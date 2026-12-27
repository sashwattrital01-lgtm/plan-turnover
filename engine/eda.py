"""Reproducible scripted EDA and data-integrity checks on the CMS Part C panel."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from engine.config import ORG_TYPES, RELEASES, SUPPRESSED_STATUSES


def _quantile_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    p10, p25, p50, p75, p90, p95 = (float(q) for q in np.percentile(arr, [10, 25, 50, 75, 90, 95]))
    skew = float(np.mean(((arr - mean) / std) ** 3)) if std > 0 and len(arr) > 2 else 0.0
    return {
        "n": int(len(arr)),
        "mean": round(mean, 3),
        "std": round(std, 3),
        "min": round(float(np.min(arr)), 3),
        "p10": round(p10, 3),
        "p25": round(p25, 3),
        "median": round(p50, 3),
        "p75": round(p75, 3),
        "p90": round(p90, 3),
        "p95": round(p95, 3),
        "max": round(float(np.max(arr)), 3),
        "iqr": round(p75 - p25, 3),
        "skew": round(skew, 3),
        "zero_count": int(np.sum(arr == 0.0)),
        "pct_ge_15": round(100.0 * float(np.mean(arr >= 15.0)), 2),
        "pct_ge_20": round(100.0 * float(np.mean(arr >= 20.0)), 2),
        "pct_ge_25": round(100.0 * float(np.mean(arr >= 25.0)), 2),
        "pct_ge_30": round(100.0 * float(np.mean(arr >= 30.0)), 2),
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    sx = float(np.std(ax))
    sy = float(np.std(ay))
    if sx == 0.0 or sy == 0.0:
        return None
    return round(float(np.corrcoef(ax, ay)[0, 1]), 4)


def run_eda(panels: dict[str, Any]) -> dict[str, Any]:
    """Compute reproducible EDA, integrity audits, transitions, and autocorrelations."""
    annual_by_year: dict[int, list[dict[str, Any]]] = panels["annual_by_year"]
    coverage_by_year: list[dict[str, Any]] = panels["coverage_by_year"]
    revisions_by_year: dict[int, dict[str, Any]] = panels["revisions_by_year"]
    years = [spec.star_year for spec in RELEASES]

    # 1. Per-year distributions
    by_year: list[dict[str, Any]] = []
    obs_maps: dict[int, dict[str, float]] = {}
    status_maps: dict[int, dict[str, str]] = {}
    non_integer_count = 0
    out_of_bounds_count = 0
    duplicate_key_count = 0
    part_d_leaked_count = 0

    for yr in years:
        recs = annual_by_year[yr]
        seen: set[str] = set()
        vals: list[float] = []
        omap: dict[str, float] = {}
        smap: dict[str, str] = {}
        for r in recs:
            cid = r["contract_id"]
            if cid in seen:
                duplicate_key_count += 1
            seen.add(cid)
            if not str(r["measure_code"]).startswith("C"):
                part_d_leaked_count += 1
            if r["part_c_eligible"]:
                smap[cid] = r["status"]
            if r["rate_pct"] is not None:
                v = float(r["rate_pct"])
                if not (0.0 <= v <= 100.0):
                    out_of_bounds_count += 1
                if abs(v - round(v)) > 1e-9:
                    non_integer_count += 1
                vals.append(v)
                omap[cid] = v
        obs_maps[yr] = omap
        status_maps[yr] = smap
        stats = _quantile_summary(vals)
        stats["star_year"] = yr
        stats["measurement_year"] = yr - 2
        by_year.append(stats)

    # 2. Pooled distribution & org-type breakdown across all Part C years
    all_obs_vals: list[float] = []
    org_vals: dict[str, list[float]] = {ot: [] for ot in ORG_TYPES}
    org_counts: Counter[str] = Counter()
    org_suppressed: Counter[str] = Counter()
    excluded_org_counts: Counter[str] = Counter()
    for yr in years:
        for r in annual_by_year[yr]:
            ot = r["org_type"] or "Unknown"
            if not r["part_c_eligible"]:
                excluded_org_counts[ot] += 1
                continue
            org_counts[ot] += 1
            if r["rate_pct"] is not None:
                all_obs_vals.append(float(r["rate_pct"]))
                org_vals.setdefault(ot, []).append(float(r["rate_pct"]))
            elif r["status"] in SUPPRESSED_STATUSES:
                org_suppressed[ot] += 1

    org_summary: list[dict[str, Any]] = []
    for ot, eligible_n in org_counts.most_common():
        vals = org_vals.get(ot, [])
        q = _quantile_summary(vals)
        org_summary.append(
            {
                "org_type": ot,
                "eligible_contract_years": int(eligible_n),
                "observed_contract_years": len(vals),
                "suppressed_contract_years": int(org_suppressed[ot]),
                "coverage_pct": round(100.0 * len(vals) / eligible_n, 2) if eligible_n else None,
                "mean_rate_pct": q.get("mean"),
                "median_rate_pct": q.get("median"),
                "p90_rate_pct": q.get("p90"),
                "max_rate_pct": q.get("max"),
            }
        )

    # 3. Autocorrelation across pooled consecutive contract pairs (lags 1, 2, 3)
    autocorr: dict[str, Any] = {}
    for lag in (1, 2, 3):
        xs: list[float] = []
        ys: list[float] = []
        for yr in years:
            prev_yr = yr - lag
            if prev_yr not in obs_maps:
                continue
            cur = obs_maps[yr]
            prv = obs_maps[prev_yr]
            for cid, yv in cur.items():
                if cid in prv:
                    xs.append(prv[cid])
                    ys.append(yv)
        autocorr[f"lag_{lag}"] = {
            "pairs": len(xs),
            "pearson_r": _pearson(xs, ys),
        }

    # 4. Year-to-year transition counts (pooled across consecutive Part C pairs)
    transitions: Counter[str] = Counter()
    for i in range(1, len(years)):
        prv = status_maps[years[i - 1]]
        cur = status_maps[years[i]]
        for cid in set(prv) | set(cur):
            s_prev = prv.get(cid, "absent")
            s_cur = cur.get(cid, "absent")
            g_prev = (
                "observed" if s_prev == "observed" else ("absent" if s_prev == "absent" else "supp")
            )
            g_cur = (
                "observed" if s_cur == "observed" else ("absent" if s_cur == "absent" else "supp")
            )
            transitions[f"{g_prev}_to_{g_cur}"] += 1

    # 5. Regime comparison (descriptive only; no causal claim)
    early_vals = [v for yr in years if yr <= 2022 for v in obs_maps[yr].values()]
    late_vals = [v for yr in years if yr >= 2023 for v in obs_maps[yr].values()]

    # 6. Revision audit across multi-vintage releases (Fall vs Spring)
    revision_audit = [
        {"star_year": yr, **rev}
        for yr, rev in sorted(revisions_by_year.items())
        if rev.get("has_multiple_vintages")
    ]

    # 7. Coverage totals
    total_elig = sum(c["part_c_eligible"] for c in coverage_by_year)
    total_obs = sum(c["observed"] for c in coverage_by_year)
    total_supp = sum(c["suppressed"] for c in coverage_by_year)
    total_not_req = sum(c["not_required"] for c in coverage_by_year)
    unique_part_c = len({cid for yr in years for cid in status_maps[yr]})
    unique_observed = len({cid for yr in years for cid in obs_maps[yr]})

    return {
        "integrity_checks": {
            "duplicate_contract_year_keys": duplicate_key_count,
            "part_d_codes_leaked": part_d_leaked_count,
            "out_of_bounds_values": out_of_bounds_count,
            "non_integer_values": non_integer_count,
            "all_passed": (
                duplicate_key_count == 0 and part_d_leaked_count == 0 and out_of_bounds_count == 0
            ),
        },
        "panel_totals": {
            "star_years": len(years),
            "first_star_year": years[0],
            "last_star_year": years[-1],
            "first_measurement_year": years[0] - 2,
            "last_measurement_year": years[-1] - 2,
            "vintages_parsed": len(panels["vintage_meta"]),
            "vintage_total_rows": panels["vintage_total_records"],
            "unique_part_c_contracts": unique_part_c,
            "unique_observed_contracts": unique_observed,
            "eligible_contract_years": total_elig,
            "observed_contract_years": total_obs,
            "suppressed_contract_years": total_supp,
            "excluded_not_required_rows": total_not_req,
            "overall_coverage_pct": round(100.0 * total_obs / total_elig, 2)
            if total_elig
            else None,
        },
        "pooled_distribution": _quantile_summary(all_obs_vals),
        "regime_comparison": {
            "early_sy2015_2022": _quantile_summary(early_vals),
            "late_sy2023_2027": _quantile_summary(late_vals),
            "mean_shift_pp": round(
                float(np.mean(late_vals)) - float(np.mean(early_vals)),
                3,
            )
            if early_vals and late_vals
            else None,
        },
        "autocorrelation": autocorr,
        "transitions_pooled": dict(sorted(transitions.items())),
        "org_type_summary": org_summary,
        "excluded_org_types": dict(excluded_org_counts.most_common()),
        "revision_audit": revision_audit,
        "distribution_by_year": by_year,
    }
