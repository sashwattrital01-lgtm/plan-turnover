"""Public analytical API for Plan Turnover (CMS Part C voluntary disenrollment)."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

from engine.config import (
    BACKTEST_YEARS,
    CMS_SOURCE_URL,
    DEFAULT_RELEASE_YEAR,
    DEFAULT_REVIEW_COUNT,
    DEFAULT_RISK_CUTOFF,
    DERIVED_DIR,
    MEASURE_CMIT_ID,
    MEASURE_LABEL,
    ORG_TYPES,
    RELEASE_BY_YEAR,
)

__all__ = ["catalog", "analyze", "clear_cache"]

VALID_VIEWS = ("contract_rates", "yearly_history")
VALID_ORG_TYPES = ("all", *ORG_TYPES)
MAX_CHART_POINTS = 500


@lru_cache(maxsize=1)
def _load_artifacts() -> dict[str, Any]:
    required = (
        "provenance.json",
        "coverage.json",
        "eda_summary.json",
        "backtest.json",
        "predictions.json",
    )
    for name in required:
        path = DERIVED_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"Derived artifact missing: {path}. Run `python -m engine.build` to generate it."
            )
    return {
        "provenance": json.loads((DERIVED_DIR / "provenance.json").read_text(encoding="utf-8")),
        "coverage": json.loads((DERIVED_DIR / "coverage.json").read_text(encoding="utf-8")),
        "eda": json.loads((DERIVED_DIR / "eda_summary.json").read_text(encoding="utf-8")),
        "backtest": json.loads((DERIVED_DIR / "backtest.json").read_text(encoding="utf-8")),
        "predictions": json.loads((DERIVED_DIR / "predictions.json").read_text(encoding="utf-8")),
    }


def clear_cache() -> None:
    """Clear in-memory derived artifact cache (useful after rebuilds or in tests)."""
    _load_artifacts.cache_clear()


def _finite_or_none(value: Any, ndigits: int | None = None) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return round(num, ndigits) if ndigits is not None else num


def catalog() -> dict[str, Any]:
    """Return service metadata, methodology summary, and normalized UI controls."""
    artifacts = _load_artifacts()
    prov = artifacts["provenance"]
    eval_years = list(BACKTEST_YEARS)
    release_options = [
        {
            "value": str(yr),
            "label": f"{yr} (CY {RELEASE_BY_YEAR[yr].measurement_year} data, {RELEASE_BY_YEAR[yr].measure_code})",
        }
        for yr in reversed(eval_years)
    ]
    org_options = [{"value": "all", "label": "All Part C contract types"}] + [
        {"value": ot, "label": ot} for ot in ORG_TYPES
    ]
    return {
        "title": "Plan Turnover",
        "description": (
            "Out-of-sample annual forecast and coverage audit of CMS Part C "
            f"'{MEASURE_LABEL}' raw percentage rates across Medicare Advantage contracts, "
            "Star Years 2015–2027 (measuring calendar years 2013–2025). "
            "Source type: official federal administrative annual measure data ZIPs."
        ),
        "source": (
            "CMS Part C & D Star Ratings Data Tables — Raw Measure Data "
            f"(CMIT {MEASURE_CMIT_ID}; annual contract aggregates only)"
        ),
        "source_url": CMS_SOURCE_URL,
        "snapshot": prov["snapshot_date"],
        "methods": [
            (
                "Program-aware versioned extraction: maps CMS Part C measure codes across releases "
                "(2015–2027: C30, C27, C27, C29, C30, C29, C28, C24, C24, C26, C26, C29, C28) "
                "while strictly excluding Part D codes (D03/D04/D05) and all Star scores."
            ),
            (
                "Contract/year/vintage panel: tracks 18 CSV vintages (Fall and Spring for 2015–2019, "
                "annual releases for 2020–2027) to separate within-year vintage revisions from "
                "year-over-year rate changes, plus suppressed, new, and vanished contract counts."
            ),
            (
                "Leak-free rolling evaluation (Star Years 2019–2027): fits lag-based partially pooled "
                "ridge regression predicting centered deviation from prior-year market mean using "
                "only releases <= T-1 (with parent-org leave-one-out and org-type pooling) and "
                "compares directly against prior-year carry-forward in percentage points (pp)."
            ),
            (
                "Decision review queue & empirical intervals: ranks contracts by predicted turnover "
                "against the risk cutoff and review limit, paired with 80% prediction intervals "
                "calibrated strictly from past out-of-sample residuals."
            ),
        ],
        "controls": [
            {
                "key": "release",
                "label": "Star Ratings release",
                "type": "select",
                "options": release_options,
                "default": str(DEFAULT_RELEASE_YEAR),
            },
            {
                "key": "risk_cutoff",
                "label": "High-risk cutoff",
                "type": "range",
                "min": 5,
                "max": 45,
                "step": 1,
                "default": DEFAULT_RISK_CUTOFF,
                "unit": "%",
            },
            {
                "key": "review_count",
                "label": "Contracts to review",
                "type": "range",
                "min": 5,
                "max": 100,
                "step": 5,
                "default": DEFAULT_REVIEW_COUNT,
                "unit": "contracts",
            },
            {
                "key": "org_type",
                "label": "Contract type",
                "type": "select",
                "options": org_options,
                "default": "all",
            },
            {
                "key": "view",
                "label": "View",
                "type": "select",
                "options": [
                    {"value": "contract_rates", "label": "Contract rates (observed vs forecast)"},
                    {"value": "yearly_history", "label": "Yearly forecast history (MAE)"},
                ],
                "default": "contract_rates",
            },
        ],
    }


def _normalize_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        raw: dict[str, Any] = {}
    elif isinstance(params, dict):
        raw = dict(params)
    else:
        raise ValueError("params must be a dict or None")

    # release
    release_raw = raw.get("release", str(DEFAULT_RELEASE_YEAR))
    if not isinstance(release_raw, str):
        raise ValueError("release must be a string Star Year (e.g. '2027')")
    valid_releases = {str(y) for y in BACKTEST_YEARS}
    if release_raw not in valid_releases:
        raise ValueError(
            f"Unsupported release {release_raw!r}; expected one of {sorted(valid_releases)}"
        )
    release_yr = int(release_raw)

    # risk_cutoff
    cutoff_raw = raw.get("risk_cutoff", DEFAULT_RISK_CUTOFF)
    if isinstance(cutoff_raw, bool) or not isinstance(cutoff_raw, (int, float)):
        raise ValueError("risk_cutoff must be numeric")
    cutoff = float(cutoff_raw)
    if not math.isfinite(cutoff) or not (5.0 <= cutoff <= 45.0):
        raise ValueError("risk_cutoff must be finite and within [5, 45]")

    # review_count
    review_raw = raw.get("review_count", DEFAULT_REVIEW_COUNT)
    if isinstance(review_raw, bool) or not isinstance(review_raw, (int, float)):
        raise ValueError("review_count must be numeric")
    if not math.isfinite(float(review_raw)) or float(review_raw) != int(review_raw):
        raise ValueError("review_count must be an integer")
    review_count = int(review_raw)
    if not (5 <= review_count <= 100):
        raise ValueError("review_count must be within [5, 100]")

    # org_type
    org_raw = raw.get("org_type", "all")
    if not isinstance(org_raw, str) or org_raw not in VALID_ORG_TYPES:
        raise ValueError(f"Invalid org_type {org_raw!r}; expected one of {VALID_ORG_TYPES}")

    # view
    view_raw = raw.get("view", "contract_rates")
    if not isinstance(view_raw, str) or view_raw not in VALID_VIEWS:
        raise ValueError(f"Invalid view {view_raw!r}; expected one of {VALID_VIEWS}")

    return {
        "release": str(release_yr),
        "release_year": release_yr,
        "risk_cutoff": round(cutoff, 2),
        "review_count": review_count,
        "org_type": org_raw,
        "view": view_raw,
    }


def _compute_slice_metrics(
    items: list[dict[str, Any]],
    risk_cutoff: float,
    review_count: int,
) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "ridge_mae": None,
            "ridge_rmse": None,
            "ridge_bias": None,
            "cf_mae": None,
            "cf_rmse": None,
            "cf_bias": None,
            "delta_mae": None,
            "delta_mae_pct": None,
            "pi80_coverage_pct": None,
            "actual_high_risk_count": 0,
            "reviewed_count": 0,
            "ridge_flagged_count": 0,
            "ridge_reviewed_hits": 0,
            "ridge_precision_pct": None,
            "ridge_recall_pct": None,
            "ridge_reviewed_mean_actual": None,
            "cf_reviewed_hits": 0,
            "cf_precision_pct": None,
            "cf_recall_pct": None,
            "all_mean_actual": None,
            "lift_pct": None,
            "ranked_ridge": [],
        }

    abs_ridge = [abs(x["p"] - x["a"]) for x in items]
    sq_ridge = [(x["p"] - x["a"]) ** 2 for x in items]
    err_ridge = [x["p"] - x["a"] for x in items]

    abs_cf = [abs(x["cf"] - x["a"]) for x in items]
    sq_cf = [(x["cf"] - x["a"]) ** 2 for x in items]
    err_cf = [x["cf"] - x["a"] for x in items]

    covered = sum(1 for x in items if x["lo"] <= x["a"] <= x["hi"])

    ridge_mae = sum(abs_ridge) / n
    ridge_rmse = math.sqrt(sum(sq_ridge) / n)
    ridge_bias = sum(err_ridge) / n
    cf_mae = sum(abs_cf) / n
    cf_rmse = math.sqrt(sum(sq_cf) / n)
    cf_bias = sum(err_cf) / n
    delta_mae = ridge_mae - cf_mae
    delta_mae_pct = (100.0 * delta_mae / cf_mae) if cf_mae > 0 else None

    ranked_ridge = sorted(items, key=lambda x: (-x["p"], x["id"]))
    ranked_cf = sorted(items, key=lambda x: (-x["cf"], x["id"]))

    actual_high = [x for x in items if x["a"] >= risk_cutoff]
    actual_high_n = len(actual_high)
    ridge_flagged_n = sum(1 for x in items if x["p"] >= risk_cutoff)

    rev_ridge = ranked_ridge[:review_count]
    rev_cf = ranked_cf[:review_count]
    k_rev = len(rev_ridge)

    ridge_hits = sum(1 for x in rev_ridge if x["a"] >= risk_cutoff)
    cf_hits = sum(1 for x in rev_cf if x["a"] >= risk_cutoff)

    ridge_prec = (100.0 * ridge_hits / k_rev) if k_rev else None
    cf_prec = (100.0 * cf_hits / k_rev) if k_rev else None
    ridge_rec = (100.0 * ridge_hits / actual_high_n) if actual_high_n else None
    cf_rec = (100.0 * cf_hits / actual_high_n) if actual_high_n else None

    all_mean = sum(x["a"] for x in items) / n
    rev_mean = sum(x["a"] for x in rev_ridge) / k_rev if k_rev else None
    lift_pct = (
        (100.0 * (rev_mean - all_mean) / all_mean)
        if (rev_mean is not None and all_mean > 0)
        else None
    )

    return {
        "n": n,
        "ridge_mae": round(ridge_mae, 3),
        "ridge_rmse": round(ridge_rmse, 3),
        "ridge_bias": round(ridge_bias, 3),
        "cf_mae": round(cf_mae, 3),
        "cf_rmse": round(cf_rmse, 3),
        "cf_bias": round(cf_bias, 3),
        "delta_mae": round(delta_mae, 3),
        "delta_mae_pct": round(delta_mae_pct, 2) if delta_mae_pct is not None else None,
        "pi80_coverage_pct": round(100.0 * covered / n, 2),
        "actual_high_risk_count": actual_high_n,
        "reviewed_count": k_rev,
        "ridge_flagged_count": ridge_flagged_n,
        "ridge_reviewed_hits": ridge_hits,
        "ridge_precision_pct": round(ridge_prec, 2) if ridge_prec is not None else None,
        "ridge_recall_pct": round(ridge_rec, 2) if ridge_rec is not None else None,
        "ridge_reviewed_mean_actual": round(rev_mean, 2) if rev_mean is not None else None,
        "cf_reviewed_hits": cf_hits,
        "cf_precision_pct": round(cf_prec, 2) if cf_prec is not None else None,
        "cf_recall_pct": round(cf_rec, 2) if cf_rec is not None else None,
        "all_mean_actual": round(all_mean, 2),
        "lift_pct": round(lift_pct, 1) if lift_pct is not None else None,
        "ranked_ridge": ranked_ridge,
    }


def _build_chart_contract_rates(
    ranked_ridge: list[dict[str, Any]],
    release_yr: int,
    org_type: str,
) -> dict[str, Any]:
    meas_yr = RELEASE_BY_YEAR[release_yr].measurement_year
    pts = [
        {
            "x": x["id"],
            "a": _finite_or_none(x["a"], 2),
            "b": _finite_or_none(x["p"], 2),
            "lo": _finite_or_none(x["lo"], 2),
            "hi": _finite_or_none(x["hi"], 2),
        }
        for x in ranked_ridge[:MAX_CHART_POINTS]
    ]
    scope = "All Part C" if org_type == "all" else org_type
    return {
        "title": f"SY {release_yr} (CY {meas_yr}) Contract Turnover Rates — {scope} (n={len(ranked_ridge)})",
        "unit": "%",
        "a": "Observed",
        "b": "Forecast",
        "points": pts,
    }


def _build_chart_yearly_history(yearly_bt: list[dict[str, Any]]) -> dict[str, Any]:
    pts = [
        {
            "x": f"{y['star_year']} (CY {str(y['measurement_year'])[-2:]})",
            "a": _finite_or_none(y["ridge"]["mae"], 3),
            "b": _finite_or_none(y["carry_forward"]["mae"], 3),
        }
        for y in yearly_bt
    ]
    return {
        "title": "Rolling Out-of-Sample Forecast Error (SY 2019–2027, matched contracts)",
        "unit": "pp",
        "a": "Ridge MAE",
        "b": "Carry-forward MAE",
        "points": pts,
    }


def analyze(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run offline analytical query against precomputed CMS Part C artifacts."""
    cfg = _normalize_params(params)
    artifacts = _load_artifacts()

    release_yr: int = cfg["release_year"]
    risk_cutoff: float = cfg["risk_cutoff"]
    review_count: int = cfg["review_count"]
    org_type: str = cfg["org_type"]
    view: str = cfg["view"]

    coverage_by_year = artifacts["coverage"]["coverage_by_year"]
    revisions_by_year = artifacts["coverage"]["revisions_by_year"]
    cov_row = next(c for c in coverage_by_year if c["star_year"] == release_yr)

    raw_preds = artifacts["predictions"]["predictions_by_year"][str(release_yr)]
    filtered = raw_preds if org_type == "all" else [x for x in raw_preds if x["ot"] == org_type]
    slice_stats = _compute_slice_metrics(filtered, risk_cutoff, review_count)

    yearly_bt = artifacts["backtest"]["yearly"]
    bt_by_year = {y["star_year"]: y for y in yearly_bt}
    spec = RELEASE_BY_YEAR[release_yr]

    # Build the 4 required KPI metrics
    if slice_stats["n"] > 0:
        sign = "+" if (slice_stats["delta_mae"] or 0.0) > 0 else ""
        ridge_detail = (
            f"{sign}{slice_stats['delta_mae']:.3f} pp vs carry-forward "
            f"({sign}{slice_stats['delta_mae_pct']:.1f}%), RMSE {slice_stats['ridge_rmse']:.2f} pp, "
            f"80% PI cov {slice_stats['pi80_coverage_pct']:.1f}% (n={slice_stats['n']})"
        )
        cf_detail = (
            f"Prior-year rate baseline; RMSE {slice_stats['cf_rmse']:.2f} pp, "
            f"bias {slice_stats['cf_bias']:+.2f} pp on matched contracts"
        )
        prec_detail = (
            f"{slice_stats['ridge_reviewed_hits']}/{slice_stats['reviewed_count']} reviewed >= {risk_cutoff:.0f}% "
            f"(vs {slice_stats['cf_reviewed_hits']}/{slice_stats['reviewed_count']} baseline); "
            f"recall {slice_stats['ridge_recall_pct']:.1f}%"
            if slice_stats["ridge_recall_pct"] is not None
            else f"{slice_stats['ridge_reviewed_hits']}/{slice_stats['reviewed_count']} reviewed >= {risk_cutoff:.0f}%; 0 actual high-risk contracts in slice"
        )
    else:
        ridge_detail = f"No matched contracts for org_type='{org_type}' in SY {release_yr}"
        cf_detail = "Undefined for empty filtered slice"
        prec_detail = "Undefined for empty filtered slice"

    cov_detail = (
        f"{cov_row['observed']}/{cov_row['part_c_eligible']} Part C eligible; "
        f"{cov_row['suppressed']} suppressed, {cov_row['new_contracts']} new, "
        f"{cov_row['vanished_contracts']} vanished, {cov_row['vintage_revisions']} vintage revisions"
    )

    metrics = [
        {
            "label": "Ridge MAE",
            "value": _finite_or_none(slice_stats["ridge_mae"], 3),
            "unit": "pp",
            "detail": ridge_detail,
        },
        {
            "label": "Carry-forward MAE",
            "value": _finite_or_none(slice_stats["cf_mae"], 3),
            "unit": "pp",
            "detail": cf_detail,
        },
        {
            "label": "High-Risk Precision",
            "value": _finite_or_none(slice_stats["ridge_precision_pct"], 2),
            "unit": "%",
            "detail": prec_detail,
        },
        {
            "label": "Measure Coverage",
            "value": _finite_or_none(cov_row["coverage_pct"], 2),
            "unit": "%",
            "detail": cov_detail,
        },
    ]

    if view == "contract_rates":
        chart = _build_chart_contract_rates(slice_stats["ranked_ridge"], release_yr, org_type)
        rows = [
            {
                "Contract": x["id"],
                "Organization": x["nm"],
                "Org Type": x["ot"],
                "Parent Org": x["po"],
                "Observed (%)": _finite_or_none(x["a"], 2),
                "Forecast (%)": _finite_or_none(x["p"], 2),
                "Prior Rate (%)": _finite_or_none(x["pr"], 2),
                "Error (pp)": _finite_or_none(x["p"] - x["a"], 2),
                "Baseline Error (pp)": _finite_or_none(x["cf"] - x["a"], 2),
                "Review Flag": "Flagged" if x["p"] >= risk_cutoff else "Watch",
                "Actual High Risk": x["a"] >= risk_cutoff,
            }
            for x in slice_stats["ranked_ridge"][:review_count]
        ]
    else:
        chart = _build_chart_yearly_history(yearly_bt)
        rows = []
        for c in coverage_by_year:
            bt = bt_by_year.get(c["star_year"])
            rows.append(
                {
                    "Star Year": c["star_year"],
                    "Measured CY": c["measurement_year"],
                    "Measure Code": c["measure_code"],
                    "Part C Eligible": c["part_c_eligible"],
                    "Observed": c["observed"],
                    "Suppressed": c["suppressed"],
                    "Coverage (%)": _finite_or_none(c["coverage_pct"], 2),
                    "New": c["new_contracts"],
                    "Vanished": c["vanished_contracts"],
                    "Revisions": c["vintage_revisions"],
                    "Mean Rate (%)": _finite_or_none(c["mean_rate_pct"], 2),
                    "Ridge MAE (pp)": _finite_or_none(bt["ridge"]["mae"], 3) if bt else None,
                    "Carry-forward MAE (pp)": _finite_or_none(bt["carry_forward"]["mae"], 3)
                    if bt
                    else None,
                }
            )

    if slice_stats["n"] == 0:
        note = (
            f"No matched lag-1 Part C contracts found for org_type='{org_type}' in Star Year {release_yr} "
            f"(code {spec.measure_code}, CY {spec.measurement_year}). "
            "Excludes Part D codes (D03/D04/D05), all Star scores, PDP/E rows, and private records. "
            "Units: rates in %, forecast errors in percentage points (pp)."
        )
    else:
        note = (
            f"Star Year {release_yr} ({spec.measure_code}) measures CY {spec.measurement_year} voluntary "
            f"disenrollment; release-level coverage is {cov_row['observed']}/{cov_row['part_c_eligible']} "
            f"Part C contracts ({cov_row['not_required']} PDP/E non-required excluded). "
            "Excludes Part D codes (D03/D04/D05), all Star scores, and beneficiary-level records. "
            "Units: rates in %, errors in percentage points (pp)."
        )

    model_for_year = next(
        (m for m in artifacts["backtest"]["model_history"] if m["star_year"] == release_yr),
        None,
    )

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows,
        "note": note,
        "extra": {
            "selected": {
                "release": cfg["release"],
                "risk_cutoff": risk_cutoff,
                "review_count": review_count,
                "org_type": org_type,
                "view": view,
                "measurement_year": spec.measurement_year,
                "measure_code": spec.measure_code,
            },
            "review_summary": {k: v for k, v in slice_stats.items() if k != "ranked_ridge"},
            "coverage": {
                "selected_release": cov_row,
                "selected_revisions": revisions_by_year.get(str(release_yr)),
                "coverage_by_year": coverage_by_year,
            },
            "historical_2027_check": artifacts["backtest"]["historical_2027_check"],
            "yearly_history": yearly_bt,
            "overall_backtest": artifacts["backtest"]["overall"],
            "all_observed_backtest": artifacts["backtest"]["all_observed_summary"],
            "model_info": {
                "selected_release_model": model_for_year,
                "feature_names": artifacts["backtest"]["feature_names"],
                "alpha_grid": artifacts["backtest"]["alpha_grid"],
            },
            "eda": artifacts["eda"],
            "measure_codes": [
                {
                    "star_year": r["star_year"],
                    "measurement_year": r["measurement_year"],
                    "measure_code": r["measure_code"],
                    "release_label": r["release_label"],
                }
                for r in artifacts["provenance"]["releases"]
            ],
            "provenance": {
                "source": artifacts["provenance"]["source"],
                "source_url": artifacts["provenance"]["source_url"],
                "measure_cmit_id": artifacts["provenance"]["measure_cmit_id"],
                "snapshot_date": artifacts["provenance"]["snapshot_date"],
                "exclusions": artifacts["provenance"]["exclusions"],
                "vintages_parsed": len(artifacts["provenance"]["vintages"]),
            },
        },
    }
