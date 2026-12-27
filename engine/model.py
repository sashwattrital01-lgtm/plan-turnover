"""Leak-free rolling backtest with partially pooled ridge regression and carry-forward."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.config import BACKTEST_YEARS, ORG_TYPES, RELEASES

ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

FEATURE_NAMES: tuple[str, ...] = (
    "lag1_dev",
    "lag2_dev",
    "has_lag2",
    "hist_dev",
    "parent_dev",
    "obs_tenure",
    *(f"org_{ot.lower().replace(' ', '_')}" for ot in ORG_TYPES),
)


@dataclass(frozen=True)
class SampleRow:
    """Strictly past-only feature vector paired with realized Star Year outcome."""

    star_year: int
    measurement_year: int
    contract_id: str
    contract_name: str
    org_type: str
    parent_org: str
    actual: float
    prior_rate: float | None  # y_{i, T-1} if observed
    prior_market_mean: float  # mu_{T-1}
    features: list[float]


def _normalize_parent(parent_org: str) -> str:
    return " ".join(parent_org.strip().lower().split())


def build_feature_samples(
    annual_by_year: dict[int, list[dict[str, Any]]],
    *,
    matched_only: bool = True,
) -> dict[int, list[SampleRow]]:
    """Build strictly causal lag features for every target Star Year >= 2016.

    For target Star Year T, every feature, mean anchor, historical average,
    tenure count, and leave-one-out parent-org deviation uses ONLY releases <= T - 1.
    """
    years = sorted(annual_by_year.keys())
    obs_by_year: dict[int, dict[str, float]] = {}
    meta_by_year: dict[int, dict[str, dict[str, Any]]] = {}
    mean_by_year: dict[int, float] = {}
    parent_stats_by_year: dict[int, dict[str, tuple[float, int]]] = {}

    for yr in years:
        omap: dict[str, float] = {}
        mmap: dict[str, dict[str, Any]] = {}
        for r in annual_by_year[yr]:
            if not r["part_c_eligible"]:
                continue
            cid = r["contract_id"]
            mmap[cid] = r
            if r["rate_pct"] is not None:
                omap[cid] = float(r["rate_pct"])
        obs_by_year[yr] = omap
        meta_by_year[yr] = mmap
        mean_by_year[yr] = float(np.mean(list(omap.values()))) if omap else 0.0

        # Parent-org sum/count of centered deviations for leave-one-out pooling
        p_sum: dict[str, float] = defaultdict(float)
        p_cnt: dict[str, int] = defaultdict(int)
        mu = mean_by_year[yr]
        for cid, val in omap.items():
            po = _normalize_parent(mmap[cid]["parent_org"])
            if po:
                p_sum[po] += val - mu
                p_cnt[po] += 1
        parent_stats_by_year[yr] = {po: (p_sum[po], p_cnt[po]) for po in p_sum}

    samples_by_year: dict[int, list[SampleRow]] = {}
    # Running historical deviations strictly BEFORE current target year yr
    hist_devs: dict[str, list[float]] = defaultdict(list)

    for idx, yr in enumerate(years):
        if idx >= 1:
            prev_yr = years[idx - 1]
            prev2_yr = years[idx - 2] if idx >= 2 else None
            mu_prev = mean_by_year[prev_yr]
            mu_prev2 = mean_by_year[prev2_yr] if prev2_yr is not None else 0.0
            prev_obs = obs_by_year[prev_yr]
            prev2_obs = obs_by_year[prev2_yr] if prev2_yr is not None else {}
            prev_parent = parent_stats_by_year[prev_yr]
            cur_obs = obs_by_year[yr]
            cur_meta = meta_by_year[yr]

            year_samples: list[SampleRow] = []
            for cid in sorted(cur_obs):
                has_lag1 = cid in prev_obs
                if matched_only and not has_lag1:
                    continue
                actual = cur_obs[cid]
                rec = cur_meta[cid]
                ot = rec["org_type"]
                po_norm = _normalize_parent(rec["parent_org"])

                lag1_dev = (prev_obs[cid] - mu_prev) if has_lag1 else 0.0
                has_lag2 = cid in prev2_obs
                lag2_dev = (prev2_obs[cid] - mu_prev2) if has_lag2 else 0.0

                prior_hist = hist_devs.get(cid, [])
                hist_dev = float(np.mean(prior_hist)) if prior_hist else 0.0
                tenure = float(np.log1p(len(prior_hist)))

                # Leave-one-out parent organization deviation from prior year ONLY
                parent_dev = 0.0
                if po_norm and po_norm in prev_parent:
                    tot_s, tot_n = prev_parent[po_norm]
                    if has_lag1:
                        # Exclude contract i itself if it belongs to same parent in prev_yr
                        prev_po = _normalize_parent(meta_by_year[prev_yr][cid]["parent_org"])
                        if prev_po == po_norm:
                            tot_s -= prev_obs[cid] - mu_prev
                            tot_n -= 1
                    if tot_n > 0:
                        parent_dev = tot_s / tot_n

                org_ohe = [1.0 if ot == name else 0.0 for name in ORG_TYPES]
                feats = [
                    lag1_dev,
                    lag2_dev,
                    1.0 if has_lag2 else 0.0,
                    hist_dev,
                    parent_dev,
                    tenure,
                    *org_ohe,
                ]
                year_samples.append(
                    SampleRow(
                        star_year=yr,
                        measurement_year=yr - 2,
                        contract_id=cid,
                        contract_name=rec["contract_name"],
                        org_type=ot,
                        parent_org=rec["parent_org"],
                        actual=actual,
                        prior_rate=prev_obs[cid] if has_lag1 else None,
                        prior_market_mean=mu_prev,
                        features=feats,
                    )
                )
            samples_by_year[yr] = year_samples

        # AFTER creating target-year yr samples, update running history with yr
        mu_cur = mean_by_year[yr]
        for cid, val in obs_by_year[yr].items():
            hist_devs[cid].append(val - mu_cur)

    return samples_by_year


def _fit_ridge(
    x_train: np.ndarray,
    z_train: np.ndarray,
    alpha: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered-target ridge regression with unpenalized intercept and standardized X."""
    x_mean = np.mean(x_train, axis=0)
    x_std = np.std(x_train, axis=0)
    safe_std = np.where(x_std > 1e-12, x_std, 1.0)
    x_scaled = (x_train - x_mean) / safe_std

    n_samples, n_features = x_scaled.shape
    design = np.column_stack([np.ones(n_samples, dtype=np.float64), x_scaled])
    penalty = np.zeros((n_features + 1, n_features + 1), dtype=np.float64)
    for j in range(1, n_features + 1):
        penalty[j, j] = alpha

    a_mat = design.T @ design + penalty
    b_vec = design.T @ z_train
    weights = np.linalg.solve(a_mat, b_vec)
    intercept = float(weights[0])
    coef = weights[1:]
    return intercept, coef, x_mean, safe_std


def _predict_ridge(
    x: np.ndarray,
    mu_prev: np.ndarray,
    intercept: float,
    coef: np.ndarray,
    x_mean: np.ndarray,
    safe_std: np.ndarray,
) -> np.ndarray:
    x_scaled = (x - x_mean) / safe_std
    raw = mu_prev + intercept + x_scaled @ coef
    return np.clip(raw, 0.0, 100.0)


def _select_alpha(
    train_by_year: dict[int, list[SampleRow]],
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> float:
    """Select ridge alpha via strictly internal expanding-window MAE on training years."""
    train_years = sorted(train_by_year.keys())
    if len(train_years) < 2:
        return 100.0

    # Use up to the last 3 training years as inner validation folds (all <= T-1)
    val_years = train_years[max(1, len(train_years) - 3) :]
    best_alpha = 100.0
    best_mae = float("inf")

    for alpha in alpha_grid:
        abs_errors: list[float] = []
        for vy in val_years:
            sub_train = [s for y in train_years if y < vy for s in train_by_year[y]]
            val_rows = train_by_year[vy]
            if len(sub_train) < 20 or not val_rows:
                continue
            x_tr = np.asarray([s.features for s in sub_train], dtype=np.float64)
            z_tr = np.asarray([s.actual - s.prior_market_mean for s in sub_train], dtype=np.float64)
            x_va = np.asarray([s.features for s in val_rows], dtype=np.float64)
            mu_va = np.asarray([s.prior_market_mean for s in val_rows], dtype=np.float64)
            y_va = np.asarray([s.actual for s in val_rows], dtype=np.float64)
            intercept, coef, x_mean, safe_std = _fit_ridge(x_tr, z_tr, alpha)
            preds = _predict_ridge(x_va, mu_va, intercept, coef, x_mean, safe_std)
            abs_errors.extend(np.abs(y_va - preds).tolist())
        if abs_errors:
            mae = float(np.mean(abs_errors))
            if mae < best_mae:
                best_mae = mae
                best_alpha = alpha

    return best_alpha


def _score_predictions(
    actuals: np.ndarray,
    preds: np.ndarray,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> dict[str, Any]:
    if len(actuals) == 0:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "median_ae": None,
            "pi80_coverage_pct": None,
        }
    err = preds - actuals
    abs_err = np.abs(err)
    out: dict[str, Any] = {
        "n": int(len(actuals)),
        "mae": round(float(np.mean(abs_err)), 3),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "bias": round(float(np.mean(err)), 3),
        "median_ae": round(float(np.median(abs_err)), 3),
        "pi80_coverage_pct": None,
    }
    if lo is not None and hi is not None:
        covered = (actuals >= lo) & (actuals <= hi)
        out["pi80_coverage_pct"] = round(100.0 * float(np.mean(covered)), 2)
    return out


def _run_cohort_backtest(
    samples_by_year: dict[int, list[SampleRow]],
    eval_years: tuple[int, ...],
    *,
    warmup_year: int = 2018,
) -> dict[str, Any]:
    """Run expanding-window rolling evaluation over eval_years with past-only residuals."""
    all_target_years = sorted(samples_by_year.keys())
    prior_oos_residuals: list[float] = []
    # Also track per-year predictions & models
    yearly_results: list[dict[str, Any]] = []
    predictions_by_year: dict[int, list[dict[str, Any]]] = {}
    model_history: list[dict[str, Any]] = []

    pooled_actual: list[float] = []
    pooled_ridge: list[float] = []
    pooled_cf: list[float] = []
    pooled_mean: list[float] = []
    pooled_lo: list[float] = []
    pooled_hi: list[float] = []

    start_year = min(warmup_year, eval_years[0])
    for target_yr in all_target_years:
        if target_yr < start_year:
            continue
        train_map = {y: samples_by_year[y] for y in all_target_years if y < target_yr}
        train_rows = [s for y in sorted(train_map) for s in train_map[y]]
        test_rows = samples_by_year[target_yr]
        if len(train_rows) < 30 or not test_rows:
            continue

        alpha = _select_alpha(train_map)
        x_tr = np.asarray([s.features for s in train_rows], dtype=np.float64)
        z_tr = np.asarray([s.actual - s.prior_market_mean for s in train_rows], dtype=np.float64)
        intercept, coef, x_mean, safe_std = _fit_ridge(x_tr, z_tr, alpha)

        x_te = np.asarray([s.features for s in test_rows], dtype=np.float64)
        mu_te = np.asarray([s.prior_market_mean for s in test_rows], dtype=np.float64)
        y_te = np.asarray([s.actual for s in test_rows], dtype=np.float64)
        cf_te = np.asarray(
            [s.prior_rate if s.prior_rate is not None else s.prior_market_mean for s in test_rows],
            dtype=np.float64,
        )
        ridge_te = _predict_ridge(x_te, mu_te, intercept, coef, x_mean, safe_std)

        # Empirical 80% interval from strictly past OOS residuals (fallback to training residuals)
        if len(prior_oos_residuals) >= 50:
            q10, q90 = (float(q) for q in np.percentile(prior_oos_residuals, [10, 90]))
            interval_source = "past_oos_residuals"
        else:
            tr_preds = _predict_ridge(
                x_tr,
                np.asarray([s.prior_market_mean for s in train_rows], dtype=np.float64),
                intercept,
                coef,
                x_mean,
                safe_std,
            )
            tr_actual = np.asarray([s.actual for s in train_rows], dtype=np.float64)
            q10, q90 = (float(q) for q in np.percentile(tr_actual - tr_preds, [10, 90]))
            interval_source = "in_sample_train_residuals"

        lo_te = np.clip(ridge_te + q10, 0.0, 100.0)
        hi_te = np.clip(ridge_te + q90, 0.0, 100.0)

        # Record ONLY evaluated backtest years (warmup_year feeds OOS residuals only)
        if target_yr in eval_years:
            ridge_sc = _score_predictions(y_te, ridge_te, lo_te, hi_te)
            cf_sc = _score_predictions(y_te, cf_te)
            mean_sc = _score_predictions(y_te, mu_te)
            delta_mae = (
                round(ridge_sc["mae"] - cf_sc["mae"], 3)
                if ridge_sc["mae"] is not None and cf_sc["mae"] is not None
                else None
            )
            delta_pct = (
                round(100.0 * (ridge_sc["mae"] - cf_sc["mae"]) / cf_sc["mae"], 2)
                if cf_sc["mae"] not in (None, 0.0) and ridge_sc["mae"] is not None
                else None
            )
            yearly_results.append(
                {
                    "star_year": target_yr,
                    "measurement_year": target_yr - 2,
                    "train_start_year": min(train_map),
                    "train_end_year": max(train_map),
                    "train_n": len(train_rows),
                    "test_n": len(test_rows),
                    "alpha": alpha,
                    "interval_source": interval_source,
                    "pi_q10_pp": round(q10, 3),
                    "pi_q90_pp": round(q90, 3),
                    "observed_mean_pct": round(float(np.mean(y_te)), 3),
                    "ridge_mean_pct": round(float(np.mean(ridge_te)), 3),
                    "prior_market_mean_pct": round(float(np.mean(mu_te)), 3),
                    "ridge": ridge_sc,
                    "carry_forward": cf_sc,
                    "market_mean": mean_sc,
                    "ridge_minus_cf_mae_pp": delta_mae,
                    "ridge_vs_cf_mae_pct": delta_pct,
                }
            )
            model_history.append(
                {
                    "star_year": target_yr,
                    "train_years": [min(train_map), max(train_map)],
                    "alpha": alpha,
                    "intercept": round(intercept, 4),
                    "coefficients": {
                        name: round(float(val), 4)
                        for name, val in zip(FEATURE_NAMES, coef, strict=True)
                    },
                }
            )
            rows_out: list[dict[str, Any]] = []
            for s, pr, lo_v, hi_v, cf_v in zip(
                test_rows, ridge_te, lo_te, hi_te, cf_te, strict=True
            ):
                rows_out.append(
                    {
                        "id": s.contract_id,
                        "nm": s.contract_name,
                        "ot": s.org_type,
                        "po": s.parent_org,
                        "a": round(float(s.actual), 2),
                        "p": round(float(pr), 2),
                        "lo": round(float(lo_v), 2),
                        "hi": round(float(hi_v), 2),
                        "cf": round(float(cf_v), 2),
                        "pr": round(float(s.prior_rate), 2) if s.prior_rate is not None else None,
                    }
                )
            predictions_by_year[target_yr] = rows_out

            pooled_actual.extend(y_te.tolist())
            pooled_ridge.extend(ridge_te.tolist())
            pooled_cf.extend(cf_te.tolist())
            pooled_mean.extend(mu_te.tolist())
            pooled_lo.extend(lo_te.tolist())
            pooled_hi.extend(hi_te.tolist())

        # Append THIS year's OOS residuals AFTER scoring so future years can use them
        prior_oos_residuals.extend((y_te - ridge_te).tolist())

    p_act = np.asarray(pooled_actual, dtype=np.float64)
    p_rid = np.asarray(pooled_ridge, dtype=np.float64)
    p_cf = np.asarray(pooled_cf, dtype=np.float64)
    p_mu = np.asarray(pooled_mean, dtype=np.float64)
    p_lo = np.asarray(pooled_lo, dtype=np.float64)
    p_hi = np.asarray(pooled_hi, dtype=np.float64)

    overall_ridge = _score_predictions(p_act, p_rid, p_lo, p_hi)
    overall_cf = _score_predictions(p_act, p_cf)
    overall_mean = _score_predictions(p_act, p_mu)

    return {
        "overall": {
            "eval_years": list(eval_years),
            "ridge": overall_ridge,
            "carry_forward": overall_cf,
            "market_mean": overall_mean,
            "ridge_minus_cf_mae_pp": round(overall_ridge["mae"] - overall_cf["mae"], 3)
            if overall_ridge["mae"] is not None and overall_cf["mae"] is not None
            else None,
            "ridge_vs_cf_mae_pct": round(
                100.0 * (overall_ridge["mae"] - overall_cf["mae"]) / overall_cf["mae"], 2
            )
            if overall_cf["mae"] not in (None, 0.0) and overall_ridge["mae"] is not None
            else None,
        },
        "yearly": yearly_results,
        "predictions_by_year": predictions_by_year,
        "model_history": model_history,
    }


def run_backtest(
    annual_by_year: dict[int, list[dict[str, Any]]],
    coverage_by_year: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run matched-lag and all-observed rolling evaluations plus historical 2027 check."""
    matched_samples = build_feature_samples(annual_by_year, matched_only=True)
    all_obs_samples = build_feature_samples(annual_by_year, matched_only=False)

    matched_bt = _run_cohort_backtest(matched_samples, BACKTEST_YEARS, warmup_year=2018)
    all_obs_bt = _run_cohort_backtest(all_obs_samples, BACKTEST_YEARS, warmup_year=2018)

    # Explicit historical 2027 check (Star Year 2027 measures CY 2025)
    cov_2027 = next((c for c in coverage_by_year if c["star_year"] == 2027), None)
    bt_2027 = next((y for y in matched_bt["yearly"] if y["star_year"] == 2027), None)
    all_2027 = next((y for y in all_obs_bt["yearly"] if y["star_year"] == 2027), None)
    spec_2027 = next(r for r in RELEASES if r.star_year == 2027)

    historical_2027_check = {
        "star_year": 2027,
        "measurement_year": 2025,
        "measure_code": spec_2027.measure_code,
        "release_label": spec_2027.release_label,
        "trained_through_star_year": 2026,
        "trained_through_measurement_year": 2024,
        "coverage": cov_2027,
        "matched_lag": bt_2027,
        "all_observed_with_fallback": all_2027,
    }

    return {
        "feature_names": list(FEATURE_NAMES),
        "alpha_grid": list(ALPHA_GRID),
        "eval_years": list(BACKTEST_YEARS),
        "matched": matched_bt,
        "all_observed_summary": {
            "overall": all_obs_bt["overall"],
            "yearly": all_obs_bt["yearly"],
        },
        "historical_2027_check": historical_2027_check,
    }
