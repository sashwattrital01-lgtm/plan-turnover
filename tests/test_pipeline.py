"""Tests for CMS ingestion, panel integrity, measure versioning, and leakage prevention."""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from engine.config import DERIVED_DIR, RELEASES
from engine.ingest import download_with_retry, ensure_raw_releases, validate_zip
from engine.model import build_feature_samples, run_backtest
from engine.panel import parse_value


def _load_json(name: str):
    return json.loads((DERIVED_DIR / name).read_text(encoding="utf-8"))


def test_parse_value_handles_numeric_and_suppression():
    assert parse_value(" 14% ") == (14.0, "observed")
    assert parse_value("0%") == (0.0, "observed")
    assert parse_value("23.5%") == (23.5, "observed")
    assert parse_value("Plan not required to report measure ") == (None, "not_required")
    assert parse_value("Not enough data available") == (None, "not_enough_data")
    assert parse_value("Plan too new to be measured") == (None, "too_new")
    assert parse_value("No data available") == (None, "no_data")
    assert parse_value("") == (None, "no_data")
    with pytest.raises(ValueError, match="Out-of-range"):
        parse_value("105%")
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_value("STAR_5")


def test_versioned_part_c_measure_codes_and_no_part_d():
    prov = _load_json("provenance.json")
    code_by_year = {r["star_year"]: r["measure_code"] for r in prov["releases"]}
    # Verified 2024–2027 Part C codes explicitly required by spec
    assert code_by_year[2024] == "C26"
    assert code_by_year[2025] == "C26"
    assert code_by_year[2026] == "C29"
    assert code_by_year[2027] == "C28"
    assert all(code.startswith("C") for code in code_by_year.values())
    assert len(prov["releases"]) == len(RELEASES) == 13
    assert len(prov["vintages"]) == 18

    panel = _load_json("annual_panel.json")
    assert len(panel) > 8000
    seen_keys = set()
    for row in panel:
        assert row["mc"].startswith("C")
        assert not row["mc"].startswith("D")
        assert row["s"] != "not_required"
        key = (row["y"], row["id"])
        assert key not in seen_keys
        seen_keys.add(key)
        if row["v"] is not None:
            assert 0.0 <= row["v"] <= 100.0
            assert row["s"] == "observed"
        else:
            assert row["s"] in ("not_enough_data", "too_new", "no_data")


def test_coverage_reconciliation_and_eda_integrity():
    cov = _load_json("coverage.json")["coverage_by_year"]
    eda = _load_json("eda_summary.json")
    assert eda["integrity_checks"]["all_passed"] is True
    assert eda["integrity_checks"]["duplicate_contract_year_keys"] == 0
    assert eda["integrity_checks"]["part_d_codes_leaked"] == 0
    assert eda["integrity_checks"]["out_of_bounds_values"] == 0

    for c in cov:
        assert c["part_c_eligible"] + c["not_required"] == c["total_contracts"]
        assert c["observed"] + c["suppressed"] == c["part_c_eligible"]
        assert c["not_enough_data"] + c["too_new"] + c["no_data"] == c["suppressed"]
        expected_pct = round(100.0 * c["observed"] / c["part_c_eligible"], 2)
        assert c["coverage_pct"] == expected_pct
        assert c["measurement_year"] == c["star_year"] - 2

    # 2015 has Fall/Spring vintage differences; 2016 and 2019 have 0
    cov_by_year = {c["star_year"]: c for c in cov}
    assert cov_by_year[2015]["vintage_count"] == 2
    assert cov_by_year[2015]["vintage_revisions"] == 5
    assert cov_by_year[2018]["vintage_status_revisions"] == 2
    assert cov_by_year[2027]["measurement_year"] == 2025


def test_rolling_backtest_has_no_temporal_leakage():
    bt = _load_json("backtest.json")
    for y in bt["yearly"]:
        assert y["train_end_year"] < y["star_year"]
        assert y["train_start_year"] < y["train_end_year"]
        # After warmup year 2018, every backtest year uses strictly past OOS residuals
        assert y["interval_source"] == "past_oos_residuals"

    # Explicit invariance test: perturbing future target outcomes must NOT alter
    # feature vectors or predictions for earlier target years
    panel_raw = _load_json("annual_panel.json")
    annual_by_year: dict[int, list[dict]] = {}
    for r in panel_raw:
        annual_by_year.setdefault(r["y"], []).append(
            {
                "star_year": r["y"],
                "measurement_year": r["cy"],
                "contract_id": r["id"],
                "org_type": r["ot"],
                "contract_name": r["nm"],
                "parent_org": r["po"],
                "rate_pct": r["v"],
                "status": r["s"],
                "part_c_eligible": True,
                "measure_code": r["mc"],
            }
        )

    mutated = copy.deepcopy(annual_by_year)
    for rec in mutated[2027]:
        if rec["rate_pct"] is not None:
            rec["rate_pct"] = 99.0

    feats_orig = build_feature_samples(annual_by_year, matched_only=True)
    feats_mut = build_feature_samples(mutated, matched_only=True)
    for yr in range(2019, 2027):
        assert feats_orig[yr] == feats_mut[yr]
    # Even for 2027 itself, features (built strictly from <=2026) must be identical!
    for a, b in zip(feats_orig[2027], feats_mut[2027], strict=True):
        assert a.features == b.features
        assert a.prior_rate == b.prior_rate
        assert a.prior_market_mean == b.prior_market_mean

    cov = _load_json("coverage.json")["coverage_by_year"]
    bt_orig = run_backtest(annual_by_year, cov)
    bt_mut = run_backtest(mutated, cov)
    for yr in range(2019, 2027):
        assert (
            bt_orig["matched"]["predictions_by_year"][yr]
            == bt_mut["matched"]["predictions_by_year"][yr]
        )


def test_metrics_reconcile_with_predictions_and_deterministic():
    preds = _load_json("predictions.json")["predictions_by_year"]
    bt = _load_json("backtest.json")
    for y in bt["yearly"]:
        rows = preds[str(y["star_year"])]
        assert len(rows) == y["test_n"]
        ridge_mae = round(sum(abs(r["p"] - r["a"]) for r in rows) / len(rows), 3)
        cf_mae = round(sum(abs(r["cf"] - r["a"]) for r in rows) / len(rows), 3)
        assert abs(ridge_mae - y["ridge"]["mae"]) <= 0.01
        assert abs(cf_mae - y["carry_forward"]["mae"]) <= 0.01

    h27 = bt["historical_2027_check"]
    assert h27["star_year"] == 2027
    assert h27["measurement_year"] == 2025
    assert h27["measure_code"] == "C28"
    assert h27["trained_through_star_year"] == 2026


def test_ingest_retry_recovery_and_validation(tmp_path: Path):
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("data.csv", "a,b\n1,2\n")
    zip_bytes = good_zip.read_bytes()
    assert validate_zip(good_zip) is True

    # Retry succeeds after 1 transient 503 error
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, content=b"temporary outage")
        return httpx.Response(
            200,
            headers={"content-length": str(len(zip_bytes))},
            content=zip_bytes,
        )

    dest = tmp_path / "recovered.zip"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        meta = download_with_retry(
            "https://example.test/cms.zip",
            dest,
            kind="zip",
            max_retries=3,
            client=client,
        )
    assert attempts["count"] == 2
    assert meta["status"] == "downloaded"
    assert validate_zip(dest) is True

    # Invalid ZIP payload is rejected cleanly with no leftover .part file
    bad_dest = tmp_path / "bad.zip"

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not a zip archive")

    with (
        httpx.Client(transport=httpx.MockTransport(bad_handler)) as client,
        pytest.raises(RuntimeError, match="Failed to download"),
    ):
        download_with_retry(
            "https://example.test/bad.zip",
            bad_dest,
            kind="zip",
            max_retries=2,
            client=client,
        )
    assert not bad_dest.exists()
    assert not bad_dest.with_suffix(".zip.part").exists()

    # Offline mode fails explicitly when raw archive is absent
    with pytest.raises(FileNotFoundError, match="Offline mode"):
        ensure_raw_releases(raw_dir=tmp_path / "empty_raw", offline=True)
