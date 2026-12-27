"""Repeatable build pipeline: ingest CMS ZIPs, build panel, EDA, and backtest artifacts."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.config import (
    CMS_SOURCE_URL,
    DERIVED_DIR,
    MEASURE_CMIT_ID,
    MEASURE_LABEL,
    RAW_DIR,
    RELEASES,
)
from engine.eda import run_eda
from engine.ingest import ensure_raw_releases
from engine.model import run_backtest
from engine.panel import build_panels


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _write_json_pretty(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def run_build(
    *,
    raw_dir: Path = RAW_DIR,
    derived_dir: Path = DERIVED_DIR,
    offline: bool = False,
    refresh: bool = False,
) -> dict[str, Any]:
    """Execute full ingestion, panel, EDA, and rolling backtest pipeline."""
    manifest = ensure_raw_releases(raw_dir=raw_dir, offline=offline, refresh=refresh)
    panels = build_panels(raw_dir=raw_dir)
    eda = run_eda(panels)
    backtest = run_backtest(panels["annual_by_year"], panels["coverage_by_year"])

    snapshot_date = datetime.now(UTC).strftime("%Y-%m-%d")

    provenance = {
        "source": "Centers for Medicare & Medicaid Services (CMS) Part C & D Star Ratings Data Tables",
        "source_url": CMS_SOURCE_URL,
        "measure_label": MEASURE_LABEL,
        "measure_cmit_id": MEASURE_CMIT_ID,
        "exclusions": [
            "Part D 'Members Choosing to Leave the Plan' (D03/D04/D05)",
            "All Star Ratings scores, domain stars, summary ratings, and cut points",
            "PDP and Employer/Union Direct Contract PDP rows (not required to report Part C measure)",
            "Any beneficiary-level or private records (annual contract aggregates only)",
        ],
        "snapshot_date": snapshot_date,
        "releases": [
            {
                "star_year": spec.star_year,
                "measurement_year": spec.measurement_year,
                "measure_code": spec.measure_code,
                "release_label": spec.release_label,
                "zip_url": spec.zip_url,
                "tech_notes_url": spec.tech_notes_url,
                "star_weight_note": spec.star_weight_note,
            }
            for spec in RELEASES
        ],
        "vintages": panels["vintage_meta"],
        "raw_files": [
            {
                "star_year": f["star_year"],
                "role": f["role"],
                "path": f["path"],
                "size_bytes": f["size_bytes"],
                "sha256": f["sha256"],
                "last_modified": f.get("last_modified"),
            }
            for f in manifest["files"]
        ],
    }

    coverage_payload = {
        "coverage_by_year": panels["coverage_by_year"],
        "revisions_by_year": {str(k): v for k, v in panels["revisions_by_year"].items()},
    }

    predictions_payload = {
        "eval_years": backtest["eval_years"],
        "predictions_by_year": {
            str(k): v for k, v in backtest["matched"]["predictions_by_year"].items()
        },
    }

    backtest_summary = {
        "feature_names": backtest["feature_names"],
        "alpha_grid": backtest["alpha_grid"],
        "eval_years": backtest["eval_years"],
        "overall": backtest["matched"]["overall"],
        "yearly": backtest["matched"]["yearly"],
        "model_history": backtest["matched"]["model_history"],
        "all_observed_summary": backtest["all_observed_summary"],
        "historical_2027_check": backtest["historical_2027_check"],
    }

    _write_json_pretty(derived_dir / "provenance.json", provenance)
    _write_json_pretty(derived_dir / "coverage.json", coverage_payload)
    _write_json_pretty(derived_dir / "eda_summary.json", eda)
    _write_json_pretty(derived_dir / "backtest.json", backtest_summary)
    _write_json(derived_dir / "predictions.json", predictions_payload)
    _write_json(derived_dir / "annual_panel.json", panels["annual_panel"])

    overall = backtest["matched"]["overall"]
    return {
        "snapshot_date": snapshot_date,
        "releases": len(RELEASES),
        "vintages": len(panels["vintage_meta"]),
        "annual_panel_rows": len(panels["annual_panel"]),
        "integrity_passed": eda["integrity_checks"]["all_passed"],
        "overall_ridge_mae": overall["ridge"]["mae"],
        "overall_cf_mae": overall["carry_forward"]["mae"],
        "overall_n": overall["ridge"]["n"],
        "historical_2027_ridge_mae": backtest["historical_2027_check"]["matched_lag"]["ridge"][
            "mae"
        ],
        "historical_2027_cf_mae": backtest["historical_2027_check"]["matched_lag"]["carry_forward"][
            "mae"
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build CMS Part C Members Choosing to Leave the Plan analytical artifacts."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download; require valid cached archives in data/raw/.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download all configured CMS archives even if cached.",
    )
    args = parser.parse_args(argv)
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be used together")

    summary = run_build(offline=args.offline, refresh=args.refresh)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
