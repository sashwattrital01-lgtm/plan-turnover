"""Program-aware CMS Measure Data extraction and contract/year/vintage panel builder."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.config import (
    MEASURE_LABEL,
    RAW_DIR,
    RELEASES,
    STATUS_MAP,
    SUPPRESSED_STATUSES,
    ReleaseSpec,
)

CONTRACT_ID_RE = re.compile(r"^[EHRS]\d{4}$")
PART_C_CODE_RE = re.compile(r"^(C\d{2})\s*:")
NUMERIC_PCT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*%?$")
DATE_RANGE_RE = re.compile(r"(\d{2}/\d{2}/\d{4})\s*[-–—]\s*(\d{2}/\d{2}/\d{4})")
FILE_DATE_RE = re.compile(r"(\d{4})[_-](\d{2})[_-](\d{2})")
MONTH_DATE_RE = re.compile(
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2})\s+(\d{4})",
    re.I,
)
MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


@dataclass(frozen=True)
class VintageCSV:
    """One discovered CMS Measure Data CSV inside an annual ZIP archive."""

    star_year: int
    vintage_id: str
    vintage_kind: str  # "fall" | "spring" | "annual"
    release_date: str
    source_member: str
    raw_bytes: bytes


def _infer_vintage_metadata(star_year: int, member_name: str) -> tuple[str, str, str]:
    low = member_name.lower()
    if "fall release" in low:
        kind = "fall"
    elif "spring release" in low:
        kind = "spring"
    else:
        kind = "annual"

    rel_date = ""
    m_iso = FILE_DATE_RE.search(member_name.split("::")[-1].split("/")[-1])
    if m_iso:
        rel_date = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    else:
        m_mon = MONTH_DATE_RE.search(member_name)
        if m_mon:
            mm = MONTH_MAP[m_mon.group(1)[:3].lower()]
            dd = int(m_mon.group(2))
            yyyy = int(m_mon.group(3))
            rel_date = f"{yyyy:04d}-{mm:02d}-{dd:02d}"

    vintage_id = f"{star_year}_{kind}"
    return vintage_id, kind, rel_date


def _is_measure_data_csv(filename: str) -> bool:
    low = filename.lower()
    if not low.endswith(".csv"):
        return False
    if "display" in low or "star" in low and "measure stars" in low:
        return False
    if "disenrollment" in low or "cut point" in low or "cutpoint" in low:
        return False
    if "domain" in low or "summary" in low or "cai" in low or "notes" in low:
        return False
    return "measure data" in low or "measure_data" in low or low.endswith("_data.csv")


def discover_measure_csvs(zip_path: Path, star_year: int) -> list[VintageCSV]:
    """Recursively locate all Part C/D Measure Data CSVs inside a CMS ZIP archive."""
    found: list[VintageCSV] = []

    def walk(zf: zipfile.ZipFile, prefix: str = "") -> None:
        for info in zf.infolist():
            name = prefix + info.filename
            low = info.filename.lower()
            if low.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(zf.read(info.filename))) as nzf:
                    walk(nzf, prefix=name + " :: ")
            elif _is_measure_data_csv(info.filename):
                vintage_id, kind, rel_date = _infer_vintage_metadata(star_year, name)
                found.append(
                    VintageCSV(
                        star_year=star_year,
                        vintage_id=vintage_id,
                        vintage_kind=kind,
                        release_date=rel_date,
                        source_member=name,
                        raw_bytes=zf.read(info.filename),
                    )
                )

    with zipfile.ZipFile(zip_path) as zf:
        walk(zf)

    if not found:
        raise ValueError(f"No Measure Data CSV found inside {zip_path}")

    # Deterministic order: fall -> spring -> annual, then release_date, then name
    order = {"fall": 0, "spring": 1, "annual": 2}
    found.sort(key=lambda v: (order.get(v.vintage_kind, 9), v.release_date, v.source_member))
    return found


def decode_csv_text(raw_bytes: bytes) -> str:
    """Decode CMS CSV bytes safely (handles UTF-8 with BOM and Windows-1252)."""
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("cp1252")


def parse_value(raw_value: str) -> tuple[float | None, str]:
    """Parse a raw CMS percentage cell into (numeric_rate_0_100, status_code)."""
    cleaned = raw_value.strip()
    if not cleaned:
        return None, "no_data"
    m = NUMERIC_PCT_RE.match(cleaned)
    if m:
        val = float(m.group(1))
        if not (0.0 <= val <= 100.0):
            raise ValueError(f"Out-of-range percentage value: {raw_value!r}")
        return val, "observed"
    status = STATUS_MAP.get(cleaned.lower())
    if status is None:
        raise ValueError(f"Unrecognized CMS cell token: {raw_value!r}")
    return None, status


def parse_vintage_csv(vintage: VintageCSV, spec: ReleaseSpec) -> dict[str, Any]:
    """Extract Part C 'Members Choosing to Leave the Plan' records from one CSV vintage.

    Explicitly verifies the matched column is a Part C code (`C##:`) matching the
    versioned registry, and excludes all Part D codes (`D##:`) and star ratings.
    """
    text = decode_csv_text(vintage.raw_bytes)
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 6:
        raise ValueError(f"CSV too short in {vintage.source_member}: {len(rows)} rows")

    # Locate the unique Part C measure column matching MEASURE_LABEL
    matches: list[tuple[int, int, str, str]] = []
    for r_idx in range(min(6, len(rows))):
        for c_idx, cell in enumerate(rows[r_idx]):
            cell_s = cell.strip()
            if MEASURE_LABEL.lower() in cell_s.lower():
                cm = PART_C_CODE_RE.match(cell_s)
                if cm:
                    matches.append((r_idx, c_idx, cm.group(1), cell_s))

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 Part C column for {MEASURE_LABEL!r} in "
            f"{vintage.source_member}, found {len(matches)}: {matches}"
        )

    hdr_row, col_idx, measure_code, col_header = matches[0]
    if measure_code != spec.measure_code:
        raise ValueError(
            f"Measure code mismatch for Star Year {spec.star_year}: "
            f"expected {spec.measure_code}, found {measure_code} ({col_header!r})"
        )

    # Locate first data row by contract ID regex
    data_start = None
    for r_idx in range(hdr_row + 1, min(10, len(rows))):
        if rows[r_idx] and CONTRACT_ID_RE.match(rows[r_idx][0].strip()):
            data_start = r_idx
            break
    if data_start is None:
        raise ValueError(f"Could not locate contract data start in {vintage.source_member}")

    period_text = " ".join(
        rows[r_idx][col_idx].strip()
        for r_idx in range(hdr_row + 1, data_start)
        if col_idx < len(rows[r_idx])
    ).strip()
    pm = DATE_RANGE_RE.search(period_text)
    if pm:
        start_yr = int(pm.group(1).split("/")[-1])
        end_yr = int(pm.group(2).split("/")[-1])
        if start_yr != spec.measurement_year or end_yr != spec.measurement_year:
            raise ValueError(
                f"Measurement period mismatch in {vintage.source_member}: "
                f"{period_text!r}, expected CY {spec.measurement_year}"
            )

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in rows[data_start:]:
        if not r:
            continue
        cid = r[0].strip()
        if not cid:
            continue
        if not CONTRACT_ID_RE.match(cid):
            continue
        if cid in seen_ids:
            raise ValueError(f"Duplicate contract ID {cid} in {vintage.source_member}")
        seen_ids.add(cid)

        org_type = r[1].strip() if len(r) > 1 else ""
        contract_name = r[2].strip() if len(r) > 2 else ""
        marketing_name = r[3].strip() if len(r) > 3 else ""
        parent_org = r[4].strip() if len(r) > 4 else ""
        raw_val = r[col_idx].strip() if col_idx < len(r) else ""
        rate, status = parse_value(raw_val)
        part_c_eligible = status != "not_required"

        records.append(
            {
                "star_year": spec.star_year,
                "measurement_year": spec.measurement_year,
                "vintage_id": vintage.vintage_id,
                "vintage_kind": vintage.vintage_kind,
                "release_date": vintage.release_date,
                "measure_code": measure_code,
                "contract_id": cid,
                "org_type": org_type,
                "contract_name": contract_name,
                "marketing_name": marketing_name,
                "parent_org": parent_org,
                "rate_pct": rate,
                "status": status,
                "part_c_eligible": part_c_eligible,
            }
        )

    return {
        "star_year": spec.star_year,
        "measurement_year": spec.measurement_year,
        "vintage_id": vintage.vintage_id,
        "vintage_kind": vintage.vintage_kind,
        "release_date": vintage.release_date,
        "measure_code": measure_code,
        "column_header": col_header,
        "measurement_period": period_text,
        "source_member": vintage.source_member,
        "record_count": len(records),
        "records": records,
    }


def compute_vintage_revisions(vintages_for_year: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare earliest vs latest vintage within a single Star Year."""
    if len(vintages_for_year) < 2:
        return {
            "has_multiple_vintages": False,
            "vintage_count": len(vintages_for_year),
            "revision_count": 0,
            "rate_revision_count": 0,
            "status_revision_count": 0,
            "added_in_latest": 0,
            "removed_in_latest": 0,
            "examples": [],
        }

    first = vintages_for_year[0]
    last = vintages_for_year[-1]
    d1 = {r["contract_id"]: r for r in first["records"]}
    d2 = {r["contract_id"]: r for r in last["records"]}

    added = 0
    removed = 0
    rate_rev = 0
    status_rev = 0
    examples: list[dict[str, Any]] = []

    for cid in sorted(set(d1) | set(d2)):
        r1 = d1.get(cid)
        r2 = d2.get(cid)
        if r1 is None:
            added += 1
            examples.append(
                {
                    "contract_id": cid,
                    "change": "added",
                    "from_vintage": first["vintage_id"],
                    "to_vintage": last["vintage_id"],
                    "from_value": None,
                    "to_value": r2["rate_pct"] if r2["rate_pct"] is not None else r2["status"],
                }
            )
        elif r2 is None:
            removed += 1
            examples.append(
                {
                    "contract_id": cid,
                    "change": "removed",
                    "from_vintage": first["vintage_id"],
                    "to_vintage": last["vintage_id"],
                    "from_value": r1["rate_pct"] if r1["rate_pct"] is not None else r1["status"],
                    "to_value": None,
                }
            )
        elif r1["status"] != r2["status"] or r1["rate_pct"] != r2["rate_pct"]:
            if r1["rate_pct"] is not None and r2["rate_pct"] is not None:
                rate_rev += 1
                change = "rate_revised"
            else:
                status_rev += 1
                change = "status_revised"
            examples.append(
                {
                    "contract_id": cid,
                    "change": change,
                    "from_vintage": first["vintage_id"],
                    "to_vintage": last["vintage_id"],
                    "from_value": r1["rate_pct"] if r1["rate_pct"] is not None else r1["status"],
                    "to_value": r2["rate_pct"] if r2["rate_pct"] is not None else r2["status"],
                }
            )

    return {
        "has_multiple_vintages": True,
        "vintage_count": len(vintages_for_year),
        "from_vintage": first["vintage_id"],
        "to_vintage": last["vintage_id"],
        "from_release_date": first["release_date"],
        "to_release_date": last["release_date"],
        "revision_count": added + removed + rate_rev + status_rev,
        "rate_revision_count": rate_rev,
        "status_revision_count": status_rev,
        "added_in_latest": added,
        "removed_in_latest": removed,
        "examples": examples[:15],
    }


def build_panels(
    raw_dir: Path = RAW_DIR,
    releases: tuple[ReleaseSpec, ...] = RELEASES,
) -> dict[str, Any]:
    """Build contract/year/vintage panel, primary annual panel, and coverage summary."""
    vintage_meta: list[dict[str, Any]] = []
    annual_by_year: dict[int, list[dict[str, Any]]] = {}
    revisions_by_year: dict[int, dict[str, Any]] = {}
    all_vintage_records_count = 0

    for spec in releases:
        zip_path = raw_dir / spec.zip_filename
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing raw CMS archive: {zip_path}")
        discovered = discover_measure_csvs(zip_path, spec.star_year)
        parsed_vintages = [parse_vintage_csv(v, spec) for v in discovered]
        for pv in parsed_vintages:
            all_vintage_records_count += pv["record_count"]
            vintage_meta.append(
                {
                    "star_year": pv["star_year"],
                    "measurement_year": pv["measurement_year"],
                    "vintage_id": pv["vintage_id"],
                    "vintage_kind": pv["vintage_kind"],
                    "release_date": pv["release_date"],
                    "measure_code": pv["measure_code"],
                    "column_header": pv["column_header"],
                    "measurement_period": pv["measurement_period"],
                    "source_member": pv["source_member"],
                    "record_count": pv["record_count"],
                }
            )
        revisions_by_year[spec.star_year] = compute_vintage_revisions(parsed_vintages)
        # Primary annual snapshot is the latest published vintage for that Star Year
        annual_by_year[spec.star_year] = parsed_vintages[-1]["records"]

    # Coverage, churn (new/vanished), and YoY changes across primary annual panel
    coverage_by_year: list[dict[str, Any]] = []
    prev_eligible: set[str] | None = None
    prev_obs: dict[str, float] | None = None

    for spec in releases:
        yr = spec.star_year
        recs = annual_by_year[yr]
        status_counts = Counter(r["status"] for r in recs)
        elig_recs = [r for r in recs if r["part_c_eligible"]]
        elig_ids = {r["contract_id"] for r in elig_recs}
        obs_map = {r["contract_id"]: r["rate_pct"] for r in recs if r["rate_pct"] is not None}

        obs_count = len(obs_map)
        elig_count = len(elig_ids)
        not_req = status_counts["not_required"]
        suppressed = sum(status_counts[s] for s in SUPPRESSED_STATUSES)
        coverage_pct = round(100.0 * obs_count / elig_count, 2) if elig_count else None

        if prev_eligible is None or prev_obs is None:
            new_elig = None
            vanished_elig = None
            newly_obs = None
            lost_obs = None
            yoy_matched = None
            yoy_changed = None
            yoy_up = None
            yoy_down = None
            yoy_mean_abs = None
            yoy_mean_delta = None
        else:
            new_elig = len(elig_ids - prev_eligible)
            vanished_elig = len(prev_eligible - elig_ids)
            newly_obs = len(set(obs_map) - set(prev_obs))
            lost_obs = len(set(prev_obs) - set(obs_map))
            matched_ids = sorted(set(obs_map) & set(prev_obs))
            deltas = [obs_map[cid] - prev_obs[cid] for cid in matched_ids]
            yoy_matched = len(deltas)
            yoy_changed = sum(1 for d in deltas if d != 0.0)
            yoy_up = sum(1 for d in deltas if d > 0.0)
            yoy_down = sum(1 for d in deltas if d < 0.0)
            yoy_mean_abs = round(sum(abs(d) for d in deltas) / yoy_matched, 3) if deltas else None
            yoy_mean_delta = round(sum(deltas) / yoy_matched, 3) if deltas else None

        vals = sorted(obs_map.values())
        mean_rate = round(sum(vals) / len(vals), 3) if vals else None
        median_rate = (
            round(
                (vals[len(vals) // 2] + vals[(len(vals) - 1) // 2]) / 2.0,
                3,
            )
            if vals
            else None
        )
        rev = revisions_by_year[yr]
        coverage_by_year.append(
            {
                "star_year": yr,
                "measurement_year": spec.measurement_year,
                "measure_code": spec.measure_code,
                "release_label": spec.release_label,
                "total_contracts": len(recs),
                "not_required": not_req,
                "part_c_eligible": elig_count,
                "observed": obs_count,
                "suppressed": suppressed,
                "not_enough_data": status_counts["not_enough_data"],
                "too_new": status_counts["too_new"],
                "no_data": status_counts["no_data"],
                "coverage_pct": coverage_pct,
                "new_contracts": new_elig,
                "vanished_contracts": vanished_elig,
                "newly_observed": newly_obs,
                "lost_observation": lost_obs,
                "vintage_count": rev["vintage_count"],
                "vintage_revisions": rev["revision_count"],
                "vintage_rate_revisions": rev["rate_revision_count"],
                "vintage_status_revisions": rev["status_revision_count"],
                "yoy_matched": yoy_matched,
                "yoy_changed": yoy_changed,
                "yoy_up": yoy_up,
                "yoy_down": yoy_down,
                "yoy_mean_delta_pp": yoy_mean_delta,
                "yoy_mean_abs_delta_pp": yoy_mean_abs,
                "mean_rate_pct": mean_rate,
                "median_rate_pct": median_rate,
            }
        )
        prev_eligible = elig_ids
        prev_obs = obs_map

    # Compact primary annual panel (only Part C eligible rows; Part D excluded rows
    # remain fully counted in coverage_by_year)
    annual_panel: list[dict[str, Any]] = []
    for spec in releases:
        for r in annual_by_year[spec.star_year]:
            if r["part_c_eligible"]:
                annual_panel.append(
                    {
                        "y": r["star_year"],
                        "cy": r["measurement_year"],
                        "id": r["contract_id"],
                        "ot": r["org_type"],
                        "nm": r["contract_name"],
                        "po": r["parent_org"],
                        "v": r["rate_pct"],
                        "s": r["status"],
                        "mc": r["measure_code"],
                    }
                )

    return {
        "vintage_meta": vintage_meta,
        "vintage_total_records": all_vintage_records_count,
        "revisions_by_year": revisions_by_year,
        "coverage_by_year": coverage_by_year,
        "annual_panel": annual_panel,
        "annual_by_year": annual_by_year,
    }
