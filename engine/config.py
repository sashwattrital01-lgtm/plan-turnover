"""Versioned configuration and verified CMS Part C source registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"

CMS_SOURCE_URL = "https://www.cms.gov/medicare/health-drug-plans/part-c-d-performance-data"
MEASURE_LABEL = "Members Choosing to Leave the Plan"
MEASURE_CMIT_ID = "00446-01-C-PARTC"
CONTRACT_PREFIX_PART_C = ("H", "R")
CONTRACT_PREFIX_PART_D_ONLY = ("S", "E")

# Suppression / non-numeric status normalization map (exact lower-cased CMS strings)
STATUS_MAP: dict[str, str] = {
    "plan not required to report measure": "not_required",
    "not enough data available": "not_enough_data",
    "plan too new to be measured": "too_new",
    "no data available": "no_data",
}

SUPPRESSED_STATUSES = ("not_enough_data", "too_new", "no_data")

ORG_TYPES = (
    "Local CCP",
    "Regional CCP",
    "1876 Cost",
    "PFFS",
    "MSA",
    "Demo",
)


@dataclass(frozen=True)
class ReleaseSpec:
    """Verified annual CMS Star Ratings release metadata."""

    star_year: int
    measurement_year: int
    measure_code: str
    zip_url: str
    zip_filename: str
    tech_notes_url: str | None = None
    tech_notes_filename: str | None = None
    release_label: str = ""
    star_weight_note: str = ""


# Verified directly against CMS ZIPs and Technical Notes (downloaded 2026-12-27).
# Part D disenrollment codes (D03, D04, D05) and all Star scores are strictly excluded.
RELEASES: tuple[ReleaseSpec, ...] = (
    ReleaseSpec(
        star_year=2015,
        measurement_year=2013,
        measure_code="C30",
        zip_url="https://www.cms.gov/medicare/prescription-drug-coverage/prescriptiondrugcovgenin/downloads/2015_star_ratings_and_display_measures.zip",
        zip_filename="2015.zip",
        release_label="Fall 2014 / Spring 2015",
    ),
    ReleaseSpec(
        star_year=2016,
        measurement_year=2014,
        measure_code="C27",
        zip_url="https://www.cms.gov/medicare/prescription-drug-coverage/prescriptiondrugcovgenin/downloads/2016_star_ratings_and_display_measures.zip",
        zip_filename="2016.zip",
        release_label="Fall 2015 / Spring 2016",
    ),
    ReleaseSpec(
        star_year=2017,
        measurement_year=2015,
        measure_code="C27",
        zip_url="https://www.cms.gov/medicare/prescription-drug-coverage/prescriptiondrugcovgenin/downloads/2017_star_ratings_and_display_measures.zip",
        zip_filename="2017.zip",
        release_label="Fall 2016 / Spring 2017",
    ),
    ReleaseSpec(
        star_year=2018,
        measurement_year=2016,
        measure_code="C29",
        zip_url="https://www.cms.gov/medicare/prescription-drug-coverage/prescriptiondrugcovgenin/downloads/2018-star-ratings-and-display-measures.zip",
        zip_filename="2018.zip",
        release_label="Fall 2017 / Spring 2018",
    ),
    ReleaseSpec(
        star_year=2019,
        measurement_year=2017,
        measure_code="C30",
        zip_url="https://www.cms.gov/files/zip/2019-star-ratings-and-display-measures.zip",
        zip_filename="2019.zip",
        release_label="Fall 2018 / Spring 2019",
    ),
    ReleaseSpec(
        star_year=2020,
        measurement_year=2018,
        measure_code="C29",
        zip_url="https://www.cms.gov/files/zip/2020-star-ratings-and-display-measures.zip",
        zip_filename="2020.zip",
        release_label="Oct 21, 2019",
        star_weight_note="1.5 (star weight only; unused)",
    ),
    ReleaseSpec(
        star_year=2021,
        measurement_year=2019,
        measure_code="C28",
        zip_url="https://www.cms.gov/files/zip/2021-star-ratings-and-display-measures.zip",
        zip_filename="2021.zip",
        release_label="Oct 8, 2020",
    ),
    ReleaseSpec(
        star_year=2022,
        measurement_year=2020,
        measure_code="C24",
        zip_url="https://www.cms.gov/files/zip/2022-star-ratings-and-display-measures.zip",
        zip_filename="2022.zip",
        release_label="Oct 6, 2021",
    ),
    ReleaseSpec(
        star_year=2023,
        measurement_year=2021,
        measure_code="C24",
        zip_url="https://www.cms.gov/files/zip/2023-star-ratings-and-display-measures.zip",
        zip_filename="2023.zip",
        release_label="Oct 4, 2022",
    ),
    ReleaseSpec(
        star_year=2024,
        measurement_year=2022,
        measure_code="C26",
        zip_url="https://www.cms.gov/files/zip/2024-star-ratings-data-tables-jul-2-2024.zip",
        zip_filename="2024.zip",
        tech_notes_url="https://www.cms.gov/files/document/2024-star-ratings-technical-notes.pdf",
        tech_notes_filename="2024_tech_notes.pdf",
        release_label="Jul 2, 2024 (recalculated)",
        star_weight_note="4.0 (star weight only; unused)",
    ),
    ReleaseSpec(
        star_year=2025,
        measurement_year=2023,
        measure_code="C26",
        zip_url="https://www.cms.gov/files/zip/2025-star-ratings-data-tables.zip",
        zip_filename="2025.zip",
        tech_notes_url="https://www.cms.gov/files/document/2025-star-ratings-technical-notes.pdf",
        tech_notes_filename="2025_tech_notes.pdf",
        release_label="Dec 2, 2024",
        star_weight_note="4.0 (star weight only; unused)",
    ),
    ReleaseSpec(
        star_year=2026,
        measurement_year=2024,
        measure_code="C29",
        zip_url="https://www.cms.gov/files/zip/2026-star-ratings-data-tables.zip",
        zip_filename="2026.zip",
        tech_notes_url="https://www.cms.gov/files/document/2026-star-ratings-technical-notes.pdf",
        tech_notes_filename="2026_tech_notes.pdf",
        release_label="Oct 8, 2025 (ZIP updated Aug 17, 2026)",
        star_weight_note="2.0 (star weight only; unused)",
    ),
    ReleaseSpec(
        star_year=2027,
        measurement_year=2025,
        measure_code="C28",
        zip_url="https://www.cms.gov/files/zip/2027-star-ratings-data-tables-oct-8-2026.zip",
        zip_filename="2027.zip",
        tech_notes_url="https://www.cms.gov/files/document/2027-star-ratings-technical-notes.pdf",
        tech_notes_filename="2027_tech_notes.pdf",
        release_label="Oct 8, 2026",
        star_weight_note="2.0 (star weight only; unused)",
    ),
)

RELEASE_BY_YEAR: dict[int, ReleaseSpec] = {r.star_year: r for r in RELEASES}
BACKTEST_YEARS: tuple[int, ...] = tuple(r.star_year for r in RELEASES if r.star_year >= 2019)
DEFAULT_RELEASE_YEAR = 2027
DEFAULT_RISK_CUTOFF = 20
DEFAULT_REVIEW_COUNT = 25
