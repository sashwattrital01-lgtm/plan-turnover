# Plan Turnover

## Decision and scope

Healthcare contract forecast. CMS Part C 'Members Choosing to Leave the Plan' raw measure data. https://www.cms.gov/medicare/health-drug-plans/part-c-d-performance-data lists ZIPs, 2024–27 codes C26,C26,C29,C28, exclude D03 and all star scores. Collect multiple earlier comparable annual releases too, inspect technical notes. Build contract/year/vintage panel, lag-based partially pooled regression (ridge is fine) and carry-forward. Score later annual files out of sample in percentage points. Show suppressed/revision/new/vanished counts and coverage, historical 2027 check (measures 2025). Controls release, risk cutoff and number of contracts to review. Return rates across contracts and yearly forecast history. No personal care claims. See #5.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### Analytical foundation handoff (`feat/analytics`, 2026-12-27)

#### Modules and responsibilities
- `engine/config.py`: Verified versioned CMS Part C source registry (`RELEASES`, Star Years 2015–2027, CY 2013–2025, Part C codes `C30, C27, C27, C29, C30, C29, C28, C24, C24, C26, C26, C29, C28`), suppression token map, org-type list, defaults.
- `engine/ingest.py`: Resilient `httpx` ingestion with timeouts, exponential-backoff retries, atomic `.part` writes, ZIP/PDF validation, SHA-256 checksums, cached recovery, and `--offline` / `--refresh` modes. Raw archives live in gitignored `data/raw/` with `data/raw/manifest.json`.
- `engine/panel.py`: Recursive ZIP/nested-ZIP discovery and program-aware Measure Data CSV parser (UTF-8-BOM / cp1252, multi-row headers, trailing spaces, exact Part C code assertion, rejects Part D `D03`/`D04`/`D05` and star score files). Builds 18-vintage audit (`revisions_by_year`), primary annual panel, and release-level coverage/suppression/new/vanished/YoY table.
- `engine/eda.py`: Scripted EDA producing per-year and pooled quantile distributions, org-type coverage/rates, lag 1–3 autocorrelations, year-to-year transitions, regime comparison, revision audit, and integrity assertions.
- `engine/model.py`: Leak-free expanding-window rolling backtest (SY 2019–2027, warmed up at SY 2018 for past-only OOS residual intervals). Centered-target partially pooled ridge regression (`y_{i,T} - mu_{T-1}`, unpenalized intercept, standardized features, internal expanding-window alpha selection) vs carry-forward (`y_{i,T-1}`) and prior-year market mean (`mu_{T-1}`). Evaluates both matched-lag cohort (primary) and all-observed fallback cohort (secondary), plus explicit `historical_2027_check`.
- `engine/build.py`: `python -m engine.build` CLI (`--offline`, `--refresh`) writing compact offline JSON artifacts into `data/derived/`.
- `engine/__init__.py`: Cached, offline, zero-network/zero-training-per-request service interface exporting `catalog()` and `analyze(params)`.
- `docs/methods.md`: Exact mathematical spec, CMS Technical Notes verification (2020 and 2024–2027 PDFs), licensing, rebuild commands, empirical findings, and limitations.
- `tests/test_pipeline.py`, `tests/test_api.py`: 10 pytest tests covering parsing, versioned codes, coverage reconciliation, future-mutation leakage invariance, metric reconciliation, retry/validation/offline failure, catalog/analyze contracts, parameter validation, empty slice handling, and determinism.

#### Compact derived artifacts (`data/derived/`, ~2.1 MB total)
- `provenance.json`: Source URLs, snapshot date, exclusions, 13 release specs, 18 vintage records, SHA-256 digests of raw files.
- `coverage.json`: `coverage_by_year` (13 rows: `total_contracts`, `not_required`, `part_c_eligible`, `observed`, `suppressed`, `not_enough_data`, `too_new`, `no_data`, `coverage_pct`, `new_contracts`, `vanished_contracts`, `newly_observed`, `lost_observation`, `vintage_count`, `vintage_revisions`, `vintage_rate_revisions`, `vintage_status_revisions`, YoY deltas, mean/median) + `revisions_by_year` (with Fall vs Spring examples).
- `eda_summary.json`: `integrity_checks`, `panel_totals`, `pooled_distribution`, `regime_comparison`, `autocorrelation`, `transitions_pooled`, `org_type_summary`, `excluded_org_types`, `revision_audit`, `distribution_by_year`.
- `backtest.json`: `feature_names`, `alpha_grid`, `eval_years`, `overall`, `yearly` (9 releases), `model_history`, `all_observed_summary`, `historical_2027_check`.
- `predictions.json`: Per-release matched-lag contract predictions (`id`, `nm`, `ot`, `po`, `a`, `p`, `lo`, `hi`, `cf`, `pr`).
- `annual_panel.json`: Compact Part C eligible annual panel (`y`, `cy`, `id`, `ot`, `nm`, `po`, `v`, `s`, `mc`; 8,862 rows).

#### Service interface contract (`engine.catalog()` / `engine.analyze(params)`)
- Controls (5): `release` (select `"2019"`–`"2027"`, default `"2027"`), `risk_cutoff` (range `5–45`, step `1`, default `20`, `%`), `review_count` (range `5–100`, step `5`, default `25`, `contracts`), `org_type` (select `"all"` or one of 6 Part C org types, default `"all"`), `view` (select `"contract_rates"` | `"yearly_history"`, default `"contract_rates"`).
- No `custom_routes(app)` required; `service.py` untouched per contract.
- `metrics` (exact 4): `Ridge MAE` (pp), `Carry-forward MAE` (pp), `High-Risk Precision` (%), `Measure Coverage` (%).
- `chart`:
  - `view="contract_rates"`: Observed vs Forecast (%) across matched contracts (362–493 points, sorted by forecast descending, with `lo`/`hi` 80% empirical band).
  - `view="yearly_history"`: Ridge MAE vs Carry-forward MAE (pp) across SY 2019–2027 (9 real releases; never padded).
- `extra`: `selected`, `review_summary`, `coverage`, `historical_2027_check`, `yearly_history`, `overall_backtest`, `all_observed_backtest`, `model_info`, `eda`, `measure_codes`, `provenance`.

#### Actual data dates and verified metrics (snapshot `2026-12-27`)
- Releases: 13 Star Years (2015–2027), measuring CY 2013–2025; 18 CSV vintages (12,896 vintage rows).
- Part C eligible panel: 8,862 contract-years (1,288 unique contracts; 803 Part D-only rows excluded: 766 `PDP`, 37 `Employer/Union Only Direct Contract PDP`), 5,915 observed (66.75% overall coverage), 2,947 suppressed. Annual coverage ranges 58.7% (SY 2021) to 75.2% (SY 2027).
- Integrity checks: 0 duplicate keys, 0 Part D leaks, 0 out-of-bounds values, 0 non-integer values (`all_passed: true`).
- Within-year vintage revisions (Fall vs Spring, 2015–2019): 2015 = 5 (contract add/remove), 2016 = 0, 2017 = 1 (removal), 2018 = 2 (status `too_new` → `observed`), 2019 = 0. Zero numeric rate restatements.
- Regime shift (descriptive): SY 2015–2022 vs SY 2023–2027 mean shift = `+5.402 pp`. Lag-1 autocorrelation `r = 0.8157` (`n = 4,989` pairs).
- Rolling out-of-sample backtest (SY 2019–2027, matched-lag `n = 3,966`):
  - **Partially pooled Ridge**: MAE `3.862 pp`, RMSE `5.875 pp`, bias `-0.161 pp`, median AE `2.576 pp`, nominal 80% PI coverage `73.75%`.
  - **Carry-forward baseline**: MAE `3.696 pp`, RMSE `6.252 pp`, bias `-0.180 pp`, median AE `2.000 pp`.
  - **Prior-year market mean baseline**: MAE `8.236 pp`, RMSE `10.384 pp`, bias `+0.181 pp`.
  - Delta (Ridge vs Carry-forward): RMSE **`-0.377 pp` (`-6.0%`, wins 7/9 years)**; MAE `+0.166 pp` (`+4.5%`, because 20.0% of matched integer-rounded rates change by 0 pp and 43.1% by ≤1 pp).
- All-observed cohort with market-mean fallback (`n = 4,371`): Ridge MAE `4.663 pp` / RMSE `7.133 pp` vs Carry-forward MAE `4.566 pp` / RMSE `7.812 pp`.
- **Historical 2027 check** (SY 2027, `C28`, measures CY 2025, trained strictly through SY 2026 / CY 2024):
  - Coverage: `517/687` Part C eligible (`75.2%`), `170` suppressed, `31` new, `64` vanished, `48` `not_required` excluded.
  - Matched-lag (`n = 468`): Ridge MAE **`4.379 pp`** vs Carry-forward `4.797 pp` (`-0.418 pp`, `-8.7%`); Ridge RMSE **`6.361 pp`** vs Carry-forward `7.386 pp` (`-1.025 pp`, `-13.9%`).

#### Assumptions and limitations
- Only CMS raw annual contract-level aggregates are used; no beneficiary-level records or personal care claims.
- CMS publishes integer-rounded percentages (`0–100%`), compressing small movements and favoring carry-forward under L1 loss.
- Survivorship gap: exiting/suppressed contracts tend to have higher prior-year disenrollment than survivors (e.g., SY 2025 had SY 2024 all-contract mean 18.64% vs 17.24% for matched survivors, `-1.40 pp`).
- Nominal 80% empirical prediction intervals achieved 73.75% coverage due to higher SY 2023–2027 volatility relative to earlier residuals.
- Raw `parent_org` strings are normalized only for case/whitespace and do not link M&A lineage across years.
- Note on SY 2026 ZIP: Measure Data CSV is dated Oct 8, 2025 while the CMS ZIP container was updated Aug 17, 2026 (Summary Ratings XLSX only). SY 2024 Measure Data is from the Jul 2, 2024 recalculated ZIP (Notes CSV confirms recalculation affected Tukey star cut-point guardrails, not raw measure percentages).

#### Refresh and verification commands
```powershell
uv sync --python 3.11
uv run --locked python -m engine.build --offline   # rebuild from cached data/raw/
uv run --locked python -m engine.build             # download missing + rebuild
uv run --locked pytest -q                          # 10 passed
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## Service integration

Verified 0c91cd7 with the FastAPI service on 27 December 2026. The 23 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the voluntary departures view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 23 Python tests and 4 browser tests, including all 5 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
