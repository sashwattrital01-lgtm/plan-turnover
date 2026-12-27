# Plan Turnover

**Medicare Advantage contract turnover forecasts**

Use public contract-level voluntary disenrollment rates to prioritize quality reviews. Select a Star Ratings release, set a screening threshold and compare the resulting contract list with published outcomes.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Plan Turnover dashboard showing voluntary departures for the default scenario](docs/desktop.png)

## What the default run shows

The default release uses calendar-year 2025 outcomes. On matched contracts the ridge model reduces mean absolute error by 0.418 percentage points relative to carrying the previous rate forward. Missing measures limit coverage.

| Measure | Result |
| --- | ---: |
| Ridge MAE | 4.379 pp |
| Carry-forward MAE | 4.797 pp |
| High-Risk Precision | 96% |
| Measure Coverage | 75.25% |

`release=2027` · `risk_cutoff=20` · `review_count=25` · `org_type=all` · `view=contract_rates`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/plan-turnover.git
cd plan-turnover
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t plan-turnover .
docker run --rm -p 127.0.0.1:8000:8000 plan-turnover
```

## Method and scope

Resolve the Part C measure by vintage, align releases with their measurement years and train on prior years. Ridge minimizes squared residuals plus a penalty on squared coefficients. Forecast error is measured in percentage points. The screening cutoff is a review choice. Aggregate outcomes cannot establish individual behavior or clinical quality.

**Data** · [CMS Part C and D performance data and Star Ratings tables](https://www.cms.gov/medicare/health-drug-plans/part-c-d-performance-data)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

## How the pieces connect

```mermaid
flowchart LR
    A["CMS · Part C"] --> B["Validate and prepare"]
    B --> C["Voluntary departures"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **23 Python tests** and **4 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
