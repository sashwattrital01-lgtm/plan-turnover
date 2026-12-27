# Plan Turnover architecture

## Decision

Healthcare contract forecast. CMS Part C 'Members Choosing to Leave the Plan' raw measure data. https://www.cms.gov/medicare/health-drug-plans/part-c-d-performance-data lists ZIPs, 2024–27 codes C26,C26,C29,C28, exclude D03 and all star scores. Collect multiple earlier comparable annual releases too, inspect technical notes. Build contract/year/vintage panel, lag-based partially pooled regression (ridge is fine) and carry-forward. Score later annual files out of sample in percentage points. Show suppressed/revision/new/vanished counts and coverage, historical 2027 check (measures 2025). Controls release, risk cutoff and number of contracts to review. Return rates across contracts and yearly forecast history. No personal care claims. See #5.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
