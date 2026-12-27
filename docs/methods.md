# Methods — Plan Turnover

## 1. Objective and Scope

This analytical package evaluates and forecasts annual contract-level voluntary disenrollment rates from the **CMS Part C** measure **"Members Choosing to Leave the Plan"** (CMIT ID: `00446-01-C-PARTC`).

- **Only annual contract-level aggregates** published by CMS are used. No beneficiary-level, clinical, claims, or private records are collected or stored.
- **Explicit exclusions**:
  - Part D equivalents (`D03`, `D04`, `D05`) are excluded.
  - All Star Ratings scores, domain stars, summary ratings, cut points, and improvement/disaster star adjustments are excluded.
  - Part D-only contract types (`PDP` and `Employer/Union Only Direct Contract PDP`, prefixes `S` and `E`) are marked `not_required` and excluded from Part C coverage denominators and modeling.
  - No causal claims or personal care recommendations are made.

## 2. Source Data, URLs, and Licensing

- **Portal**: <https://www.cms.gov/medicare/health-drug-plans/part-c-d-performance-data>
- **Source agency**: Centers for Medicare & Medicaid Services (CMS), U.S. Department of Health and Human Services — Medicare Beneficiary Database Suite of Systems (MBDSS) administrative data published inside annual Star Ratings Data Tables ZIPs.
- **Licensing**: Works of the U.S. federal government published by CMS are in the public domain in the United States (17 U.S.C. § 105). Standard attribution to CMS is retained in `data/derived/provenance.json`.
- **Snapshot collected**: `2026-12-27` (13 Star Years: 2015–2027, measuring calendar years 2013–2025; 18 CSV vintages including Fall and Spring releases for Star Years 2015–2019).

### Versioned Part C Measure Code Registry

| Star Year | Measured CY | Measure Code | Vintages | Release Label |
| --- | --- | --- | --- | --- |
| 2015 | 2013 | `C30` | Fall + Spring (2) | Fall 2014 / Spring 2015 |
| 2016 | 2014 | `C27` | Fall + Spring (2) | Fall 2015 / Spring 2016 |
| 2017 | 2015 | `C27` | Fall + Spring (2) | Fall 2016 / Spring 2017 |
| 2018 | 2016 | `C29` | Fall + Spring (2) | Fall 2017 / Spring 2018 |
| 2019 | 2017 | `C30` | Fall + Spring (2) | Fall 2018 / Spring 2019 |
| 2020 | 2018 | `C29` | Annual (1) | Oct 21, 2019 |
| 2021 | 2019 | `C28` | Annual (1) | Oct 8, 2020 |
| 2022 | 2020 | `C24` | Annual (1) | Oct 6, 2021 |
| 2023 | 2021 | `C24` | Annual (1) | Oct 4, 2022 |
| 2024 | 2022 | `C26` | Annual (1) | Jul 2, 2024 (recalculated) |
| 2025 | 2023 | `C26` | Annual (1) | Dec 2, 2024 |
| 2026 | 2024 | `C29` | Annual (1) | Oct 8, 2025 (ZIP updated Aug 17, 2026) |
| 2027 | 2025 | `C28` | Annual (1) | Oct 8, 2026 |

Per CMS Technical Notes (verified directly in 2020 and 2024–2027 PDFs):
- **Metric**: Percentage of enrollees choosing to leave the contract during CY `Y - 2` (disenrollment reason codes `11` Voluntary through plan, `13` Enrollment in another plan, `14` Retroactive, `99` Other) divided by all beneficiaries enrolled in the contract at any time during CY `Y - 2`. Displayed as an **integer percentage** (`0%`–`100%`).
- **CMS involuntary exclusions** (already removed by CMS before publication): contract service area reductions, PBP terminations, special enrollment exceptions, LIS reassignments, employer group plans, passive MMP enrollments, 1876 Cost transitions, out-of-area moves, and contracts with `< 1,000` enrollees.
- **CMS suppression tokens** normalized in `engine/panel.py`:
  - `Plan not required to report measure` → `not_required` (excluded Part D-only)
  - `Not enough data available` → `not_enough_data` (suppressed)
  - `Plan too new to be measured` → `too_new` (suppressed)
  - `No data available` → `no_data` (suppressed)
- **Within-year vintage revisions vs YoY changes**: Fall and Spring CSVs for 2015–2019 are compared separately to audit restatements (`vintage_revisions`). Across 2015–2019, 8 total contract-vintage differences occurred (5 in 2015, 0 in 2016, 1 in 2017, 2 in 2018, 0 in 2019), with 0 numeric rate restatements among contracts observed in both Fall and Spring. Year-over-year changes (`y_t - y_{t-1}`) are tracked separately.

Note: `2024 Star Ratings Data Table - Notes (Jul 2 2024).csv` explains that CMS recalculated 2024 *overall/summary Star Ratings* for Tukey outlier deletion guardrails; raw measure rates are unaffected by star cut-point guardrails. Similarly, CMS Major Disaster policies adjust *Measure Stars*, not the raw disenrollment percentage.

## 3. Exact Mathematical Specification

### 3.1 Information Set and Leak-Free Timing

For target Star Year $T \in \{2019, \dots, 2027\}$ (measuring Calendar Year $T - 2$), CMS publishes release $T$ after release $T - 1$ is already available. Therefore, every anchor, feature, standardization statistic, hyperparameter choice, model weight, and residual quantile used to forecast $T$ is computed strictly from releases $s \le T - 1$.

### 3.2 Centered-Target Partially Pooled Ridge Regression

Let $y_{i,s} \in [0, 100]$ be the observed raw percentage rate for contract $i$ in Star Year $s$, and let $\mu_{s-1}$ be the mean observed Part C rate across all observed contracts in release $s - 1$. The model predicts the deviation from the prior-year market level:

$$z_{i,s} = y_{i,s} - \mu_{s-1}$$

Using strictly past features $\mathbf{x}_{i,s-1}$ (standardized to $\tilde{\mathbf{x}}_{i,s-1}$ using training-window mean and standard deviation, with zero-variance features guarded by denominator `1.0`):

1. `lag1_dev`: $y_{i,s-1} - \mu_{s-1}$ (0 if lag 1 missing in the all-observed fallback cohort)
2. `lag2_dev`: $y_{i,s-2} - \mu_{s-2}$ if observed, else `0.0`
3. `has_lag2`: $\mathbf{1}[y_{i,s-2}\text{ observed}]$
4. `hist_dev`: expanding mean of contract $i$'s prior centered deviations $(y_{i,u} - \mu_u)$ for $u \le s - 1$
5. `parent_dev`: leave-one-out mean of same-parent-organization contracts' centered deviations in year $s - 1$ (excluding contract $i$ itself when present in $s - 1$; `0.0` if solo or missing parent) — **parent-organization partial pooling**
6. `obs_tenure`: $\ln(1 + n_{i,\le s-1})$ where $n_{i,\le s-1}$ is the count of prior observed releases
7. `org_*`: 6 one-hot indicators (`Local CCP`, `Regional CCP`, `1876 Cost`, `PFFS`, `MSA`, `Demo`) — **organization-type partial pooling**

The closed-form ridge estimator minimizes:

$$\min_{\beta_0, \boldsymbol{\beta}} \sum_{(i,s) \in \mathcal{D}_{\text{train}}(T)} \left(z_{i,s} - \beta_0 - \tilde{\mathbf{x}}_{i,s-1}^\top \boldsymbol{\beta}\right)^2 + \alpha \|\boldsymbol{\beta}\|_2^2$$

with unpenalized intercept $\beta_0$, solved directly via `np.linalg.solve`. Predictions are clipped to valid percentage bounds:

$$\hat{y}_{i,T} = \operatorname{clip}\bigl(\mu_{T-1} + \beta_0 + \tilde{\mathbf{x}}_{i,T-1}^\top \boldsymbol{\beta},\; 0,\; 100\bigr)$$

### 3.3 Hyperparameter Selection & Empirical Prediction Intervals

- **Regularization $\alpha$**: Selected per target year $T$ over $\{0.1, 1, 3, 10, 30, 100, 300, 1000\}$ by minimizing MAE on up to the last 3 inner expanding-window validation years strictly inside $s \le T - 1$.
- **80% Empirical Prediction Interval**: Using out-of-sample residuals $e_{i,s} = y_{i,s} - \hat{y}_{i,s}$ from strictly prior evaluated releases $s < T$ (warmed up starting at Star Year 2018 so even 2019 has past OOS residuals), set $q_{10}, q_{90}$ as the 10th and 90th empirical percentiles and form:

$$\text{PI}_{80}(i, T) = \bigl[\operatorname{clip}(\hat{y}_{i,T} + q_{10}, 0, 100),\; \operatorname{clip}(\hat{y}_{i,T} + q_{90}, 0, 100)\bigr]$$

### 3.4 Baselines and Decision Queue Metrics

- **Carry-forward baseline** (primary): $\hat{y}^{\text{CF}}_{i,T} = y_{i,T-1}$ on the matched-lag cohort (falling back to $\mu_{T-1}$ on the secondary all-observed cohort reported in `extra.all_observed_backtest`).
- **Prior-year market mean baseline** (reference): $\hat{y}^{\text{MM}}_{i,T} = \mu_{T-1}$.
- **Error metrics** (all in percentage points, `pp`):
  - $\text{MAE} = \frac{1}{n}\sum |\hat{y}_i - y_i|$
  - $\text{RMSE} = \sqrt{\frac{1}{n}\sum (\hat{y}_i - y_i)^2}$
  - $\text{Bias} = \frac{1}{n}\sum (\hat{y}_i - y_i)$
- **Review-queue decision metrics** (for cutoff $c$ and limit $K$):
  - Rank contracts by predicted rate descending (tie-broken by `contract_id` ascending).
  - Precision = $100 \times |\{i \in \text{top-}K : y_i \ge c\}| / |\text{top-}K|$.
  - Recall = $100 \times |\{i \in \text{top-}K : y_i \ge c\}| / |\{i : y_i \ge c\}|$.
  - Lift = $100 \times (\bar{y}_{\text{top-}K} - \bar{y}_{\text{all}}) / \bar{y}_{\text{all}}$.

## 4. Key Empirical Findings and Limitations

- **Coverage & churn (SY2015–2027)**: 8,862 Part C eligible contract-years (1,288 unique contracts; 803 Part D-only rows excluded), 5,915 observed (66.75% coverage), 2,947 suppressed. Annual coverage rose from a trough of 58.7% (SY2021) to 75.2% (SY2027).
- **Regime shift**: Mean voluntary disenrollment rose from ~10–13% (SY2015–2022) to ~16–19% (SY2023–2027), a descriptive shift of **+5.40 pp**.
- **Persistence & integer rounding**: Lag-1 Pearson autocorrelation is `0.816` (`n = 4,989`). Among matched evaluation pairs (`n = 3,966`), **20.0%** have exact 0 pp change and **43.1%** move by ≤1 pp.
- **Ridge vs Carry-forward tradeoff**:
  - Pooled SY2019–2027 matched-lag (`n = 3,966`): Ridge achieves lower **RMSE (5.875 vs 6.252 pp, −6.0%)**, beating carry-forward on RMSE in 7 of 9 years by shrinking extreme mean-reverting spikes. Carry-forward achieves slightly lower pooled **MAE (3.696 vs 3.862 pp, +4.5% for Ridge)** because integer-rounded low-churn contracts rarely move.
  - Historical SY2027 check (CY2025, `n = 468` matched): Ridge outperforms carry-forward on both **MAE (4.379 vs 4.797 pp, −8.7%)** and **RMSE (6.361 vs 7.386 pp, −13.9%)**.
- **Survivorship gap**: Contracts leaving the panel between releases tend to carry higher prior-year disenrollment than survivors (e.g., in SY2025, the SY2024 all-contract mean was 18.64% vs 17.24% for surviving matched contracts, a −1.40 pp gap).
- **Empirical interval under-coverage**: Pooled 80% empirical prediction interval achieved **73.75%** coverage because volatility expanded during SY2023–2027 relative to earlier residuals.
- **Limitations**: Integer rounding suppresses sub-percentage-point variation; small contracts (`<1,000` enrollees) and new contracts are absent (`not_enough_data` / `too_new`); parent-org identifiers are raw CMS strings normalized only for case/whitespace and do not track mergers/acquisitions across years; external market events (benefit changes, plan exits, CMS policy shifts) are unobserved.

## 5. Rebuild Instructions

```powershell
# Install locked Python 3.11 environment
uv sync --python 3.11

# Full build (downloads missing CMS ZIPs into gitignored data/raw/, regenerates data/derived/)
uv run --locked python -m engine.build

# Offline rebuild from already-cached data/raw/
uv run --locked python -m engine.build --offline

# Force re-download of all CMS source archives
uv run --locked python -m engine.build --refresh

# Verification checks
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The committed `data/derived/` JSON artifacts (~2.1 MB total) allow `engine.catalog()` and `engine.analyze(params)` to run fully offline from a clean checkout without `data/raw/`.
