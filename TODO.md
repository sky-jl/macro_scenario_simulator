# Future Work

Tracked items for future development sessions.

---

## 1. Add More Countries and Regions

**Goal:** Expand beyond Canada + US to China, EU (Eurozone), and others.

**Implementation notes:**
- Add `CN_CONFIG` and `EU_CONFIG` dicts in `scenario_model.py` (same `_build_config()` pattern)
- Expand `RHO_CROSS` from a scalar to an N×N correlation matrix (currently 2×2)
- `simulate_multi()` already handles N countries via `configs` list — just add configs
- Key calibration decisions per new country:
  - GDP shock volatility (China: higher ~3.0%; EU: ~1.8%)
  - Oil sensitivity (China: high demand, positive beta; EU: similar to US)
  - FX convention (CNY/USD or EUR/USD)
  - ERP calibration (China: higher ~8%; EU: ~5.5%)
  - Cross-country GDP correlations with CA and US
- Dashboard: add country tab for each new country; cross-country comparison needs to handle N countries

---

## 2. Add Trade Variables and Central Bank Policy Rate

**Goal:** Model trade balances and distinguish between the central bank policy rate (short-term) and the 10Y market rate.

**Trade balance:**
- Add a trade balance variable (% of GDP deviation) to the VAR
- Drivers: FX rate (currency depreciation improves trade), GDP gap (weak domestic demand improves net exports), oil price (for commodity exporters)
- Requires expanding VAR from 6 to 7 variables per country

**Central bank rate (policy rate):**
- Currently only the 10Y rate is modeled
- Add a short-term policy rate (e.g., BoC overnight rate / Fed funds rate)
- The yield curve spread (10Y minus policy rate) could be an additional VAR variable or derived
- Policy rate equation: Taylor-rule style — cuts when GDP gap negative, unemployment high
- Requires expanding VAR to 7 or 8 variables per country
- Update A matrix, correlation matrix, and `_build_config()` to handle variable N_VAR

---

## 3. Allow Users to Import Baseline Forecasts

**Goal:** Replace the hardcoded baseline paths with user-provided forecasts (e.g., from Bloomberg, IMF, BoC MPR).

**Implementation notes:**
- Accept CSV/Excel upload in the Streamlit dashboard
- Expected format: quarterly columns (Q1 2025, Q2 2025, ...), row per variable
- `build_baseline()` currently uses analytic formulas — replace with interpolated/extrapolated values from uploaded data
- Fall back to current analytic baseline if no upload provided
- Validate: check for required variables, fill missing quarters by extrapolation, warn on implausible values

**Backend (`scenario_model.py`):**
- `build_baseline()` needs a `custom_baseline` parameter (dict of arrays, same keys as current return value)
- If provided, skip the analytic formulas and use the custom arrays directly

**Dashboard (`dashboard.py`):**
- Add file uploader widget in sidebar
- Parse and validate the upload
- Pass custom baseline to `simulate_multi()`

---

## 4. Use Historical Data to Estimate Parameters

**Goal:** Replace expert-calibrated A matrix and correlations with estimates from historical macro data.

**Implementation notes:**
- Data sources: FRED (US), Bank of Canada, Statistics Canada, OECD
- Estimate VAR(1) via OLS or MLE on quarterly data (e.g., 1990–present)
- Estimate correlation matrix from VAR residuals
- Store estimated parameters as "data-driven" alternative configs alongside current "expert" configs
- Allow dashboard toggle: "Expert calibration" vs "Data-estimated"

**Key challenges:**
- Historical oil price should use the World Oil model structure, not per-country
- ERP is not directly observable — use implied ERP estimates (e.g., Damodaran) or model-implied
- Structural breaks (e.g., COVID, GFC) need to be handled (dummy variables or sample truncation)
- Stationarity: output gap, rate deviations are stationary; need to difference or detrend levels

**Suggested approach:**
1. Download data, construct VAR state variables (deviations from HP-filtered trend or BoC estimates)
2. Estimate VAR(1) with `statsmodels.tsa.VAR` or manual OLS
3. Compute residual correlation matrix
4. Validate: eigenvalues < 1, impulse response functions look reasonable
5. Export as new config dicts to `scenario_model.py`

---

## Tech Debt / Minor Improvements

- Add unit tests for `simulate()`, `build_baseline()`, `extract_scenarios()`
- Add `requirements-dev.txt` with test/dev dependencies
- Consider caching `simulate_multi()` output in Streamlit (currently re-runs on every widget change)
- Add export button for scenario tables (CSV download)
