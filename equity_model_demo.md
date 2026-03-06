# Equity Model Demo — ERP + DDM Scenario Simulator

A walkthrough of the equity pricing model used in the macro scenario simulator, with standalone Python and Excel implementations for quick testing.

---

## 1. Overview

The simulator derives equity prices from a **Dividend Discount Model (DDM)**, also known as the Gordon Growth Model. Equity is **not** a VAR state variable — it is computed each quarter from three inputs that are:

```
Equity Price  =  Dividends  /  (k − g)
```

| Symbol | Meaning | Source |
|--------|---------|--------|
| `D` | Dividends (grows at baseline rate) | Deterministic baseline |
| `k` | Discount rate = 10Y rate + ERP | From VAR simulation |
| `g` | Expected growth = div_growth + gap_sensitivity × output_gap | Partially from VAR |

The key insight: in a recession, both `k` rises (ERP spikes up, rates may stay elevated) and `g` falls (output gap goes negative), so the spread `k − g` widens sharply — compressing equity prices more than a direct log-deviation model would.

---

## 2. The ERP VAR Equation

**VAR variable 5** is the ERP *deviation* (in percentage points) from the baseline ERP path.

```
erp_dev(t) = A[5,1] × unemp_dev(t-1)
           + A[5,2] × rate_dev(t-1)
           + A[5,3] × oil_dev(t-1)
           + A[5,5] × erp_dev(t-1)
           + shock_erp(t)
           + growth_beta[5] × GDP_growth_deviation(t)   ← contemporaneous GDP channel
```

**Calibrated coefficients:**

| Coefficient | Canada | US | Interpretation |
|-------------|--------|----|----------------|
| A[5,1] unemp | +0.03 | +0.03 | Higher unemployment → higher ERP |
| A[5,2] rate | +0.05 | +0.05 | Higher rates → slightly higher ERP |
| A[5,3] oil | −0.02 | −0.02 | Oil collapse → ERP spikes |
| A[5,5] persistence | 0.90 | 0.88 | ERP is slow-moving |
| growth_beta | −0.30 | −0.35 | GDP growth compresses ERP (negative sign) |

**ERP level** = baseline ERP + deviation, clipped to [−4%, +6%] deviation range.

**Baseline ERP** decays exponentially toward long-run:
```
ERP_baseline(t) = ERP_lr + (ERP_0 − ERP_lr) × exp(−speed × t)
```

| Parameter | Canada | US |
|-----------|--------|----|
| ERP at t=0 | 6.0% | 5.0% |
| Long-run ERP | 5.5% | 4.8% |
| Convergence speed | 0.08/quarter | 0.08/quarter |
| Shock vol (quarterly) | 0.40% | 0.30% |

---

## 3. DDM Equity Derivation

Each quarter, after the VAR step:

```python
# Step 1: ERP level (baseline + stochastic deviation)
ERP_t = ERP_baseline(t) + erp_deviation(t)

# Step 2: Expected growth (baseline + output gap sensitivity)
g_expected = div_growth + div_gap_sens * output_gap(t)

# Step 3: Discount spread (floored at 1% to avoid blowup)
k_minus_g = rate(t) + ERP_t − g_expected
k_minus_g = max(k_minus_g, 0.01)

# Step 4: Equity price (DDM)
Equity(t) = Dividends(t) / k_minus_g
```

**Dividend level** grows deterministically at the baseline quarterly growth rate from an initial level anchored to `P_0`:
```
D_0 = P_0 × k_minus_g_baseline(0)
D(t) = D_0 × (1 + div_growth_quarterly)^t
```

**DDM parameters:**

| Parameter | Canada | US |
|-----------|--------|----|
| Initial equity | TSX 5,000 | S&P 5,200 |
| Baseline div growth | 3.5%/yr | 4.0%/yr |
| Gap sensitivity (div_gap_sens) | 0.30 | 0.30 |

---

## 4. Why This Amplifies Drawdowns

**Simple log-deviation model (old):** equity moves proportionally with a fixed beta on GDP growth. A −2% GDP gap → roughly −X% equity.

**DDM model (current):** three channels act simultaneously in a recession:

1. **Rate channel**: rates may stay high → `k` elevated
2. **ERP channel**: recession triggers ERP spike (via GDP growth channel, unemp, and shock correlation) → `k` rises further
3. **Growth channel**: negative output gap reduces `g_expected` → spread widens from both sides

Example (stylized):
| Quarter | Output Gap | ERP | 10Y Rate | k − g | Equity |
|---------|-----------|-----|----------|-------|--------|
| Q0 (baseline) | 0.0% | 5.0% | 4.3% | 4.3% + 5.0% − 4.0% = 5.3% | S&P 5,200 |
| Q4 downside | −3.5% | 7.5% | 4.5% | 4.5% + 7.5% − (4.0% − 1.1%) = 9.1% | ~3,030 (−42%) |
| Q8 recovery | −1.0% | 6.2% | 4.1% | 4.1% + 6.2% − (4.0% − 0.3%) = 6.6% | ~4,185 (−20%) |

The non-linearity comes from `k − g` expanding multiplicatively — a 2× widening of the spread halves equity prices.

---

## 5. Python Quick-Start

### 5.1 Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib streamlit
```

### 5.2 Minimal Standalone Simulation (no dashboard)

```python
import numpy as np

# ── Parameters ──────────────────────────────────────────────────────
ERP_0      = 0.050     # initial ERP 5%
ERP_LR     = 0.048     # long-run ERP 4.8%
ERP_SPEED  = 0.08      # convergence speed
RATE_0     = 0.043     # initial 10Y rate 4.3%
DIV_GROWTH = 0.040     # annual dividend growth 4.0%
GAP_SENS   = 0.30      # output gap effect on expected growth
EQ_0       = 5200.0    # S&P starting level
N_STEPS    = 20        # 20 quarters
SEED       = 42

rng = np.random.default_rng(SEED)

# ── Baseline ERP and rate paths ──────────────────────────────────────
q = np.arange(N_STEPS + 1)
erp_bl   = ERP_LR + (ERP_0 - ERP_LR) * np.exp(-ERP_SPEED * q)
rate_bl  = 0.038 + (RATE_0 - 0.038) * np.exp(-0.10 * q)  # rate converges to 3.8%

# Baseline k−g and dividends
div_qtr  = (1 + DIV_GROWTH) ** 0.25 - 1
k_g_bl   = rate_bl + erp_bl - DIV_GROWTH
k_g_bl   = np.maximum(k_g_bl, 0.01)
D0       = EQ_0 * k_g_bl[0]
div_bl   = D0 * (1 + div_qtr) ** q
equity_bl = div_bl / k_g_bl

# ── Single stochastic path (simplified — no full VAR) ────────────────
# Just simulate ERP and output gap shocks independently for demo
sigma_erp = 0.003       # 30 bps quarterly shock vol
sigma_gap = 0.020       # 2% quarterly GDP gap shock vol
erp_persistence = 0.88  # ERP AR(1) coefficient
gap_persistence = 0.80  # output gap AR(1) coefficient
growth_beta_erp = -0.35 # GDP growth compresses ERP

erp_dev = np.zeros(N_STEPS + 1)
gap_dev = np.zeros(N_STEPS + 1)
equity  = np.zeros(N_STEPS + 1)
equity[0] = EQ_0

for t in range(N_STEPS):
    # Correlated shocks: recession hits GDP and spikes ERP together
    z_gap = rng.standard_normal()
    z_erp = -0.45 * z_gap + np.sqrt(1 - 0.45**2) * rng.standard_normal()

    gap_shock = sigma_gap * z_gap
    erp_shock = sigma_erp * z_erp

    gap_dev[t+1] = gap_persistence * gap_dev[t] + gap_shock
    gdp_growth_dev = gap_dev[t+1] - gap_dev[t]

    erp_dev[t+1] = (erp_persistence * erp_dev[t]
                    + erp_shock
                    + growth_beta_erp * gdp_growth_dev)
    erp_dev[t+1] = np.clip(erp_dev[t+1], -0.04, 0.06)

    ERP_t   = erp_bl[t+1] + erp_dev[t+1]
    rate_t  = rate_bl[t+1]
    g_t     = DIV_GROWTH + GAP_SENS * gap_dev[t+1]
    k_g_t   = max(rate_t + ERP_t - g_t, 0.01)

    equity[t+1] = div_bl[t+1] / k_g_t

# ── Print results ────────────────────────────────────────────────────
print(f"{'Quarter':<10} {'Output Gap':>12} {'ERP':>10} {'k-g':>10} {'Equity':>12} {'vs Baseline':>14}")
print("-" * 72)
for t in q:
    ERP_t  = erp_bl[t] + erp_dev[t]
    g_t    = DIV_GROWTH + GAP_SENS * gap_dev[t]
    k_g_t  = max(rate_bl[t] + ERP_t - g_t, 0.01)
    pct_vs_bl = (equity[t] / equity_bl[t] - 1) * 100
    print(f"Q{t:<9} {gap_dev[t]*100:>+11.2f}% {ERP_t*100:>9.2f}% {k_g_t*100:>9.2f}% {equity[t]:>12,.0f} {pct_vs_bl:>+13.1f}%")
```

### 5.3 Run the Full Model

```bash
# Batch mode — prints tables and saves fan chart PNGs to outputs/
python3 scenario_model.py

# Interactive dashboard with sliders
streamlit run dashboard.py
```

### 5.4 Extract Scenario Numbers Programmatically

```python
from scenario_model import simulate_multi, extract_scenarios, CA_CONFIG, US_CONFIG

# Run simulation
all_results = simulate_multi([CA_CONFIG, US_CONFIG])

# Get US equity scenarios
us = all_results['United States']
scenarios = extract_scenarios(us['quarters'], us['results'], us['baselines'])

# Print equity at Y1, Y2, Y5 for each scenario
snap = [4, 8, 20]  # Y1, Y2, Y5
for label, sc in scenarios.items():
    eq = sc['mean']['Equity Index (S&P)']
    print(f"{label}: Y1={eq[4]:,.0f}  Y2={eq[8]:,.0f}  Y5={eq[20]:,.0f}")
```

---

## 6. Excel Monte Carlo Model

Four sheets total. The model uses `RAND()` to draw correlated shocks, builds one live path, then uses Excel's **Data Table** to re-run it N times and collect a distribution.

Press **F9** anywhere to regenerate all paths with new random draws.

---

### Sheet 1: Params

Create named ranges (Formulas → Define Name) for each cell so all other sheets can reference them by name.

| Cell | Name | Value | Description |
|------|------|-------|-------------|
| B2 | `ERP_0` | 5.0% | Equity Risk Premium at t=0. The extra return investors demand above the risk-free rate to hold equities. Starts at 5% for US. |
| B3 | `ERP_lr` | 4.8% | Long-run ERP. The level ERP gradually reverts to over the 5-year horizon as uncertainty fades. |
| B4 | `ERP_speed` | 0.08 | Speed of ERP mean-reversion per quarter. Higher = faster convergence to ERP_lr. At 0.08, half-life ≈ 8-9 quarters. |
| B5 | `rate_0` | 4.3% | 10-year government bond yield at t=0. Feeds directly into the DDM discount rate. |
| B6 | `rate_lr` | 3.8% | Long-run 10Y rate. Rates gradually converge here over the horizon (e.g., as central bank cuts normalize). |
| B7 | `rate_speed` | 0.10 | Speed of rate mean-reversion per quarter. At 0.10, half-life ≈ 7 quarters. |
| B8 | `div_growth` | 4.0% | Annual dividend growth rate (baseline). Dividends grow at this rate regardless of economic conditions — the deterministic component of `g` in the DDM. |
| B9 | `div_gap_sens` | 0.30 | How much the output gap shifts expected growth `g`. A −3% output gap reduces expected dividend growth by 0.30×3% = 0.9pp, widening `k−g` and lowering equity. |
| B10 | `eq_0` | 5200 | Initial equity index level (S&P 500 starting value). Used to anchor the dividend level: D₀ = eq_0 × (k−g) at t=0. |
| B11 | `sigma_gap` | 0.8% | Quarterly shock volatility for the GDP output gap. **Keep this small in the simplified 2-variable model.** σ=2% gives steady-state gap vol of 3.3% (too wide); σ=0.8% gives ~1.3% steady-state vol, producing reasonable ±10–20% equity bands at Y5. Formula: σ_ss = σ / √(1 − gap_persist²). |
| B12 | `sigma_erp` | 0.30% | Quarterly shock volatility for the ERP deviation. 30bps per quarter; small individually but accumulates via AR(1) persistence. |
| B13 | `corr_gap_erp` | -0.45 | Correlation between GDP gap shocks and ERP shocks. Negative: recessions (negative gap shock) tend to spike ERP simultaneously, amplifying the equity drawdown. |
| B14 | `gap_persist` | 0.80 | AR(1) persistence of the output gap deviation. How much of last quarter's gap survives into this quarter. At 0.80, shocks take ~3 years to fully fade. |
| B15 | `erp_persist_up` | 0.92 | ERP persistence when erp_dev **> 0** (ERP elevated above baseline — bad/stress state). High value means ERP stays elevated for many quarters after a spike. Half-life ≈ 8-9 quarters. Use to control how long a recession drawdown persists. |
| B16 | `erp_persist_dn` | 0.80 | ERP persistence when erp_dev **< 0** (ERP compressed below baseline — euphoric/upside state). Lower value means ERP snaps back toward baseline faster. Half-life ≈ 3 quarters. Creates an asymmetric distribution: downturns linger, recoveries are quicker. |
| B17 | `growth_beta_erp` | -0.35 | Contemporaneous effect of GDP growth on ERP. Negative: when the economy grows (gap rises), ERP compresses, boosting equity. When GDP contracts, ERP spikes. |
| B18 | `N_sims` | 500 | Number of Monte Carlo simulations to run in the Data Table. 500 is fast; increase to 1000+ for smoother percentile estimates. |

The Cholesky factor for (gap, ERP) correlation is pre-computed:

| Cell | Name | Formula | Note |
|------|------|---------|------|
| B20 | `chol_11` | `=1` | L[1,1] |
| B21 | `chol_21` | `=corr_gap_erp` | L[2,1] = ρ |
| B22 | `chol_22` | `=SQRT(1-corr_gap_erp^2)` | L[2,2] = √(1−ρ²) |

Long-run equilibrium reference (for sanity check — does not feed the model):

| Cell | Name | Formula | Note |
|------|------|---------|------|
| B25 | `k_minus_g_0` | `=rate_0+ERP_0-div_growth` | Discount spread at t=0 |
| B26 | `k_minus_g_lr` | `=rate_lr+ERP_lr-div_growth` | Long-run discount spread |
| B27 | `eq_lr_Y5` | `=eq_0*(B25/B26)*(1+div_growth)^5` | Long-run equilibrium equity at Y5 — the deterministic baseline target. Compare against your 50th percentile to confirm model is calibrated correctly. |

> **Calibration check:** If `k_minus_g_lr > k_minus_g_0` (ERP or rates rising long-run), equity has a valuation headwind; dividend compounding must overcome it. If `eq_lr_Y5` is below `eq_0`, your long-run assumptions imply equity should be flat or declining in real terms — reconsider whether ERP_lr or rate_lr are set correctly.
>
> **Watch out for ERP_lr > ERP_0:** Having `ERP_lr > ERP_0` means ERP starts compressed and drifts UP — an unusual assumption (normally ERP starts elevated and normalizes lower). This creates a persistent valuation drag on equity. Make sure this reflects your actual view (e.g., current environment has unusually low ERP that will normalize higher).

---

### Sheet 2: SinglePath

This sheet simulates **one stochastic path** (Q0 through Q20). Every F9 draws a fresh set of random numbers and produces a new path. Rows = quarters, columns = variables.

**Row 1: Headers** (A1:P1)

```
Quarter | z1 | z2 | eps_gap | eps_erp | gap_dev | erp_dev | ERP_bl | Rate_bl | ERP_level | g_expected | k_minus_g | Div_level | Equity | k_minus_g_bl | Equity_bl
```

**Row 2 (Q0 — initial conditions, no shocks):**

| Col | Header | Formula |
|-----|--------|---------|
| A2 | Quarter | `0` |
| B2 | z1 | _(blank — no shock at Q0)_ |
| C2 | z2 | _(blank)_ |
| D2 | eps_gap | `0` |
| E2 | eps_erp | `0` |
| F2 | gap_dev | `0` |
| G2 | erp_dev | `0` |
| H2 | ERP_bl | `=ERP_lr+(ERP_0-ERP_lr)*EXP(-ERP_speed*A2)` |
| I2 | Rate_bl | `=rate_lr+(rate_0-rate_lr)*EXP(-rate_speed*A2)` |
| J2 | ERP_level | `=H2+G2` |
| K2 | g_expected | `=div_growth+div_gap_sens*F2` |
| L2 | k_minus_g | `=MAX(I2+J2-K2, 1%)` |
| M2 | Div_level | `=eq_0*MAX(I2+H2-div_growth,2%)` — this is D₀, the initial dividend level. Do **not** copy this formula down. |
| N2 | Equity | `=eq_0` |
| O2 | k_minus_g_bl | `=MAX(I2+H2-div_growth, 2%)` |
| P2 | Equity_bl | `=eq_0` |

**Rows 3–22 (Q1 through Q20) — copy row 3 down:**

| Col | Header | Formula for row 3 (Q1) |
|-----|--------|------------------------|
| A3 | Quarter | `=A2+1` |
| B3 | z1 | `=NORM.S.INV(RAND())` |
| C3 | z2 | `=NORM.S.INV(RAND())` |
| D3 | eps_gap | `=sigma_gap*B3` |
| E3 | eps_erp | `=sigma_erp*(chol_21*B3 + chol_22*C3)` |
| F3 | gap_dev | `=MEDIAN(-15%, gap_persist*F2 + D3, 15%)` |
| G3 | erp_dev | `=MEDIAN(-1.5%, IF(G2>=0, erp_persist_up, erp_persist_dn)*G2 + E3 + growth_beta_erp*(F3-F2), 4%)` |
| H3 | ERP_bl | `=ERP_lr+(ERP_0-ERP_lr)*EXP(-ERP_speed*A3)` |
| I3 | Rate_bl | `=rate_lr+(rate_0-rate_lr)*EXP(-rate_speed*A3)` |
| J3 | ERP_level | `=H3+G3` |
| K3 | g_expected | `=div_growth+div_gap_sens*F3` |
| L3 | k_minus_g | `=MAX(I3+J3-K3, 2%)` |
| M3 | Div_level | `=$M$2*(1+(1+div_growth)^0.25-1)^A3` |
| N3 | Equity | `=MIN(O3*(P3/L3), P3*1.35)` |
| O3 | k_minus_g_bl | `=MAX(I3+H3-div_growth, 2%)` |
| P3 | Equity_bl | `=$M$2/O3` |

> **Why cols O and P (baseline anchor)?** Writing `N3 = M3/L3` mixes the growing dividend trend (M3) with the stochastic discount rate (L3) — the fan chart looks like noise around a flat level. Instead, express equity as `Equity_bl × (k_minus_g_bl / k_minus_g_stochastic)`. Col P is the deterministic growing baseline; col N is that baseline multiplied by a stochastic ratio that oscillates around 1. This makes the upward trend clearly visible in the fan chart with bands centered on P.
>
> **Why `MIN(..., P3*1.35)` cap on equity?** Without an upside cap, when k_minus_g drops close to 2%, the equity ratio (k_minus_g_bl / k_minus_g) can reach 2.4× or higher, causing 90th and 95th percentiles to cluster at the same ceiling (probability mass spike at the cap). Capping equity at 1.35× the baseline keeps the upper tail spread out naturally. Adjust 1.35 to control the max upside: 1.25 = tight (+25%), 1.50 = generous (+50%).
>
> **Why asymmetric erp_persist?** Using `IF(G2>=0, erp_persist_up, erp_persist_dn)` in G3 means: when ERP is elevated (stress state), it decays slowly (`erp_persist_up = 0.92`); when ERP is compressed (good state), it snaps back quickly (`erp_persist_dn = 0.80`). This produces a **left-skewed equity distribution** — downturns are prolonged, recoveries happen faster — which better reflects observed market behaviour (fear lingers, optimism fades).
>
> **Why clips of −1.5% to +4% on erp_dev (not −4% to +6%)?** The wider −4% clip allowed ERP_level to fall to near 0%, causing k_minus_g to approach the 2% floor on positive paths — creating a hard ceiling on equity and bunching the 90th/95th percentiles. Tightening to −1.5% keeps ERP_level at least (baseline − 1.5%), preventing k_minus_g from collapsing on the upside. The +4% cap (instead of +6%) limits the maximum ERP spike; if you want deeper downside, widen this back.
>
> **Why `MEDIAN(-15%, ..., 15%)` on gap_dev?** Without clipping, gap_dev can reach ±10% in a bad quarter sequence, then `div_gap_sens × gap_dev` shifts k_minus_g by ±3%, producing nonsensical equity swings of 50–100% in one quarter. The ±15% clip is loose enough to allow severe recessions while preventing mathematical blow-ups.
>
> **Why floor at 2% on k_minus_g?** Prevents equity from going to infinity in extreme draws. With the equity ratio cap at 1.35×, the floor is rarely binding — it's a safety net, not the primary upside constraint.

> **What should jump on F9 vs what should stay stable:**
>
> | Column | Jumps on F9? | Why |
> |--------|-------------|-----|
> | A (Quarter) | No | Just row numbers |
> | B, C (z1, z2) | Yes | `RAND()` redraws every recalculate |
> | D, E (eps_gap, eps_erp) | Yes | Scaled from z1/z2 |
> | F, G (gap_dev, erp_dev) | Yes | AR(1) built on shocks |
> | H, I (ERP_bl, Rate_bl) | **No** | Pure exponential formula, no RAND() — these are the deterministic baseline |
> | J (ERP_level) | Yes | = H + G; G is stochastic |
> | K, L (g_expected, k_minus_g) | Yes | Depend on F and J |
> | M (Div_level) | **No** | `=$M$2*(1+div_qtr_g)^t` — grows deterministically from the fixed D₀ |
> | N (Equity) | Yes | = O × (P/L); stochastic ratio times baseline |
> | O (k_minus_g_bl) | **No** | Deterministic — depends only on H and I (both deterministic) |
> | P (Equity_bl) | **No** | Deterministic — `=$M$2/O`; the growing equity baseline |
>
> If H, I, M, O, or P are jumping, there is a formula error. Check that they contain no `RAND()`, that M uses `$M$2` (absolute), and that O and P reference only H and I columns.

> **Note on gap_dev (col F) and erp_dev (col G):**
>
> The Python model applies `growth_beta_erp` in two sequential steps:
> 1. Update `gap_dev` via pure AR(1): `gap_dev[t] = 0.80 × gap_dev[t-1] + eps_gap`
> 2. Then compute how much gap changed this quarter (`Δgap = gap_dev[t] − gap_dev[t-1]`) and apply it to ERP: `erp_dev[t] += growth_beta_erp × Δgap`
>
> In Excel this maps naturally to two separate columns — F then G — because Excel evaluates left to right:
>
> - **F3 (gap_dev):** `=gap_persist*F2 + D3`
>   Gap evolves as a pure AR(1). `growth_beta_erp` does **not** appear here at all — the GDP growth channel only flows into ERP, not back into gap.
>
> - **G3 (erp_dev):** `=MEDIAN(-1.5%, IF(G2>=0, erp_persist_up, erp_persist_dn)*G2 + E3 + growth_beta_erp*(F3-F2), 4%)`
>   `(F3-F2)` is `Δgap` — the change in gap this quarter. Since F3 is already computed when Excel reaches G3, there is no circular reference.
>   The `IF(G2>=0, ...)` switches persistence depending on whether last quarter's erp_dev was positive (stress) or negative (euphoric). `MEDIAN(-1.5%, …, 4%)` clips the ERP deviation: max +4pp above baseline (severe stress) and max −1.5pp below baseline (mild euphoria).
>
> **The circular reference trap to avoid:** If you mistakenly wrote `=gap_persist*F2 + D3 + growth_beta_erp*(F3-F2)` in cell F3, Excel would flag a circular reference because F3 appears inside its own formula. The fix is that `growth_beta_erp` belongs only in G3, not F3.

**Anchor cells for the MonteCarlo sheet** — add these below the path table (e.g., row 25):

| Cell | Name | Formula | Meaning |
|------|------|---------|---------|
| B25 | `out_Y1` | `=N6` | Equity at Q4 (Y1) |
| B26 | `out_Y2` | `=N10` | Equity at Q8 (Y2) |
| B27 | `out_Y5` | `=N22` | Equity at Q20 (Y5) |
| B28 | `out_ERP_Y1` | `=J6` | ERP level at Q4 |
| B29 | `out_gap_Y1` | `=F6` | Output gap at Q4 |

---

### Sheet 3: MonteCarlo

This sheet uses Excel's **Data Table** to run 500 simulations and collect equity and ERP at Y1, Y2, Y5.

**Step 1 — Set up the output columns (row 1: headers, rows 2–501: results)**

| Col | Header |
|-----|--------|
| A | Trigger (leave blank — Data Table uses this) |
| B | Equity_Y1 |
| C | Equity_Y2 |
| D | Equity_Y5 |
| E | ERP_Y1 |
| F | Gap_Y1 |

**Step 2 — Set up the trigger cell and link row 1 output formulas**

First, pick an empty cell to use as the trigger — **H1** works. Leave it blank (value = 0). Its only job is to give the Data Table something to vary.

Now enter the output formulas in row 1, cols B–F. **B1 must include `+0*$H$1`** to link H1 into the calculation chain — this is what makes Excel accept H1 as a valid input cell:

| Cell | Formula |
|------|---------|
| B1 | `=SinglePath!out_Y1 + 0*$H$1` |
| C1 | `=SinglePath!out_Y2` |
| D1 | `=SinglePath!out_Y5` |
| E1 | `=SinglePath!out_ERP_Y1` |
| F1 | `=SinglePath!out_gap_Y1` |

> Why `+0*$H$1`? Excel's Data Table requires the column input cell to appear somewhere in the formula chain feeding the output cells. Without this, Excel has no path from H1 to the outputs and raises "input cell reference is not valid". Adding `+0*$H$1` creates that path without changing any numbers.

**Step 3 — Fill column A with row numbers (optional)**

A2: `1`, A3: `2`, ..., A501: `500`  (or just leave blank)

**Step 4 — Run the Data Table**

1. Select the range **A1:F501** (header row + 500 result rows)
2. Data → What-If Analysis → Data Table
3. **Row input cell**: leave blank
4. **Column input cell**: `$H$1` (the trigger cell)
5. Click OK

Excel will run 500 iterations. Each iteration feeds a value from column A into H1, which forces the entire SinglePath sheet to recalculate with new `RAND()` draws, and captures the outputs into that row.

> **Important:** After the Data Table runs, results are static (frozen arrays). To re-run with new random draws, delete B2:F501 and redo the Data Table. To permanently freeze results, copy B2:F501 → Paste Special → Values.

---

### Sheet 4: Percentiles

Compute scenario percentiles and deviations from the Data Table output.

**Setup (assume MonteCarlo results are in MonteCarlo!B2:F501):**

| Row | Label | Equity Y1 | Equity Y2 | Equity Y5 |
|-----|-------|-----------|-----------|-----------|
| 2 | Downside (10th) | `=PERCENTILE(MonteCarlo!B$2:B$501,10%)` | `=PERCENTILE(MonteCarlo!C$2:C$501,10%)` | `=PERCENTILE(MonteCarlo!D$2:D$501,10%)` |
| 3 | Base (50th) | `=PERCENTILE(MonteCarlo!B$2:B$501,50%)` | ... | ... |
| 4 | Upside (70th) | `=PERCENTILE(MonteCarlo!B$2:B$501,70%)` | ... | ... |
| 5 | Baseline (det.) | `=SinglePath!N6` _(read from Q0 baseline)_ ... | | |

**Deviation from base (rows 7–8):**

| Row | Label | Formula |
|-----|-------|---------|
| 7 | Downside vs Base | `=B2-B3` (repeat for Y2, Y5) |
| 8 | Upside vs Base | `=B4-B3` |

**ERP and gap at Y1 (for sanity checks):**

| Label | Formula |
|-------|---------|
| ERP 10th pct | `=PERCENTILE(MonteCarlo!E$2:E$501,10%)` |
| ERP 50th pct | `=PERCENTILE(MonteCarlo!E$2:E$501,50%)` |
| ERP 90th pct | `=PERCENTILE(MonteCarlo!E$2:E$501,90%)` |
| Gap 10th pct | `=PERCENTILE(MonteCarlo!F$2:F$501,10%)` |
| Gap 50th pct | `=PERCENTILE(MonteCarlo!F$2:F$501,50%)` |

**Suggested charts to build:**

1. **Equity distribution at Y5** — Histogram of MonteCarlo!D2:D501 (Insert → Chart → Histogram)
2. **Scenario comparison** — Bar chart of Downside/Base/Upside equity at Y1, Y2, Y5
3. **ERP vs Equity scatter at Y1** — Scatter of MonteCarlo!E2:E501 (x) vs B2:B501 (y) — should show strong negative correlation

---

### What is simplified vs the Python model

| Feature | Excel (this model) | Python model |
|---------|-------------------|--------------|
| Variables | 2 (gap + ERP) | 6 per country (full VAR) |
| Paths | 500 | 10,000 |
| Shock dampening (path convergence) | Optional (taper D/E cols by `MAX(1-t/20, 0.1)`) | Yes (IFRS 9 taper after Y1) |
| Asymmetric ERP persistence | Yes (`erp_persist_up` / `erp_persist_dn`) | No (single A[5,5] coefficient) |
| Equity upside cap | Yes (`MIN(..., P3*1.35)`) | No (hard clip only) |
| Permanent gap | Not included | Yes (asymmetric) |
| Oil price | Not included | Shared global AR(1) |
| Cross-country correlation | Not included | Gaussian copula (ρ=0.65) |
| ERP clips | −1.5% / +4% via MEDIAN() | −4% / +6% |
| DDM equity | Yes (same formula) | Yes |
| Recalculate | F9 | Re-run script |

---

## 7. Key Tests to Run with Your Coworker

### Test 1: Sanity check — does baseline equity stay flat?
Run `python3 scenario_model.py` and check the "Base (50th)" equity column. With no shocks, equity should track near the deterministic baseline (TSX 5,000 / S&P 5,200 at Q0, slowly growing).

### Test 2: Recession sensitivity
In the dashboard (`streamlit run dashboard.py`), move the **ERP beta** slider more negative and observe the Equity Index fan chart — the downside band should deepen significantly.

### Test 3: Isolated DDM mechanics
Use the standalone Python snippet in Section 5.2 to print quarter-by-quarter equity paths for a single stressed path. Verify that:
- A +200bps ERP spike → roughly −25% to −40% equity impact
- A −3% output gap → roughly additional −5% to −10% impact via growth channel
- ERP reverts as recession fades → equity recovers gradually

### Test 4: Excel cross-check
Plug Q4 baseline values into Sheet 3 with a +1.5% ERP shock and −2% output gap. Confirm the Excel equity drop matches the Python simulation's downside scenario within ~5 percentage points.

### Test 5: ERP correlation check
```python
from scenario_model import simulate_multi, CA_CONFIG, US_CONFIG
import numpy as np

all_res = simulate_multi([CA_CONFIG, US_CONFIG])
us = all_res['United States']

# ERP deviation at Q4 (Y1) vs output gap at Q4
erp_q4 = us['results']['ERP (%)'][4, :]        # all 10,000 paths
gdp_q4 = us['results']['Output Gap (%)'][4, :]

corr = np.corrcoef(erp_q4, gdp_q4)[0, 1]
print(f"ERP vs Output Gap correlation at Q4: {corr:.3f}")
# Expected: approximately -0.40 to -0.50 (ERP spikes when output gap negative)
```

---

## 8. Quick Reference — Equity Response Table

Approximate equity drawdown from baseline under different stress combinations (S&P 5,200 starting level):

| Output Gap | ERP Spike | Approx k−g | Equity Change |
|-----------|-----------|-----------|---------------|
| 0% | 0% | ~5.3% | 0% (baseline) |
| −1% | +0.5% | ~6.1% | −13% |
| −2% | +1.5% | ~7.4% | −28% |
| −3% | +2.5% | ~8.8% | −40% |
| −4% | +3.5% | ~10.4% | −49% |
| −5% | +4.5% | ~12.1% | −56% |

Notes: assumes rate stays flat at 4.3%, div_growth = 4.0%, baseline k−g ≈ 5.3%. Actual simulation results will differ slightly due to dividend growth path and rate movements.

---

## 9. How This Model Helps — Use Cases, Pros & Cons

### What problem it solves

Traditional equity scenario models use a **fixed beta**: "a 1% GDP shock → X% equity move." That works for small shocks but badly underestimates tail events. In a severe recession:
- ERP spikes (investor fear)
- Growth expectations collapse
- These happen simultaneously and compound each other

The DDM model captures all three channels as a **non-linear spread**: `k − g = rate + ERP − g_expected`. A 2× widening of this spread halves equity prices — which a linear beta model would never produce.

---

### Use cases

| Use case | How the model helps |
|----------|---------------------|
| **IFRS 9 / ECL stress scenarios** | Provides equity path under base/downside/upside macro scenarios consistent with the GDP and rate paths. Avoids ad-hoc equity assumptions disconnected from macro. |
| **Portfolio stress testing** | Fan chart quantifies P10/P50/P90 equity outcomes. Asymmetric persistence (erp_persist_up > erp_persist_dn) produces realistic left-skewed distributions for VaR/CVaR. |
| **Strategic asset allocation** | Long-run `eq_lr_Y5` shows where equity gravitates given your ERP and rate assumptions. Dividend growth vs. valuation drag trade-off is explicit. |
| **Client / management reporting** | Fan chart with baseline trend + uncertainty bands is easier to communicate than a point forecast. "In the downside scenario, equity falls ~35% by Y1, recovering to ~20% below baseline by Y5." |
| **Sensitivity / scenario comparison** | Quickly swap ERP_0, rate_lr, div_growth to answer: "what if ERP normalizes to 6%?" or "what if rates stay at 4.5%?" — no re-coding needed. |
| **Excel audit trail** | Simplified 2-variable Excel model lets a non-quant colleague inspect and verify the logic formula by formula before signing off on the Python output. |

---

### Pros

**1. Economically coherent**
Every equity move traces back to something observable: ERP, dividend growth, 10Y rate, output gap. No black-box residuals.

**2. Non-linear amplification in tail events**
In a severe recession, a −3% output gap + +2.5% ERP spike pushes k−g from 5.3% to 8.8% — equity falls ~40%. A linear beta model with the same GDP shock might only produce −15%. The DDM better matches historical crash magnitudes (2008: −50%, COVID: −34% peak-to-trough).

**3. Consistent macro–equity link**
The same GDP path that drives loan losses in an IFRS 9 model also drives equity — no disconnect between your macro and market scenarios.

**4. Transparent asymmetry controls**
`erp_persist_up` vs `erp_persist_dn` let you deliberately build in "downturns linger, recoveries come faster" without a complex non-linear model. Each slider has an economic story.

**5. Excel-verifiable**
The 2-variable simplified model replicates the core mechanics in a spreadsheet. Useful for governance, audit, and explaining results to non-quants.

---

### Cons / Limitations

**1. Highly sensitive near the k−g floor**
`Equity = D / (k−g)` is a convex function. When k−g is small (say 3%), a 1pp ERP spike drops equity by 33%. When k−g is large (say 8%), the same spike drops equity by only 12.5%. This non-linearity means **parameter choices near the floor have outsized impact** — calibrate ERP_0 and rate_0 carefully.

**2. No dividend cuts in recessions**
Dividends grow deterministically. In a real recession, companies cut dividends — this model understates the downside slightly through this channel. Can be partially addressed by making `div_growth` state-dependent, but adds complexity.

**3. Single aggregate index**
No sector decomposition (growth vs value, defensives vs cyclicals). A tech-heavy portfolio would behave differently from this aggregate model.

**4. Mean-reverting by construction**
ERP and output gap both mean-revert to baseline. The model cannot generate **permanent ERP re-ratings** (e.g., a structural shift from 5% to 7% ERP over a decade) without changing ERP_lr. Good for cyclical scenarios, less suited for secular regime change.

**5. Jensen's inequality bias**
Because `E[1/(k−g)] > 1/E[k−g]`, the stochastic median equity path sits *below* the deterministic baseline. This is mathematically correct but can mislead if readers expect the 50th percentile to match the baseline projection. Always compare against `Equity_bl` (col P), not just the 50th percentile number.

**6. 2-variable Excel is a simplification**
The Python model has 6 VAR state variables per country (unemployment, rates, oil, FX all affect ERP and equity). The Excel model ignores these cross-effects. It is useful for intuition and audit but should not replace the full Python output for official scenarios.

---

### When to use which version

| Question | Use |
|----------|-----|
| Official base/downside/upside for IFRS 9 | Python full model |
| Quick sensitivity: "what if ERP rises 1%?" | Excel Sheet 2 (single path, F9) |
| Distribution / percentiles for a presentation | Excel Monte Carlo (Sheet 3–4) |
| Cross-country consistency check | Python only (shared oil, GDP copula) |
| Explaining the model to a non-quant | Excel walkthrough (Section 6) |
| Debugging why a number changed | Excel — inspect col-by-col |
