# Macro Scenario Simulator — Methodology Documentation

## 1. Purpose and Overview

This model generates **probability-weighted macroeconomic scenarios** for use in IFRS 9 Expected Credit Loss (ECL) calculations, stress testing, and risk management. It produces thousands of plausible future paths for key economic variables — GDP, unemployment, interest rates, commodity prices, exchange rates, and equity markets — over a 5-year quarterly horizon.

The model answers a simple question: *"Given where the economy is today, what is the range of places it could plausibly be in 1, 2, 3, 4, and 5 years?"*

### What the model produces

For each country (currently Canada and the United States), the model outputs:

- **10,000 simulated paths** for 6 macroeconomic state variables over 20 quarters (5 years), plus several derived variables
- **Fan charts** showing the range of outcomes at each point in time, from optimistic to pessimistic
- **Scenarios by percentiles** — Base (i.e., 50th), Downside (e.g., 10th), and Upside (e.g., 70th) — each representing a coherent, internally consistent economic narrative extracted from the simulated paths
- **Deviation tables** showing how the Downside and Upside scenarios differ from Base
- **A shared World Oil price** — a single global oil path used by all countries, shown in a dedicated World Oil tab

### Key design principles

1. **All variables move together consistently.** When GDP falls, unemployment rises, interest rates drop, equities decline, and commodity prices weaken — all in the same scenario. This is achieved through correlated shocks and cross-variable dynamics.

2. **Scenarios partially revert to baseline over time.** A recession doesn't last forever. The model builds in economic self-correction: stress is concentrated in the first 1-2 years, and the economy gradually returns toward its long-run trend by Year 5. However, a portion of the shock becomes **permanent** (structural breaks), so extreme scenarios retain a residual gap at the horizon.

3. **Countries are linked.** A global downturn affects both Canada and the United States simultaneously. This is modeled through correlated GDP shocks across countries and a single shared global oil price.

4. **Equity responds structurally, not mechanically.** Rather than modeling equity as a simple log-deviation in the VAR, the model uses a Dividend Discount Model (DDM) where equity prices respond to changes in the Equity Risk Premium (ERP) and growth expectations — amplifying drawdowns during recessions.

---

## 2. Model Architecture

The model has three layers:

```
Layer 1: Deterministic Baseline
    "Where do we expect the economy to go?"
    → Central forecast for each variable (e.g., GDP grows ~0.45% per quarter)

Layer 2: Stochastic Deviations (VAR model)
    "How might the economy deviate from our forecast?"
    → Random shocks that push variables above/below baseline

Layer 3: Cross-Country Linkage (Copula)
    "How are countries connected?"
    → Correlated GDP shocks ensure global recessions hit multiple economies
```

### 2.1 Layer 1: The Baseline

The **baseline** is the deterministic central forecast — what we expect each variable to do in the absence of surprises. It represents the "most likely" path and serves as the anchor around which stochastic scenarios are generated.

Each variable follows a smooth trajectory toward its long-run equilibrium:

| Variable | Starting Point | Long-Run Target | Behavior |
|---|---|---|---|
| GDP Growth | ~0.50% QoQ | ~0.45% QoQ | Slight near-term softening, then stabilization |
| Unemployment | 5.8% (CA) / 3.8% (US) | 6.0% / 4.0% (NAIRU) | Gradual convergence to natural rate |
| 10-Year Rate | 4.0% (CA) / 4.3% (US) | 3.5% / 3.8% | Slow normalization toward neutral rate |
| Oil Price (World) | $80/bbl | $75/bbl | Gradual decline; single global path shared by all countries |
| FX | CAD 0.735 / DXY 104 | CAD 0.730 / DXY 102 | Slow convergence |
| ERP | 6.0% (CA) / 5.0% (US) | 5.5% / 4.8% | Slow convergence; spikes during recessions |
| Equity Index | TSX 5,000 / S&P 5,200 | DDM-derived | Not a VAR state — derived from rate + ERP + growth expectations via DDM |

The baseline is **not** a prediction — it is a reference point. The stochastic model generates scenarios that deviate from this baseline in both directions.

### 2.2 Layer 2: The VAR(1) Model

#### What is a VAR(1)?

VAR stands for **Vector Autoregression**. It is the industry-standard model for simulating multiple economic variables that influence each other over time.

The core idea is simple:

> **Where the economy is next quarter depends on where it is this quarter, plus a random shock.**

In mathematical notation:

```
x(t) = A × x(t-1) + shock(t)
```

Where:
- **x(t)** = the state of the economy at quarter t (a vector of 6 deviations from baseline)
- **A** = the "transition matrix" — a 6×6 table of numbers that encodes how each variable responds to lagged values of itself and other variables
- **shock(t)** = a random disturbance drawn from a multivariate normal distribution

Each element of x(t) represents how far a variable has deviated from its baseline at quarter t. For example, if x(t) for unemployment is +0.02, that means unemployment is 2 percentage points above its baseline forecast.

#### The six variables

The VAR model tracks six deviations from baseline:

| # | Variable | What the deviation means |
|---|----------|------------------------|
| 0 | **GDP Output Gap** | How far GDP level is below (negative) or above (positive) its baseline trend, in log terms. This is the central variable that drives the others. |
| 1 | **Unemployment** | Percentage point deviation from baseline unemployment rate |
| 2 | **10-Year Government Bond Rate** | Percentage point deviation from baseline rate |
| 3 | **Oil Price** | Log deviation from the global oil baseline — value is overridden by the shared World Oil model |
| 4 | **Exchange Rate** | Log deviation from baseline FX rate |
| 5 | **Equity Risk Premium (ERP)** | Percentage point deviation from baseline ERP (e.g., +0.02 means ERP is 2pp above baseline) |

Two variables are **not** modeled as VAR states — they are derived:
- **GDP Growth** is computed from changes in the GDP level
- **Equity Index** is computed from the ERP, 10Y rate, and GDP growth expectations via the DDM

This ensures GDP growth and level are always perfectly consistent, and equity responds structurally to changes in discount rates and risk sentiment.

#### Two mechanisms: VAR step vs. GDP growth channel

Each variable is updated each quarter by two separate mechanisms:

**VAR step (lagged dynamics):** The autoregressive part. Each variable carries forward from the previous quarter, potentially influenced by other variables' lagged values. This captures **persistence and slow-moving cross-effects** — for example, "rates stay low because unemployment is still high."

**GDP growth channel (contemporaneous impact):** After the VAR step, we compute the GDP growth deviation (the change in the output gap this quarter). This is applied immediately to other variables via growth beta coefficients. This captures the **fast, within-quarter impact of new economic activity** — for example, "rates dropped because GDP just contracted."

Without the growth channel, unemployment would only respond to the output gap **level** — meaning a recovering economy (still below baseline but growing) would keep pushing unemployment up. With the growth channel, the positive GDP growth pulls unemployment back down, which is how the real economy works.

---

## 3. Variable-by-Variable Model Equations

This section describes exactly how each variable is modeled, what drives it, and why. All coefficients shown are for **Canada**; US values are noted where they differ materially.

### 3.1 GDP Output Gap

The output gap is the central variable. It measures how far actual GDP is above or below its baseline trend (in log terms). All other variables ultimately respond to the output gap through the GDP growth channel.

**Equation (VAR step):**
```
gap(t) = 0.82 × gap(t-1) - 0.02 × unemp(t-1) + 0.01 × rate(t-1)
         + 0.005 × oil(t-1) + 0.005 × equity(t-1) + shock
```

**Equation (permanent component):**
```
perm_gap(t) = perm_gap(t-1) + frac × GDP_shock(t)
gap(t)      = gap(t) + (1 - 0.82) × perm_gap(t)
```

**Drivers and interpretation:**

| Driver | Coefficient | Meaning |
|---|---|---|
| Own lag | 0.82 (CA) / 0.80 (US) | Persistent but mean-reverting. A 4% gap today becomes ~3.3% next quarter without new shocks. Half-life ~4 quarters. |
| Unemployment (lagged) | -0.02 | High unemployment drags on growth (weak demand) |
| 10Y Rate (lagged) | +0.01 | Higher rates slightly support gap via monetary policy signaling |
| Oil (lagged) | +0.005 | Marginal energy sector effect |
| Equity (lagged) | +0.005 | Wealth effect — higher equity values support consumption |
| Random shock | σ = 2.5% (CA) / 2.0% (US) | The largest shock of any variable. This is the primary source of uncertainty. |
| Permanent component | 25% of positive shocks, 15% of negative shocks | Creates structural breaks — upside scenarios retain more permanent gains than downside scenarios lose. |

**GDP Growth** is derived, not modeled:
```
GDP_growth(t) = GDP_level(t) / GDP_level(t-1) - 1
GDP_level(t)  = baseline_level(t) × exp(gap(t))
```

This ensures growth and level are always perfectly consistent.

**Why the output gap is central:** Every other variable responds to GDP growth (= the change in the output gap). When the gap widens (negative growth), unemployment rises, rates fall, oil drops, the currency weakens, and equities decline. When the gap narrows (positive growth), these effects reverse.

### 3.2 Unemployment Rate

Unemployment measures the labor market's response to economic conditions. It is the "stickiest" variable — it moves slowly and lags behind GDP.

**Equation (VAR step):**
```
unemp(t) = 0.95 × unemp(t-1) + shock
```

**Equation (growth channel):**
```
unemp(t) += -0.40 × GDP_growth_deviation(t)
```

**Final value:**
```
Unemployment(t) = baseline_unemp(t) + unemp(t),  clipped to [3%, 20%]
```

**Drivers and interpretation:**

| Driver | Coefficient | Meaning |
|---|---|---|
| Own lag | 0.95 (CA) / 0.93 (US) | Very sticky — once unemployment rises, it takes many quarters to come back down. Half-life ~14 quarters (CA) / ~10 quarters (US). |
| GDP growth | -0.40 (CA) / -0.35 (US) | **Okun's Law.** A 1% GDP contraction raises unemployment by 0.40 percentage points. This is the primary driver. |
| Random shock | σ = 0.15pp (CA) / 0.12pp (US) | Small idiosyncratic labor market surprises |
| Shock correlation with GDP | -0.40 | When GDP gets bad shocks, unemployment tends to get bad shocks too |

**No other variables directly drive unemployment** — the A matrix has zeros for rate, oil, FX, and equity in the unemployment row. Only its own persistence and GDP growth matter. This is a deliberate simplification: in reality, unemployment responds to many factors, but GDP growth captures the dominant channel.

**Key behavior:** In a recession, unemployment spikes quickly (driven by negative GDP growth). In the recovery, it comes down slowly (high persistence of 0.95). This asymmetric speed — fast up, slow down — is realistic and well-documented empirically.

### 3.3 10-Year Government Bond Rate

The 10-year rate reflects market expectations about future economic growth and central bank policy.

**Equation (VAR step):**
```
rate(t) = -0.02 × unemp(t-1) + 0.92 × rate(t-1) + 0.01 × oil(t-1) + shock
```

**Equation (growth channel):**
```
rate(t) += 0.25 × GDP_growth_deviation(t)
```

**Final value:**
```
10Y_Rate(t) = baseline_rate(t) + rate(t),  clipped to [0.5%, 12%]
```

**Drivers and interpretation:**

| Driver | Coefficient | Meaning |
|---|---|---|
| Own lag | 0.92 | Persistent — rate trends change slowly |
| Unemployment (lagged) | -0.02 | Higher unemployment signals a weak economy → central bank keeps rates low → long rates fall |
| Oil (lagged) | +0.01 | Higher oil → inflation expectations rise → long rates edge up |
| GDP growth | +0.25 (CA) / +0.30 (US) | **Primary contemporaneous driver.** Strong growth → markets expect rate hikes → long rates rise. Weak growth → rates drop. |
| Random shock | σ = 0.20pp | Bond market surprises (term premium shifts, flight to safety) |
| Shock correlation with GDP | +0.20 | GDP and rate shocks are mildly positively correlated |

**Key behavior:** In a recession, rates fall sharply driven by two channels: (1) negative GDP growth pulls rates down immediately via the growth channel; (2) rising unemployment continues to drag rates lower via the lagged effect. In the recovery, rates rise as growth turns positive and unemployment falls.

### 3.4 Oil Price (World Oil Model)

Oil is a global commodity priced in USD. Unlike all other variables, oil is **not** modeled separately per country — a single global oil price path is computed once and shared across all countries. This ensures that Canada and the US see identical oil prices, which is realistic for a globally traded commodity.

#### Global AR(1) Model

The oil log-deviation follows a standalone AR(1) with a global GDP demand channel:

```
epsilon_oil(t) = sigma_oil × z_oil(t) + OIL_GDP_BETA × sigma_oil × avg_z_gap(t)
ln_oil(t) = a_oil × ln_oil(t-1) + epsilon_oil(t)
```

Where:
- `z_oil(t)` is an independent global oil shock (standard normal)
- `avg_z_gap(t)` is the **average GDP gap z-score across all countries** at quarter t — capturing the global demand channel
- `OIL_GDP_BETA = 0.30` — oil co-moves positively with the world economy

**Final value:**
```
Oil_Price(t) = exp(baseline_ln_oil(t) + ln_oil(t))
```

**World Oil parameters:**

| Parameter | Value | Meaning |
|---|---|---|
| `a_oil` | 0.90 | Oil price persistence — shocks take time to unwind |
| `sigma_oil` | 4.0% | Quarterly oil shock volatility (large — oil is volatile) |
| `oil_0` | $80/bbl | Initial oil price |
| `oil_lr` | $75/bbl | Long-run equilibrium |
| `oil_speed` | 0.08 | Baseline convergence rate |
| `OIL_GDP_BETA` | 0.30 | Demand channel: oil responds to average global GDP |

#### Why shared across countries?

Previously, each country drew independent oil z-scores, producing different oil paths for Canada and the US. This was economically incorrect — oil is priced globally, not locally. The World Oil Model fixes this: both countries see the same oil price at every quarter in every scenario.

#### How oil feeds back into country models

Each country's VAR still has oil as state variable (index 3), and this state is used for lagged cross-effects — oil influences FX rates and interest rates through the A matrix. However, after each VAR step, the oil deviation `x[I_OIL]` is **overridden** with the shared world oil state. This means:
- The A-matrix oil→FX and oil→rate channels remain active
- The oil path itself is globally determined, not country-specific

#### Key behavior
Oil drops during global recessions (demand destruction via `avg_z_gap`) and recovers as growth returns. The single shared path also means that in cross-country comparisons, the oil trajectory is identical for Canada and the US — differences in FX and equity paths arise from country-specific ERP and growth dynamics, not from different oil prices.

### 3.5 Exchange Rate (CAD/USD or USD Index)

The exchange rate measures the value of the domestic currency. For Canada, this is CAD/USD (higher = stronger CAD). For the US, this is the DXY index (higher = stronger USD). Deviations are in log terms.

**Equation (VAR step):**
```
ln_fx(t) = 0.02 × rate(t-1) + 0.08 × oil(t-1) + 0.88 × ln_fx(t-1) + shock   [Canada]
ln_fx(t) = 0.01 × rate(t-1) + 0.03 × oil(t-1) + 0.90 × ln_fx(t-1) + shock   [US]
```

**Equation (growth channel):**
```
ln_fx(t) += 0.30 × GDP_growth_deviation(t)     [Canada]
ln_fx(t) += 0.15 × GDP_growth_deviation(t)     [US]
```

**Final value:**
```
FX(t) = exp(baseline_ln_fx(t) + ln_fx(t))
```

**Drivers and interpretation:**

| Driver | Coefficient (CA / US) | Meaning |
|---|---|---|
| Own lag | 0.88 / 0.90 | FX rates are persistent |
| 10Y Rate (lagged) | +0.02 / +0.01 | Higher domestic rates → capital inflows → currency strengthens |
| Oil (lagged) | +0.08 / +0.03 | Higher oil → stronger CAD (commodity currency). The US has a much smaller oil-to-FX link because the USD is a reserve currency, not a commodity currency. |
| GDP growth | +0.30 / +0.15 | Growth → stronger currency. Canada's CAD is twice as growth-sensitive as the USD. |
| Random shock | σ = 1.2% (CA) / 0.8% (US) | FX market surprises |
| Shock correlation with oil | +0.45 (CA) / +0.20 (US) | Oil and CAD are strongly co-linked — this is one of the strongest correlations in the model |

**FX is the most "driven" variable** — it responds to interest rates, oil prices, AND GDP growth simultaneously. This makes sense economically: a currency like the Canadian dollar is a barometer of the entire economy. When growth falters, rates drop, oil falls, and the CAD weakens — all reinforcing each other.

**Key behavior:** In a recession, the currency weakens through three channels: falling GDP growth, falling rates, and falling oil. The recovery path mirrors this in reverse. The Canadian dollar is more volatile and more recession-sensitive than the US dollar.

### 3.6 Equity Risk Premium (ERP) and DDM-Derived Equity

The equity model has two components: (1) the **ERP** is modeled as a VAR state variable, and (2) the **Equity Index** is derived from a Dividend Discount Model (DDM). This structure produces larger, more realistic equity drawdowns than a simple log-deviation approach.

#### VAR State Variable 5: ERP Deviation

The ERP deviation measures how far the equity risk premium has moved from its baseline (in percentage points). High ERP = stressed markets; low ERP = calm, optimistic markets.

**Equation (VAR step):**
```
erp(t) = 0.03 × unemp(t-1) + 0.05 × rate(t-1) - 0.02 × oil(t-1)
       + 0.90 × erp(t-1) + shock                                     [Canada]

erp(t) = 0.03 × unemp(t-1) + 0.05 × rate(t-1) - 0.02 × oil(t-1)
       + 0.88 × erp(t-1) + shock                                     [US]
```

**Equation (growth channel — negative):**
```
erp(t) += -0.30 × GDP_growth_deviation(t)     [Canada]
erp(t) += -0.35 × GDP_growth_deviation(t)     [US]
```

**ERP level:**
```
ERP(t) = baseline_ERP(t) + erp(t),   clipped to [-4%, +6%] deviation
```

Where `baseline_ERP(t) = erp_lr + (erp_0 - erp_lr) × exp(-erp_speed × t)`.

**Drivers and interpretation:**

| Driver | Coefficient (CA / US) | Meaning |
|---|---|---|
| Own lag | 0.90 / 0.88 | ERP is persistent — risk sentiment changes slowly |
| Unemployment (lagged) | +0.03 | Rising unemployment signals economic weakness → investors demand higher return |
| 10Y Rate (lagged) | +0.05 | Higher rates often signal tighter financial conditions → ERP edges up |
| Oil (lagged) | -0.02 | Falling oil (demand destruction signal) → higher uncertainty → higher ERP |
| GDP growth | **-0.30 / -0.35** | **Primary driver.** Strong growth compresses the risk premium (markets become optimistic). Contraction spikes ERP. The sign is opposite to all other growth betas — this is the risk channel. |
| Random shock | σ = 0.40% (CA) / 0.30% (US) | Quarterly ERP surprises (sentiment shifts) |
| Shock correlation with GDP | **-0.40 / -0.45** | When GDP gets a bad shock, ERP gets a bad (positive) shock simultaneously |

#### DDM-Derived Equity Index

The Equity Index is **not** a VAR state variable. It is computed each quarter from the current 10Y rate, ERP level, and expected dividend growth:

```
g_expected(t)  = div_growth + div_gap_sens × output_gap(t)
k_minus_g(t)   = rate(t) + ERP(t) - g_expected(t)   [floored at 1%]
Equity(t)      = Dividends(t) / k_minus_g(t)
```

Where:
- `div_growth` = long-run dividend growth rate (3.5% CA / 4.0% US, annualized)
- `div_gap_sens = 0.30` — a positive output gap raises expected earnings growth
- `Dividends(t)` = baseline dividend level growing at the quarterly compound rate of `div_growth`
- The floor of 1% on `k - g` prevents mathematical blowup when rates are very low and ERP is compressed

**DDM calibration:**

| Parameter | Canada | US |
|---|---|---|
| ERP at t=0 | 6.0% | 5.0% |
| Long-run ERP | 5.5% | 4.8% |
| Dividend growth | 3.5% annual | 4.0% annual |
| div_gap_sens | 0.30 | 0.30 |
| Equity at t=0 | TSX 5,000 | S&P 5,200 |

#### Why DDM produces larger drawdowns

In a recession, three things happen simultaneously that compound:

1. **ERP spikes** — GDP contraction triggers the growth channel (`-0.30 × negative_growth`) and correlated shocks → `erp(t)` rises sharply
2. **Rates may fall** — but in early recession, before monetary policy reacts, rates can be sticky or even elevated
3. **Growth expectations fall** — `g_expected` decreases as the output gap turns negative → `k - g` rises further

All three push `k_minus_g` up, making equity prices drop steeply. Conversely, in an expansion:
- ERP compresses via the negative growth beta
- Growth expectations rise with the positive output gap
- `k - g` falls → equity prices rise

This is more realistic than a pure log-deviation VAR, which would produce symmetric, smooth responses without the amplification from the ERP/discount-rate channel.

**Key behavior in a recession:**
1. **Quarter 1-2:** GDP growth turns negative → growth channel pushes ERP sharply higher. Growth expectations fall. `k - g` widens → equity drops 10-25%.
2. **Quarter 3-4:** Unemployment rises (lagged) → ERP continues elevated. If rates fall, this provides partial offset through the lower `rate` component of `k - g`.
3. **Recovery:** GDP growth turns positive → ERP compresses via growth channel. Output gap improves → `g_expected` rises. `k - g` falls → equity recovers.

### 3.7 Derived Variables: GDP Growth and Equity Index

Two outputs shown in the dashboard are **not** VAR state variables — they are derived each quarter from the VAR states:

**GDP Growth:**
```
GDP_level(t)  = baseline_level(t) × exp(output_gap(t))
GDP_growth(t) = GDP_level(t) / GDP_level(t-1) - 1
```
This ensures perfect consistency: if the output gap goes from -4% to -3%, the implied growth rate is above baseline (recovery). If the gap goes from -2% to -3%, growth is below baseline (deterioration).

**Equity Index** (see Section 3.6 for full DDM equations):
```
Equity(t) = Dividends(t) / (rate(t) + ERP(t) - g_expected(t))
```
Equity responds to the rate, ERP, and growth expectations — not modeled as a separate VAR state.

### 3.8 Summary: What Drives What

```
World Oil ─────────────────────────────────────→ Oil Price (shared, overrides VAR)
                                                        │
GDP Output Gap ─── (via Δ gap = GDP growth) ──→ Unemployment
                                            ──→ 10Y Rate
                                            ──→ ERP  ← (growth compresses ERP)
                                            ──→ Exchange Rate

Unemployment  ──(lagged)──→ 10Y Rate, ERP
10Y Rate      ──(lagged)──→ Exchange Rate, ERP
Oil Price     ──(lagged)──→ 10Y Rate, Exchange Rate, ERP

ERP + 10Y Rate + Growth Expectations ──(DDM)──→ Equity Index (derived)
```

GDP growth is the **primary driver** of everything. The lagged cross-effects in the A matrix add secondary dynamics. For equity specifically, the ERP channel means drawdowns are amplified: a recession simultaneously raises the risk premium (ERP up) and lowers growth expectations (g down), causing the DDM discount spread `k - g` to widen sharply.

---

## 4. Permanent Gap (Structural Breaks)

### The problem with full reversion

A standard mean-reverting model implies that after 5 years, every scenario returns exactly to the baseline. This is unrealistic:

- **Downside:** Recessions can cause lasting **scarring** — businesses close permanently, workers lose skills, capital investment is deferred
- **Upside:** Booms can create lasting **structural gains** — new industries emerge, productivity rises, innovation accelerates

### How the model handles it

Each quarter, a fraction of the GDP shock is added to a **permanent component** that never mean-reverts:

```
permanent_gap(t) = permanent_gap(t-1) + fraction × GDP_shock(t)
```

The fraction is **asymmetric**:
- **Positive shocks:** 25% becomes permanent (larger structural gains)
- **Negative shocks:** 15% becomes permanent (policy cushions some losses)

This means:
- **Downside paths** accumulate negative permanent shifts → GDP ends ~0.7% below baseline at Year 5
- **Upside paths** accumulate positive permanent shifts → GDP ends ~1.2% above baseline at Year 5
- **Base scenario:** Positive and negative shocks roughly cancel → permanent component ≈ 0

The asymmetry (upside retains more than downside) can be interpreted as a long-run productivity bias: the economy tends to capture more from good shocks than it loses from bad shocks, reflecting innovation, policy response, and adaptation.

---

## 5. Scenario Extraction

The model generates 10,000 paths. From these, three representative scenarios are extracted by selecting paths within **±2.5 percentile points** of each target percentile — approximately 5% of all paths, or ~500 out of 10,000. This band is wide enough to produce a stable scenario mean (standard error ≈ σ/√500 ≈ σ/22) but narrow enough that all selected paths represent economically similar outcomes.

### Base Scenario (50th percentile)

Paths whose terminal (Year 5) GDP level falls within the 47.5th–52.5th percentile of terminal GDP levels. Their average across all variables at each quarter becomes the Base scenario.

### Downside Scenario (user-selected, default 10th percentile)

Paths whose **worst GDP level** (trough at any quarter) falls within ±2.5pp of the target downside percentile. This captures recession-shaped paths — GDP falls sharply, then partially recovers.

Using the trough rather than the terminal value ensures the Downside scenario looks like a real recession (sharp decline followed by recovery) rather than a permanently depressed economy.

### Upside Scenario (user-selected, default 70th percentile)

Paths whose terminal GDP level falls within ±2.5pp of the target upside percentile. This captures a moderate expansion — a plausible "good outcome."

The default 70th percentile (rather than 90th) is a practical choice for IFRS 9 probability weighting: it represents a realistic upside without requiring an implausibly strong boom.

### Why "jointly conditioned"?

Each scenario averages the **same set of paths** across all variables. When the Downside GDP is -4%, the unemployment, rates, ERP, FX, and equity values shown are from those same recession paths — everything is internally consistent.

This is different from taking the 10th percentile of GDP and the 10th percentile of unemployment independently, which could produce inconsistent combinations (e.g., low GDP with low unemployment).

---

## 6. Fan Charts — How to Read Them

Each fan chart shows the range of possible outcomes for one variable over the 5-year horizon.

- **Yellow solid line:** Deterministic baseline (central forecast)
- **Blue shaded band:** Output-gap-conditional 10th–90th percentile band (80% of paths). At each timestep, paths are sorted by their output gap value, and the band boundaries are computed from the paths closest to the 10th and 90th percentiles of the output gap — ensuring the band reflects the range associated with weak vs. strong economic outcomes rather than unconditional path extremes.
- **Red dashed line:** Joint Downside scenario — average of paths within ±2.5pp of the target downside percentile (default 10th), selected on GDP trough score
- **Green dashed line:** Joint Upside scenario — same approach targeting the upside percentile (default 70th), selected on terminal GDP score
- **White/grey line:** Base scenario — same approach targeting the 50th percentile

**Key insight:** The fan widens in Year 1 (maximum uncertainty during the stress period) and narrows toward baseline by Year 5 (economy self-corrects), but does not fully close due to the permanent gap component. Extreme paths retain a residual deviation from baseline at the horizon.

**Oil Price** is shown in a dedicated "World Oil" tab rather than per-country charts, since it is a single global path shared by all countries.

---

## 7. Cross-Country Linkage (Gaussian Copula)

Countries are linked through a **Gaussian copula on GDP shocks**. This means:

- Each country has its own independent VAR model with country-specific parameters
- But the GDP output gap shocks are **correlated across countries**
- When Canada draws a large negative GDP shock, the US tends to draw a negative GDP shock too

The correlation parameter (ρ = 0.65) is calibrated to reflect the empirical co-movement of Canadian and US business cycles.

**How it works mechanically:**

1. At each quarter, draw correlated GDP z-scores for all countries from a multivariate normal distribution
2. Draw independent z-scores for the other 5 variables in each country
3. Feed these into each country's Cholesky matrix to produce the full correlated shock vector
4. Run each country's VAR step independently

This preserves each country's internal correlation structure (e.g., Canadian GDP-to-oil linkage) while adding the cross-country GDP linkage.

---

## 8. Country-Specific Calibration

### Canada
- **Commodity economy:** CAD/USD is strongly linked to oil (+0.08 lagged A-matrix effect) and GDP growth (+0.30 growth beta)
- **Less diversified:** Wider output gap shocks (σ = 2.5% quarterly)
- **Stickier labor market:** Unemployment persistence = 0.95, half-life ~14 quarters
- **Higher ERP and risk premium:** Baseline ERP = 6.0% (vs 5.0% US), reflecting smaller market and commodity concentration
- **ERP growth beta:** -0.30 (GDP growth compresses ERP by 0.30pp per 1% GDP growth)
- **Dividend growth:** 3.5% annual

### United States
- **Diversified economy:** Lower FX sensitivity (+0.15 growth beta) and oil/FX lagged effects
- **Larger, more stable:** Narrower output gap shocks (σ = 2.0% quarterly)
- **More flexible labor market:** Unemployment persistence = 0.93, half-life ~10 quarters
- **Stronger rate sensitivity in FX:** USD DXY responds more strongly to rate differentials
- **ERP growth beta:** -0.35 (slightly stronger ERP compression in upswings, reflecting deeper/more liquid equity market)
- **Dividend growth:** 4.0% annual

### Shared
- **World Oil:** Single global oil path, identical for both countries (see Section 3.4)
- Same shock dampening schedule
- Cross-country GDP shock correlation: ρ = 0.65

---

## 9. Key Parameters Summary

**Country-specific parameters:**

| Parameter | Description | Canada | US |
|---|---|---|---|
| A[0,0] | Output gap persistence | 0.82 | 0.80 |
| σ_gap | GDP shock volatility (quarterly) | 2.5% | 2.0% |
| Okun beta | Unemployment response to GDP growth | -0.40 | -0.35 |
| Rate beta | 10Y rate response to GDP growth | +0.25 | +0.30 |
| FX beta | Exchange rate response to GDP growth | +0.30 | +0.15 |
| ERP beta | ERP response to GDP growth (negative = compression) | -0.30 | -0.35 |
| A[5,5] | ERP persistence | 0.90 | 0.88 |
| σ_ERP | ERP shock volatility (quarterly) | 0.40% | 0.30% |
| ERP at t=0 | Initial equity risk premium | 6.0% | 5.0% |
| ERP long-run | Long-run equity risk premium | 5.5% | 4.8% |
| div_growth | Baseline annual dividend growth | 3.5% | 4.0% |
| div_gap_sens | Growth expectation sensitivity to output gap | 0.30 | 0.30 |

**Global / shared parameters:**

| Parameter | Description | Value |
|---|---|---|
| a_oil | World oil AR(1) persistence | 0.90 |
| σ_oil | World oil shock volatility (quarterly) | 4.0% |
| OIL_GDP_BETA | Oil demand channel (global GDP→oil) | 0.30 |
| Perm gap (upside) | Fraction of positive shocks that become permanent | 25% |
| Perm gap (downside) | Fraction of negative shocks that become permanent | 15% |
| ρ_cross | Cross-country GDP correlation | 0.65 |
| Shock decay | Dampening rate after Q4 | 0.45 |
| N_PATHS | Number of simulated paths | 10,000 |
| Horizon | Simulation horizon | 20 quarters (5 years) |

---

## 10. Limitations and Assumptions

1. **Linear dynamics.** The VAR(1) model assumes linear relationships between variables. In reality, economic relationships can be non-linear (e.g., unemployment may respond differently to a 1% GDP drop vs. a 5% GDP drop).

2. **Expert-calibrated, not estimated.** The A matrix, correlation structure, and growth betas are calibrated based on economic judgment and stylized facts, not estimated from historical data. This is common in forward-looking stress testing models where the future may differ from the past.

3. **Gaussian shocks.** Shocks are drawn from a multivariate normal distribution, which may understate the probability of extreme tail events. In practice, the clipping bounds (e.g., output gap capped at +/-15%) provide implicit tail control.

4. **Shock dampening is a modeling choice.** The exponential decay of shocks after Year 1 is an assumption, not a result. It reflects the IFRS 9 expectation that scenarios revert to baseline but may not capture situations where stress persists longer.

5. **Asymmetric permanent gaps are stylized.** The 25%/15% split between upside and downside persistence is a modeling assumption. Empirical estimates of hysteresis effects vary widely.

6. **Two countries only.** The copula currently links Canada and the US. Adding more countries would require expanding the cross-country correlation matrix.

---

## 11. Glossary

| Term | Definition |
|---|---|
| **VAR(1)** | Vector Autoregression of order 1 — a model where each variable depends on the previous quarter's values of all variables |
| **Output Gap** | The percentage difference between actual GDP level and its baseline trend. Negative = recession, positive = boom |
| **Baseline** | The deterministic central forecast path for each variable |
| **A Matrix** | The 6×6 transition matrix encoding how variables influence each other across quarters |
| **Growth Beta** | The coefficient determining how strongly a variable responds to within-quarter GDP growth changes |
| **Permanent Gap** | The accumulated structural component of shocks that does not mean-revert, creating lasting deviations from baseline |
| **Cholesky Decomposition** | A mathematical technique to generate correlated random variables from independent ones |
| **Gaussian Copula** | A method for linking the distributions of different variables (here, GDP across countries) through their correlation |
| **ERP** | Equity Risk Premium — the excess return investors require to hold equities over risk-free bonds. VAR state variable 5. High ERP = stressed/bearish markets; low ERP = calm/bullish markets. |
| **DDM** | Dividend Discount Model (also Gordon Growth Model) — values equity as `P = D / (k - g)` where `D` = dividends, `k` = discount rate (rate + ERP), `g` = expected dividend growth |
| **World Oil Model** | A standalone global AR(1) model for oil price, shared identically across all countries. Computed once in `simulate_multi()` and used to override the per-country oil VAR state. |
| **IFRS 9** | International Financial Reporting Standard 9 — requires banks to estimate expected credit losses using probability-weighted macroeconomic scenarios |
| **ECL** | Expected Credit Loss — the probability-weighted estimate of credit losses over a defined horizon |
| **NAIRU** | Non-Accelerating Inflation Rate of Unemployment — the long-run "natural" unemployment rate |
| **Fan Chart** | A visualization showing the range of possible outcomes as shaded bands around a central path |
| **Joint Scenario** | A scenario where all variables are drawn from the same set of simulation paths, ensuring internal consistency |
| **Shock Dampening** | The gradual reduction of shock intensity over time, causing scenarios to converge back toward baseline |
| **Okun's Law** | The empirical relationship between GDP growth and changes in unemployment |
| **Hysteresis** | The phenomenon where temporary shocks have permanent effects on the economy (e.g., recession scarring) |
| **Output-Gap-Conditional Band** | Fan band percentiles computed by conditioning on the output gap value at each timestep — paths are ranked by their output gap and the band reflects the range across weak-to-strong economic outcomes |
