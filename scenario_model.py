"""
Multi-Country Macro Stochastic Scenario Model  —  VAR(1) + Gaussian Copula
===========================================================================
Architecture:
  - VAR(1) per country: x_t = A · x_{t-1} + ε_t,  ε_t ~ N(0, Σ)
  - Cross-country GDP copula: correlated GDP gap shocks across countries
  - 6 variables per country + GDP growth (derived)
  - IFRS9 stress horizon: shocks taper after Y1 → fans widen then close

Variables (per country):
  0: GDP Output Gap (log level deviation from baseline)
  1: Unemployment (% level deviation)
  2: 10Y Rate (% level deviation)
  3: Oil Price (log deviation)
  4: FX (log deviation)  — CAD/USD for Canada, DXY for US
  5: Equity Index (log deviation)
  —: GDP Growth (derived from level change)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from matplotlib.ticker import FuncFormatter

# ─────────────────────────────────────────────────────────────────────
# GLOBAL SETTINGS
# ─────────────────────────────────────────────────────────────────────
SEED     = 42
N_PATHS  = 10000
N_STEPS  = 20            # 20 quarters = 5 years

# Variable indices (same for all countries)
I_GAP, I_UNEMP, I_RATE, I_OIL, I_FX, I_ERP = range(6)
N_VAR = 6

# Cross-country GDP copula correlation
RHO_CROSS = 0.65

# Shock dampening schedule (IFRS9 stress horizon)
# Full shocks in Y1, taper after Q4 → all fans widen then close
SHOCK_SCHEDULE = np.array([
    np.exp(-0.45 * max(0, t - 4))
    for t in range(1, N_STEPS + 1)
])

# Permanent gap fraction: this share of the output gap becomes structural
# (does not mean-revert). Creates permanent upside/downside by horizon end.
# 0.0 = full reversion to baseline, 1.0 = no reversion at all
# Asymmetric: upside structural gains can differ from downside scarring
PERM_GAP_FRAC_UP   = 0.25   # positive shocks → larger structural gains (innovation, investment)
PERM_GAP_FRAC_DOWN = 0.15   # negative shocks → smaller scarring (policy cushions losses)

# Oil demand channel: global GDP drives oil price
OIL_GDP_BETA = 0.30   # oil responds to average cross-country GDP shocks

# World (global) oil model — single shared oil price across all countries
WORLD_OIL = {
    'oil_0': 80.0, 'oil_lr': 75.0, 'oil_speed': 0.08,
    'a_oil': 0.90, 'sigma_oil': 0.04,
}


# ─────────────────────────────────────────────────────────────────────
# COUNTRY CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────

def _build_config(name, A, growth_beta, sigma_vec, corr, baseline_params,
                  var_labels, var_fmts, clip_bounds, output_file):
    """Build a country config dict with derived objects (CHOL, eigenvalues)."""
    cov  = np.diag(sigma_vec) @ corr @ np.diag(sigma_vec)
    chol = np.linalg.cholesky(cov)
    eigvals = np.linalg.eigvals(A)
    assert np.all(np.abs(eigvals) < 1.0), \
        f"{name}: A matrix not stationary! eigenvalues: {eigvals}"
    return {
        'name': name,
        'A': A,
        'growth_beta': growth_beta,
        'sigma_vec': sigma_vec,
        'corr': corr,
        'cov': cov,
        'chol': chol,
        'eigvals': eigvals,
        'baseline_params': baseline_params,
        'var_labels': var_labels,
        'var_fmts': var_fmts,
        'clip_bounds': clip_bounds,
        'output_file': output_file,
    }


# ── CANADA ──────────────────────────────────────────────────────────
CA_CONFIG = _build_config(
    name='Canada',
    A=np.array([
        #  gap    unemp   rate   ln_oil  ln_fx   erp
        [ 0.82,  -0.02,  0.01,   0.005,  0.00,  0.00],
        [ 0.00,   0.95,  0.00,   0.00,   0.00,  0.00],
        [ 0.00,  -0.02,  0.92,   0.01,   0.00,  0.00],
        [ 0.00,   0.00,  0.00,   0.90,   0.00,  0.00],
        [ 0.00,   0.00,  0.02,   0.08,   0.88,  0.00],
        [ 0.00,   0.03,  0.05,  -0.02,   0.00,  0.90],
    ]),
    growth_beta=np.array([0.00, -0.40, 0.25, 0.50, 0.30, -0.30]),
    sigma_vec=np.array([0.025, 0.0015, 0.002, 0.04, 0.012, 0.004]),
    corr=np.array([
        [ 1.00, -0.40,  0.20,  0.15,  0.10, -0.40],
        [-0.40,  1.00, -0.10, -0.05, -0.05,  0.30],
        [ 0.20, -0.10,  1.00,  0.05,  0.05,  0.15],
        [ 0.15, -0.05,  0.05,  1.00,  0.45, -0.15],
        [ 0.10, -0.05,  0.05,  0.45,  1.00, -0.10],
        [-0.40,  0.30,  0.15, -0.15, -0.10,  1.00],
    ]),
    baseline_params={
        'gdp_start': 0.50, 'gdp_dip': 0.04, 'gdp_dip_q': 5,
        'gdp_recov_rate': 0.021, 'gdp_recov_end': 12, 'gdp_lr': 0.45,
        'unemp_0': 0.058, 'unemp_lr': 0.060, 'unemp_speed': 0.15,
        'rate_0': 0.040, 'rate_lr': 0.035, 'rate_speed': 0.10,
        'oil_0': 80.0, 'oil_lr': 75.0, 'oil_speed': 0.08,
        'fx_0': 0.735, 'fx_lr': 0.730, 'fx_speed': 0.08,
        'erp_0': 0.060, 'erp_lr': 0.055, 'erp_speed': 0.08,
        'div_growth': 0.035, 'div_gap_sens': 0.30,
        'eq_0': 5000.0,
    },
    var_labels=['GDP Growth (QoQ %)', 'GDP Growth (YoY %)', 'Output Gap (%)', 'GDP Level (Index)',
                'Unemployment (%)', '10Y Rate (%)',
                'CAD/USD', 'Equity Index'],
    var_fmts=[
        ('GDP Growth (QoQ %)',    '{:+.2f}%'),
        ('GDP Growth (YoY %)',    '{:+.2f}%'),
        ('Output Gap (%)',    '{:+.2f}%'),
        ('GDP Level (Index)', '{:.1f}'),
        ('Unemployment (%)',  '{:.2f}%'),
        ('10Y Rate (%)',      '{:.2f}%'),
        ('CAD/USD',           '{:.4f}'),
        ('Equity Index',      '{:,.0f}'),
    ],
    clip_bounds={
        I_GAP: (-0.15, 0.15), I_UNEMP: (-0.03, 0.03), I_RATE: (-0.03, 0.03),
        I_OIL: (-0.5, 0.5), I_FX: (-0.3, 0.3), I_ERP: (-0.04, 0.06),
    },
    output_file='outputs/canada_macro_fan.png',
)


# ── UNITED STATES ───────────────────────────────────────────────────
US_CONFIG = _build_config(
    name='United States',
    A=np.array([
        #  gap    unemp   rate   ln_oil  ln_fx   erp
        [ 0.80,  -0.02,  0.01,   0.003,  0.00,  0.00],
        [ 0.00,   0.93,  0.00,   0.00,   0.00,  0.00],
        [ 0.00,  -0.02,  0.92,   0.005,  0.00,  0.00],
        [ 0.00,   0.00,  0.00,   0.90,   0.00,  0.00],
        [ 0.00,   0.00,  0.01,   0.03,   0.90,  0.00],
        [ 0.00,   0.03,  0.05,  -0.02,   0.00,  0.88],
    ]),
    growth_beta=np.array([0.00, -0.35, 0.30, 0.20, 0.15, -0.35]),
    sigma_vec=np.array([0.020, 0.0012, 0.002, 0.04, 0.008, 0.003]),
    corr=np.array([
        [ 1.00, -0.45,  0.25,  0.10,  0.05, -0.45],
        [-0.45,  1.00, -0.10, -0.05, -0.03,  0.30],
        [ 0.25, -0.10,  1.00,  0.05,  0.10,  0.15],
        [ 0.10, -0.05,  0.05,  1.00,  0.20, -0.15],
        [ 0.05, -0.03,  0.10,  0.20,  1.00, -0.10],
        [-0.45,  0.30,  0.15, -0.15, -0.10,  1.00],
    ]),
    baseline_params={
        'gdp_start': 0.55, 'gdp_dip': 0.04, 'gdp_dip_q': 5,
        'gdp_recov_rate': 0.025, 'gdp_recov_end': 12, 'gdp_lr': 0.50,
        'unemp_0': 0.038, 'unemp_lr': 0.040, 'unemp_speed': 0.15,
        'rate_0': 0.043, 'rate_lr': 0.038, 'rate_speed': 0.10,
        'oil_0': 80.0, 'oil_lr': 75.0, 'oil_speed': 0.08,
        'fx_0': 104.0, 'fx_lr': 102.0, 'fx_speed': 0.06,
        'erp_0': 0.050, 'erp_lr': 0.048, 'erp_speed': 0.08,
        'div_growth': 0.040, 'div_gap_sens': 0.30,
        'eq_0': 5200.0,
    },
    var_labels=['GDP Growth (QoQ %)', 'GDP Growth (YoY %)', 'Output Gap (%)', 'GDP Level (Index)',
                'Unemployment (%)', '10Y Rate (%)',
                'USD Index (DXY)', 'Equity Index (S&P)'],
    var_fmts=[
        ('GDP Growth (QoQ %)',       '{:+.2f}%'),
        ('GDP Growth (YoY %)',       '{:+.2f}%'),
        ('Output Gap (%)',       '{:+.2f}%'),
        ('GDP Level (Index)',    '{:.1f}'),
        ('Unemployment (%)',     '{:.2f}%'),
        ('10Y Rate (%)',         '{:.2f}%'),
        ('USD Index (DXY)',      '{:.1f}'),
        ('Equity Index (S&P)',   '{:,.0f}'),
    ],
    clip_bounds={
        I_GAP: (-0.15, 0.15), I_UNEMP: (-0.025, 0.025), I_RATE: (-0.03, 0.03),
        I_OIL: (-0.5, 0.5), I_FX: (-0.2, 0.2), I_ERP: (-0.04, 0.06),
    },
    output_file='outputs/us_macro_fan.png',
)


# ─────────────────────────────────────────────────────────────────────
# BASELINE PATHS (deterministic)
# ─────────────────────────────────────────────────────────────────────
def build_baseline(cfg):
    p = cfg['baseline_params']
    q = np.arange(N_STEPS + 1)  # 0..20

    # GDP growth baseline (QoQ %): starts high, dips, recovers
    gdp_bl = np.where(
        q <= p['gdp_dip_q'],
        p['gdp_start'] - p['gdp_dip'] * q,
        np.where(q <= p['gdp_recov_end'],
                 (p['gdp_start'] - p['gdp_dip'] * p['gdp_dip_q'])
                 + p['gdp_recov_rate'] * (q - p['gdp_dip_q']),
                 p['gdp_lr'])
    ) / 100  # convert to decimal

    # GDP level baseline (cumulated from QoQ growth)
    gdp_level_bl = 100.0 * np.cumprod(np.concatenate([[1.0], 1 + gdp_bl[1:]]))

    # Unemployment: exponential convergence to long-run
    unemp_bl = p['unemp_0'] + (p['unemp_lr'] - p['unemp_0']) * (1 - np.exp(-p['unemp_speed'] * q))

    # 10Y Rate: exponential decay to long-run
    rate_bl = p['rate_lr'] + (p['rate_0'] - p['rate_lr']) * np.exp(-p['rate_speed'] * q)

    # Oil: exponential convergence in log space
    ln_oil_bl = np.log(p['oil_lr']) + (np.log(p['oil_0']) - np.log(p['oil_lr'])) * np.exp(-p['oil_speed'] * q)
    oil_bl = np.exp(ln_oil_bl)

    # FX: exponential convergence in log space
    ln_fx_bl = np.log(p['fx_lr']) + (np.log(p['fx_0']) - np.log(p['fx_lr'])) * np.exp(-p['fx_speed'] * q)
    fx_bl = np.exp(ln_fx_bl)

    # ERP: exponential convergence to long-run
    erp_bl = p['erp_lr'] + (p['erp_0'] - p['erp_lr']) * np.exp(-p['erp_speed'] * q)

    # Equity via DDM: P = D / (r + ERP - g)
    # Baseline discount spread = rate + ERP - dividend growth
    div_growth = p['div_growth']
    k_minus_g_bl = rate_bl + erp_bl - div_growth
    k_minus_g_bl = np.maximum(k_minus_g_bl, 0.01)  # floor to prevent blowup

    # Dividend level grows at div_growth rate (quarterly)
    div_qtr_g = (1 + div_growth) ** 0.25 - 1
    d0 = p['eq_0'] * k_minus_g_bl[0]  # initial dividend = P0 * (k-g)
    div_level_bl = d0 * (1 + div_qtr_g) ** q

    # Equity = dividends / discount spread
    equity_bl = div_level_bl / k_minus_g_bl

    return {
        'gdp': gdp_bl,
        'gdp_level': gdp_level_bl,
        'unemp': unemp_bl,
        'rate': rate_bl,
        'oil': oil_bl,
        'fx': fx_bl,
        'erp': erp_bl,
        'equity': equity_bl,
        'k_minus_g': k_minus_g_bl,
        'div_level': div_level_bl,
        'ln_oil': ln_oil_bl,
        'ln_fx': ln_fx_bl,
    }


# ─────────────────────────────────────────────────────────────────────
# SIMULATION — VAR(1) per country
# ─────────────────────────────────────────────────────────────────────
def simulate(cfg, z_gap_series, z_oil_series, x_oil_shared, rng, n_paths=N_PATHS):
    """Simulate one country's VAR(1) with pre-drawn GDP gap, oil z-scores, and shared oil state."""
    bl  = build_baseline(cfg)
    p   = cfg['baseline_params']
    n   = N_STEPS + 1
    A   = cfg['A']
    chol = cfg['chol']
    growth_beta = cfg['growth_beta']
    clips = cfg['clip_bounds']
    labels = cfg['var_labels']

    # State arrays (n_steps+1, n_paths)
    gdp_level = np.full((n, n_paths), 100.0)
    gdp       = np.zeros((n, n_paths))
    unemp     = np.zeros((n, n_paths))
    rate      = np.zeros((n, n_paths))
    oil       = np.zeros((n, n_paths))
    fx        = np.zeros((n, n_paths))
    erp       = np.zeros((n, n_paths))
    equity    = np.zeros((n, n_paths))

    # Initial conditions
    gdp[0]    = bl['gdp'][0]
    unemp[0]  = bl['unemp'][0]
    rate[0]   = bl['rate'][0]
    oil[0]    = bl['oil'][0]
    fx[0]     = bl['fx'][0]
    erp[0]    = bl['erp'][0]
    equity[0] = bl['equity'][0]

    # VAR state: deviations from baseline (6 × n_paths)
    x = np.zeros((N_VAR, n_paths))
    # Permanent gap component: accumulates a fraction of shocks that never reverts
    perm_gap = np.zeros(n_paths)

    # Indices for independently drawn z-scores (excluding GDP gap and oil)
    z_indep_idx = [I_UNEMP, I_RATE, I_FX, I_ERP]

    for t in range(N_STEPS):
        # Build z vector: GDP gap from copula, oil shared, others independent
        z = np.empty((N_VAR, n_paths))
        z[I_GAP] = z_gap_series[t]   # from GDP copula
        z[I_OIL] = z_oil_series[t]   # shared across countries
        z[z_indep_idx] = rng.standard_normal((len(z_indep_idx), n_paths))

        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            eps = chol @ z

        # Scale all shocks by dampening schedule
        eps *= SHOCK_SCHEDULE[t]

        # Accumulate permanent gap from GDP shocks (asymmetric)
        perm_frac = np.where(eps[I_GAP] >= 0, PERM_GAP_FRAC_UP, PERM_GAP_FRAC_DOWN)
        perm_gap += perm_frac * eps[I_GAP]

        # Save previous gap for growth computation
        gap_prev = x[I_GAP].copy()

        # VAR(1) step: transitory component mean-reverts, permanent does not
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            x = A @ x + eps
        np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # Add permanent gap (shifts the mean-reversion target away from 0)
        x[I_GAP] = x[I_GAP] + perm_gap - A[I_GAP, I_GAP] * perm_gap

        # GDP growth deviation → cross-effects on other variables
        gdp_growth_dev = x[I_GAP] - gap_prev
        for i in range(N_VAR):
            if growth_beta[i] != 0.0:
                x[i] += growth_beta[i] * gdp_growth_dev

        # Override oil with shared global state
        x[I_OIL] = x_oil_shared[t + 1]

        # Clip deviations
        for i, (lo, hi) in clips.items():
            x[i] = np.clip(x[i], lo, hi)

        # GDP level and growth
        gdp_level[t+1] = bl['gdp_level'][t+1] * np.exp(x[I_GAP])
        gdp[t+1] = gdp_level[t+1] / gdp_level[t] - 1

        # Other variables
        unemp[t+1]  = np.clip(bl['unemp'][t+1] + x[I_UNEMP], 0.03, 0.20)
        rate[t+1]   = np.clip(bl['rate'][t+1] + x[I_RATE], 0.005, 0.12)
        oil[t+1]    = np.exp(bl['ln_oil'][t+1] + x[I_OIL])
        fx[t+1]     = np.exp(bl['ln_fx'][t+1] + x[I_FX])

        # ERP level = baseline + deviation
        erp[t+1] = bl['erp'][t+1] + x[I_ERP]

        # DDM equity pricing: P = D / (r + ERP - g)
        g_expected = p['div_growth'] + p['div_gap_sens'] * x[I_GAP]
        k_minus_g = rate[t+1] + erp[t+1] - g_expected
        k_minus_g = np.clip(k_minus_g, 0.01, None)  # floor to prevent blowup
        equity[t+1] = bl['div_level'][t+1] / k_minus_g

    quarters = np.arange(n)
    output_gap = (gdp_level / bl['gdp_level'][:, None] - 1) * 100

    # Map variable labels to arrays (oil removed from var_labels, so fx=6, eq=7)
    fx_label  = labels[6]   # 'CAD/USD' or 'USD Index (DXY)'
    eq_label  = labels[7]   # 'Equity Index' or 'Equity Index (S&P)'

    # YoY growth: level[t] / level[t-4] - 1  (NaN for first 4 quarters)
    gdp_yoy = np.full_like(gdp, np.nan)
    gdp_yoy[4:] = (gdp_level[4:] / gdp_level[:-4] - 1)
    bl_gdp_yoy = np.full(n, np.nan)
    bl_gdp_yoy[4:] = (bl['gdp_level'][4:] / bl['gdp_level'][:-4] - 1)

    results = {
        'GDP Growth (QoQ %)':    gdp * 100,
        'GDP Growth (YoY %)':    gdp_yoy * 100,
        'Output Gap (%)':    output_gap,
        'GDP Level (Index)': gdp_level,
        'Unemployment (%)':  unemp * 100,
        '10Y Rate (%)':      rate * 100,
        'Oil Price (USD)':   oil,
        fx_label:            fx,
        'ERP (%)':           erp * 100,
        eq_label:            equity,
    }
    baselines = {
        'GDP Growth (QoQ %)':    bl['gdp'] * 100,
        'GDP Growth (YoY %)':    bl_gdp_yoy * 100,
        'Output Gap (%)':    np.zeros(n),
        'GDP Level (Index)': bl['gdp_level'],
        'Unemployment (%)':  bl['unemp'] * 100,
        '10Y Rate (%)':      bl['rate'] * 100,
        'Oil Price (USD)':   bl['oil'],
        fx_label:            bl['fx'],
        'ERP (%)':           bl['erp'] * 100,
        eq_label:            bl['equity'],
    }

    return quarters, results, baselines


# ─────────────────────────────────────────────────────────────────────
# MULTI-COUNTRY SIMULATION (Gaussian Copula on GDP shocks)
# ─────────────────────────────────────────────────────────────────────
def simulate_multi(configs, rho_cross=RHO_CROSS, n_paths=N_PATHS, seed=SEED):
    """Run all countries with correlated GDP gap shocks via Gaussian copula."""
    rng = np.random.default_rng(seed)
    n_countries = len(configs)

    # Build cross-country GDP correlation matrix
    cross_corr = np.full((n_countries, n_countries), rho_cross)
    np.fill_diagonal(cross_corr, 1.0)
    cross_chol = np.linalg.cholesky(cross_corr)

    # Pre-draw correlated GDP gap z-scores: (n_countries, N_STEPS, n_paths)
    z_gaps = np.empty((n_countries, N_STEPS, n_paths))
    for t in range(N_STEPS):
        z_indep = rng.standard_normal((n_countries, n_paths))
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            z_corr = cross_chol @ z_indep  # correlate across countries
        z_gaps[:, t, :] = z_corr

    # World oil model: shared AR(1) with GDP demand channel
    # Uses WORLD_OIL params so oil is identical across all countries
    z_oil_shared = rng.standard_normal((N_STEPS, n_paths))
    avg_z_gap = z_gaps.mean(axis=0)  # average GDP z-score across countries
    a_oil = WORLD_OIL['a_oil']
    sigma_oil = WORLD_OIL['sigma_oil']
    x_oil_shared = np.zeros((N_STEPS + 1, n_paths))
    for t in range(N_STEPS):
        eps_oil = (sigma_oil * z_oil_shared[t]
                   + OIL_GDP_BETA * sigma_oil * avg_z_gap[t])
        eps_oil *= SHOCK_SCHEDULE[t]
        x_oil_shared[t + 1] = a_oil * x_oil_shared[t] + eps_oil

    # World oil baseline and stochastic absolute prices (for World tab display)
    q_arr = np.arange(N_STEPS + 1)
    wo = WORLD_OIL
    ln_oil_bl_world = (np.log(wo['oil_lr'])
                       + (np.log(wo['oil_0']) - np.log(wo['oil_lr']))
                       * np.exp(-wo['oil_speed'] * q_arr))
    oil_bl_world = np.exp(ln_oil_bl_world)
    oil_prices_world = np.exp(ln_oil_bl_world[:, None] + x_oil_shared)

    # Simulate each country
    all_results = {}
    for i, cfg in enumerate(configs):
        # Each country gets its own RNG stream for non-GDP/oil shocks
        country_rng = np.random.default_rng(seed + i + 1)
        quarters, results, baselines = simulate(
            cfg, z_gaps[i], z_oil_shared, x_oil_shared, country_rng, n_paths)
        all_results[cfg['name']] = {
            'config': cfg,
            'quarters': quarters,
            'results': results,
            'baselines': baselines,
        }

    # World results (global variables shown in World tab)
    all_results['World'] = {
        'quarters': np.arange(N_STEPS + 1),
        'oil_prices': oil_prices_world,
        'oil_baseline': oil_bl_world,
    }

    return all_results


# ─────────────────────────────────────────────────────────────────────
# JOINT SCENARIO EXTRACTION
# ─────────────────────────────────────────────────────────────────────
def extract_scenarios(quarters, results, baselines, target_pcts=(10, 50, 70)):
    gdp_level    = results['GDP Level (Index)']
    gdp_level_bl = baselines['GDP Level (Index)']

    level_ratio = gdp_level / gdp_level_bl[:, None]
    score_trough = level_ratio.min(axis=0) - 1
    score_terminal = gdp_level[-1, :] / gdp_level_bl[-1] - 1

    labels = {}
    for pct in target_pcts:
        if pct == 50:
            labels[pct] = 'Base (50th)'
        elif pct < 50:
            labels[pct] = f'Downside ({pct}th)'
        else:
            labels[pct] = f'Upside ({pct}th)'
    band   = 0.05

    scenarios = {}
    for pct in target_pcts:
        # Use trough score for downside (below median), terminal score for upside/base
        score = score_trough if pct < 50 else score_terminal
        lo   = np.percentile(score, max(0,   pct - 100*band/2))
        hi   = np.percentile(score, min(100, pct + 100*band/2))
        mask = (score >= lo) & (score <= hi)
        rep  = np.argmin(np.abs(score - np.percentile(score, pct)))
        scenarios[labels[pct]] = {
            'pct':   pct,
            'n_sel': mask.sum(),
            'mask':  mask,
            'mean':  {k: v[:, mask].mean(axis=1) for k, v in results.items()},
            'paths': {k: v[:, mask]               for k, v in results.items()},
            'rep':   {k: v[:, rep]               for k, v in results.items()},
        }
    return scenarios


# ─────────────────────────────────────────────────────────────────────
# FAN CHART PLOT
# ─────────────────────────────────────────────────────────────────────
FAN_PCTS   = [5, 10, 30, 50, 70, 90, 95]
FAN_COLORS = {
    5: '#ef4444', 10: '#fb923c', 30: '#fbbf24',
    50: '#ffffff',
    70: '#34d399', 90: '#38bdf8', 95: '#818cf8'
}

def plot_fan_charts(quarters, results, baselines, scenarios, cfg):
    DARK  = '#070d1a'
    PANEL = '#0d1525'
    GRID  = '#1a2640'
    TEXT  = '#e2e8f0'
    MUT   = '#64748b'

    # Build var_configs from config labels
    fmt_map = {
        'GDP Growth (QoQ %)':      FuncFormatter(lambda x, _: f'{x:.2f}%'),
        'GDP Growth (YoY %)':      FuncFormatter(lambda x, _: f'{x:.2f}%'),
        'Output Gap (%)':      FuncFormatter(lambda x, _: f'{x:+.1f}%'),
        'GDP Level (Index)':   FuncFormatter(lambda x, _: f'{x:.1f}'),
        'Unemployment (%)':    FuncFormatter(lambda x, _: f'{x:.1f}%'),
        '10Y Rate (%)':        FuncFormatter(lambda x, _: f'{x:.1f}%'),
    }
    # FX and Equity labels vary by country (oil removed from var_labels)
    fx_label = cfg['var_labels'][6]
    eq_label = cfg['var_labels'][7]
    if 'DXY' in fx_label:
        fmt_map[fx_label] = FuncFormatter(lambda x, _: f'{x:.1f}')
    else:
        fmt_map[fx_label] = FuncFormatter(lambda x, _: f'{x:.3f}')
    fmt_map[eq_label] = FuncFormatter(lambda x, _: f'{x:,.0f}')

    var_configs = [(lbl, fmt_map[lbl]) for lbl in cfg['var_labels']]

    sc_styles = {
        'Downside (10th)': ('#ef4444', 1.8, '--'),
        'Base (50th)':     ('#facc15', 2.2, '-'),
        'Upside (70th)':   ('#34d399', 1.8, '--'),
    }

    n_vars = len(var_configs)
    n_cols_grid = 3
    n_rows_grid = (n_vars + n_cols_grid - 1) // n_cols_grid

    fig = plt.figure(figsize=(22, 6.5 * n_rows_grid), facecolor=DARK)
    gs  = gridspec.GridSpec(n_rows_grid, n_cols_grid, figure=fig,
                            hspace=0.40, wspace=0.30,
                            left=0.06, right=0.97,
                            top=0.93, bottom=0.08)

    x     = quarters
    xlbls = {0: 'Q0', 1: 'Q1', 2: 'Q2', 4: 'Y1', 8: 'Y2', 12: 'Y3', 16: 'Y4', 20: 'Y5'}

    for idx, (name, fmt) in enumerate(var_configs):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor(PANEL)

        arr  = results[name]
        pcts = {p: np.percentile(arr, p, axis=1) for p in FAN_PCTS}

        for (lo, hi), alpha in [((5, 95), 0.10), ((10, 90), 0.14), ((30, 70), 0.20)]:
            ax.fill_between(x, pcts[lo], pcts[hi],
                            color='#3b82f6', alpha=alpha, linewidth=0)

        for p in [5, 30, 70, 95]:
            ax.plot(x, pcts[p], color=FAN_COLORS[p], lw=0.9,
                    ls='--' if p in (5, 95) else '-', alpha=0.75)

        ax.plot(x, pcts[50], color='white', lw=1.5, alpha=0.5, ls=':')

        bl_arr = baselines[name]
        if bl_arr is not None:
            ax.plot(x, bl_arr, color='#facc15', lw=2.4, ls='-', zorder=6)

        for sc_label, (color, lw, ls) in sc_styles.items():
            if sc_label == 'Base (50th)':
                continue
            sc_path = scenarios[sc_label]['mean'][name]
            ax.plot(x, sc_path, color=color, lw=lw, ls=ls, alpha=0.85, zorder=5)

        tick_q = sorted(xlbls.keys())
        ax.set_xticks(tick_q)
        ax.set_xticklabels([xlbls[q] for q in tick_q], fontsize=7.5, color=MUT)
        ax.set_xlim(0, N_STEPS)

        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.tick_params(colors=MUT, labelsize=8)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.9)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_title(name, color=TEXT, fontsize=11, fontweight='bold', pad=8)

    for idx in range(len(var_configs), n_rows_grid * n_cols_grid):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])
        ax.set_visible(False)

    fan_h = [mlines.Line2D([], [], color=FAN_COLORS[p], lw=1.0,
                            ls='--' if p in (5, 95) else '-',
                            label=f'{p}th %ile')
             for p in [5, 30, 70, 95]]
    extra_h = [
        mlines.Line2D([], [], color='#facc15', lw=2.4, label='Baseline (deterministic)'),
        mlines.Line2D([], [], color='#ef4444', lw=1.8, ls='--', label='Downside (10th, joint)'),
        mlines.Line2D([], [], color='#34d399', lw=1.8, ls='--', label='Upside (70th, joint)'),
        mlines.Line2D([], [], color='white',   lw=1.5, ls=':',  label='Median (marginal)'),
    ]
    fig.legend(handles=fan_h + extra_h,
               loc='lower center', ncol=10, fontsize=8,
               facecolor=PANEL, labelcolor=TEXT, framealpha=0.85,
               bbox_to_anchor=(0.5, 0.020))

    fig.suptitle(
        f'{cfg["name"]} Macro Stochastic Scenarios  ·  VAR(1) Model  ·  '
        f'{N_PATHS:,} Paths  ·  Quarterly  ·  5-Year Horizon',
        color=TEXT, fontsize=13, fontweight='bold', y=0.965)

    os.makedirs('outputs', exist_ok=True)
    plt.savefig(cfg['output_file'], dpi=150, bbox_inches='tight', facecolor=DARK)
    print(f"  Saved: {cfg['output_file']}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────
# SCENARIO TABLE + DEVIATION TABLE
# ─────────────────────────────────────────────────────────────────────
def print_tables(quarters, results, baselines, scenarios, cfg):

    snap_q  = [0, 1, 2, 4, 8, 12, 16, 20]
    snap_lb = ['Q0', 'Q1', 'Q2', 'Y1', 'Y2', 'Y3', 'Y4', 'Y5']
    var_fmts = cfg['var_fmts']
    eigvals  = cfg['eigvals']
    sigma_vec = cfg['sigma_vec']

    sc_order = ['Downside (10th)', 'Base (50th)', 'Upside (70th)']

    W = 110
    col_w = 8
    hdr = f'  {"Variable":<26} ' + '  '.join(f'{lb:>{col_w}}' for lb in snap_lb)

    print('\n' + '=' * W)
    print(f'  {cfg["name"].upper()} MACRO SCENARIO TABLE  |  Jointly Conditioned on Terminal GDP Level')
    print('  50th pct = Base  |  10th pct = Downside  |  70th pct = Upside')
    print('=' * W)

    for sc_label in sc_order:
        sc = scenarios[sc_label]
        print(f'\n  -- {sc_label}  ({sc["n_sel"]} paths selected)')
        print(hdr)
        print('  ' + '-' * (W - 2))
        for var_name, fmt in var_fmts:
            path = sc['mean'][var_name]
            row = '  '.join(f'{fmt.format(path[q]):>{col_w}}' for q in snap_q)
            print(f'  {var_name:<26} {row}')

    print('\n' + '=' * W)
    print('  DEVIATION FROM BASE (50th)  |  Delta = Scenario - Base')
    print('=' * W)

    base_paths = scenarios['Base (50th)']['mean']

    for sc_label in ['Downside (10th)', 'Upside (70th)']:
        sc = scenarios[sc_label]
        print(f'\n  -- {sc_label} minus Base')
        print(hdr)
        print('  ' + '-' * (W - 2))
        for var_name, fmt in var_fmts:
            sc_path   = sc['mean'][var_name]
            base_path = base_paths[var_name]
            delta     = sc_path - base_path
            if '%' in fmt:
                row = '  '.join(f'{delta[q]:>+{col_w}.2f}%' for q in snap_q)
            elif '$' in fmt:
                row = '  '.join(f'{delta[q]:>+{col_w}.1f}' for q in snap_q)
            else:
                row = '  '.join(f'{delta[q]:>+{col_w}.4f}' for q in snap_q)
            print(f'  {var_name:<26} {row}')

    print(f'\n  -- Deterministic Baseline (reference)')
    print(hdr)
    print('  ' + '-' * (W - 2))
    for var_name, fmt in var_fmts:
        bl_arr = baselines[var_name]
        if bl_arr is None:
            continue
        row = '  '.join(f'{fmt.format(bl_arr[q]):>{col_w}}' for q in snap_q)
        print(f'  {var_name:<26} {row}')

    print('\n' + '=' * W)
    print('  Notes:')
    print(f'  - VAR(1) model: x_t = A*x_{{t-1}} + eps, eps ~ N(0, Sigma)')
    print(f'  - A matrix eigenvalues: {", ".join(f"{v:.3f}" for v in sorted(np.abs(eigvals), reverse=True))}')
    print(f'  - Residual vol (quarterly): Gap={sigma_vec[0]:.3f}, Unemp={sigma_vec[1]:.3f}, Rate={sigma_vec[2]:.3f}, Oil={sigma_vec[3]:.3f}, FX={sigma_vec[4]:.3f}, ERP={sigma_vec[5]:.3f}')
    print(f'  - Cross-country GDP copula: ρ = {RHO_CROSS:.2f}')
    print('=' * W)


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    configs = [CA_CONFIG, US_CONFIG]

    # Print eigenvalue checks
    for cfg in configs:
        ev_sorted = sorted(np.abs(cfg['eigvals']), reverse=True)
        print(f'{cfg["name"]} — A matrix eigenvalues:')
        for i, ev in enumerate(ev_sorted):
            print(f'  λ_{i}: {ev:.4f}')
        print(f'  All < 1.0 ✓ (stationary)\n')

    print(f'Simulating {N_PATHS:,} paths x {N_STEPS} quarters '
          f'({len(configs)} countries, GDP copula ρ={RHO_CROSS})...')
    all_results = simulate_multi(configs)

    for cfg in configs:
        name = cfg['name']
        data = all_results[name]
        quarters  = data['quarters']
        results   = data['results']
        baselines = data['baselines']

        print(f'\n{"─" * 60}')
        print(f'  {name}')
        print(f'{"─" * 60}')

        scenarios = extract_scenarios(quarters, results, baselines)

        print(f'  Plotting fan charts...')
        plot_fan_charts(quarters, results, baselines, scenarios, cfg)

        print_tables(quarters, results, baselines, scenarios, cfg)

    # ── Cross-country correlation check
    print(f'\n{"=" * 60}')
    print(f'  CROSS-COUNTRY GDP CORRELATION CHECK')
    print(f'{"=" * 60}')
    ca_gap = all_results['Canada']['results']['GDP Level (Index)'][-1, :]
    us_gap = all_results['United States']['results']['GDP Level (Index)'][-1, :]
    ca_bl  = all_results['Canada']['baselines']['GDP Level (Index)'][-1]
    us_bl  = all_results['United States']['baselines']['GDP Level (Index)'][-1]
    ca_dev = ca_gap / ca_bl - 1
    us_dev = us_gap / us_bl - 1
    corr_actual = np.corrcoef(ca_dev, us_dev)[0, 1]
    print(f'  Terminal GDP gap correlation (CA vs US): {corr_actual:.3f}  (target ρ={RHO_CROSS})')
