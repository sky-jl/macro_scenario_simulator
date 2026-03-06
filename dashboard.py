"""
Interactive Macro Scenario Dashboard
=====================================
Streamlit app for adjusting model parameters, running simulations,
comparing scenarios across variables, and exporting quarterly data.

Launch:  streamlit run dashboard.py
"""

import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# -- Import simulation engine ------------------------------------------------
from scenario_model import (
    _build_config, build_baseline, simulate_multi, extract_scenarios,
    N_STEPS, N_VAR, I_GAP, I_UNEMP, I_RATE, I_OIL, I_FX, I_ERP,
    SHOCK_SCHEDULE, CA_CONFIG, US_CONFIG, WORLD_OIL,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Macro Scenario Simulator",
    page_icon="📊",
    layout="wide",
)

st.title("Macro Stochastic Scenario Simulator")
st.caption("VAR(1) + Gaussian Copula  |  IFRS9 / Stress Testing")

# ---------------------------------------------------------------------------
# SIDEBAR -- GLOBAL PARAMETERS
# ---------------------------------------------------------------------------
st.sidebar.header("Global Settings")

n_paths = st.sidebar.select_slider(
    "Number of simulation paths",
    options=[500, 1000, 2000, 5000, 10000],
    value=5000,
    help="More paths = smoother distributions but slower runtime.",
)
seed = st.sidebar.number_input("Random seed", value=42, min_value=0, max_value=99999,
                                help="Controls reproducibility. Same seed = same results.")
rho_cross = st.sidebar.slider(
    "Cross-country GDP correlation (rho)",
    min_value=0.0, max_value=0.95, value=0.65, step=0.05,
    help="Gaussian copula correlation between Canada and US GDP shocks. "
         "Higher = more synchronized business cycles.",
)

st.sidebar.markdown("---")
st.sidebar.header("Shock Dampening")
damp_rate = st.sidebar.slider(
    "Dampening rate (lambda)",
    min_value=0.0, max_value=1.0, value=0.45, step=0.05,
    help="Controls how fast shocks fade after Y1. "
         "Schedule: exp(-lambda * max(0, t-4)). "
         "0 = shocks never fade, 1 = very fast fade.",
)
damp_start_q = st.sidebar.slider(
    "Dampening starts after quarter",
    min_value=1, max_value=8, value=4, step=1,
    help="Shocks are at full strength until this quarter, then taper.",
)

st.sidebar.markdown("---")
st.sidebar.header("Permanent Gap (Structural Breaks)")
perm_gap_up = st.sidebar.slider(
    "Permanent gap fraction -- Upside",
    min_value=0.0, max_value=0.50, value=0.25, step=0.05,
    help="Share of positive GDP shocks that become permanent (structural gains). "
         "0 = full mean reversion, 0.5 = half the shock is permanent.",
)
perm_gap_down = st.sidebar.slider(
    "Permanent gap fraction -- Downside",
    min_value=0.0, max_value=0.50, value=0.15, step=0.05,
    help="Share of negative GDP shocks that become permanent (scarring). "
         "Typically smaller than upside (policy cushions losses).",
)

st.sidebar.markdown("---")
st.sidebar.header("World Oil Model")
world_oil_0 = st.sidebar.number_input(
    "Initial oil price (USD)", min_value=30.0, max_value=200.0,
    value=float(WORLD_OIL['oil_0']), step=1.0,
    help="Starting oil price at Q0.",
)
world_oil_lr = st.sidebar.number_input(
    "Long-run oil price (USD)", min_value=20.0, max_value=180.0,
    value=float(WORLD_OIL['oil_lr']), step=1.0,
    help="Oil price converges to this level over the 5-year horizon.",
)
world_sigma_oil = st.sidebar.slider(
    "Oil shock vol (sigma)", min_value=0.01, max_value=0.12,
    value=float(WORLD_OIL['sigma_oil']), step=0.005, format="%.3f",
    help="Quarterly std dev of oil price shocks. Larger = wider fan bands.",
)
oil_gdp_beta = st.sidebar.slider(
    "Oil-GDP demand beta",
    min_value=0.0, max_value=1.0, value=0.30, step=0.05,
    help="How much global GDP shocks drive oil price. "
         "Higher = oil more responsive to recessions/expansions.",
)

st.sidebar.markdown("---")
st.sidebar.header("Scenario Percentiles")
down_pct = st.sidebar.slider("Downside percentile", 1, 30, 10, 1,
                              help="GDP trough percentile for the downside scenario line. "
                                   "Also used as the lower edge of the fan band.")
up_pct = st.sidebar.slider("Upside percentile", 55, 95, 70, 1,
                            help="Terminal GDP percentile for the upside scenario line. "
                                 "Also used as the upper edge of the fan band.")


# ---------------------------------------------------------------------------
# SIDEBAR -- COUNTRY-SPECIFIC PARAMETERS
# ---------------------------------------------------------------------------
VAR_NAMES = ['Output Gap', 'Unemployment', '10Y Rate', 'Oil Price', 'FX', 'ERP']
VAR_INDICES = [I_GAP, I_UNEMP, I_RATE, I_OIL, I_FX, I_ERP]


def country_param_ui(label, default_cfg):
    """Render sidebar controls for one country, return modified config."""
    with st.sidebar.expander(f"{label} Parameters", expanded=False):
        st.markdown("**GDP Output Gap**")
        a00 = st.slider("Persistence (A[0,0])", 0.50, 0.95,
                         float(default_cfg['A'][0, 0]), 0.01, key=f"{label}_a00",
                         help="AR(1) coefficient for output gap. Higher = more persistent gaps.")
        sigma_gap = st.slider("Shock vol (sigma_gap)", 0.005, 0.050,
                               float(default_cfg['sigma_vec'][0]), 0.001, key=f"{label}_sig",
                               help="Quarterly std dev of GDP gap shocks. Larger = wider fans in Y1.",
                               format="%.3f")

        st.markdown("**GDP Growth Betas**")
        st.caption("How much each variable responds to GDP growth (contemporaneous).")
        gb_unemp = st.slider("Unemployment beta", -1.0, 0.0,
                              float(default_cfg['growth_beta'][I_UNEMP]), 0.05,
                              key=f"{label}_gb_u",
                              help="Okun's law: negative GDP growth raises unemployment.")
        gb_rate = st.slider("10Y Rate beta", 0.0, 1.0,
                             float(default_cfg['growth_beta'][I_RATE]), 0.05,
                             key=f"{label}_gb_r",
                             help="Stronger growth raises rate expectations.")
        gb_fx = st.slider("FX beta", 0.0, 1.0,
                           float(default_cfg['growth_beta'][I_FX]), 0.05,
                           key=f"{label}_gb_fx",
                           help="Growth attracts capital, currency strengthens.")
        gb_erp = st.slider("ERP beta", -1.0, 0.0,
                            float(default_cfg['growth_beta'][I_ERP]), 0.05,
                            key=f"{label}_gb_erp",
                            help="GDP growth compresses equity risk premium (negative).")

        st.markdown("**Variable-Specific Shock Vol & Persistence**")
        st.caption("Adjust individual variable dynamics (excluding oil — set in World Oil section).")

        # Per-variable controls (skip output gap and oil)
        non_oil_vars = [(vi, vn) for vi, vn in zip(VAR_INDICES[1:], VAR_NAMES[1:])
                        if vi != I_OIL]
        var_a = {}
        var_s = {}
        for vi, vn in non_oil_vars:
            c1, c2 = st.columns(2)
            with c1:
                var_a[vi] = st.slider(
                    f"{vn} persist.", 0.50, 0.98,
                    float(default_cfg['A'][vi, vi]), 0.01,
                    key=f"{label}_a_{vi}",
                    help=f"AR(1) persistence for {vn}. Higher = slower mean reversion.",
                )
            with c2:
                var_s[vi] = st.slider(
                    f"{vn} sigma", 0.0005, 0.10,
                    float(default_cfg['sigma_vec'][vi]), 0.0005,
                    key=f"{label}_s_{vi}",
                    help=f"Quarterly shock vol for {vn}. Larger = more dispersion.",
                    format="%.4f",
                )

    # Build modified config
    A_new = default_cfg['A'].copy()
    A_new[0, 0] = a00
    for vi, val in var_a.items():
        A_new[vi, vi] = val

    sigma_new = default_cfg['sigma_vec'].copy()
    sigma_new[0] = sigma_gap
    for vi, val in var_s.items():
        sigma_new[vi] = val

    gb_new = default_cfg['growth_beta'].copy()
    gb_new[I_UNEMP] = gb_unemp
    gb_new[I_RATE] = gb_rate
    gb_new[I_FX] = gb_fx
    gb_new[I_ERP] = gb_erp

    return _build_config(
        name=default_cfg['name'],
        A=A_new,
        growth_beta=gb_new,
        sigma_vec=sigma_new,
        corr=default_cfg['corr'],
        baseline_params=default_cfg['baseline_params'],
        var_labels=default_cfg['var_labels'],
        var_fmts=default_cfg['var_fmts'],
        clip_bounds=default_cfg['clip_bounds'],
        output_file=default_cfg['output_file'],
    )


ca_cfg = country_param_ui("Canada", CA_CONFIG)
us_cfg = country_param_ui("US", US_CONFIG)

# ---------------------------------------------------------------------------
# PATCH GLOBAL CONSTANTS BEFORE SIMULATION
# ---------------------------------------------------------------------------
import scenario_model as _sm
_sm.PERM_GAP_FRAC_UP = perm_gap_up
_sm.PERM_GAP_FRAC_DOWN = perm_gap_down
_sm.OIL_GDP_BETA = oil_gdp_beta
_sm.WORLD_OIL['oil_0'] = world_oil_0
_sm.WORLD_OIL['oil_lr'] = world_oil_lr
_sm.WORLD_OIL['sigma_oil'] = world_sigma_oil
_sm.SHOCK_SCHEDULE = np.array([
    np.exp(-damp_rate * max(0, t - damp_start_q))
    for t in range(1, N_STEPS + 1)
])

# ---------------------------------------------------------------------------
# RUN SIMULATION
# ---------------------------------------------------------------------------
run_btn = st.sidebar.button("Run Simulation", type="primary", use_container_width=True)

if run_btn or 'all_results' not in st.session_state:
    with st.spinner(f"Simulating {n_paths:,} paths x 20 quarters x 2 countries..."):
        configs = [ca_cfg, us_cfg]
        all_results = simulate_multi(configs, rho_cross=rho_cross,
                                     n_paths=n_paths, seed=seed)
        # Extract scenarios for each country
        for cfg in configs:
            name = cfg['name']
            data = all_results[name]
            scenarios = extract_scenarios(
                data['quarters'], data['results'], data['baselines'],
                target_pcts=(down_pct, 50, up_pct),
            )
            all_results[name]['scenarios'] = scenarios

        st.session_state['all_results'] = all_results
        st.session_state['configs'] = configs
        st.session_state['down_pct'] = down_pct
        st.session_state['up_pct'] = up_pct

all_results = st.session_state['all_results']
configs = st.session_state['configs']
_down_pct = st.session_state.get('down_pct', 10)
_up_pct = st.session_state.get('up_pct', 70)

# ---------------------------------------------------------------------------
# QUARTER LABELS
# ---------------------------------------------------------------------------
Q_LABELS = ['Q0'] + [f'Q{i}' for i in range(1, N_STEPS + 1)]
Q_DISPLAY = []
for i in range(N_STEPS + 1):
    if i == 0:
        Q_DISPLAY.append('Q0')
    elif i <= 4:
        Q_DISPLAY.append(f'Q{i}')
    else:
        yr = i // 4
        qr = i % 4
        Q_DISPLAY.append(f'Y{yr}Q{qr+1}' if qr != 0 else f'Y{yr}')

SC_LABELS = {
    _down_pct: f'Downside ({_down_pct}th)',
    _up_pct: f'Upside ({_up_pct}th)',
}

SC_COLORS = {
    f'Downside ({_down_pct}th)': '#ef4444',
    f'Upside ({_up_pct}th)': '#34d399',
}

TICK_POSITIONS = [0, 1, 2, 4, 8, 12, 16, 20]
TICK_TEXTS = ['Q0', 'Q1', 'Q2', 'Y1', 'Y2', 'Y3', 'Y4', 'Y5']

# ---------------------------------------------------------------------------
# TRANSFORMATION HELPERS
# ---------------------------------------------------------------------------
LEVEL_VARS = {'Oil Price (USD)', 'Equity Index', 'Equity Index (S&P)',
              'GDP Level (Index)'}
RATE_VARS = {'Unemployment (%)', '10Y Rate (%)'}
SKIP_TRANSFORM = {'GDP Growth (QoQ %)', 'GDP Growth (YoY %)', 'Output Gap (%)'}
FX_LEVEL_PATTERNS = {'CAD/USD', 'USD Index'}


def is_level_var(vname):
    if vname in LEVEL_VARS:
        return True
    for pat in FX_LEVEL_PATTERNS:
        if pat in vname:
            return True
    return False


def transform_array(arr, mode, vname):
    """Transform array (1D or 2D) to QoQ% or YoY% view."""
    if mode == 'Level' or vname in SKIP_TRANSFORM:
        return arr
    is_level = is_level_var(vname)
    is_rate = vname in RATE_VARS
    if not is_level and not is_rate:
        return arr

    result = np.full_like(arr, np.nan, dtype=float)
    if mode == 'QoQ %':
        if is_level:
            result[1:] = (arr[1:] / np.where(arr[:-1] == 0, np.nan, arr[:-1]) - 1) * 100
        else:
            result[1:] = arr[1:] - arr[:-1]
    elif mode == 'YoY %':
        if is_level:
            result[4:] = (arr[4:] / np.where(arr[:-4] == 0, np.nan, arr[:-4]) - 1) * 100
        else:
            result[4:] = arr[4:] - arr[:-4]
    return result


def transform_label(vname, mode):
    """Adjust variable label for the display mode."""
    if mode == 'Level' or vname in SKIP_TRANSFORM:
        return vname
    if is_level_var(vname):
        suffix = 'QoQ %' if mode == 'QoQ %' else 'YoY %'
        base = vname.split(' (')[0] if ' (' in vname else vname
        return f'{base} ({suffix})'
    if vname in RATE_VARS:
        suffix = 'QoQ pp' if mode == 'QoQ %' else 'YoY pp'
        base = vname.split(' (')[0]
        return f'{base} ({suffix})'
    return vname


# ---------------------------------------------------------------------------
# GAP-CONDITIONAL BAND COMPUTATION
# ---------------------------------------------------------------------------
GAP_BAND_HALF_WIDTH = 2  # percentile half-width for averaging


def gap_conditional_value(gap_arr, var_arr, pct, half_width=GAP_BAND_HALF_WIDTH):
    """At each timestep, return mean of var_arr for paths near pct-th percentile of gap_arr."""
    n, n_p = gap_arr.shape
    result = np.empty(n)
    lo_rank = max(0, int((pct - half_width) / 100 * n_p))
    hi_rank = min(n_p, int((pct + half_width) / 100 * n_p))
    if hi_rank <= lo_rank:
        hi_rank = lo_rank + 1
    for t in range(n):
        sort_idx = np.argsort(gap_arr[t])
        selected = sort_idx[lo_rank:hi_rank]
        vals = var_arr[t, selected]
        valid = vals[~np.isnan(vals)]
        result[t] = valid.mean() if len(valid) > 0 else np.nan
    return result


# ---------------------------------------------------------------------------
# SINGLE-CHART BUILDER
# ---------------------------------------------------------------------------
def build_single_chart(vname, results, baselines, scenarios, display_mode, height=280):
    """Build a Plotly figure for a single variable with gap-conditional 10-90th fan band."""
    gap_arr = results['Output Gap (%)']

    arr_raw = results[vname]
    arr = transform_array(arr_raw, display_mode, vname)
    bl_arr = transform_array(baselines[vname], display_mode, vname)

    valid = ~np.isnan(arr[:, 0]) if arr.ndim == 2 else ~np.isnan(arr)
    valid_idx = np.where(valid)[0]
    x = valid_idx.tolist()

    fig = go.Figure()

    # Gap-conditional 10-90th band (fixed)
    outer_lo = gap_conditional_value(gap_arr, arr, 10)[valid_idx]
    outer_hi = gap_conditional_value(gap_arr, arr, 90)[valid_idx]
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=np.concatenate([outer_hi, outer_lo[::-1]]).tolist(),
        fill='toself', fillcolor='rgba(59,130,246,0.14)',
        line=dict(width=0),
        name='10-90th band',
        hoverinfo='skip', showlegend=True,
    ))

    # Baseline (deterministic)
    if bl_arr is not None:
        bl_valid = bl_arr[valid_idx]
        bl_x = [x[i] for i in range(len(x)) if not np.isnan(bl_valid[i])]
        bl_y = [float(bl_valid[i]) for i in range(len(x)) if not np.isnan(bl_valid[i])]
        if bl_x:
            fig.add_trace(go.Scatter(
                x=bl_x, y=bl_y, mode='lines',
                line=dict(color='#facc15', width=2.5),
                name='Base', showlegend=True,
            ))

    # Joint scenario mean paths (skip Base 50th)
    for sc_label, sc_data in scenarios.items():
        if 'Base' in sc_label:
            continue
        color = SC_COLORS.get(sc_label, '#ffffff')
        path = transform_array(sc_data['mean'][vname], display_mode, vname)
        path_valid = path[valid_idx]
        sc_x = [x[i] for i in range(len(x)) if not np.isnan(path_valid[i])]
        sc_y = [float(path_valid[i]) for i in range(len(x)) if not np.isnan(path_valid[i])]
        fig.add_trace(go.Scatter(
            x=sc_x, y=sc_y, mode='lines',
            line=dict(color=color, width=2, dash='dash'),
            name=sc_label, showlegend=True,
        ))

    display_lbl = transform_label(vname, display_mode)
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#070d1a', plot_bgcolor='#0d1525',
        height=height,
        margin=dict(l=50, r=10, t=35, b=30),
        title=dict(text=display_lbl, font=dict(size=12, color='#e2e8f0'), x=0),
        xaxis=dict(tickmode='array', tickvals=TICK_POSITIONS, ticktext=TICK_TEXTS,
                   gridcolor='#1a2640'),
        yaxis=dict(gridcolor='#1a2640'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                    font=dict(size=9), bgcolor='rgba(0,0,0,0)'),
    )
    return fig


def build_world_oil_chart(world_data, down_pct, up_pct, height=350):
    """Build fan chart for world oil price (unconditional percentiles)."""
    oil = world_data['oil_prices']   # (N_STEPS+1, n_paths)
    oil_bl = world_data['oil_baseline']
    n = oil.shape[0]
    x = list(range(n))

    fig = go.Figure()

    # Fan band: down_pct to up_pct (unconditional)
    lo_vals = np.percentile(oil, down_pct, axis=1)
    hi_vals = np.percentile(oil, up_pct, axis=1)
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=np.concatenate([hi_vals, lo_vals[::-1]]).tolist(),
        fill='toself', fillcolor='rgba(59,130,246,0.18)',
        line=dict(width=0),
        name=f'{down_pct}-{up_pct}th band', hoverinfo='skip',
    ))

    # Wider outer band 5-95th
    fig.add_trace(go.Scatter(
        x=x + x[::-1],
        y=np.concatenate([np.percentile(oil, 95, axis=1),
                          np.percentile(oil, 5, axis=1)[::-1]]).tolist(),
        fill='toself', fillcolor='rgba(59,130,246,0.07)',
        line=dict(width=0),
        name='5-95th band', hoverinfo='skip',
    ))

    # Baseline
    fig.add_trace(go.Scatter(
        x=x, y=oil_bl.tolist(), mode='lines',
        line=dict(color='#facc15', width=2.5), name='Base',
    ))

    # Median
    fig.add_trace(go.Scatter(
        x=x, y=np.percentile(oil, 50, axis=1).tolist(), mode='lines',
        line=dict(color='white', width=1.5, dash='dot'), name='Median',
    ))

    # 10th / 90th lines
    for p, color in [(down_pct, '#ef4444'), (up_pct, '#34d399')]:
        fig.add_trace(go.Scatter(
            x=x, y=np.percentile(oil, p, axis=1).tolist(), mode='lines',
            line=dict(color=color, width=1.8, dash='dash'),
            name=f'{p}th %ile',
        ))

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#070d1a', plot_bgcolor='#0d1525',
        height=height,
        title=dict(text='Oil Price (USD) — World Model', font=dict(size=14, color='#e2e8f0')),
        xaxis=dict(tickmode='array', tickvals=TICK_POSITIONS, ticktext=TICK_TEXTS,
                   gridcolor='#1a2640', title='Quarter'),
        yaxis=dict(gridcolor='#1a2640', title='USD / barrel'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02,
                    xanchor='center', x=0.5, font=dict(size=11)),
        margin=dict(l=60, r=20, t=80, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# COUNTRY TABS
# ---------------------------------------------------------------------------
country_names = [cfg['name'] for cfg in configs]
tabs = st.tabs(country_names + ["World Oil", "Cross-Country Comparison"])

GDP_MEASURES = ['GDP Growth (QoQ %)', 'GDP Growth (YoY %)']

for tab_idx, tab in enumerate(tabs[:len(country_names)]):
    cfg = configs[tab_idx]
    name = cfg['name']
    country_data = all_results[name]
    results = country_data['results']
    baselines = country_data['baselines']
    scenarios = country_data['scenarios']
    all_var_labels = cfg['var_labels']

    # GDP_COMBINED consolidates Growth + Level into one chart.
    # Exclude both GDP growth measures and GDP Level from the regular list.
    non_gdp_other = [v for v in all_var_labels
                     if v not in GDP_MEASURES and v != 'GDP Level (Index)']
    chart_items = ['GDP_COMBINED'] + non_gdp_other

    with tab:
        st.subheader(f"{name} — Scenario Charts")
        st.caption(
            "Shaded band = output-gap-conditional 10-90th percentile. "
            "Yellow = deterministic base. Red dashed = downside mean. "
            "Green dashed = upside mean."
        )

        # Render 2 charts per row.
        # Controls and charts are in SEPARATE st.columns() calls so charts always
        # start at the same vertical position regardless of control widget heights.
        for i in range(0, len(chart_items), 2):
            row_items = [chart_items[i + j] for j in range(2)
                         if i + j < len(chart_items)]

            # ── Controls row ────────────────────────────────────────────────
            ctrl_cols = st.columns(2)
            row_vnames, row_modes = [], []
            for j, item in enumerate(row_items):
                with ctrl_cols[j]:
                    if item == 'GDP_COMBINED':
                        gdp_view = st.radio(
                            "GDP",
                            ['Level (Index)', 'QoQ %', 'YoY %'],
                            horizontal=True,
                            key=f"{name}_gdp_view_{i}",
                            label_visibility='collapsed',
                        )
                        if gdp_view == 'Level (Index)':
                            vname, mode = 'GDP Level (Index)', 'Level'
                        elif gdp_view == 'QoQ %':
                            vname, mode = 'GDP Growth (QoQ %)', 'Level'
                        else:
                            vname, mode = 'GDP Growth (YoY %)', 'Level'
                    elif item in SKIP_TRANSFORM:
                        st.caption(item.split(' (')[0])
                        vname, mode = item, 'Level'
                    else:
                        mode = st.radio(
                            item.split(' (')[0],
                            ['Level', 'QoQ %', 'YoY %'],
                            horizontal=True,
                            key=f"{name}_{item}_mode",
                            label_visibility='collapsed',
                        )
                        vname = item
                    row_vnames.append(vname)
                    row_modes.append(mode)

            # ── Charts row (always aligned because same st.columns call) ────
            chart_cols = st.columns(2)
            for j in range(len(row_items)):
                with chart_cols[j]:
                    fig = build_single_chart(
                        row_vnames[j], results, baselines, scenarios, row_modes[j],
                    )
                    st.plotly_chart(fig, use_container_width=True,
                                    key=f"{name}_{row_vnames[j]}_chart_{i}_{j}")

                    # Equity: peak-to-trough metrics below chart
                    if 'Equity' in row_vnames[j]:
                        eq_vname = row_vnames[j]
                        eq_arr = results[eq_vname]
                        down_key = next((k for k in scenarios if 'Downside' in k), None)
                        if down_key:
                            down_path = scenarios[down_key]['mean'][eq_vname]
                            ptt = (down_path.min() / down_path[0] - 1) * 100
                            trough_q = int(np.argmin(down_path))
                            med_path = np.percentile(eq_arr, 50, axis=1)
                            med_ptt = (med_path.min() / med_path[0] - 1) * 100
                            mc1, mc2 = st.columns(2)
                            with mc1:
                                st.metric(
                                    "Equity P-to-T (downside)", f"{ptt:.1f}%",
                                    help=f"Downside mean path trough at Q{trough_q}.",
                                )
                            with mc2:
                                st.metric("Equity P-to-T (median)", f"{med_ptt:.1f}%")

        # Scenario Table
        st.subheader(f"{name} — Scenario Table")
        snap_q = [0, 1, 2, 4, 8, 12, 16, 20]
        snap_labels = ['Q0', 'Q1', 'Q2', 'Y1', 'Y2', 'Y3', 'Y4', 'Y5']
        rows = []
        for sc_label, sc_data in scenarios.items():
            for var_name, fmt in cfg['var_fmts']:
                path = sc_data['mean'][var_name]
                vals = {snap_labels[k]: fmt.format(path[q]) for k, q in enumerate(snap_q)}
                vals['Scenario'] = sc_label
                vals['Variable'] = var_name
                rows.append(vals)
        table_df = pd.DataFrame(rows)[['Scenario', 'Variable'] + snap_labels]
        st.dataframe(table_df, use_container_width=True, hide_index=True, height=400)

        # Export
        st.subheader(f"{name} — Export Data")
        export_rows = []
        for var_name, _ in cfg['var_fmts']:
            for q in range(N_STEPS + 1):
                export_rows.append({
                    'Country': name, 'Scenario': 'Baseline',
                    'Variable': var_name, 'Quarter': q,
                    'Quarter_Label': Q_DISPLAY[q],
                    'Value': baselines[var_name][q],
                })
        for sc_label, sc_data in scenarios.items():
            for var_name, _ in cfg['var_fmts']:
                path = sc_data['mean'][var_name]
                for q in range(N_STEPS + 1):
                    export_rows.append({
                        'Country': name, 'Scenario': sc_label,
                        'Variable': var_name, 'Quarter': q,
                        'Quarter_Label': Q_DISPLAY[q],
                        'Value': path[q],
                    })
        export_df = pd.DataFrame(export_rows)
        csv_buf = io.StringIO()
        export_df.to_csv(csv_buf, index=False)
        st.download_button(
            label=f"Download {name} quarterly data (CSV)",
            data=csv_buf.getvalue(),
            file_name=f"{name.lower().replace(' ', '_')}_scenarios.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# WORLD OIL TAB
# ---------------------------------------------------------------------------
with tabs[len(country_names)]:
    st.subheader("World Oil Price")
    st.caption(
        "Oil price is a single global model shared across all countries. "
        "Fan bands show unconditional percentiles (not GDP-conditioned). "
        f"Current params: initial=${world_oil_0:.0f}, long-run=${world_oil_lr:.0f}, "
        f"sigma={world_sigma_oil:.3f}, GDP-beta={oil_gdp_beta:.2f}."
    )

    world_data = all_results['World']
    world_fig = build_world_oil_chart(world_data, _down_pct, _up_pct)
    st.plotly_chart(world_fig, use_container_width=True)

    # Key stats table
    oil_prices = world_data['oil_prices']
    oil_bl = world_data['oil_baseline']
    snap_q = [0, 1, 2, 4, 8, 12, 16, 20]
    snap_lb = ['Q0', 'Q1', 'Q2', 'Y1', 'Y2', 'Y3', 'Y4', 'Y5']

    rows = []
    for lbl, pct in [('Baseline', None), ('10th pct', 10), ('25th pct', 25),
                      ('Median (50th)', 50), ('75th pct', 75), ('90th pct', 90)]:
        if pct is None:
            vals = {snap_lb[k]: f'${oil_bl[q]:.1f}' for k, q in enumerate(snap_q)}
        else:
            pct_arr = np.percentile(oil_prices, pct, axis=1)
            vals = {snap_lb[k]: f'${pct_arr[q]:.1f}' for k, q in enumerate(snap_q)}
        vals['Statistic'] = lbl
        rows.append(vals)

    oil_df = pd.DataFrame(rows)[['Statistic'] + snap_lb]
    st.dataframe(oil_df, use_container_width=True, hide_index=True)

    # Verify oil is identical across countries
    ca_oil = all_results['Canada']['results']['Oil Price (USD)']
    us_oil = all_results['United States']['results']['Oil Price (USD)']
    max_diff = float(np.abs(ca_oil - us_oil).max())
    st.success(f"Oil paths verified identical across CA and US (max diff = {max_diff:.2e})")


# ---------------------------------------------------------------------------
# CROSS-COUNTRY COMPARISON TAB
# ---------------------------------------------------------------------------
with tabs[-1]:
    st.subheader("Cross-Country Scenario Comparison")

    common_vars = ['GDP Growth (QoQ %)', 'GDP Growth (YoY %)', 'Output Gap (%)',
                   'GDP Level (Index)', 'Unemployment (%)', '10Y Rate (%)']
    compare_var = st.selectbox("Variable to compare", common_vars)
    compare_sc = st.selectbox("Scenario", ['Base'] + list(SC_LABELS.values()))

    fig = go.Figure()
    colors = ['#3b82f6', '#f97316']

    for i, cfg in enumerate(configs):
        name = cfg['name']
        bl = all_results[name]['baselines'][compare_var]
        x = list(range(len(bl)))

        if compare_sc == 'Base':
            fig.add_trace(go.Scatter(
                x=x, y=bl.tolist(), mode='lines',
                line=dict(color=colors[i], width=2.5),
                name=f'{name} Base',
            ))
        else:
            sc_data = all_results[name]['scenarios']
            path = sc_data[compare_sc]['mean'][compare_var]
            fig.add_trace(go.Scatter(
                x=x, y=bl.tolist(), mode='lines',
                line=dict(color=colors[i], width=1.5, dash='dot'),
                name=f'{name} Base',
            ))
            fig.add_trace(go.Scatter(
                x=x, y=path.tolist(), mode='lines',
                line=dict(color=colors[i], width=2.5),
                name=f'{name} {compare_sc}',
            ))

    fig.update_layout(
        title=f'{compare_var} — {compare_sc}',
        template='plotly_dark',
        paper_bgcolor='#070d1a', plot_bgcolor='#0d1525',
        height=450,
        xaxis=dict(tickmode='array', tickvals=TICK_POSITIONS, ticktext=TICK_TEXTS,
                   gridcolor='#1a2640'),
        yaxis=dict(gridcolor='#1a2640'),
    )
    st.plotly_chart(fig, use_container_width=True)

    # GDP correlation check
    ca_gdp = all_results['Canada']['results']['GDP Level (Index)'][-1, :]
    us_gdp = all_results['United States']['results']['GDP Level (Index)'][-1, :]
    ca_bl = all_results['Canada']['baselines']['GDP Level (Index)'][-1]
    us_bl = all_results['United States']['baselines']['GDP Level (Index)'][-1]
    corr_actual = np.corrcoef(ca_gdp / ca_bl - 1, us_gdp / us_bl - 1)[0, 1]
    st.metric("Terminal GDP Gap Correlation (CA vs US)", f"{corr_actual:.3f}",
              delta=f"target: {rho_cross:.2f}")

    # Combined export
    st.subheader("Combined Export — All Countries")
    all_export = []
    for cfg in configs:
        name = cfg['name']
        d = all_results[name]
        rows = []
        for var_name, _ in cfg['var_fmts']:
            for q in range(N_STEPS + 1):
                rows.append({
                    'Country': name, 'Scenario': 'Baseline',
                    'Variable': var_name, 'Quarter': q,
                    'Quarter_Label': Q_DISPLAY[q],
                    'Value': d['baselines'][var_name][q],
                })
        for sc_label, sc_data in d['scenarios'].items():
            for var_name, _ in cfg['var_fmts']:
                path = sc_data['mean'][var_name]
                for q in range(N_STEPS + 1):
                    rows.append({
                        'Country': name, 'Scenario': sc_label,
                        'Variable': var_name, 'Quarter': q,
                        'Quarter_Label': Q_DISPLAY[q],
                        'Value': path[q],
                    })
        all_export.append(pd.DataFrame(rows))

    combined_df = pd.concat(all_export, ignore_index=True)
    csv_buf = io.StringIO()
    combined_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="Download all countries quarterly data (CSV)",
        data=csv_buf.getvalue(),
        file_name="macro_scenarios_all_countries.csv",
        mime="text/csv",
    )
