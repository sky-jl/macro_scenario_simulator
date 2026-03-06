# Multi-Country Macro Stochastic Scenario Simulator

VAR(1) + Gaussian Copula Monte Carlo simulator for IFRS 9 / stress testing. Generates 5,000 correlated stochastic paths for Canada and the United States over a 5-year (20-quarter) horizon, with jointly-conditioned downside, base, and upside scenarios.

See [docs/methodology.md](docs/methodology.md) for full model documentation.

## Architecture

| Component | Description |
|---|---|
| VAR(1) per country | 6 state variables: output gap, unemployment, 10Y rate, oil (shared), FX, ERP |
| Gaussian Copula | Cross-country GDP shock correlation (ρ = 0.65) |
| World Oil Model | Single global AR(1) oil price shared across all countries |
| DDM Equity | Equity index derived from `P = D / (r + ERP - g)` — responds structurally to ERP and growth expectations |
| Permanent Gap | Asymmetric structural breaks: 25% of upside shocks / 15% of downside shocks become permanent |
| Shock Dampening | Shocks taper after Y1 (IFRS 9 stress horizon) — fans widen then close |

## Files

| File | Description |
|---|---|
| `scenario_model.py` | Simulation engine: VAR configs, baseline paths, Monte Carlo, scenario extraction |
| `dashboard.py` | Streamlit interactive dashboard |
| `docs/methodology.md` | Full methodology documentation |
| `outputs/` | Generated fan chart PNGs |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Interactive dashboard:**
```bash
streamlit run dashboard.py
```

**Batch output (fan charts + scenario tables):**
```bash
python3 scenario_model.py
```
