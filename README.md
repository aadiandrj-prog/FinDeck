# FinDeck
### Quantitative Portfolio Optimization & Risk Analytics Platform

This repository contains an institutional-style portfolio engine split into four decoupled layers:

1. **Data & Simulation Layer**: Generates correlated synthetic market paths with NumPy/Pandas and fits EWMA volatility.
2. **Optimization Module**: Computes constrained mean-variance portfolio weights with SciPy SLSQP.
3. **Event-Driven Backtester**: Processes market events sequentially and executes rebalances as orders/fills.
4. **Risk & Analytics Dashboard**: Calculates VaR, CVaR, Sharpe, drawdown, allocation, and trade analytics, then renders either a static HTML dashboard or an interactive Streamlit app.

The project now uses the scientific Python stack:

```text
NumPy      vectorized synthetic path generation and portfolio math
Pandas     price, return, covariance, drawdown, and analytics frames
SciPy      constrained SLSQP optimization
Plotly     interactive dashboard charts
Streamlit  interactive web dashboard
```

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run

Generate the static dashboard:

```bash
python3 run_engine.py
```

The default run writes:

```text
reports/dashboard.html
```

Open that file in a browser to inspect the rendered analytics dashboard.

Launch the interactive Streamlit dashboard:

```bash
python3 -m streamlit run app.py
```

## Test

```bash
python3 -m unittest discover -s tests
```

## Architecture

```text
src/qrpie/data_simulation.py  -> synthetic prices, return matrices, EWMA vol
src/qrpie/optimization.py     -> SciPy constrained mean-variance optimizer
src/qrpie/backtester.py       -> event-driven sequential execution loop
src/qrpie/risk.py             -> VaR, CVaR, Sharpe, drawdown, return analytics
src/qrpie/dashboard.py        -> static HTML dashboard renderer
src/qrpie/streamlit_app.py    -> interactive Streamlit intelligence dashboard
src/qrpie/engine.py           -> end-to-end orchestration
```

## CLI Options

```bash
python3 run_engine.py --seed 42 --capital 2500000 --days 1260 --rebalance-days 21 --output reports/dashboard.html
```
