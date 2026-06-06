"""Interactive Streamlit dashboard for the quant engine."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from qrpie.engine import run_engine
from qrpie.risk import backtest_frame


def _format_percent(value: float) -> str:
    return f"{value * 100.0:,.2f}%"


@st.cache_data(show_spinner=False)
def _cached_run(
    seed: int,
    trading_days: int,
    training_days: int,
    starting_capital: float,
    rebalance_days: int,
    risk_aversion: float,
    risk_free_rate: float,
):
    return run_engine(
        output_path="reports/dashboard.html",
        seed=seed,
        trading_days=trading_days,
        training_days=training_days,
        starting_capital=starting_capital,
        rebalance_days=rebalance_days,
        risk_aversion=risk_aversion,
        risk_free_rate=risk_free_rate,
    )


def main() -> None:
    st.set_page_config(
        page_title="Quantitative Risk & Portfolio Intelligence Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Quantitative Risk & Portfolio Intelligence Engine")

    with st.sidebar:
        st.header("Scenario")
        seed = st.number_input("Simulation seed", min_value=1, max_value=10_000, value=7)
        trading_days = st.slider("Trading days", min_value=360, max_value=2520, value=1008, step=21)
        training_days = st.slider(
            "Training days",
            min_value=126,
            max_value=min(756, trading_days - 21),
            value=min(252, trading_days - 21),
            step=21,
        )
        starting_capital = st.number_input(
            "Starting capital",
            min_value=100_000.0,
            max_value=100_000_000.0,
            value=1_000_000.0,
            step=100_000.0,
        )
        rebalance_days = st.slider("Rebalance frequency", 5, 63, 21, step=1)
        risk_aversion = st.slider("Risk aversion", 1.0, 20.0, 7.5, step=0.5)
        risk_free_rate = st.slider("Risk-free rate", 0.0, 0.08, 0.02, step=0.005)

    run = _cached_run(
        int(seed),
        int(trading_days),
        int(training_days),
        float(starting_capital),
        int(rebalance_days),
        float(risk_aversion),
        float(risk_free_rate),
    )

    report = run.risk_report
    metric_cols = st.columns(8)
    metric_cols[0].metric("Final Equity", f"${report.final_equity:,.0f}")
    metric_cols[1].metric("Total Return", _format_percent(report.total_return))
    metric_cols[2].metric("Ann. Return", _format_percent(report.annualized_return))
    metric_cols[3].metric("Ann. Vol", _format_percent(report.annualized_volatility))
    metric_cols[4].metric("Sharpe", f"{report.sharpe:,.2f}")
    metric_cols[5].metric("Sortino", f"{report.sortino:,.2f}")
    metric_cols[6].metric("VaR 95", _format_percent(report.historical_var_95))
    metric_cols[7].metric("CVaR 95", _format_percent(report.historical_cvar_95))

    frame = backtest_frame(run.backtest)
    equity_fig = go.Figure()
    equity_fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["equity"],
            mode="lines",
            name="Equity",
            line={"color": "#147d7e", "width": 2.5},
        )
    )
    equity_fig.update_layout(
        height=430,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_title="Portfolio Value",
        xaxis_title=None,
    )

    allocation = pd.DataFrame(
        {
            "Asset": list(run.optimization.weights.keys()),
            "Weight": list(run.optimization.weights.values()),
            "Risk Contribution": [
                run.optimization.risk_contributions[asset]
                for asset in run.optimization.weights
            ],
            "EWMA Volatility": [
                run.volatility_estimates[asset]
                for asset in run.optimization.weights
            ],
        }
    )
    allocation_fig = px.bar(
        allocation,
        x="Asset",
        y=["Weight", "Risk Contribution"],
        barmode="group",
        color_discrete_sequence=["#147d7e", "#b3831b"],
        height=430,
    )
    allocation_fig.update_layout(
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_tickformat=".0%",
        yaxis_title="Share",
        legend_title=None,
    )

    left, right = st.columns([1.45, 1.0])
    with left:
        st.subheader("Equity Curve")
        st.plotly_chart(equity_fig, use_container_width=True)
    with right:
        st.subheader("Allocation vs Risk Contribution")
        st.plotly_chart(allocation_fig, use_container_width=True)

    risk_left, risk_right = st.columns([1.0, 1.0])
    with risk_left:
        st.subheader("Drawdown")
        drawdown_fig = px.area(
            frame,
            x=frame.index,
            y="drawdown",
            color_discrete_sequence=["#b84a52"],
            height=330,
        )
        drawdown_fig.update_layout(
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            yaxis_tickformat=".0%",
            xaxis_title=None,
            yaxis_title="Drawdown",
        )
        st.plotly_chart(drawdown_fig, use_container_width=True)

    with risk_right:
        st.subheader("Daily Return Distribution")
        hist_fig = px.histogram(
            frame.iloc[1:],
            x="return",
            nbins=40,
            color_discrete_sequence=["#2f5f98"],
            height=330,
        )
        hist_fig.add_vline(
            x=-report.historical_var_95,
            line_dash="dash",
            line_color="#b84a52",
            annotation_text="VaR 95",
        )
        hist_fig.update_layout(
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            xaxis_tickformat=".1%",
            xaxis_title="Daily Return",
            yaxis_title="Observations",
        )
        st.plotly_chart(hist_fig, use_container_width=True)

    data_left, data_right = st.columns([1.0, 1.0])
    with data_left:
        st.subheader("Optimized Allocation")
        styled_allocation = allocation.copy()
        st.dataframe(
            styled_allocation,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Weight": st.column_config.ProgressColumn(
                    "Weight",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
                "Risk Contribution": st.column_config.NumberColumn(format="%.2%"), 
                "EWMA Volatility": st.column_config.NumberColumn(format="%.2%"),
            },
        )

    with data_right:
        st.subheader("Recent Fills")
        trades = pd.DataFrame([trade.__dict__ for trade in run.backtest.trades])
        if trades.empty:
            st.info("No fills generated for this scenario.")
        else:
            st.dataframe(trades.tail(20), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
