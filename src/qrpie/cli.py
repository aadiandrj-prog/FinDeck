"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from qrpie.engine import run_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Quantitative Risk & Portfolio Intelligence Engine."
    )
    parser.add_argument("--output", default="reports/dashboard.html", help="HTML dashboard path.")
    parser.add_argument("--seed", type=int, default=7, help="Synthetic market seed.")
    parser.add_argument("--days", type=int, default=1008, help="Total synthetic trading days.")
    parser.add_argument("--training-days", type=int, default=252, help="Training window length.")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="Starting capital.")
    parser.add_argument("--rebalance-days", type=int, default=21, help="Rebalance frequency.")
    parser.add_argument("--risk-aversion", type=float, default=7.5, help="Optimizer risk aversion.")
    parser.add_argument("--risk-free-rate", type=float, default=0.02, help="Annual risk-free rate.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run = run_engine(
        output_path=args.output,
        seed=args.seed,
        trading_days=args.days,
        training_days=args.training_days,
        starting_capital=args.capital,
        rebalance_days=args.rebalance_days,
        risk_free_rate=args.risk_free_rate,
        risk_aversion=args.risk_aversion,
    )
    dashboard = Path(run.dashboard_path).resolve()
    report = run.risk_report
    print(f"Dashboard: {dashboard}")
    print(f"Final equity: ${report.final_equity:,.0f}")
    print(f"Total return: {report.total_return * 100.0:,.2f}%")
    print(f"Sharpe: {report.sharpe:,.2f}")
    print(f"VaR 95: {report.historical_var_95 * 100.0:,.2f}%")
    return 0
