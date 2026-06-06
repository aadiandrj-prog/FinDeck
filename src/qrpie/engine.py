"""End-to-end orchestration for the quant engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from qrpie.backtester import BacktestResult, EventDrivenBacktester, TargetWeightStrategy
from qrpie.dashboard import DashboardContext, render_dashboard
from qrpie.data_simulation import (
    MarketData,
    SimulationConfig,
    default_asset_universe,
    fit_ewma_volatility,
    generate_synthetic_market_data,
)
from qrpie.optimization import (
    MeanVarianceOptimizer,
    OptimizationResult,
    optimization_inputs_from_market_data,
)
from qrpie.risk import RiskReport, calculate_risk_report


@dataclass(frozen=True)
class EngineRun:
    market_data: MarketData
    training_data: MarketData
    backtest_data: MarketData
    volatility_estimates: dict[str, float]
    optimization: OptimizationResult
    backtest: BacktestResult
    risk_report: RiskReport
    dashboard_path: Path


def run_engine(
    *,
    output_path: str | Path = "reports/dashboard.html",
    seed: int = 7,
    trading_days: int = 1008,
    training_days: int = 252,
    starting_capital: float = 1_000_000.0,
    rebalance_days: int = 21,
    risk_free_rate: float = 0.02,
    risk_aversion: float = 7.5,
) -> EngineRun:
    if trading_days <= training_days + 5:
        raise ValueError("trading_days must exceed training_days by at least 6 observations.")

    base_config = default_asset_universe()
    config = SimulationConfig(
        assets=base_config.assets,
        correlation=base_config.correlation,
        trading_days=trading_days,
        seed=seed,
        start_date=base_config.start_date,
    )
    market_data = generate_synthetic_market_data(config)
    training_data = market_data.slice(0, training_days)
    backtest_data = market_data.slice(training_days)

    volatility_estimates = fit_ewma_volatility(training_data)
    optimization_inputs = optimization_inputs_from_market_data(
        training_data,
        risk_free_rate=risk_free_rate,
        risk_aversion=risk_aversion,
        lower_bound=0.0,
        upper_bound=0.55,
    )
    optimization = MeanVarianceOptimizer().optimize(optimization_inputs)

    strategy = TargetWeightStrategy(
        optimization.weights,
        rebalance_days=rebalance_days,
        drift_threshold=0.04,
        investable_fraction=0.995,
    )
    backtest = EventDrivenBacktester(
        starting_capital=starting_capital,
        commission_bps=1.0,
        slippage_bps=0.5,
    ).run(backtest_data, strategy)
    risk_report = calculate_risk_report(backtest, risk_free_rate=risk_free_rate)

    dashboard_path = render_dashboard(
        DashboardContext(
            title="Quantitative Risk & Portfolio Intelligence Engine",
            training_start=training_data.dates[0],
            training_end=training_data.dates[-1],
            backtest_start=backtest_data.dates[0],
            backtest_end=backtest_data.dates[-1],
            volatility_estimates=volatility_estimates,
            optimization=optimization,
            backtest=backtest,
            risk_report=risk_report,
        ),
        output_path=output_path,
    )

    return EngineRun(
        market_data=market_data,
        training_data=training_data,
        backtest_data=backtest_data,
        volatility_estimates=volatility_estimates,
        optimization=optimization,
        backtest=backtest,
        risk_report=risk_report,
        dashboard_path=dashboard_path,
    )
