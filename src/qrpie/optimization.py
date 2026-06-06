"""Constrained portfolio optimization module."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize

from qrpie.data_simulation import MarketData, expected_annual_returns
from qrpie.math_utils import TRADING_DAYS


@dataclass(frozen=True)
class OptimizationInputs:
    assets: tuple[str, ...]
    expected_returns: dict[str, float]
    covariance: tuple[tuple[float, ...], ...]
    risk_free_rate: float = 0.02
    risk_aversion: float = 7.5
    lower_bound: float = 0.0
    upper_bound: float = 0.55
    max_iterations: int = 1200
    learning_rate: float = 0.08
    tolerance: float = 1e-10


@dataclass(frozen=True)
class OptimizationResult:
    assets: tuple[str, ...]
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe: float
    risk_contributions: dict[str, float]
    objective_value: float
    iterations: int


def optimization_inputs_from_market_data(
    market_data: MarketData,
    risk_free_rate: float = 0.02,
    risk_aversion: float = 7.5,
    lower_bound: float = 0.0,
    upper_bound: float = 0.55,
) -> OptimizationInputs:
    returns = np.log(market_data.to_frame() / market_data.to_frame().shift(1)).dropna()
    covariance = (returns.cov().fillna(0.0) * TRADING_DAYS).to_numpy(dtype=float)
    return OptimizationInputs(
        assets=market_data.assets,
        expected_returns=expected_annual_returns(market_data),
        covariance=tuple(tuple(value for value in row) for row in covariance),
        risk_free_rate=risk_free_rate,
        risk_aversion=risk_aversion,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )


class MeanVarianceOptimizer:
    """SLSQP optimizer for long-only bounded mean-variance portfolios."""

    def optimize(self, inputs: OptimizationInputs) -> OptimizationResult:
        count = len(inputs.assets)
        if count == 0:
            raise ValueError("At least one asset is required.")

        expected = np.array(
            [inputs.expected_returns.get(asset, 0.0) for asset in inputs.assets],
            dtype=float,
        )
        covariance = np.array(inputs.covariance, dtype=float)
        covariance = np.nan_to_num(covariance, nan=0.0, posinf=0.0, neginf=0.0)
        bounds = [(inputs.lower_bound, inputs.upper_bound) for _ in inputs.assets]
        initial = np.full(count, 1.0 / count)

        def objective(weights: np.ndarray) -> float:
            portfolio_return = float(weights @ expected)
            variance = float(weights @ covariance @ weights)
            return -(portfolio_return - 0.5 * inputs.risk_aversion * variance)

        def gradient(weights: np.ndarray) -> np.ndarray:
            return -(expected - inputs.risk_aversion * covariance @ weights)

        result = minimize(
            objective,
            initial,
            method="SLSQP",
            jac=gradient,
            bounds=bounds,
            constraints=({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}),
            options={
                "maxiter": inputs.max_iterations,
                "ftol": inputs.tolerance,
                "disp": False,
            },
        )

        if not result.success:
            raise RuntimeError(
                f"Optimization failed: {result.message}"
            )
        weights = np.asarray(result.x, dtype=float)
        weights = np.clip(weights, inputs.lower_bound, inputs.upper_bound)
        weights = weights / weights.sum()

        portfolio_return = float(weights @ expected)
        variance = max(float(weights @ covariance @ weights), 0.0)
        volatility = math.sqrt(variance)
        sharpe = (
            (portfolio_return - inputs.risk_free_rate) / volatility
            if volatility > 0.0
            else 0.0
        )
        covariance_weights = covariance @ weights
        total_variance = max(float(weights @ covariance_weights), 0.0)
        if total_variance > 0.0:
            risk_contributions = {
                asset: float((weights[index] * covariance_weights[index]) / total_variance)
                for index, asset in enumerate(inputs.assets)
            }
        else:
            risk_contributions = {asset: 0.0 for asset in inputs.assets}

        objective = portfolio_return - 0.5 * inputs.risk_aversion * variance
        return OptimizationResult(
            assets=inputs.assets,
            weights={
                asset: round(float(weights[index]), 10)
                for index, asset in enumerate(inputs.assets)
            },
            expected_return=portfolio_return,
            volatility=volatility,
            sharpe=sharpe,
            risk_contributions=risk_contributions,
            objective_value=objective,
            iterations=int(getattr(result, "nit", 0)),
        )
