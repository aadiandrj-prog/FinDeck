"""Small numerical helpers used across the engine.

The project intentionally avoids external numerical dependencies. These helpers
keep the math explicit and testable without turning domain modules into a
collection of hand-written loops.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


EPSILON = 1e-12
TRADING_DAYS = 252


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def mat_vec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    return [dot(row, vector) for row in matrix]


def quad_form(vector: Sequence[float], matrix: Sequence[Sequence[float]]) -> float:
    return dot(vector, mat_vec(matrix, vector))


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def variance(values: Sequence[float], sample: bool = True) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    denominator = len(values) - 1 if sample else len(values)
    return sum((value - center) ** 2 for value in values) / denominator


def stdev(values: Sequence[float], sample: bool = True) -> float:
    return math.sqrt(max(variance(values, sample=sample), 0.0))


def transpose(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    if not rows:
        return []
    return [list(column) for column in zip(*rows)]


def log_returns(prices: Sequence[float]) -> list[float]:
    returns: list[float] = []
    for previous, current in zip(prices, prices[1:]):
        if previous <= 0.0 or current <= 0.0:
            returns.append(0.0)
        else:
            returns.append(math.log(current / previous))
    return returns


def simple_returns(values: Sequence[float]) -> list[float]:
    returns: list[float] = []
    for previous, current in zip(values, values[1:]):
        if abs(previous) < EPSILON:
            returns.append(0.0)
        else:
            returns.append((current / previous) - 1.0)
    return returns


def covariance_matrix(
    rows: Sequence[Sequence[float]],
    annualization: float = 1.0,
) -> list[list[float]]:
    """Compute a sample covariance matrix from time x asset observations."""

    if not rows:
        return []

    asset_count = len(rows[0])
    if len(rows) < 2:
        return [[0.0 for _ in range(asset_count)] for _ in range(asset_count)]

    centers = [mean(column) for column in transpose(rows)]
    denominator = len(rows) - 1
    matrix: list[list[float]] = []

    for i in range(asset_count):
        row: list[float] = []
        for j in range(asset_count):
            covariance = sum(
                (observation[i] - centers[i]) * (observation[j] - centers[j])
                for observation in rows
            ) / denominator
            row.append(covariance * annualization)
        matrix.append(row)

    return matrix


def correlation_to_covariance(
    annual_volatilities: Sequence[float],
    correlation: Sequence[Sequence[float]],
) -> list[list[float]]:
    matrix: list[list[float]] = []
    for i, volatility_i in enumerate(annual_volatilities):
        row: list[float] = []
        for j, volatility_j in enumerate(annual_volatilities):
            row.append(volatility_i * volatility_j * correlation[i][j])
        matrix.append(row)
    return matrix


def cholesky(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return a lower-triangular Cholesky factor.

    A tiny diagonal floor is used so near-positive-semidefinite correlation
    matrices remain usable for synthetic path generation.
    """

    size = len(matrix)
    lower = [[0.0 for _ in range(size)] for _ in range(size)]

    for i in range(size):
        for j in range(i + 1):
            residual = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                lower[i][j] = math.sqrt(max(residual, EPSILON))
            else:
                lower[i][j] = residual / max(lower[j][j], EPSILON)

    return lower


def correlated_normals(
    independent_normals: Sequence[float],
    cholesky_factor: Sequence[Sequence[float]],
) -> list[float]:
    output: list[float] = []
    for row in cholesky_factor:
        output.append(sum(weight * shock for weight, shock in zip(row, independent_normals)))
    return output


def quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    probability = clamp(probability, 0.0, 1.0)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def drawdown_series(values: Sequence[float]) -> list[float]:
    peak = -math.inf
    drawdowns: list[float] = []
    for value in values:
        peak = max(peak, value)
        if peak <= 0.0 or peak == -math.inf:
            drawdowns.append(0.0)
        else:
            drawdowns.append((value / peak) - 1.0)
    return drawdowns


def max_drawdown(values: Sequence[float]) -> float:
    drawdowns = drawdown_series(values)
    return min(drawdowns) if drawdowns else 0.0


def annualized_return(start_value: float, end_value: float, periods: int) -> float:
    if start_value <= 0.0 or end_value <= 0.0 or periods <= 0:
        return 0.0
    years = periods / TRADING_DAYS
    return (end_value / start_value) ** (1.0 / years) - 1.0


def annualized_volatility(returns: Sequence[float]) -> float:
    return stdev(list(returns)) * math.sqrt(TRADING_DAYS)


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(value, 0.0) for value in weights.values())
    if total <= EPSILON:
        if not weights:
            return {}
        equal = 1.0 / len(weights)
        return {asset: equal for asset in weights}
    return {asset: max(value, 0.0) / total for asset, value in weights.items()}


def project_to_bounded_simplex(
    values: Sequence[float],
    lower_bounds: float | Sequence[float] = 0.0,
    upper_bounds: float | Sequence[float] = 1.0,
    target_sum: float = 1.0,
) -> list[float]:
    """Project values onto a bounded simplex using bisection.

    Solves argmin ||x - values|| subject to sum(x) = target_sum and
    lower_i <= x_i <= upper_i.
    """

    count = len(values)
    if isinstance(lower_bounds, (int, float)):
        lower = [float(lower_bounds)] * count
    else:
        lower = [float(value) for value in lower_bounds]

    if isinstance(upper_bounds, (int, float)):
        upper = [float(upper_bounds)] * count
    else:
        upper = [float(value) for value in upper_bounds]

    lower_total = sum(lower)
    upper_total = sum(upper)
    if target_sum < lower_total - EPSILON or target_sum > upper_total + EPSILON:
        raise ValueError("Bounded simplex is infeasible for the requested target sum.")

    lo = min(value - high for value, high in zip(values, upper)) - 1.0
    hi = max(value - low for value, low in zip(values, lower)) + 1.0

    for _ in range(100):
        threshold = (lo + hi) / 2.0
        projected = [
            clamp(value - threshold, low, high)
            for value, low, high in zip(values, lower, upper)
        ]
        total = sum(projected)
        if total > target_sum:
            lo = threshold
        else:
            hi = threshold

    projected = [
        clamp(value - ((lo + hi) / 2.0), low, high)
        for value, low, high in zip(values, lower, upper)
    ]

    residual = target_sum - sum(projected)
    if abs(residual) > 1e-10:
        for index in range(count):
            if residual > 0:
                capacity = upper[index] - projected[index]
                delta = min(capacity, residual)
            else:
                capacity = projected[index] - lower[index]
                delta = -min(capacity, abs(residual))
            projected[index] += delta
            residual -= delta
            if abs(residual) <= 1e-10:
                break

    return projected


def finite_or_zero(value: float) -> float:
    if math.isfinite(value):
        return value
    return 0.0


def cumulative_sum(values: Iterable[float]) -> list[float]:
    total = 0.0
    output: list[float] = []
    for value in values:
        total += value
        output.append(total)
    return output
