"""Data and simulation layer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math

import numpy as np
import pandas as pd

from qrpie.math_utils import TRADING_DAYS


@dataclass(frozen=True)
class AssetSpec:
    ticker: str
    name: str
    starting_price: float
    annual_drift: float
    annual_volatility: float


@dataclass(frozen=True)
class SimulationConfig:
    assets: tuple[AssetSpec, ...]
    correlation: tuple[tuple[float, ...], ...]
    trading_days: int = 1008
    seed: int = 7
    start_date: date = date(2022, 1, 3)


@dataclass(frozen=True)
class MarketData:
    assets: tuple[str, ...]
    dates: tuple[str, ...]
    prices: tuple[tuple[float, ...], ...]

    def to_frame(self) -> pd.DataFrame:
        index = pd.to_datetime(list(self.dates))
        return pd.DataFrame(self.prices, columns=self.assets, index=index)

    @classmethod
    def from_frame(cls, prices: pd.DataFrame) -> "MarketData":
        clean = prices.sort_index().astype(float)
        return cls(
            assets=tuple(str(column) for column in clean.columns),
            dates=tuple(index.date().isoformat() for index in clean.index),
            prices=tuple(
                tuple(round(float(value), 4) for value in row)
                for row in clean.to_numpy()
            ),
        )

    def slice(self, start: int = 0, stop: int | None = None) -> "MarketData":
        return MarketData(
            assets=self.assets,
            dates=self.dates[start:stop],
            prices=self.prices[start:stop],
        )

    def latest_prices(self) -> dict[str, float]:
        if not self.prices:
            return {asset: 0.0 for asset in self.assets}
        latest = self.prices[-1]
        return {asset: latest[index] for index, asset in enumerate(self.assets)}

    def series(self, asset: str) -> list[float]:
        return self.to_frame()[asset].astype(float).tolist()

    def log_return_matrix(self) -> list[list[float]]:
        frame = self.to_frame()
        returns = np.log(frame / frame.shift(1)).dropna()
        return returns.astype(float).values.tolist()

    def simple_return_matrix(self) -> list[list[float]]:
        return self.to_frame().pct_change().dropna().fillna(0.0).values.tolist()


def default_asset_universe() -> SimulationConfig:
    assets = (
        AssetSpec("US_EQ", "US Equity", 100.0, 0.085, 0.185),
        AssetSpec("INTL_EQ", "International Equity", 95.0, 0.070, 0.205),
        AssetSpec("GOVT_BD", "Government Bonds", 100.0, 0.035, 0.060),
        AssetSpec("CREDIT", "Investment Grade Credit", 100.0, 0.047, 0.090),
        AssetSpec("COMDTY", "Commodities", 80.0, 0.055, 0.240),
    )
    correlation = (
        (1.00, 0.76, -0.18, 0.28, 0.32),
        (0.76, 1.00, -0.12, 0.33, 0.39),
        (-0.18, -0.12, 1.00, 0.31, -0.05),
        (0.28, 0.33, 0.31, 1.00, 0.18),
        (0.32, 0.39, -0.05, 0.18, 1.00),
    )
    return SimulationConfig(assets=assets, correlation=correlation)


def business_dates(start: date, periods: int) -> tuple[str, ...]:
    output: list[str] = []
    current = start
    while len(output) < periods:
        if current.weekday() < 5:
            output.append(current.isoformat())
        current += timedelta(days=1)
    return tuple(output)


def generate_synthetic_market_data(config: SimulationConfig) -> MarketData:
    """Generate correlated geometric Brownian motion price paths."""

    rng = np.random.default_rng(config.seed)
    asset_count = len(config.assets)
    dt = 1.0 / TRADING_DAYS
    drift = np.array(
        [
            (asset.annual_drift - 0.5 * asset.annual_volatility**2) * dt
            for asset in config.assets
        ],
        dtype=float,
    )
    volatility = np.array(
        [asset.annual_volatility * math.sqrt(dt) for asset in config.assets],
        dtype=float,
    )
    correlation = np.array(config.correlation, dtype=float)
    shocks = rng.multivariate_normal(
        mean=np.zeros(asset_count),
        cov=correlation,
        size=max(config.trading_days - 1, 0),
    )
    log_increments = drift + shocks * volatility
    cumulative = np.vstack([np.zeros(asset_count), np.cumsum(log_increments, axis=0)])
    starting_prices = np.array([asset.starting_price for asset in config.assets], dtype=float)
    prices = starting_prices * np.exp(cumulative)

    index = pd.to_datetime(business_dates(config.start_date, config.trading_days))
    frame = pd.DataFrame(
        prices,
        columns=[asset.ticker for asset in config.assets],
        index=index,
    )
    return MarketData(
        assets=tuple(asset.ticker for asset in config.assets),
        dates=tuple(index.date.astype(str)),
        prices=tuple(
            tuple(round(float(value), 4) for value in row)
            for row in frame.to_numpy()
        ),
    )


def fit_ewma_volatility(
    market_data: MarketData,
    decay: float = 0.94,
    annualization: int = TRADING_DAYS,
) -> dict[str, float]:
    """Fit annualized EWMA volatility estimates by asset."""

    returns = np.log(market_data.to_frame() / market_data.to_frame().shift(1)).dropna()
    if returns.empty:
        return {asset: 0.0 for asset in market_data.assets}
    ewma_variance = returns.pow(2).ewm(alpha=1.0 - decay, adjust=False).mean().iloc[-1]
    return {
        asset: float(math.sqrt(max(ewma_variance[asset], 0.0) * annualization))
        for asset in market_data.assets
    }


def fit_realized_volatility(
    market_data: MarketData,
    annualization: int = TRADING_DAYS,
) -> dict[str, float]:
    returns = np.log(market_data.to_frame() / market_data.to_frame().shift(1)).dropna()
    volatility = returns.std(ddof=1).fillna(0.0) * math.sqrt(annualization)
    return {asset: float(volatility[asset]) for asset in market_data.assets}


def expected_annual_returns(market_data: MarketData) -> dict[str, float]:
    returns = np.log(market_data.to_frame() / market_data.to_frame().shift(1)).dropna()
    if returns.empty:
        return {asset: 0.0 for asset in market_data.assets}
    annualized = np.exp(returns.mean() * TRADING_DAYS) - 1.0
    return {asset: float(annualized[asset]) for asset in market_data.assets}
