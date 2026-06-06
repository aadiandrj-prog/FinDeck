"""Event-driven backtesting layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from qrpie.data_simulation import MarketData
from qrpie.math_utils import normalize_weights, simple_returns


@dataclass(frozen=True)
class DataEvent:
    date: str
    prices: dict[str, float]
    event_type: str = field(default="DATA", init=False)


@dataclass(frozen=True)
class SignalEvent:
    date: str
    target_weights: dict[str, float]
    event_type: str = field(default="SIGNAL", init=False)


@dataclass(frozen=True)
class OrderEvent:
    date: str
    asset: str
    quantity: float
    reference_price: float
    event_type: str = field(default="ORDER", init=False)


@dataclass(frozen=True)
class FillEvent:
    date: str
    asset: str
    quantity: float
    fill_price: float
    commission: float
    event_type: str = field(default="FILL", init=False)


@dataclass(frozen=True)
class Trade:
    date: str
    asset: str
    side: str
    quantity: float
    price: float
    notional: float
    commission: float


@dataclass(frozen=True)
class PortfolioSnapshot:
    date: str
    equity: float
    cash: float
    positions: dict[str, float]
    weights: dict[str, float]
    turnover: float


@dataclass(frozen=True)
class BacktestResult:
    snapshots: tuple[PortfolioSnapshot, ...]
    trades: tuple[Trade, ...]
    starting_capital: float

    @property
    def final_equity(self) -> float:
        return self.snapshots[-1].equity if self.snapshots else self.starting_capital

    @property
    def total_return(self) -> float:
        if self.starting_capital <= 0.0:
            return 0.0
        return (self.final_equity / self.starting_capital) - 1.0

    def equity_curve(self) -> list[float]:
        return [snapshot.equity for snapshot in self.snapshots]

    def daily_returns(self) -> list[float]:
        return simple_returns(self.equity_curve())


class TargetWeightStrategy:
    """Emits target-weight signals on schedule or when drift is too large."""

    def __init__(
        self,
        target_weights: dict[str, float],
        rebalance_days: int = 21,
        drift_threshold: float = 0.05,
        investable_fraction: float = 0.995,
    ) -> None:
        if rebalance_days <= 0:
            raise ValueError("rebalance_days must be positive.")
        self._target_weights = normalize_weights(target_weights)
        self._rebalance_days = rebalance_days
        self._drift_threshold = drift_threshold
        self._investable_fraction = investable_fraction
        self._last_rebalance_index: int | None = None

    def on_data(
        self,
        index: int,
        event: DataEvent,
        portfolio: "Portfolio",
    ) -> SignalEvent | None:
        should_rebalance = self._last_rebalance_index is None
        if self._last_rebalance_index is not None:
            should_rebalance = index - self._last_rebalance_index >= self._rebalance_days

        current = portfolio.current_weights(event.prices)
        for asset, target in self._target_weights.items():
            if abs(current.get(asset, 0.0) - target) >= self._drift_threshold:
                should_rebalance = True
                break

        if not should_rebalance:
            return None

        self._last_rebalance_index = index
        scaled_target = {
            asset: weight * self._investable_fraction
            for asset, weight in self._target_weights.items()
        }
        return SignalEvent(date=event.date, target_weights=scaled_target)


class Portfolio:
    def __init__(
        self,
        assets: Iterable[str],
        starting_capital: float,
        commission_bps: float = 1.0,
        slippage_bps: float = 0.5,
        min_trade_value: float = 100.0,
    ) -> None:
        self.assets = tuple(assets)
        self.cash = starting_capital
        self.positions = {asset: 0.0 for asset in self.assets}
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self.min_trade_value = min_trade_value

    def value(self, prices: dict[str, float]) -> float:
        holdings = sum(self.positions[asset] * prices[asset] for asset in self.assets)
        return self.cash + holdings

    def current_weights(self, prices: dict[str, float]) -> dict[str, float]:
        equity = self.value(prices)
        if equity <= 0.0:
            return {asset: 0.0 for asset in self.assets}
        return {
            asset: (self.positions[asset] * prices[asset]) / equity
            for asset in self.assets
        }

    def generate_orders(self, signal: SignalEvent, prices: dict[str, float]) -> list[OrderEvent]:
        equity = self.value(prices)
        orders: list[OrderEvent] = []
        for asset in self.assets:
            price = prices[asset]
            target_value = equity * signal.target_weights.get(asset, 0.0)
            current_value = self.positions[asset] * price
            delta_value = target_value - current_value
            if abs(delta_value) < self.min_trade_value or price <= 0.0:
                continue
            orders.append(
                OrderEvent(
                    date=signal.date,
                    asset=asset,
                    quantity=delta_value / price,
                    reference_price=price,
                )
            )
        return orders

    def execute_order(self, order: OrderEvent) -> FillEvent:
        side_multiplier = 1.0 if order.quantity >= 0.0 else -1.0
        fill_price = order.reference_price * (
            1.0 + side_multiplier * self.slippage_bps / 10000.0
        )
        notional = order.quantity * fill_price
        commission = abs(notional) * self.commission_bps / 10000.0
        self.cash -= notional + commission
        self.positions[order.asset] += order.quantity
        return FillEvent(
            date=order.date,
            asset=order.asset,
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
        )


class EventDrivenBacktester:
    def __init__(
        self,
        starting_capital: float = 1_000_000.0,
        commission_bps: float = 1.0,
        slippage_bps: float = 0.5,
    ) -> None:
        self.starting_capital = starting_capital
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps

    def run(self, market_data: MarketData, strategy: TargetWeightStrategy) -> BacktestResult:
        portfolio = Portfolio(
            market_data.assets,
            self.starting_capital,
            commission_bps=self.commission_bps,
            slippage_bps=self.slippage_bps,
        )
        snapshots: list[PortfolioSnapshot] = []
        trades: list[Trade] = []

        for index, (date, row) in enumerate(zip(market_data.dates, market_data.prices)):
            prices = {asset: row[position] for position, asset in enumerate(market_data.assets)}
            data_event = DataEvent(date=date, prices=prices)
            signal = strategy.on_data(index, data_event, portfolio)
            turnover = 0.0

            if signal is not None:
                orders = portfolio.generate_orders(signal, prices)
                for order in orders:
                    fill = portfolio.execute_order(order)
                    notional = fill.quantity * fill.fill_price
                    turnover += abs(notional)
                    trades.append(
                        Trade(
                            date=fill.date,
                            asset=fill.asset,
                            side="BUY" if fill.quantity >= 0.0 else "SELL",
                            quantity=abs(fill.quantity),
                            price=fill.fill_price,
                            notional=abs(notional),
                            commission=fill.commission,
                        )
                    )

            equity = portfolio.value(prices)
            snapshots.append(
                PortfolioSnapshot(
                    date=date,
                    equity=equity,
                    cash=portfolio.cash,
                    positions=dict(portfolio.positions),
                    weights=portfolio.current_weights(prices),
                    turnover=turnover,
                )
            )

        return BacktestResult(
            snapshots=tuple(snapshots),
            trades=tuple(trades),
            starting_capital=self.starting_capital,
        )
