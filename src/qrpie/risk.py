"""Risk and analytics layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from qrpie.backtester import BacktestResult
from qrpie.math_utils import TRADING_DAYS, annualized_return, drawdown_series


@dataclass(frozen=True)
class RiskReport:
    starting_capital: float
    final_equity: float
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    historical_var_95: float
    historical_cvar_95: float
    parametric_var_95: float
    win_rate: float
    best_day: float
    worst_day: float
    trailing_30d_volatility: float
    observations: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def historical_var_cvar(returns: list[float], confidence: float = 0.95) -> tuple[float, float]:
    if not returns:
        return 0.0, 0.0
    series = pd.Series(returns, dtype=float).dropna()
    if series.empty:
        return 0.0, 0.0
    tail_probability = 1.0 - confidence
    threshold = float(series.quantile(tail_probability, interpolation="linear"))
    tail = series[series <= threshold]
    var_value = max(-threshold, 0.0)
    cvar_value = max(float(-tail.mean()), 0.0) if not tail.empty else var_value
    return var_value, cvar_value


def parametric_var(returns: list[float], confidence: float = 0.95) -> float:
    if not returns:
        return 0.0
    series = pd.Series(returns, dtype=float).dropna()
    if series.empty:
        return 0.0
    z_score = float(norm.ppf(confidence))
    daily_mean = float(series.mean())
    daily_volatility = float(series.std(ddof=1))
    return max(-(daily_mean - z_score * daily_volatility), 0.0)


def backtest_frame(result: BacktestResult) -> pd.DataFrame:
    rows = [
        {
            "date": pd.to_datetime(snapshot.date),
            "equity": snapshot.equity,
            "cash": snapshot.cash,
            "turnover": snapshot.turnover,
        }
        for snapshot in result.snapshots
    ]
    if not rows:
        return pd.DataFrame(columns=["equity", "cash", "turnover", "return", "drawdown"])
    frame = pd.DataFrame(rows).set_index("date").sort_index()
    frame["return"] = frame["equity"].pct_change().fillna(0.0)
    peak = frame["equity"].cummax()
    frame["drawdown"] = (frame["equity"] / peak - 1.0).fillna(0.0)
    return frame


def calculate_risk_report(
    result: BacktestResult,
    risk_free_rate: float = 0.02,
) -> RiskReport:
    frame = backtest_frame(result)
    equity = frame["equity"]
    returns = frame["return"].iloc[1:]
    final_equity = result.final_equity
    periods = max(len(frame) - 1, 0)

    annual_return = annualized_return(result.starting_capital, final_equity, periods)
    volatility = float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS)) if not returns.empty else 0.0
    excess_return = annual_return - risk_free_rate
    sharpe = excess_return / volatility if volatility > 0.0 else 0.0

    downside = returns[returns < 0.0]
    downside_volatility = (
        float(downside.std(ddof=1) * math.sqrt(TRADING_DAYS)) if not downside.empty else 0.0
    )
    sortino = excess_return / downside_volatility if downside_volatility > 0.0 else 0.0
    returns_list = returns.astype(float).tolist()
    var_95, cvar_95 = historical_var_cvar(returns_list)
    trailing = returns.tail(30)

    return RiskReport(
        starting_capital=result.starting_capital,
        final_equity=final_equity,
        total_return=result.total_return,
        annualized_return=annual_return,
        annualized_volatility=volatility,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=float(frame["drawdown"].min()) if not frame.empty else 0.0,
        historical_var_95=var_95,
        historical_cvar_95=cvar_95,
        parametric_var_95=parametric_var(returns_list),
        win_rate=float((returns > 0.0).mean()) if not returns.empty else 0.0,
        best_day=float(returns.max()) if not returns.empty else 0.0,
        worst_day=float(returns.min()) if not returns.empty else 0.0,
        trailing_30d_volatility=float(trailing.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(trailing) > 1
        else 0.0,
        observations=int(len(returns)),
    )


def analytics_payload(result: BacktestResult) -> dict[str, list[dict[str, float | str]]]:
    frame = backtest_frame(result)

    equity = []
    for timestamp, row in frame.iterrows():
        equity.append(
            {
                "date": timestamp.date().isoformat(),
                "equity": float(row["equity"]),
                "cash": float(row["cash"]),
                "turnover": float(row["turnover"]),
                "drawdown": float(row["drawdown"]),
                "return": float(row["return"]),
            }
        )

    trades = [
        {
            "date": trade.date,
            "asset": trade.asset,
            "side": trade.side,
            "quantity": trade.quantity,
            "price": trade.price,
            "notional": trade.notional,
            "commission": trade.commission,
        }
        for trade in result.trades
    ]

    return {"equity": equity, "trades": trades}
