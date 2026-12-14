from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from swquant.backtest import BacktestResult, BacktestConfig

TRADING_DAYS_PER_YEAR = 243


@dataclass(frozen=True)
class Metrics:
    total_return: float
    annual_return: float
    max_drawdown: float
    calmar: float
    max_underwater_days: int
    win_rate: float
    profit_ratio: float
    sharpe: float
    t_stat: float
    n_trades: int
    n_days: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_metrics(result: BacktestResult, config: BacktestConfig) -> Metrics:
    equity = result.daily_equity
    if len(equity) < 2:
        raise ValueError(f"权益序列太短: {len(equity)}")

    total_return = float(equity.iloc[-1] / config.capital - 1.0)
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    annual_return = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else -1.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_drawdown = float(drawdown.min())

    underwater = drawdown < 0
    longest = 0
    current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    max_underwater_days = int(longest)

    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else math.inf if annual_return > 0 else 0.0

    daily_ret = equity.pct_change().dropna()
    if daily_ret.std(ddof=1) > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        t_stat = float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(len(daily_ret)))
    else:
        sharpe = t_stat = 0.0

    pnls = np.array([t.pnl for t in result.trades], dtype="float64")
    if len(pnls) > 0:
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        win_rate = float(len(wins) / len(pnls))
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
        profit_ratio = avg_win / avg_loss if avg_loss > 0 else math.inf if avg_win > 0 else 0.0
    else:
        win_rate = profit_ratio = 0.0

    return Metrics(
        total_return=round(total_return, 6),
        annual_return=round(annual_return, 6),
        max_drawdown=round(max_drawdown, 6),
        calmar=round(calmar, 4) if math.isfinite(calmar) else None,
        max_underwater_days=max_underwater_days,
        win_rate=round(win_rate, 4),
        profit_ratio=round(profit_ratio, 4) if math.isfinite(profit_ratio) else None,
        sharpe=round(sharpe, 4),
        t_stat=round(t_stat, 4),
        n_trades=len(result.trades),
        n_days=len(equity),
    )
