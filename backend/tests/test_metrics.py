from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig, BacktestResult, Trade
from swquant.metrics import compute_metrics


def make_result(equity_values: np.ndarray) -> BacktestResult:
    dates = pd.bdate_range("2024-01-02", periods=len(equity_values))
    equity = pd.Series(equity_values, index=dates, name="equity")
    return BacktestResult(trades=(), daily_equity=equity)


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(min_value=5, max_value=120),
    drift=st.floats(min_value=-0.02, max_value=0.02),
    vol=st.floats(min_value=0.0, max_value=0.03),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_metrics_invariants(n: int, drift: float, vol: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    equity = 2_000_000.0 * np.cumprod(1.0 + rets)
    result = make_result(equity)
    config = BacktestConfig(capital=2_000_000.0)
    m = compute_metrics(result, config)

    assert m.max_drawdown <= 0.0, "最大回撤必须非正"
    assert m.max_underwater_days <= n, "水下天数不得超过总天数"
    assert -1.0 <= m.total_return, "总收益不得低于 -100%"
    assert m.n_days == n
    assert m.win_rate == 0.0 and m.n_trades == 0, "无交易时胜率应为 0"
    if m.max_drawdown == 0.0:
        assert m.calmar is None or m.calmar >= 0


def test_metrics_known_path() -> None:
    equity = np.array([2_000_000.0, 2_100_000.0, 1_900_000.0, 2_200_000.0])
    result = make_result(equity)
    config = BacktestConfig(capital=2_000_000.0)
    m = compute_metrics(result, config)
    assert m.total_return == 0.1
    assert abs(m.max_drawdown - (1.9 / 2.1 - 1.0)) < 1e-6
    trade = Trade(
        direction=1, lots=1,
        entry_time=pd.Timestamp("2024-01-02"), exit_time=pd.Timestamp("2024-01-03"),
        near_entry=100.0, far_entry=150.0, near_exit=101.0, far_exit=149.0,
        fees=0.0, pnl=200.0 * 300,
    )
    result_with_trades = BacktestResult(trades=(trade,), daily_equity=result.daily_equity)
    m2 = compute_metrics(result_with_trades, config)
    assert m2.n_trades == 1 and m2.win_rate == 1.0
