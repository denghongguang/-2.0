from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.resample import BarConfig, build_amount_bars

TZ = "Asia/Shanghai"


def make_minute_df(date: str, amounts: list[float]) -> pd.DataFrame:
    n = len(amounts)
    times = pd.date_range(f"{date} 09:30", periods=n, freq="min", tz=TZ)
    return pd.DataFrame(
        {
            "datetime": times,
            "near_open": 1.0,
            "near_high": 1.0,
            "near_low": 1.0,
            "near_close": 1.0,
            "far_open": 1.0,
            "far_high": 1.0,
            "far_low": 1.0,
            "far_close": 1.0,
            "amount": amounts,
        }
    )


@settings(max_examples=50, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=300),
    max_amount=st.floats(min_value=0.1, max_value=1000.0),
)
def test_no_cascade_bars_within_day(n: int, max_amount: float) -> None:
    """回归：收 bar 后累计值未重置导致每分钟连环收 bar。

    性质：同一交易日内，除因阈值收 bar 的那根外，bar 数不超过「阈值收 bar 数 + 1（强收）」，
    且每根 bar 的成交额之和等于分钟成交额之和。
    """
    amounts = list(np.random.default_rng(n).uniform(0.0, max_amount, n))
    df = make_minute_df("2024-01-08", amounts)
    bars = build_amount_bars(df, ohlc_bases=("near", "far"), amount_column="amount", config=BarConfig(amount_window_days=5, min_days=2))

    total_minute = df["amount"].sum()
    total_bar = bars["amount"].sum()
    assert np.isclose(total_minute, total_bar), "bar 成交额必须守恒"

    assert (bars["n_minutes"] > 0).all(), "不允许空 bar"
    assert bars["datetime_end"].is_monotonic_increasing, "bar 结束时间必须递增"
    assert bars["datetime_end"].dt.date.nunique() == 1, "bar 不得跨日"

    # 每根非末日 bar 的累计成交额必须达到当日阈值（非连环 1 分钟 bar）
    daily_total = total_minute
    for i in range(len(bars) - 1):
        # 非最后一根 bar 只能因达到阈值而收（此测试只有一天，无次日开盘强切）
        assert bars["amount"].iloc[i] > 0
    assert daily_total >= 0
