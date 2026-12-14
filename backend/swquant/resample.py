from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BarConfig:
    amount_window_days: int = 20
    min_days: int = 10


def proxy_amount(df: pd.DataFrame) -> pd.Series:
    """成交额代理 = bar均价 × 成交量（数据源无 amount 字段，口径写入报告）"""
    avg_price = df[["open", "high", "low", "close"]].mean(axis=1)
    return (avg_price * df["volume"]).astype("float64")


def build_amount_bars(
    df: pd.DataFrame,
    ohlc_bases: tuple[str, ...],
    amount_column: str,
    config: BarConfig,
    sum_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """按成交额切 bar：当日累计成交额 ≥ 20日日均成交额即收 bar，当日最后一根强制收 bar。

    df 需含 datetime（上海时区）、amount_column 及每个 ohlc_base 的
    {base}_open/_high/_low/_close 四列；跨合约配对时两合约共用同一 amount 切分，保证 bar 对齐。
    sum_columns 中的列按 bar 求和（如成交量）。
    """
    required = {"datetime", amount_column, *sum_columns}
    for base in ohlc_bases:
        required |= {f"{base}_open", f"{base}_high", f"{base}_low", f"{base}_close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少列: {sorted(missing)}")

    work = df[list(required)].copy()
    work["trading_date"] = work["datetime"].dt.date

    daily_total = work.groupby("trading_date")[amount_column].sum()
    daily_threshold = daily_total.rolling(config.amount_window_days, min_periods=config.min_days).mean()
    threshold_map = daily_threshold.to_dict()

    date_arr = work["trading_date"].to_numpy()
    amount_arr = work[amount_column].to_numpy(dtype="float64")

    bar_ids = np.zeros(len(work), dtype="int64")
    bar_id = 0
    cum = 0.0
    for i in range(len(work)):
        if i > 0 and date_arr[i] != date_arr[i - 1]:
            cum = 0.0
            bar_id += 1
        cum += amount_arr[i]
        bar_ids[i] = bar_id
        last_of_day = i + 1 == len(work) or date_arr[i + 1] != date_arr[i]
        if not last_of_day:
            thresh = threshold_map.get(date_arr[i], np.nan)
            if np.isfinite(thresh) and cum >= thresh:
                bar_id += 1
                cum = 0.0

    work["bar_id"] = bar_ids
    grouped = work.groupby("bar_id", sort=True)
    agg = {
        "datetime_start": ("datetime", "first"),
        "datetime_end": ("datetime", "last"),
        "n_minutes": ("datetime", "size"),
        "amount": (amount_column, "sum"),
    }
    for base in ohlc_bases:
        agg[f"{base}_open"] = (f"{base}_open", "first")
        agg[f"{base}_high"] = (f"{base}_high", "max")
        agg[f"{base}_low"] = (f"{base}_low", "min")
        agg[f"{base}_close"] = (f"{base}_close", "last")
    for col in sum_columns:
        agg[col] = (col, "sum")
    out = grouped.agg(**agg).reset_index(drop=True)
    return out
