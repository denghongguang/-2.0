from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_1MIN_COLUMNS: tuple[str, ...] = ("datetime", "open", "high", "low", "close", "volume")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def load_contract_1min(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_1MIN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少必需列: {missing}")
    df = df[list(REQUIRED_1MIN_COLUMNS)].copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert("Asia/Shanghai")
    df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return df


def load_contract_5min(path: Path) -> pd.DataFrame:
    """商品 5min 线（天勤导出）：datetime 为 naive 北京时间，直接本地化到上海时区，不做 8 小时平移。"""
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_1MIN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少必需列: {missing}")
    df = df[list(REQUIRED_1MIN_COLUMNS)].copy()
    dt = pd.to_datetime(df["datetime"])
    df["datetime"] = dt.dt.tz_localize("Asia/Shanghai") if dt.dt.tz is None else dt.dt.tz_convert("Asia/Shanghai")
    df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return df
