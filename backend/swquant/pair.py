from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from swquant.config import Settings
from swquant.loader import load_contract_1min
from swquant.resample import BarConfig, build_amount_bars

MONTH_FILE_RE = re.compile(r"^(IF|IH|IC|IM)(\d{6})$")


@dataclass(frozen=True)
class PairChain:
    bars: pd.DataFrame
    transition_dates: tuple[pd.Timestamp, ...]


def list_index_contract_months(index_1min: Path, variety: str) -> list[str]:
    months: list[tuple[int, str]] = []
    for path in index_1min.glob(f"{variety}*.parquet"):
        m = MONTH_FILE_RE.match(path.stem)
        if m:
            months.append((int(m.group(2)), m.group(2)))
    return [code for _, code in sorted(months)]


def _pair_bars(
    near_path: Path,
    far_path: Path,
    bar_config: BarConfig,
) -> pd.DataFrame:
    near_df = load_contract_1min(near_path)
    far_df = load_contract_1min(far_path)
    joined = near_df.merge(far_df, on="datetime", how="inner", suffixes=("_near", "_far"))
    joined = joined.rename(
        columns={f"{c}_near": f"near_{c}" for c in ("open", "high", "low", "close")}
        | {f"{c}_far": f"far_{c}" for c in ("open", "high", "low", "close")}
    )
    avg_near = joined[["near_open", "near_high", "near_low", "near_close"]].mean(axis=1)
    avg_far = joined[["far_open", "far_high", "far_low", "far_close"]].mean(axis=1)
    joined["amount"] = avg_near * joined["volume_near"] + avg_far * joined["volume_far"]

    bars = build_amount_bars(
        joined,
        ohlc_bases=("near", "far"),
        amount_column="amount",
        config=bar_config,
        sum_columns=("volume_near", "volume_far"),
    )
    bars["trading_date"] = bars["datetime_end"].dt.normalize()
    return bars


def build_pair_chain(
    settings: Settings,
    variety: str,
    bar_config: BarConfig | None = None,
) -> PairChain:
    """相邻月份合约串成连续配对链；每个换月日（新配对首个交易日）的 bar 剔除，数据不参与后续计算。"""
    config = bar_config or BarConfig()
    months = list_index_contract_months(settings.index_1min, variety)
    if len(months) < 2:
        raise ValueError(f"{variety} 可用月份不足: {months}")

    frames: list[pd.DataFrame] = []
    transitions: list[pd.Timestamp] = []
    for i in range(len(months) - 1):
        near_path = settings.index_1min / f"{variety}{months[i]}.parquet"
        far_path = settings.index_1min / f"{variety}{months[i + 1]}.parquet"
        bars = _pair_bars(near_path, far_path, config)
        if bars.empty:
            continue
        if frames:
            transitions.append(pd.Timestamp(bars["trading_date"].iloc[0]))
        frames.append(bars)

    all_bars = pd.concat(frames, ignore_index=True)
    drop_dates = set(transitions)
    chain = all_bars[~all_bars["trading_date"].isin(drop_dates)].reset_index(drop=True)
    unique_transitions = tuple(sorted(set(transitions)))
    return PairChain(bars=chain, transition_dates=unique_transitions)


def trading_mask(chain: PairChain, trading_days: pd.DatetimeIndex) -> pd.Series:
    """换月日的前一交易日也不交易；bar 自身已剔除换月日数据。"""
    forbidden = set()
    for t in chain.transition_dates:
        forbidden.add(t)
        idx = trading_days.searchsorted(t)
        if 0 < idx < len(trading_days):
            forbidden.add(trading_days[idx - 1])
    dates = pd.DatetimeIndex(chain.bars["trading_date"])
    return ~dates.isin(forbidden)
