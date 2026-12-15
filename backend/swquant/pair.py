from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from swquant.config import Settings
from swquant.instruments import COMMODITY_SPECS
from swquant.loader import load_contract_1min, load_contract_5min
from swquant.resample import BarConfig, build_amount_bars

MONTH_FILE_RE = re.compile(r"^(IF|IH|IC|IM)(\d{6})$")
COMMODITY_FILE_RE = re.compile(r"^([a-z]{1,2})(\d{4})$")  # 商品文件名：品种字母 + YYMM，如 c2601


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


def list_commodity_contract_months(data_dir: Path, variety: str) -> list[str]:
    months: list[tuple[int, int, str]] = []
    for path in data_dir.glob(f"{variety}*.parquet"):
        m = COMMODITY_FILE_RE.match(path.stem)
        if m:
            yymm = m.group(2)
            months.append((2000 + int(yymm[:2]), int(yymm[2:]), yymm))
    return [code for _, _, code in sorted(months)]


def _pair_bars(
    near_path: Path,
    far_path: Path,
    bar_config: BarConfig,
    loader=load_contract_1min,
) -> pd.DataFrame:
    near_df = loader(near_path)
    far_df = loader(far_path)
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


def build_commodity_pair_chain(
    settings: Settings,
    variety: str,
    bar_config: BarConfig | None = None,
) -> PairChain:
    """商品相邻月份配对链：与股指同一套配对/成额bar逻辑，数据源换 5min、目录按交易所。

    注意：玉米（c）无夜盘，datetime.normalize() 即交易日；有夜盘品种需改用 trading_day 列。
    """
    spec = COMMODITY_SPECS.get(variety)
    if spec is None or not spec.exchange:
        raise ValueError(f"{variety} 不是已登记的商品品种")
    data_dir = settings.commodity_5min / spec.exchange
    months = list_commodity_contract_months(data_dir, variety)
    if len(months) < 2:
        raise ValueError(f"{variety} 可用月份不足: {months}")

    config = bar_config or BarConfig()
    frames: list[pd.DataFrame] = []
    transitions: list[pd.Timestamp] = []
    for i in range(len(months) - 1):
        bars = _pair_bars(data_dir / f"{variety}{months[i]}.parquet",
                          data_dir / f"{variety}{months[i + 1]}.parquet",
                          config, loader=load_contract_5min)
        if bars.empty:
            continue
        if frames:
            transitions.append(pd.Timestamp(bars["trading_date"].iloc[0]))
        frames.append(bars)
    if not frames:
        raise ValueError(f"{variety} 配对链为空")

    all_bars = pd.concat(frames, ignore_index=True)
    drop_dates = set(transitions)
    chain = all_bars[~all_bars["trading_date"].isin(drop_dates)].reset_index(drop=True)
    unique_transitions = tuple(sorted(set(transitions)))
    return PairChain(bars=chain, transition_dates=unique_transitions)


def build_pair_chain_for(settings: Settings, variety: str, bar_config: BarConfig | None = None) -> PairChain:
    """按品种路由：已登记商品品种走商品链，其余走股指链。"""
    if variety in COMMODITY_SPECS:
        return build_commodity_pair_chain(settings, variety, bar_config)
    return build_pair_chain(settings, variety, bar_config)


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
