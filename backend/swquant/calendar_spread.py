from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from swquant.backtest import BacktestConfig, BacktestResult, run_backtest
from swquant.config import Settings
from swquant.instruments import InstrumentSpec
from swquant.pair import PairChain, build_pair_chain, trading_mask
from swquant.signal import SignalConfig, entry_exit_mask, zscore_residual


@dataclass(frozen=True)
class SpreadParams:
    entry_z: float = 1.5
    exit_z: float = 0.4
    mean_window: int = 120
    sigma_window: int = 120
    residual_cap_sigma: float = 3.0


@dataclass(frozen=True)
class SpreadRun:
    chain: PairChain
    result: BacktestResult


def run_calendar_spread(
    settings: Settings,
    variety: str,
    spec: InstrumentSpec,
    params: SpreadParams,
    config: BacktestConfig,
) -> SpreadRun:
    chain = build_pair_chain(settings, variety)
    bars = chain.bars
    # 价差 = 绝对价差（远月 − 近月）。与 vn.py 对账工位的虚拟价差合约保持同一序列，
    # 保证虚拟合约盈亏 ≡ 两腿盈亏；z 在窗口内标准化，可吸收价差水平的长期漂移。
    spread = bars["far_close"] - bars["near_close"]
    signal_config = SignalConfig(
        mean_window=params.mean_window,
        sigma_window=params.sigma_window,
        residual_cap_sigma=params.residual_cap_sigma,
    )
    signals = zscore_residual(spread, signal_config)
    days = pd.DatetimeIndex(sorted(bars["trading_date"].unique()))
    mask = trading_mask(chain, days)
    directed = entry_exit_mask(signals, entry_z=params.entry_z, exit_z=params.exit_z, trading_mask=mask)
    result = run_backtest(bars, directed["direction"], spec, config)
    return SpreadRun(chain=chain, result=result)
