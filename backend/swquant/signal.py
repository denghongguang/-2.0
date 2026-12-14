from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalConfig:
    mean_window: int = 120
    sigma_window: int = 120
    residual_cap_sigma: float = 3.0


def spread_log_ratio(bars: pd.DataFrame, near: str, far: str) -> pd.Series:
    return np.log(bars[f"{far}_close"] / bars[f"{near}_close"])


def zscore_residual(spread: pd.Series, config: SignalConfig) -> pd.DataFrame:
    """残差 = 价差 − 滚动均值；σ 由「先截断、后平方」的残差计算，防大数漂移污染方差。

    截断上限 = residual_cap_sigma × 上一时点滚动σ（只用过去，不偷看未来）。
    """
    if len(spread) < config.mean_window + 2:
        raise ValueError(f"样本太短: {len(spread)} < mean_window {config.mean_window} + 2")
    rolling_mean = spread.rolling(config.mean_window).mean()
    resid = spread - rolling_mean
    raw_sigma = resid.rolling(config.sigma_window).std()
    cap = (config.residual_cap_sigma * raw_sigma.shift(1)).abs()
    resid_clipped = resid.clip(lower=-cap, upper=cap)
    sigma = np.sqrt((resid_clipped**2).rolling(config.sigma_window).mean())
    z = resid_clipped / sigma
    return pd.DataFrame({"spread": spread, "resid": resid, "sigma": sigma, "z": z})


def entry_exit_mask(
    signals: pd.DataFrame,
    entry_z: float,
    exit_z: float,
    trading_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """返回逐 bar 信号方向（+1/-1/0）。平仓条件：|z| 回落到 exit_z 以内。换月禁交易日由 trading_mask 提供。"""
    z = signals["z"]
    tradable = z.notna() if trading_mask is None else z.notna() & trading_mask
    direction = np.zeros(len(signals), dtype="int8")
    state = 0
    for i in range(len(signals)):
        if state != 0 and abs(z.iloc[i]) <= exit_z:
            state = 0
        if state == 0 and tradable.iloc[i]:
            if z.iloc[i] >= entry_z:
                state = -1
            elif z.iloc[i] <= -entry_z:
                state = 1
        direction[i] = state
    return pd.DataFrame({"z": z, "direction": direction})
