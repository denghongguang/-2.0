from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import IF
from swquant.signal import SignalConfig, zscore_residual


def main() -> int:
    settings = load_settings()
    run = run_calendar_spread(settings, "IF", IF, SpreadParams(), BacktestConfig())
    bars = run.chain.bars

    print(f"bars: {len(bars)}  unique datetime_end: {bars['datetime_end'].nunique()}")
    print(f"unique trading_date: {bars['trading_date'].nunique()}")
    dup = bars["datetime_end"].value_counts()
    print(f"datetime_end 重复值个数: {(dup > 1).sum()}  最大重复: {dup.max()}")
    print("重复示例:")
    for dt in dup[dup > 1].head(5).index:
        rows = bars[bars["datetime_end"] == dt][["datetime_end", "near_close", "far_close", "volume_near"]]
        print(rows.to_string())

    spread = bars["far_close"] - bars["near_close"]
    sig = zscore_residual(spread, SignalConfig(mean_window=120, sigma_window=120, residual_cap_sigma=3.0))
    z = sig["z"].to_numpy()

    # 复刻 vn 策略 z（新版：每元素用自己时点的 cap 截断，shifted 不影响），逐位置比较
    OFFSET = 10000.0
    s = (spread + OFFSET).to_numpy()
    mw, sw_, cap_k = 120, 120, 3.0
    vn_z = np.full(len(s), np.nan)
    raw_resids: list[float] = []
    clips: list[float] = []
    for j in range(len(s)):
        if j + 1 < mw:
            continue
        resid = s[j] - float(np.mean(s[j + 1 - mw:j + 1]))
        cap = cap_k * float(np.std(raw_resids[-sw_:], ddof=1)) if len(raw_resids) >= sw_ else None
        clipped = float(np.clip(resid, -cap, cap)) if cap is not None else resid
        raw_resids.append(resid)
        clips.append(clipped)
        window = clips[-sw_:]
        if len(window) == sw_:
            sigma = float(np.sqrt(np.mean(np.square(window))))
            if sigma > 0:
                vn_z[j] = clipped / sigma

    ok = np.isfinite(z) & np.isfinite(vn_z)
    dz = np.abs(z[ok] - vn_z[ok])
    print(f"\nself z 首个有效位置: {np.isfinite(z).argmax()}  vn z 首个有效位置: {np.isfinite(vn_z).argmax()}")
    print(f"位置对齐比较 bar 数: {ok.sum()}  (self 有效: {np.isfinite(z).sum()}, vn 有效: {np.isfinite(vn_z).sum()})")
    print(f"mean|dz|: {dz.mean():.6f}  max|dz|: {dz.max():.6f}")
    near = dz[np.abs(z[ok]) > 1.4]
    print(f"|z|>1.4 区域 mean|dz|: {near.mean():.6f}")
    idx = np.where(ok)[0]
    worst = np.argsort(-dz)[:10]
    print("最大偏差 top10（位置=chain.bars 行号）:")
    for w in worst:
        j = idx[w]
        print(f"  行{j}  {bars['datetime_end'].iloc[j]}  self_z={z[j]:.4f}  vn_z={vn_z[j]:.4f}  dz={dz[w]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
