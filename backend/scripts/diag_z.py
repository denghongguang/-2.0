from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.calendar_spread import SpreadParams
from swquant.config import load_settings
from swquant.instruments import IF
from swquant.pair import build_pair_chain
from swquant.signal import SignalConfig, zscore_residual
from swquant.vn_spread_strategy import SpreadZStrategy


class FakeBar:
    def __init__(self, close_price: float) -> None:
        self.close_price = close_price


def vn_z_series(spread: pd.Series, mw: int, sw: int, cap_sigma: float) -> pd.Series:
    strat = SpreadZStrategy(None, "diag", "X.LOCAL", {
        "entry_z": 1.5, "exit_z": 0.4,
        "mean_window": mw, "sigma_window": sw, "cap_sigma": cap_sigma, "lots": 1,
    })
    zs: list[float] = []
    for v in spread:
        strat.on_bar(FakeBar(float(v)))
        zs.append(strat.z_value)
    return pd.Series(zs, index=spread.index)


def main() -> int:
    settings = load_settings()
    chain = build_pair_chain(settings, "IF")
    bars = chain.bars
    spread = bars["far_close"] - bars["near_close"]

    params = SpreadParams()
    self_signals = zscore_residual(spread, SignalConfig(
        mean_window=params.mean_window,
        sigma_window=params.sigma_window,
        residual_cap_sigma=params.residual_cap_sigma,
    ))
    vn_signals = vn_z_series(spread, params.mean_window, params.sigma_window, params.residual_cap_sigma)

    self_z = self_signals["z"].dropna()
    vn_z = vn_signals.dropna()
    common = self_z.index.intersection(vn_z.index)
    a = self_z.loc[common]
    b = vn_z.loc[common]
    report = {
        "n_common": int(len(common)),
        "corr": round(float(a.corr(b)), 6),
        "max_abs_diff": round(float((a - b).abs().max()), 6),
        "mean_abs_diff": round(float((a - b).abs().mean()), 6),
        "self_first_valid": str(self_z.index[0]),
        "vn_first_valid": str(vn_z.index[0]),
        "self_z_mean": round(float(self_z.mean()), 4),
        "vn_z_mean": round(float(vn_z.mean()), 4),
    }
    print(pd.DataFrame([report]).to_string(index=False))

    diffs = (a - b).abs()
    worst = diffs.nlargest(5).index
    print("\n最大差异处:")
    for idx in worst:
        print(f"  {idx} self={self_z.loc[idx]:.4f} vn={vn_z.loc[idx]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
