from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.config import load_settings
from swquant.pair import PairChain, build_pair_chain, trading_mask
from swquant.signal import SignalConfig, entry_exit_mask, zscore_residual


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("variety", choices=["IF", "IH", "IC", "IM"])
    args = parser.parse_args()

    settings = load_settings()
    chain: PairChain = build_pair_chain(settings, args.variety)
    bars = chain.bars
    spread = np.log(bars["far_close"] / bars["near_close"])
    signals = zscore_residual(spread, SignalConfig())

    days = pd.DatetimeIndex(sorted(bars["trading_date"].unique()))
    mask = trading_mask(chain, days)
    trades = entry_exit_mask(signals, entry_z=1.5, exit_z=0.4, trading_mask=mask)

    n_entries = int(((trades["direction"] != 0) & (trades["direction"].shift(1) == 0)).sum())
    valid = signals.dropna(subset=["z"])

    report = {
        "variety": args.variety,
        "pairs": len(chain.transition_dates) + 1,
        "transition_dates": [str(t.date()) for t in chain.transition_dates],
        "bars": len(bars),
        "bars_per_day_mean": round(len(bars) / bars["trading_date"].nunique(), 3),
        "day_start": str(bars["trading_date"].iloc[0].date()),
        "day_end": str(bars["trading_date"].iloc[-1].date()),
        "z_mean": round(valid["z"].mean(), 4),
        "z_std": round(valid["z"].std(), 4),
        "z_min": round(valid["z"].min(), 3),
        "z_max": round(valid["z"].max(), 3),
        "frac_abs_z_gt_1p5": round((valid["z"].abs() > 1.5).mean(), 4),
        "frac_abs_z_gt_2": round((valid["z"].abs() > 2).mean(), 4),
        "entries_at_1p5_exit_0p4": n_entries,
    }
    settings.artifacts.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts / f"preview_chain_{args.variety}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
