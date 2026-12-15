from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig, BacktestResult
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import COMMODITY_SPECS, IC, IF, IH, IM, InstrumentSpec
from swquant.metrics import Metrics, compute_metrics

VARIETY_SPEC: dict[str, InstrumentSpec] = {
    "IF": IF, "IH": IH, "IC": IC, "IM": IM, **COMMODITY_SPECS,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("variety", choices=list(VARIETY_SPEC))
    parser.add_argument("--entry-z", type=float, default=1.5)
    parser.add_argument("--exit-z", type=float, default=0.4)
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--slippage-ticks", type=float, default=1.0)
    parser.add_argument("--max-volume-pct", type=float, default=0.10)
    args = parser.parse_args()

    settings = load_settings()
    spec = VARIETY_SPEC[args.variety]
    params = SpreadParams(entry_z=args.entry_z, exit_z=args.exit_z)
    config = BacktestConfig(lots=args.lots, slippage_ticks=args.slippage_ticks, max_volume_pct=args.max_volume_pct)
    run = run_calendar_spread(settings, args.variety, spec, params, config)
    metrics: Metrics = compute_metrics(run.result, config)

    trades_df = pd.DataFrame([{
        "direction": t.direction, "lots": t.lots,
        "entry_time": t.entry_time, "exit_time": t.exit_time,
        "near_entry": t.near_entry, "far_entry": t.far_entry,
        "near_exit": t.near_exit, "far_exit": t.far_exit,
        "fees": round(t.fees, 2), "pnl": round(t.pnl, 2),
    } for t in run.result.trades])

    settings.artifacts.mkdir(parents=True, exist_ok=True)
    trades_path = settings.artifacts / f"trades_{args.variety}.csv"
    equity_path = settings.artifacts / f"equity_{args.variety}.csv"
    trades_df.to_csv(trades_path, index=False, encoding="utf-8-sig")
    run.result.daily_equity.to_csv(equity_path, encoding="utf-8-sig")

    report = {
        "variety": args.variety,
        "params": {
            "entry_z": params.entry_z, "exit_z": params.exit_z,
            "lots": config.lots, "slippage_ticks": config.slippage_ticks,
            "max_volume_pct": config.max_volume_pct, "fee_rate": spec.fee_rate,
            "margin_rate": spec.margin_rate, "capital": config.capital,
        },
        "metrics": metrics.as_dict(),
        "outputs": {"trades": str(trades_path), "equity": str(equity_path)},
    }
    report_path = settings.artifacts / f"backtest_{args.variety}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
