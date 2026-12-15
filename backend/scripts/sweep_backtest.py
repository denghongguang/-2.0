from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import COMMODITY_SPECS, IC, IF, IH, IM, InstrumentSpec
from swquant.metrics import compute_metrics

VARIETY_SPEC: dict[str, InstrumentSpec] = {
    "IF": IF, "IH": IH, "IC": IC, "IM": IM, **COMMODITY_SPECS,
}

ENTRY_GRID = (1.5, 2.0)
EXIT_GRID = (0.4, 0.5)


def main() -> int:
    settings = load_settings()
    rows: list[dict[str, object]] = []
    for variety, entry_z, exit_z in itertools.product(VARIETY_SPEC, ENTRY_GRID, EXIT_GRID):
        spec = VARIETY_SPEC[variety]
        params = SpreadParams(entry_z=entry_z, exit_z=exit_z)
        config = BacktestConfig()
        run = run_calendar_spread(settings, variety, spec, params, config)
        m = compute_metrics(run.result, config)
        margin = sum((abs(t.near_entry) + abs(t.far_entry)) * spec.multiplier * t.lots * spec.margin_rate for t in run.result.trades)
        margin_avg = margin / max(m.n_trades, 1)
        pnl = sum(t.pnl for t in run.result.trades)
        years = max((run.result.daily_equity.index[-1] - run.result.daily_equity.index[0]).days / 365.25, 1e-9)
        rows.append({
            "variety": variety,
            "entry_z": entry_z,
            "exit_z": exit_z,
            "n_trades": m.n_trades,
            "win_rate": m.win_rate,
            "profit_ratio": m.profit_ratio,
            "max_drawdown_capital": m.max_drawdown,
            "sharpe": m.sharpe,
            "t_stat": m.t_stat,
            "max_underwater_days": m.max_underwater_days,
            "pnl_total": round(pnl, 0),
            "margin_avg": round(margin_avg, 0),
            "ann_on_margin": round(pnl / margin_avg / years, 6) if margin_avg > 0 else 0.0,
        })
        print(f"{variety} entry={entry_z} exit={exit_z} trades={m.n_trades} t={m.t_stat} margin_ann={rows[-1]['ann_on_margin']}")

    df = pd.DataFrame(rows)
    settings.artifacts.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts / "sweep_matrix.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n写入: {out}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
