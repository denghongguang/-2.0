from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import IF, InstrumentSpec
from swquant.metrics import compute_metrics

VARIETY_SPEC: dict[str, InstrumentSpec] = {"IF": IF}


def build_virtual_bars(chain_bars: pd.DataFrame) -> pd.DataFrame:
    """两腿合成虚拟价差合约：price = far_close − near_close。"""
    out = pd.DataFrame({
        "datetime": chain_bars["datetime_end"].dt.tz_localize(None),
        "open": chain_bars["far_open"] - chain_bars["near_open"],
        "high": chain_bars["far_high"] - chain_bars["near_low"],
        "low": chain_bars["far_low"] - chain_bars["near_high"],
        "close": chain_bars["far_close"] - chain_bars["near_close"],
        "volume": (chain_bars["volume_near"] + chain_bars["volume_far"]).astype("float64"),
    })
    return out


def main() -> int:
    settings = load_settings()
    spec = VARIETY_SPEC["IF"]
    params = SpreadParams(entry_z=1.5, exit_z=0.4)
    config = BacktestConfig()

    run = run_calendar_spread(settings, "IF", spec, params, config)
    self_metrics = compute_metrics(run.result, config)
    self_pnl = sum(t.pnl for t in run.result.trades)

    from vnpy.trader.constant import Exchange, Interval
    from vnpy.trader.object import BarData
    from vnpy_ctastrategy.backtesting import BacktestingEngine

    from swquant.vn_spread_strategy import SpreadZStrategy

    virtual = build_virtual_bars(run.chain.bars)
    spread_mean = float(virtual["close"].abs().mean())
    legs_mean = float((run.chain.bars["near_close"].abs() + run.chain.bars["far_close"]).mean())
    rate_virtual = spec.fee_rate * legs_mean / spread_mean

    bars: list[BarData] = []
    for row in virtual.itertuples(index=False):
        bar = BarData(
            symbol="IFSPREAD",
            exchange=Exchange.LOCAL,
            datetime=row.datetime,
            interval=Interval.MINUTE,
            open_price=row.open,
            high_price=row.high,
            low_price=row.low,
            close_price=row.close,
            volume=row.volume,
        )
        bars.append(bar)

    engine = BacktestingEngine()
    engine.set_parameters(
        vt_symbol="IFSPREAD.LOCAL",
        interval=Interval.MINUTE,
        start=virtual["datetime"].iloc[0],
        end=virtual["datetime"].iloc[-1],
        rate=rate_virtual,
        slippage=2 * spec.tick_size,
        size=spec.multiplier,
        price_tick=spec.tick_size,
        capital=config.capital,
    )
    engine.history_data = bars
    engine.strategy_class = SpreadZStrategy
    engine.strategy_setting = {
        "entry_z": 1.5,
        "exit_z": 0.4,
        "mean_window": 120,
        "sigma_window": 120,
        "cap_sigma": 3.0,
        "lots": 1,
    }
    engine.load_data = lambda: engine.output(f"注入 {len(bars)} 根虚拟价差 bar")
    engine.run_backtesting()
    engine.calculate_result()
    engine.calculate_statistics()

    vn_trades = engine.trades
    vn_pnl = float(engine.daily_df["net_pnl"].sum()) if engine.daily_df is not None else 0.0

    vn_equity = (
        engine.daily_df["balance"].copy() if engine.daily_df is not None else pd.Series(dtype="float64")
    )
    self_equity = run.result.daily_equity
    common_days = self_equity.index.tz_localize(None).intersection(vn_equity.index)
    corr = float("nan")
    if len(common_days) > 2:
        a = self_equity.copy()
        a.index = a.index.tz_localize(None)
        corr = float(a.loc[common_days].corr(vn_equity.loc[common_days]))

    report = {
        "variety": "IF",
        "params": {"entry_z": 1.5, "exit_z": 0.4, "slippage_ticks_self": 1.0, "slippage_virtual": 2.0},
        "self_engine": {
            "n_trades": self_metrics.n_trades,
            "pnl_total": round(self_pnl, 0),
            "win_rate": self_metrics.win_rate,
            "t_stat": self_metrics.t_stat,
        },
        "vnpy_engine": {
            "n_trades": len(vn_trades),
            "pnl_total": round(vn_pnl, 0),
        },
        "equity_corr": round(corr, 4) if np.isfinite(corr) else None,
        "verdict": None,
    }
    tol_trades = abs(report["self_engine"]["n_trades"] - report["vnpy_engine"]["n_trades"])
    tol_pnl = abs(self_pnl - vn_pnl) / max(abs(self_pnl), 1)
    report["verdict"] = (
        "PASS" if tol_trades <= max(2, self_metrics.n_trades * 0.05) and tol_pnl <= 0.10
        else "REVIEW"
    )

    settings.artifacts.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts / "reconcile_vnpy_IF.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
