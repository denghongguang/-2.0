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
from swquant.pair import trading_mask

VARIETY_SPEC: dict[str, InstrumentSpec] = {"IF": IF}


# 价差整体正偏移：vn.py 撮合要求 bar.high/low > 0，而贴水期价差为负会使
# low = far_low − near_high < 0，导致限价单永不穿越。整体平移不改变 z（标准化）
# 与盈亏（按差价结算），仅满足撮合引擎的正价格假设。
SPREAD_OFFSET = 10000.0


def build_virtual_bars(chain_bars: pd.DataFrame) -> pd.DataFrame:
    """两腿合成虚拟价差合约：price = far_close − near_close（加正偏移入正价格域）。"""
    out = pd.DataFrame({
        "datetime": chain_bars["datetime_end"].dt.tz_localize(None),
        "open": chain_bars["far_open"] - chain_bars["near_open"] + SPREAD_OFFSET,
        "high": chain_bars["far_high"] - chain_bars["near_low"] + SPREAD_OFFSET,
        "low": chain_bars["far_low"] - chain_bars["near_high"] + SPREAD_OFFSET,
        "close": chain_bars["far_close"] - chain_bars["near_close"] + SPREAD_OFFSET,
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

    # 禁开仓日 = 换月日 ∪ 前一交易日（与 swquant.pair.trading_mask 同口径；换月日 bar 已剔除）
    bars = run.chain.bars
    mask = trading_mask(run.chain, pd.DatetimeIndex(sorted(bars["trading_date"].unique())))
    forbidden = sorted(
        pd.DatetimeIndex(bars["trading_date"][~mask].unique()).strftime("%Y-%m-%d")
    )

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
            gateway_name="RECONCILE",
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
        pricetick=spec.tick_size,
        capital=config.capital,
    )
    engine.add_strategy(SpreadZStrategy, {
        "entry_z": 1.5,
        "exit_z": 0.4,
        "mean_window": 120,
        "sigma_window": 120,
        "cap_sigma": 3.0,
        "lots": 1,
        "aggressive_buffer": 50.0,
        "forbidden_days": forbidden,
    })
    engine.history_data = bars
    engine.run_backtesting()
    engine.calculate_result()

    vn_trades = engine.trades
    if "net_pnl" in engine.daily_df.columns:
        vn_pnl = float(engine.daily_df["net_pnl"].sum())
        vn_equity = config.capital + engine.daily_df["net_pnl"].cumsum()
        vn_equity.index = pd.DatetimeIndex(vn_equity.index)
    else:
        vn_pnl = 0.0
        vn_equity = pd.Series(dtype="float64")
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
            # vn trades 是单合约成交腿数；一回合 = 开 + 平 = 2 笔成交
            "n_trades": len(vn_trades),
            "n_rounds": len(vn_trades) // 2,
            "pnl_total": round(vn_pnl, 0),
        },
        "equity_corr": round(corr, 4) if np.isfinite(corr) else None,
        "verdict": None,
    }
    tol_trades = abs(self_metrics.n_trades - len(vn_trades) // 2)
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
