from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import IF
def build_virtual_bars(chain_bars: pd.DataFrame) -> pd.DataFrame:
    """两腿合成虚拟价差合约：price = far_close − near_close（加正偏移，与 reconcile_vnpy.py 同口径）。"""
    return pd.DataFrame({
        "datetime": chain_bars["datetime_end"].dt.tz_localize(None),
        "open": chain_bars["far_open"] - chain_bars["near_open"] + 10000.0,
        "high": chain_bars["far_high"] - chain_bars["near_low"] + 10000.0,
        "low": chain_bars["far_low"] - chain_bars["near_high"] + 10000.0,
        "close": chain_bars["far_close"] - chain_bars["near_close"] + 10000.0,
        "volume": (chain_bars["volume_near"] + chain_bars["volume_far"]).astype("float64"),
    })


def run_vn_entry_times(virtual: pd.DataFrame, config: BacktestConfig, tick_size: float, multiplier: float) -> list[str]:
    from vnpy.trader.constant import Exchange, Interval, Offset
    from vnpy.trader.object import BarData
    from vnpy_ctastrategy.backtesting import BacktestingEngine
    from swquant.vn_spread_strategy import SpreadZStrategy

    spread_mean = float(virtual["close"].abs().mean())
    legs_mean = 7000.0
    rate_virtual = 0.23e-4 * legs_mean / spread_mean

    bars: list[BarData] = []
    for row in virtual.itertuples(index=False):
        bars.append(BarData(
            symbol="IFSPREAD", exchange=Exchange.LOCAL, gateway_name="RECONCILE",
            datetime=row.datetime, interval=Interval.MINUTE,
            open_price=row.open, high_price=row.high, low_price=row.low,
            close_price=row.close, volume=row.volume,
        ))

    engine = BacktestingEngine()
    engine.set_parameters(
        vt_symbol="IFSPREAD.LOCAL", interval=Interval.MINUTE,
        start=virtual["datetime"].iloc[0], end=virtual["datetime"].iloc[-1],
        rate=rate_virtual, slippage=2 * tick_size, size=multiplier,
        pricetick=tick_size, capital=config.capital,
    )
    engine.add_strategy(SpreadZStrategy, {
        "entry_z": 1.5, "exit_z": 0.4,
        "mean_window": 120, "sigma_window": 120, "cap_sigma": 3.0, "lots": 1,
    })
    engine.history_data = bars
    engine.run_backtesting()

    entries: list[str] = []
    for trade in sorted(engine.trades.values(), key=lambda t: t.datetime or pd.Timestamp.min):
        if trade.offset == Offset.OPEN:
            entries.append(str(trade.datetime))
    return entries


def main() -> int:
    settings = load_settings()
    params = SpreadParams()
    config = BacktestConfig()
    run = run_calendar_spread(settings, "IF", IF, params, config)

    self_entries = [str(pd.Timestamp(t.entry_time).tz_localize(None)) for t in run.result.trades]
    virtual = build_virtual_bars(run.chain.bars)
    vn_entries = run_vn_entry_times(virtual, config, IF.tick_size, IF.multiplier)

    se, ve = set(self_entries), set(vn_entries)
    only_self = sorted(se - ve)
    only_vn = sorted(ve - se)
    print(f"self 回合数: {len(self_entries)}  vn 开仓数: {len(vn_entries)}  共同: {len(se & ve)}")
    print("\n仅自研有的开仓时点:")
    for t in only_self[:15]:
        print(f"  {t}")
    print("\n仅 vn 有的开仓时点:")
    for t in only_vn[:15]:
        print(f"  {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
