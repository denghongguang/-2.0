from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vnpy.trader.constant import Exchange, Interval, Offset, Status
from vnpy.trader.object import BarData, OrderData
from vnpy_ctastrategy import CtaTemplate
from vnpy_ctastrategy.backtesting import BacktestingEngine

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import IF
from swquant.vn_spread_strategy import SpreadZStrategy


SPREAD_OFFSET = 10000.0


def build_virtual_bars(chain_bars: pd.DataFrame) -> pd.DataFrame:
    """两腿合成虚拟价差合约：price = far_close − near_close（加正偏移入正价格域）。"""
    return pd.DataFrame({
        "datetime": chain_bars["datetime_end"].dt.tz_localize(None),
        "open": chain_bars["far_open"] - chain_bars["near_open"] + SPREAD_OFFSET,
        "high": chain_bars["far_high"] - chain_bars["near_low"] + SPREAD_OFFSET,
        "low": chain_bars["far_low"] - chain_bars["near_high"] + SPREAD_OFFSET,
        "close": chain_bars["far_close"] - chain_bars["near_close"] + SPREAD_OFFSET,
        "volume": (chain_bars["volume_near"] + chain_bars["volume_far"]).astype("float64"),
    })


class RecordingStrategy(SpreadZStrategy):
    """记录委托生命周期与逐 bar pos/z，用于诊断。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.order_log: list[dict] = []
        self.bar_log: list[dict] = []

    def on_order(self, order: OrderData) -> None:
        self.order_log.append({
            "vt_orderid": order.vt_orderid,
            "datetime": order.datetime,
            "direction": order.direction.value,
            "offset": order.offset.value,
            "price": order.price,
            "volume": order.volume,
            "status": order.status.value,
        })

    def on_bar(self, bar: BarData) -> None:
        super().on_bar(bar)
        self.bar_log.append({
            "datetime": bar.datetime,
            "close": bar.close_price,
            "z": self.z_value,
            "pos": self.pos,
            "trading": self.trading,
        })


def main() -> int:
    settings = load_settings()
    params = SpreadParams()
    config = BacktestConfig()
    run = run_calendar_spread(settings, "IF", IF, params, config)
    virtual = build_virtual_bars(run.chain.bars)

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
        rate=rate_virtual, slippage=2 * IF.tick_size, size=IF.multiplier,
        pricetick=IF.tick_size, capital=config.capital,
    )
    engine.add_strategy(RecordingStrategy, {
        "entry_z": 1.5, "exit_z": 0.4,
        "mean_window": 120, "sigma_window": 120, "cap_sigma": 3.0, "lots": 1,
    })
    engine.history_data = bars
    engine.run_backtesting()

    strategy = engine.strategy
    orders = strategy.order_log
    trades = sorted(engine.trades.values(), key=lambda t: t.datetime)

    # 委托按 orderid 聚合，看最终状态
    final_status: dict[str, str] = {}
    order_price: dict[str, float] = {}
    for o in orders:
        final_status[o["vt_orderid"]] = o["status"]
        order_price[o["vt_orderid"]] = o["price"]
    n_orders = len(final_status)
    filled = sum(1 for s in final_status.values() if s == Status.ALLTRADED.value)

    print(f"bar 总数: {len(bars)}  委托总数: {n_orders}  全部成交: {filled}")
    print(f"成交笔数: {len(trades)}  开仓: {sum(1 for t in trades if t.offset == Offset.OPEN)}"
          f"  平仓: {sum(1 for t in trades if t.offset != Offset.OPEN)}")
    print(f"回测结束后残留活动委托: {len(engine.active_limit_orders)} + 停止单 {len(engine.active_stop_orders)}")
    print(f"最终 pos: {strategy.pos}")

    # 成交时间分布（按日内时刻）
    tod = pd.Series([t.datetime.strftime("%H:%M") for t in trades]).value_counts()
    print("\n成交日内时刻分布 top10:")
    print(tod.head(10).to_string())

    # 成交明细（前 30 笔）
    print("\n成交明细前30笔:")
    for t in trades[:30]:
        print(f"  {t.datetime}  {t.direction.value}/{t.offset.value}  price={t.price:.1f}  vol={t.volume}")

    # 委托明细（前 20 笔，含状态）
    print("\n委托明细前20笔:")
    for oid, p in list(order_price.items())[:20]:
        print(f"  {oid}  price={p:.1f}  final={final_status[oid]}")

    # 逐日 pos 轨迹：每天最后一根 bar 的 pos
    bl = pd.DataFrame(strategy.bar_log)
    if len(bl):
        bl["date"] = pd.to_datetime(bl["datetime"]).dt.date
        eod = bl.groupby("date").tail(1)[["datetime", "pos", "z", "close"]]
        print("\n每日收盘 pos 轨迹（前30天）:")
        for r in eod.itertuples(index=False):
            print(f"  {r.datetime}  pos={r.pos}  z={r.z:.2f}  close={r.close:.1f}")

    # z 序列对齐比较：vn 策略 z vs 自研 zscore_residual（同一定义、独立实现）
    from swquant.signal import SignalConfig, zscore_residual
    spread = run.chain.bars["far_close"] - run.chain.bars["near_close"]
    sig = zscore_residual(spread, SignalConfig(
        mean_window=120, sigma_window=120, residual_cap_sigma=3.0))
    self_z = sig["z"].reset_index(drop=True)
    self_dt = pd.Series(pd.to_datetime(run.chain.bars["datetime_end"]).dt.tz_localize(None))
    vn_z = bl[["datetime", "z"]].copy()
    vn_z["datetime"] = pd.to_datetime(vn_z["datetime"])
    merged = vn_z.merge(pd.DataFrame({"datetime": self_dt, "self_z": self_z}),
                        on="datetime", how="inner")
    merged["diff"] = (merged["z"] - merged["self_z"]).abs()
    print(f"\nz 对齐 bar 数: {len(merged)}  mean|dz|: {merged['diff'].mean():.6f}  "
          f"max|dz|: {merged['diff'].max():.6f}")
    near_entry = merged[(merged["self_z"].abs() > 1.4) | (merged["z"].abs() > 1.4)]
    print(f"|z|>1.4 附近 bar 数: {len(near_entry)}  该区域 mean|dz|: {near_entry['diff'].mean():.6f}")
    worst = merged.nlargest(10, "diff")
    print("最大偏差 top10:")
    for r in worst.itertuples(index=False):
        print(f"  {r.datetime}  vn_z={r.z:.4f}  self_z={r.self_z:.4f}  dz={r['diff']:.4f}"
              if False else f"  {r.datetime}  vn_z={r.z:.4f}  self_z={r.self_z:.4f}  dz={r['diff']:.4f}")
    # 阈值翻转点：一边过 1.5 另一边没过
    flip = merged[((merged["z"].abs() >= 1.5) != (merged["self_z"].abs() >= 1.5))]
    print(f"entry 阈值翻转 bar 数: {len(flip)}")
    for r in flip.head(20).itertuples(index=False):
        print(f"  {r.datetime}  vn_z={r.z:.4f}  self_z={r.self_z:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
