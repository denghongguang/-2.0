from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from swquant.instruments import InstrumentSpec


@dataclass(frozen=True)
class BacktestConfig:
    lots: int = 1
    slippage_ticks: float = 1.0
    capital: float = 2_000_000.0
    max_volume_pct: float = 0.10


@dataclass(frozen=True)
class Trade:
    direction: int
    lots: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    near_entry: float
    far_entry: float
    near_exit: float
    far_exit: float
    fees: float
    pnl: float


@dataclass(frozen=True)
class BacktestResult:
    trades: tuple[Trade, ...]
    daily_equity: pd.Series


def _slipped_price(price: float, side: int, config: BacktestConfig, spec: InstrumentSpec) -> float:
    """side=+1 买入（滑点向上），side=-1 卖出（滑点向下）"""
    return price + side * config.slippage_ticks * spec.tick_size


def _lot_cap(volume: float, config: BacktestConfig) -> int:
    return int(np.floor(volume * config.max_volume_pct))


def run_backtest(
    bars: pd.DataFrame,
    direction: pd.Series,
    spec: InstrumentSpec,
    config: BacktestConfig,
) -> BacktestResult:
    """逐 bar 事件驱动撮合。信号在 bar i 收盘算出，成交在 bar i+1 的 open（防偷看未来）。

    direction[i] ∈ {+1, -1, 0}：+1 买远卖近，-1 卖远买近。平仓信号 = direction 变为 0。
    成交量约束：两腿各自 lots ≤ 当根 bar 成交量 × max_volume_pct；不足则延迟到下一根可成交 bar。
    """
    required = {"near_open", "far_open", "near_close", "far_close", "volume_near", "volume_far"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars 缺少列: {sorted(missing)}")
    if len(bars) != len(direction):
        raise ValueError(f"bars 与 direction 长度不一致: {len(bars)} vs {len(direction)}")

    dir_arr = direction.to_numpy(dtype="int8")
    near_open = bars["near_open"].to_numpy()
    far_open = bars["far_open"].to_numpy()
    near_close = bars["near_close"].to_numpy()
    far_close = bars["far_close"].to_numpy()
    vol_near = bars["volume_near"].to_numpy()
    vol_far = bars["volume_far"].to_numpy()
    times = pd.DatetimeIndex(bars["datetime_end"])

    trades: list[Trade] = []
    state = 0
    held_lots = 0
    pending_target: int | None = None
    entry_time: pd.Timestamp | None = None
    near_entry = far_entry = 0.0
    fees = 0.0
    sig_prev = 0  # 上一根 bar 收盘信号（逐 bar 补足建仓的依据）

    def _fill(dir_far: int, add: int, near_px: float, far_px: float, time_i: pd.Timestamp) -> None:
        """建仓/补仓一手批次：加权入场价、手续费立即计入已实现。"""
        nonlocal held_lots, near_entry, far_entry, fees, realized_cum, entry_time
        fee = (abs(near_px) + abs(far_px)) * spec.multiplier * add * spec.fee_rate
        fees += fee
        realized_cum -= fee
        near_entry = (near_entry * held_lots + near_px * add) / (held_lots + add)
        far_entry = (far_entry * held_lots + far_px * add) / (held_lots + add)
        held_lots += add
        if entry_time is None:
            entry_time = time_i

    realized: list[float] = []
    equity_dates: list[pd.Timestamp] = []
    equity_values: list[float] = []
    realized_cum = 0.0

    for i in range(len(bars)):
        cap_i = min(_lot_cap(vol_near[i], config), _lot_cap(vol_far[i], config))
        # 1) 执行上一根 bar 产生的挂起动作（以本根 open 成交；无论是否成交都消费挂单，
        #    空仓时由步骤 2 按最新收盘信号重新武装——不执行过期的旧决策）
        if pending_target is not None:
            target = pending_target
            pending_target = None
            if target == 0 and state != 0:
                # 平仓：两腿反向。平远月多单=卖出（滑点向下），平近月空单=买入（滑点向上），
                # 与开仓一样全部取不利方向，否则往返滑点互相抵消、成本约束失效。
                dir_far = 1 if state == 1 else -1
                near_px = _slipped_price(near_open[i], dir_far, config, spec)
                far_px = _slipped_price(far_open[i], -dir_far, config, spec)
                pnl = dir_far * (far_px - far_entry) * spec.multiplier * held_lots \
                    + dir_far * (near_entry - near_px) * spec.multiplier * held_lots
                fee = (abs(near_px) + abs(far_px)) * spec.multiplier * held_lots * spec.fee_rate
                fees += fee
                realized_cum += pnl - fee
                trades.append(Trade(
                    direction=state, lots=held_lots, entry_time=entry_time, exit_time=times[i],
                    near_entry=near_entry, far_entry=far_entry, near_exit=near_px, far_exit=far_px,
                    fees=fee, pnl=pnl - fee,
                ))
                state = 0
                held_lots = 0
                entry_time = None
            elif target != 0 and state == 0:
                add = min(cap_i, config.lots)
                if add > 0:
                    dir_far = target
                    near_px = _slipped_price(near_open[i], -dir_far, config, spec)
                    far_px = _slipped_price(far_open[i], dir_far, config, spec)
                    _fill(dir_far, add, near_px, far_px, times[i])
                    state = target
        elif state != 0 and held_lots < config.lots and sig_prev == state:
            # 建仓未完成且上一根收盘信号仍同向：本根 open 继续补足（防偷看：决策基于上一根收盘）。
            # 单根 bar 受成交量约束，目标手数逐 bar 补齐；期间信号归零则下一步正常平仓。
            add = min(cap_i, config.lots - held_lots)
            if add > 0:
                dir_far = state
                near_px = _slipped_price(near_open[i], -dir_far, config, spec)
                far_px = _slipped_price(far_open[i], dir_far, config, spec)
                _fill(dir_far, add, near_px, far_px, times[i])

        # 2) 由本根 bar 收盘信号产生下一根的挂起动作
        sig = int(dir_arr[i])
        if sig != state and pending_target is None:
            pending_target = sig
        sig_prev = sig

        # 3) 日内权益：按当日最后一根 bar 收盘 mark-to-market
        last_of_day = i + 1 == len(bars) or times[i].date() != times[i + 1].date()
        if last_of_day:
            unreal = 0.0
            if state != 0:
                dir_far = 1 if state == 1 else -1
                unreal = dir_far * (far_close[i] - far_entry) * spec.multiplier * held_lots \
                    + dir_far * (near_entry - near_close[i]) * spec.multiplier * held_lots
            realized.append(realized_cum)
            equity_dates.append(times[i].normalize())
            equity_values.append(config.capital + realized_cum + unreal)

    return BacktestResult(trades=tuple(trades), daily_equity=pd.Series(equity_values, index=equity_dates, name="equity"))
