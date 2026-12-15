from __future__ import annotations

from collections import deque

import numpy as np

from vnpy.trader.object import BarData, OrderData, TickData, TradeData
from vnpy_ctastrategy import CtaTemplate, StopOrder


class SpreadZStrategy(CtaTemplate):
    """虚拟价差合约均值回归对账策略。

    信号公式与 swquant.signal.zscore_residual 同一定义、独立实现（对账要求两套代码）：
      resid_j = spread_j − mean(spread[j-mw+1..j])（含当前点）
      cap_j = 3 × std(resid[j-sw..j-1], ddof=1)（只用过去，pandas shift(1) 口径）
      clipped_k = clip(resid_k, ±cap_k) —— 每个残差用它自己时点的 cap 截断
      sigma_j = sqrt(mean(clipped[j-sw+1..j]²))
      z_j = clipped_j / sigma_j
    z 有效需 mw + sw − 1 根 bar（cap 未定义的预热残差不截断，与 pandas clip 一致）。
    下单为激进限价（close ± buffer）：vn.py 撮合价 = min/max(order_price, 下一根 open)，
    缓冲足够大时成交价恒等于下一根 open，精确复现自研引擎「t+1 open 成交」口径。
    回测引擎不会自动撤单，故每根 bar 先 cancel_all，保证任意时刻最多一张活动挂单，
    否则陈旧挂单会在之后被连环撮合、pos 失控。
    """
    entry_z: float = 1.5
    exit_z: float = 0.4
    mean_window: int = 120
    sigma_window: int = 120
    cap_sigma: float = 3.0
    lots: int = 1
    aggressive_buffer: float = 50.0
    forbidden_days: list = []

    parameters = [
        "entry_z", "exit_z", "mean_window", "sigma_window", "cap_sigma", "lots",
        "aggressive_buffer", "forbidden_days",
    ]
    variables = ["pos", "z_value"]

    def __init__(self, cta_engine, strategy_name: str, vt_symbol: str, setting: dict) -> None:
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        mw = self.mean_window
        self.spreads: deque[float] = deque(maxlen=mw)
        self.raw_resids: deque[float] = deque(maxlen=self.sigma_window)
        self.clips: deque[float] = deque(maxlen=self.sigma_window)
        self.z_value: float = 0.0
        self._forbidden: frozenset[str] = frozenset(self.forbidden_days)

    def on_init(self) -> None:
        self.write_log("策略初始化（信号由窗口预热，无需历史数据）")

    def on_start(self) -> None:
        self.write_log("策略启动")

    def on_stop(self) -> None:
        self.write_log("策略停止")

    def on_tick(self, tick: TickData) -> None:
        pass

    def on_bar(self, bar: BarData) -> None:
        self.cancel_all()
        mw = self.mean_window
        sw = self.sigma_window
        self.spreads.append(bar.close_price)
        if len(self.spreads) < mw:
            return

        resid = bar.close_price - float(np.mean(self.spreads))

        # cap_j = 3 × std(前一 sw 根 bar 的原始残差, ddof=1)；不足 sw 个时 cap 未定义。
        # 与 pandas clip 对 NaN 边界的行为一致：cap 未定义时不截断（残差原样进入 σ 窗口）。
        cap = None
        if len(self.raw_resids) >= sw:
            cap = self.cap_sigma * float(np.std(np.asarray(self.raw_resids), ddof=1))
        clipped = float(np.clip(resid, -cap, cap)) if cap is not None else resid

        # cap 用当前之前的残差，故先算 cap 再入队
        self.raw_resids.append(resid)
        self.clips.append(clipped)

        if len(self.clips) < sw:
            return
        sigma = float(np.sqrt(np.mean(np.square(self.clips))))
        if sigma <= 0:
            return
        z = clipped / sigma
        self.z_value = z
        day = bar.datetime.date().isoformat()
        can_enter = day not in self._forbidden

        if self.pos == 0 and can_enter:
            if z >= self.entry_z:
                self.short(bar.close_price - self.aggressive_buffer, self.lots)
            elif z <= -self.entry_z:
                self.buy(bar.close_price + self.aggressive_buffer, self.lots)
        elif self.pos > 0 and abs(z) <= self.exit_z:
            self.sell(bar.close_price - self.aggressive_buffer, self.lots)
        elif self.pos < 0 and abs(z) <= self.exit_z:
            self.cover(bar.close_price + self.aggressive_buffer, self.lots)

    def on_order(self, order: OrderData) -> None:
        pass

    def on_trade(self, trade: TradeData) -> None:
        pass

    def on_stop_order(self, stop_order: StopOrder) -> None:
        pass
