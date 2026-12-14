from __future__ import annotations

from collections import deque

from vnpy_ctastrategy import CtaTemplate, StopOrder, TickData, BarData, TradeData, OrderData


class SpreadZStrategy(CtaTemplate):
    """虚拟价差合约均值回归对账策略。

    信号公式与 swquant.signal 独立实现（对账要求两套代码），参数与自研引擎一致：
    残差 = 价差 − 滚动均值；σ = 截断后残差的滚动 RMS，截断上限 = 3 × 上一时点滚动σ。
    """
    entry_z: float = 1.5
    exit_z: float = 0.4
    mean_window: int = 120
    sigma_window: int = 120
    cap_sigma: float = 3.0
    lots: int = 1

    entry_z = 1.5
    exit_z = 0.4
    mean_window = 120
    sigma_window = 120
    cap_sigma = 3.0
    lots = 1

    parameters = ["entry_z", "exit_z", "mean_window", "sigma_window", "cap_sigma", "lots"]
    variables = ["pos"]

    closes: deque[float]
    z_value: float = 0.0

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self.closes = deque(maxlen=max(self.mean_window, self.sigma_window) + 2)
        self.prev_sigma: float | None = None

    def on_init(self) -> None:
        self.write_log("策略初始化")
        self.load_bar(1)

    def on_start(self) -> None:
        self.write_log("策略启动")

    def on_stop(self) -> None:
        self.write_log("策略停止")

    def on_tick(self, tick: TickData) -> None:
        pass

    def on_bar(self, bar: BarData) -> None:
        self.closes.append(bar.close)
        need = max(self.mean_window, self.sigma_window) + 2
        if len(self.closes) < need:
            return

        import numpy as np

        arr = np.array(self.closes, dtype="float64")
        mean_w = self.mean_window
        sigma_w = self.sigma_window

        mean_val = arr[-mean_w:].mean()
        resid = bar.close - mean_val

        # σ：截断后残差的滚动 RMS（截断上限用上一时点 σ，只用历史）
        resid_hist = arr[-(sigma_w + 1):-1] - arr[-(sigma_w + 1):-1].mean()
        if self.prev_sigma is not None and self.prev_sigma > 0:
            cap = self.cap_sigma * self.prev_sigma
            resid_hist = np.clip(resid_hist, -cap, cap)
        sigma = float(np.sqrt((resid_hist**2).mean()))
        self.prev_sigma = sigma

        if sigma <= 0:
            return
        z = resid / sigma
        self.z_value = z

        if self.pos == 0:
            if z >= self.entry_z:
                self.short(self.lots)
            elif z <= -self.entry_z:
                self.buy(self.lots)
        elif self.pos > 0 and abs(z) <= self.exit_z:
            self.sell(self.lots)
        elif self.pos < 0 and abs(z) <= self.exit_z:
            self.cover(self.lots)

    def on_order(self, order: OrderData) -> None:
        pass

    def on_trade(self, trade: TradeData) -> None:
        pass

    def on_stop_order(self, stop_order: StopOrder) -> None:
        pass
