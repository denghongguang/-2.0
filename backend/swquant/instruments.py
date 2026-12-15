from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    multiplier: float
    tick_size: float
    fee_rate: float
    margin_rate: float
    exchange: str = ""  # 商品品种需要（数据按交易所分目录），股指留空


IF = InstrumentSpec(symbol="IF", multiplier=300.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IH = InstrumentSpec(symbol="IH", multiplier=300.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IC = InstrumentSpec(symbol="IC", multiplier=200.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IM = InstrumentSpec(symbol="IM", multiplier=200.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)

# 商品：DCE 玉米。手续费按固定元/手折算成比例（1.5元/手 ÷ 2400元/吨 × 10吨/手 ≈ 6e-5），
# 保证金按交易所+期货公司常见上浮取 10%。
CORN = InstrumentSpec(symbol="c", multiplier=10.0, tick_size=1.0, fee_rate=6e-5, margin_rate=0.10, exchange="DCE")

COMMODITY_SPECS: dict[str, InstrumentSpec] = {"c": CORN}
