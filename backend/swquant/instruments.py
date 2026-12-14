from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    multiplier: float
    tick_size: float
    fee_rate: float
    margin_rate: float


IF = InstrumentSpec(symbol="IF", multiplier=300.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IH = InstrumentSpec(symbol="IH", multiplier=300.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IC = InstrumentSpec(symbol="IC", multiplier=200.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
IM = InstrumentSpec(symbol="IM", multiplier=200.0, tick_size=0.2, fee_rate=0.23e-4, margin_rate=0.12)
