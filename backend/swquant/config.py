from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = Path(r"E:\A守望量化投研平台\机器交易策略\项目协助\data")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_root: Path
    index_1min: Path
    commodity_5min: Path
    commodity_daily: Path
    artifacts: Path


def load_settings() -> Settings:
    data_root = Path(os.environ.get("SWQUANT_DATA_ROOT", DEFAULT_DATA_ROOT))
    artifacts = Path(os.environ.get("SWQUANT_ARTIFACTS", PROJECT_ROOT / "artifacts"))
    return Settings(
        data_root=data_root,
        index_1min=data_root / "futures_1min" / "contracts",
        commodity_5min=data_root / "futures_5min" / "tq",
        commodity_daily=data_root / "futures_daily" / "tq",
        artifacts=artifacts,
    )
