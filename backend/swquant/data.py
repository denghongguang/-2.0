from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pyarrow.parquet as pq

TIME_CANDIDATES: Sequence[str] = ("datetime", "time", "date", "timestamp")


@dataclass(frozen=True)
class FileFingerprint:
    path: str
    size_bytes: int
    sha256: str
    rows: int
    columns: tuple[str, ...]
    start: str | None
    end: str | None

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["columns"] = list(self.columns)
        return payload


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def pick_time_column(columns: Iterable[str]) -> str | None:
    names = set(columns)
    for candidate in TIME_CANDIDATES:
        if candidate in names:
            return candidate
    return None


def fingerprint(path: Path, with_hash: bool = True) -> FileFingerprint:
    meta = pq.ParquetFile(path)
    columns = tuple(meta.schema_arrow.names)
    rows = meta.metadata.num_rows
    time_col = pick_time_column(columns)
    start: str | None = None
    end: str | None = None
    if time_col is not None and rows > 0:
        values = pq.read_table(path, columns=[time_col]).column(time_col).to_pylist()
        start = str(min(values))
        end = str(max(values))
    return FileFingerprint(
        path=str(path),
        size_bytes=path.stat().st_size,
        sha256=sha256_of(path) if with_hash else "",
        rows=rows,
        columns=columns,
        start=start,
        end=end,
    )
