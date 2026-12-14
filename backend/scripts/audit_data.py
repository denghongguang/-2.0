from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.config import load_settings
from swquant.data import fingerprint


def collect(directory: Path, limit: int | None, with_hash: bool) -> list[dict[str, object]]:
    files = sorted(directory.rglob("*.parquet"))
    if limit is not None:
        files = files[:limit]
    return [fingerprint(path, with_hash=with_hash).as_dict() for path in files]


def summarize(items: list[dict[str, object]]) -> dict[str, object]:
    return {
        "files": len(items),
        "rows": sum(int(item["rows"]) for item in items),
        "bytes": sum(int(item["size_bytes"]) for item in items),
        "first": items[0]["path"] if items else None,
        "last": items[-1]["path"] if items else None,
        "columns_seen": sorted({c for item in items for c in item["columns"]}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("section", choices=["index", "commodity5", "commodityd"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-hash", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    directory = {
        "index": settings.index_1min,
        "commodity5": settings.commodity_5min,
        "commodityd": settings.commodity_daily,
    }[args.section]

    if not directory.exists():
        print(f"目录不存在: {directory}")
        return 1

    items = collect(directory, args.limit, with_hash=not args.no_hash)
    report = {
        "section": args.section,
        "directory": str(directory),
        "summary": summarize(items),
        "files": items,
    }
    settings.artifacts.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts / f"fingerprint_{args.section}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
