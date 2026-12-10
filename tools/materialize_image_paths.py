#!/usr/bin/env python3
"""Materialize relative image paths in an archived Swift JSONL dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image_root", type=Path, required=True)
    parser.add_argument(
        "--check_exists",
        action="store_true",
        help="Fail when a materialized image path does not exist.",
    )
    return parser.parse_args()


def materialize(value: Any, image_root: Path, check_exists: bool) -> Any:
    if not isinstance(value, str):
        return value
    path = Path(value)
    resolved = path if path.is_absolute() else image_root / path
    resolved = resolved.expanduser().resolve()
    if check_exists and not resolved.exists():
        raise FileNotFoundError(resolved)
    return str(resolved)


def main() -> None:
    args = parse_args()
    image_root = args.image_root.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with args.input.open("r", encoding="utf-8") as source, args.output.open(
        "w", encoding="utf-8"
    ) as target:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}") from error
            row["images"] = [
                materialize(path, image_root, args.check_exists)
                for path in row.get("images", [])
            ]
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            row_count += 1
    print(f"Wrote {row_count:,} rows to {args.output}")


if __name__ == "__main__":
    main()

