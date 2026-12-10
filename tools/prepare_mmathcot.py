#!/usr/bin/env python3
"""Build the reasoning-rich MMathCoT-1M candidate pool used by ASTA.

Paper mapping (Dataset Construction): retain single-image entries with a valid
answer and at least the configured number of nonempty line-initial reasoning
steps. The output follows the ms-swift messages/images JSONL schema.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


STEP_PATTERN = re.compile(r"(?m)^\s*(Step\s+\d+:\s*)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image_root", type=Path, required=True)
    parser.add_argument("--min_steps", type=int, default=8)
    parser.add_argument(
        "--relative_images",
        action="store_true",
        help="Store paths relative to image_root for a portable archive.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}") from error


def nonempty_steps(reasoning: str) -> List[Tuple[str, str]]:
    matches = list(STEP_PATTERN.finditer(reasoning))
    steps: List[Tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(reasoning)
        content = reasoning[match.end() : end].strip()
        if content:
            steps.append((match.group(1).strip(), content))
    return steps


def normalize_reasoning(reasoning: str) -> str:
    """Normalize separators exactly as used to build the released candidate pool."""
    reasoning = reasoning.rstrip()
    reasoning = re.sub(
        r"(\S)(Step\s+\d+:)", r"\1\n\n\2", reasoning, flags=re.IGNORECASE
    )
    reasoning = re.sub(
        r"\n+(Step\s+\d+:)", r"\n\n\1", reasoning, flags=re.IGNORECASE
    )
    return re.sub(r"\n{3,}", "\n\n", reasoning)


def convert(row: Dict[str, Any], image_root: Path, min_steps: int) -> Dict[str, Any] | None:
    output = str(row.get("output", ""))
    if "†Answer:" not in output:
        return None
    reasoning, raw_answer = output.rsplit("†Answer:", 1)
    answer_for_validation = raw_answer.strip()
    if not answer_for_validation or "no answer found" in answer_for_validation.lower():
        return None
    steps = nonempty_steps(reasoning)
    if len(steps) < min_steps:
        return None

    images = row.get("image_urls") or row.get("image_url") or []
    if isinstance(images, str):
        images = [images]
    if len(images) != 1:
        return None
    image = Path(str(images[0]))
    if not image.is_absolute():
        image = image_root / image

    normalized = normalize_reasoning(reasoning)
    normalized_steps = nonempty_steps(normalized)
    normalized_reasoning = "\n\n".join(
        f"{marker} {content}" for marker, content in normalized_steps
    )
    instruction = str(row.get("instruction", ""))
    if "<image>" not in instruction:
        instruction = f"<image>{instruction}".strip()
    answer = "†Answer:" + raw_answer.lstrip()
    assistant = f"<think>\n{normalized_reasoning}\n</think>\n\n{answer}"
    return {
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": assistant},
        ],
        "images": [str(image.resolve())],
    }


def main() -> None:
    args = parse_args()
    if args.min_steps <= 0:
        raise ValueError("min_steps must be positive")
    image_root = args.image_root.expanduser().resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as target:
        for source_row in read_jsonl(args.input):
            converted = convert(source_row, image_root, args.min_steps)
            if converted is None:
                continue
            if args.relative_images:
                converted["images"] = [
                    str(Path(converted["images"][0]).relative_to(image_root))
                ]
            target.write(json.dumps(converted, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count:,} candidate samples to {args.output}")


if __name__ == "__main__":
    main()
