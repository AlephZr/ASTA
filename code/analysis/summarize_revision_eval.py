#!/usr/bin/env python3
"""Collect revision VLMEvalKit CSV files and extract headline metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


BROAD_METRICS = (
    "Hallusion",
    "SQA",
    "MMBench",
    "MME-P",
    "MME-C",
    "MMT",
    "MMT-MI",
)
MATH_METRICS = ("MathVista", "MathVision-MINI", "MathVision")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--reference",
        help="JSON object containing the full-data value for every headline metric.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def first_value(
    rows: Iterable[Dict[str, str]],
    column: str,
    row_column: Optional[str] = None,
    row_value: Optional[str] = None,
) -> Optional[float]:
    for row in rows:
        if row_column is not None:
            actual = str(row.get(row_column, "")).strip().lower()
            if actual != str(row_value).strip().lower():
                continue
        value = number(row.get(column))
        if value is not None:
            return value
    return None


def percent_if_fraction(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return value * 100.0 if -1.0 <= value <= 1.0 else value


def extract_metrics(path: Path, rows: List[Dict[str, str]]) -> Dict[str, float]:
    name = path.name
    metrics: Dict[str, float] = {}

    if "HallusionBench_score" in name:
        components = [
            first_value(rows, column, "split", "Overall")
            for column in ("aAcc", "fAcc", "qAcc")
        ]
        if all(value is not None for value in components):
            metrics["Hallusion"] = (
                sum(value for value in components if value is not None) / len(components)
            )
    elif "ScienceQA_VAL_acc" in name:
        value = percent_if_fraction(first_value(rows, "Overall", "split", "val"))
        if value is not None:
            metrics["SQA"] = value
    elif "MMBench_DEV_EN_V11_acc" in name:
        value = percent_if_fraction(first_value(rows, "Overall", "split", "dev"))
        if value is not None:
            metrics["MMBench"] = value
    elif "MME_score" in name:
        for source, target in (("perception", "MME-P"), ("reasoning", "MME-C")):
            value = first_value(rows, source)
            if value is not None:
                metrics[target] = value
    elif "MMT-Bench_VAL_MI_acc" in name:
        value = percent_if_fraction(first_value(rows, "Overall", "split", "VAL"))
        if value is not None:
            metrics["MMT-MI"] = value
    elif "MMT-Bench_VAL_acc" in name:
        value = percent_if_fraction(first_value(rows, "Overall", "split", "VAL"))
        if value is not None:
            metrics["MMT"] = value
    elif "MathVista_MINI" in name and name.endswith("_score.csv"):
        value = first_value(rows, "acc", "Task&Skill", "Overall")
        if value is not None:
            metrics["MathVista"] = value
    elif "MathVision_MINI" in name and name.endswith("_score.csv"):
        value = first_value(rows, "acc", "Subject", "Overall")
        if value is not None:
            metrics["MathVision-MINI"] = value
    elif "MathVision_" in name and "MINI" not in name and name.endswith("_score.csv"):
        value = first_value(rows, "acc", "Subject", "Overall")
        if value is not None:
            metrics["MathVision"] = value

    return metrics


def relative_aggregates(
    metrics: Dict[str, float], reference: Dict[str, float]
) -> Dict[str, float]:
    required = BROAD_METRICS + MATH_METRICS
    missing = [name for name in required if name not in metrics or name not in reference]
    if missing:
        raise ValueError(f"Missing metrics required for aggregation: {missing}")
    zero_reference = [name for name in required if reference[name] == 0]
    if zero_reference:
        raise ValueError(f"Reference metrics must be nonzero: {zero_reference}")

    broad = statistics.fmean(metrics[name] / reference[name] * 100 for name in BROAD_METRICS)
    math_score = statistics.fmean(
        metrics[name] / reference[name] * 100 for name in MATH_METRICS
    )
    return {
        "Broad Avg.": broad,
        "Math Avg.": math_score,
        "Joint": min(broad, math_score),
    }


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    if not run_root.is_dir():
        raise FileNotFoundError(run_root)

    runs: Dict[str, Dict[str, Any]] = {}
    for path in sorted(run_root.rglob("*.csv")):
        relative = path.relative_to(run_root)
        if len(relative.parts) < 2:
            continue
        run_tag = relative.parts[0]
        rows = read_csv(path)
        entry = runs.setdefault(run_tag, {"metrics": {}, "csv_files": []})
        entry["metrics"].update(extract_metrics(path, rows))
        entry["csv_files"].append(
            {
                "path": str(relative),
                "fieldnames": list(rows[0].keys()) if rows else [],
                "rows": rows,
            }
        )

    reference = None
    if args.reference:
        with Path(args.reference).open("r", encoding="utf-8") as handle:
            reference = {key: float(value) for key, value in json.load(handle).items()}
        for entry in runs.values():
            try:
                entry["aggregates"] = relative_aggregates(entry["metrics"], reference)
            except ValueError as error:
                entry["aggregate_error"] = str(error)

    output = {
        "run_root": str(run_root.resolve()),
        "reference": reference,
        "runs": runs,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                tag: {
                    "metrics": row["metrics"],
                    "aggregates": row.get("aggregates"),
                    "aggregate_error": row.get("aggregate_error"),
                }
                for tag, row in runs.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
