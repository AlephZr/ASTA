#!/usr/bin/env python3
"""Re-score saved VLMEvalKit predictions with an OpenAI-compatible judge."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


DATASETS = (
    "MMBench_DEV_EN_V11",
    "MMT-Bench_VAL_MI",
    "MMT-Bench_VAL",
    "MathVision_MINI",
    "MathVista_MINI",
    "HallusionBench",
    "ScienceQA_VAL",
    "MathVision",
    "MME",
)


def require_complete_predictions(
    output_tag: str, candidates: Dict[str, List[Path]]
) -> None:
    missing = sorted(set(DATASETS).difference(candidates))
    if missing:
        raise ValueError(
            f"Incomplete raw predictions for {output_tag}; missing: {missing}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument(
        "--run_tag",
        action="append",
        dest="run_tags",
        help="Only review this run tag. Repeat to select multiple tags.",
    )
    parser.add_argument(
        "--run_dir",
        action="append",
        dest="run_dirs",
        metavar="OUTPUT_TAG=SOURCE_DIR",
        help=(
            "Review an explicit source directory under OUTPUT_TAG. Repeat with the "
            "same OUTPUT_TAG to combine task groups from multiple directories."
        ),
    )
    parser.add_argument("--judge_model", default="chatgpt-0125")
    parser.add_argument("--nproc", type=int, default=16)
    parser.add_argument(
        "--manifest",
        help=(
            "Manifest path. Use distinct paths when logical runs share an output "
            "root and are reviewed concurrently."
        ),
    )
    return parser.parse_args()


def dataset_from_name(name: str) -> str | None:
    stem = Path(name).stem
    for dataset in DATASETS:
        if stem.endswith(f"_{dataset}"):
            return dataset
    return None


def raw_prediction_files(run_dir: Path) -> Iterable[Tuple[str, Path]]:
    candidates: Dict[str, List[Path]] = {}
    for path in run_dir.rglob("*.xlsx"):
        dataset = dataset_from_name(path.name)
        if dataset is not None:
            candidates.setdefault(dataset, []).append(path)
    for dataset, paths in sorted(candidates.items()):
        # A resumed evaluation may create multiple timestamps. Prefer the most
        # recent complete prediction file for each dataset.
        yield dataset, max(paths, key=lambda path: path.stat().st_mtime)


def parse_explicit_run_dirs(values: List[str]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--run_dir must be OUTPUT_TAG=SOURCE_DIR: {value}")
        output_tag, raw_path = value.split("=", 1)
        source = Path(raw_path)
        if not output_tag or not source.is_dir():
            raise FileNotFoundError(f"Invalid --run_dir mapping: {value}")
        grouped.setdefault(output_tag, []).append(source)
    return grouped


def result_to_jsonable(result: Any) -> Any:
    if hasattr(result, "to_dict"):
        return result.to_dict(orient="records")
    if isinstance(result, dict):
        return result
    return str(result)


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    output_root = Path(args.output_root)
    if not run_root.is_dir():
        raise FileNotFoundError(run_root)

    if args.run_dirs:
        grouped_run_dirs = parse_explicit_run_dirs(args.run_dirs)
    else:
        selected = set(args.run_tags or ())
        discovered = [
            path
            for path in sorted(run_root.iterdir())
            if path.is_dir() and (not selected or path.name in selected)
        ]
        missing = selected.difference(path.name for path in discovered)
        if missing:
            raise FileNotFoundError(f"Unknown run tags: {sorted(missing)}")
        grouped_run_dirs = {path.name: [path] for path in discovered}

    from vlmeval.dataset import build_dataset

    manifest: Dict[str, Any] = {
        "run_root": str(run_root.resolve()),
        "output_root": str(output_root.resolve()),
        "judge_model": args.judge_model,
        "nproc": args.nproc,
        "runs": {},
    }
    for output_tag, source_dirs in grouped_run_dirs.items():
        reviewed: Dict[str, Any] = {}
        candidates: Dict[str, List[Path]] = {}
        for source_dir in source_dirs:
            for dataset, source in raw_prediction_files(source_dir):
                candidates.setdefault(dataset, []).append(source)
        require_complete_predictions(output_tag, candidates)
        for dataset, sources in sorted(candidates.items()):
            source = max(sources, key=lambda path: path.stat().st_mtime)
            target_dir = output_root / output_tag / dataset
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"predictions_{dataset}.xlsx"
            if not target.exists():
                shutil.copy2(source, target)

            evaluator = build_dataset(dataset)
            result = evaluator.evaluate(
                str(target),
                model=args.judge_model,
                nproc=args.nproc,
            )
            reviewed[dataset] = {
                "source": str(source.resolve()),
                "prediction_copy": str(target.resolve()),
                "result": result_to_jsonable(result),
            }
            print(f"[reviewed] {output_tag}: {dataset}")
        manifest["runs"][output_tag] = {
            "source_dirs": [str(path.resolve()) for path in source_dirs],
            "datasets": reviewed,
        }

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else output_root / "review_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(manifest_path)


if __name__ == "__main__":
    main()
