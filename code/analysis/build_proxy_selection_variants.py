#!/usr/bin/env python3
"""Build ASTA aggregation variants and the whole-trace control.

The script reuses saved proxy vectors and score datasets. It does not run a
model forward pass, and every output contains the selected original samples so
it can be passed directly to the standard SFT launcher.

Paper mapping (Sample Aggregation Robustness and Whole-Trace Control):
- aggregation variants reuse retained step utilities
- whole-trace scoring token-weights step proxy vectors into one segment
- every variant uses the same candidate pool and top-ratio budget
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comp_score_proxy import _load_proxy_checkpoint
from filter_data_dual_score import _load_original_data


AGGREGATIONS = ("mean", "minimum", "bottom25_mean", "maximum", "token_weighted_mean")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_dataset", required=True)
    parser.add_argument("--proxy_dir", required=True)
    parser.add_argument("--original_data", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--answer_weight", type=float, default=0.7)
    parser.add_argument("--top_ratio", type=float, default=0.2)
    parser.add_argument("--step_threshold", type=float, default=0.0)
    return parser.parse_args()


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def fuse_step_score(hist: Any, answer: Any, answer_weight: float) -> Optional[float]:
    values: List[Tuple[float, float]] = []
    hist_value = _number(hist)
    answer_value = _number(answer)
    if hist_value is not None:
        values.append((1.0 - answer_weight, hist_value))
    if answer_value is not None:
        values.append((answer_weight, answer_value))
    denominator = sum(weight for weight, _ in values)
    if denominator <= 0:
        return None
    return sum(weight * value for weight, value in values) / denominator


def aggregate_scores(values: Sequence[Tuple[float, int]], mode: str) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty score sequence")
    scores = [score for score, _ in values]
    if mode == "mean":
        return float(np.mean(scores))
    if mode == "minimum":
        return float(min(scores))
    if mode == "bottom25_mean":
        count = max(1, int(math.ceil(0.25 * len(scores))))
        return float(np.mean(sorted(scores)[:count]))
    if mode == "maximum":
        return float(max(scores))
    if mode == "token_weighted_mean":
        weights = np.asarray([max(1, tokens) for _, tokens in values], dtype=np.float64)
        return float(np.average(np.asarray(scores, dtype=np.float64), weights=weights))
    raise ValueError(f"Unknown aggregation mode: {mode}")


def build_aggregation_scores(
    score_dataset: Dataset,
    answer_weight: float,
    step_threshold: float,
) -> Dict[str, Dict[int, float]]:
    grouped: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
    fallback: Dict[int, List[Tuple[float, int]]] = defaultdict(list)

    for row in score_dataset:
        if str(row.get("step_name", "")) == "answer":
            continue
        sample_id = int(row["sample_id"])
        score = fuse_step_score(
            row.get("hist_tracin_weighted"),
            row.get("final_tracin_weighted"),
            answer_weight,
        )
        if score is None:
            continue
        item = (score, int(row.get("num_tokens", 0)))
        fallback[sample_id].append(item)
        if score >= step_threshold:
            grouped[sample_id].append(item)

    output: Dict[str, Dict[int, float]] = {mode: {} for mode in AGGREGATIONS}
    for sample_id, all_values in fallback.items():
        selected = grouped.get(sample_id) or [max(all_values, key=lambda item: item[0])]
        for mode in AGGREGATIONS:
            output[mode][sample_id] = aggregate_scores(selected, mode)
    return output


def build_whole_trace_scores(proxy_dir: str) -> Dict[int, float]:
    records, vectors = _load_proxy_checkpoint(proxy_dir)
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[int(row["sample_id"])].append(row)

    scores: Dict[int, float] = {}
    for sample_id, rows in grouped.items():
        answer_rows = [
            row
            for row in rows
            if str(row.get("step_name", "")) == "answer" and int(row.get("vector_idx", -1)) >= 0
        ]
        step_rows = [
            row
            for row in rows
            if str(row.get("step_name", "")) != "answer" and int(row.get("vector_idx", -1)) >= 0
        ]
        if not answer_rows or not step_rows:
            continue
        answer = vectors[int(answer_rows[-1]["vector_idx"])]
        weights = torch.tensor(
            [max(1, int(row.get("num_tokens", 0))) for row in step_rows],
            dtype=vectors.dtype,
        )
        step_matrix = torch.stack([vectors[int(row["vector_idx"])] for row in step_rows], dim=0)
        trace = (step_matrix * weights[:, None]).sum(dim=0) / weights.sum()
        scores[sample_id] = float(torch.dot(trace, answer).item())
    return scores


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_variant(
    name: str,
    scores: Dict[int, float],
    original_rows: Sequence[Dict[str, Any]],
    output_root: str,
    top_ratio: float,
    metadata: Dict[str, Any],
) -> List[int]:
    output_dir = os.path.join(output_root, name)
    os.makedirs(output_dir, exist_ok=True)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    count = max(1, int(math.ceil(top_ratio * len(original_rows))))
    selected = [sample_id for sample_id, _ in ranked[:count] if sample_id < len(original_rows)]
    selected_set = set(selected)

    _write_jsonl(
        os.path.join(output_dir, "sample_selection_manifest.jsonl"),
        (
            {
                "sample_id": sample_id,
                "sample_score": score,
                "rank": rank,
                "selected_sample": sample_id in selected_set,
            }
            for rank, (sample_id, score) in enumerate(ranked, 1)
        ),
    )
    _write_jsonl(
        os.path.join(output_dir, "selected_sample_ids.jsonl"),
        ({"sample_id": sample_id} for sample_id in selected),
    )
    _write_jsonl(
        os.path.join(output_dir, "selected_original_data.jsonl"),
        (original_rows[sample_id] for sample_id in selected),
    )
    summary = {
        **metadata,
        "variant": name,
        "num_scored_samples": len(scores),
        "num_original_samples": len(original_rows),
        "top_ratio": top_ratio,
        "num_selected_samples": len(selected),
    }
    with open(os.path.join(output_dir, "selection_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return selected


def _safe_correlation(left: Dict[int, float], right: Dict[int, float]) -> Dict[str, float]:
    shared = sorted(set(left) & set(right))
    x = np.asarray([left[sample_id] for sample_id in shared])
    y = np.asarray([right[sample_id] for sample_id in shared])
    return {
        "num_shared": len(shared),
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.answer_weight <= 1.0:
        raise ValueError("answer_weight must be in [0, 1]")
    if not 0.0 < args.top_ratio <= 1.0:
        raise ValueError("top_ratio must be in (0, 1]")

    score_dataset = load_from_disk(args.score_dataset)
    if not isinstance(score_dataset, Dataset):
        raise ValueError("score_dataset must contain one Dataset")
    original_rows, original_format = _load_original_data(args.original_data)
    aggregation_scores = build_aggregation_scores(
        score_dataset,
        answer_weight=args.answer_weight,
        step_threshold=args.step_threshold,
    )
    whole_trace_scores = build_whole_trace_scores(args.proxy_dir)

    os.makedirs(args.output_root, exist_ok=True)
    common = {
        "score_dataset": args.score_dataset,
        "proxy_dir": args.proxy_dir,
        "original_data": args.original_data,
        "original_format": original_format,
        "original_sha256": _sha256(args.original_data),
        "answer_weight": args.answer_weight,
        "history_weight": 1.0 - args.answer_weight,
        "step_threshold": args.step_threshold,
        "score_implementation": "existing_proxy_inner_product",
    }

    selected: Dict[str, List[int]] = {}
    for mode, scores in aggregation_scores.items():
        selected[mode] = save_variant(
            f"aggregation-{mode}",
            scores,
            original_rows,
            args.output_root,
            args.top_ratio,
            {**common, "score_source": "step_scores", "sample_aggregation": mode},
        )
    selected["whole_trace"] = save_variant(
        "whole-trace",
        whole_trace_scores,
        original_rows,
        args.output_root,
        args.top_ratio,
        {**common, "score_source": "proxy_vectors", "sample_aggregation": "token_weighted_trace_mean"},
    )

    reference_scores = aggregation_scores["mean"]
    reference_set = set(selected["mean"])
    comparisons: Dict[str, Dict[str, float]] = {}
    all_scores = {**aggregation_scores, "whole_trace": whole_trace_scores}
    for name, scores in all_scores.items():
        candidate_set = set(selected[name])
        union = reference_set | candidate_set
        comparisons[name] = {
            **_safe_correlation(reference_scores, scores),
            "top_selection_intersection": len(reference_set & candidate_set),
            "top_selection_jaccard": len(reference_set & candidate_set) / len(union) if union else 1.0,
        }

    with open(os.path.join(args.output_root, "comparison_summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"reference": "mean", "comparisons": comparisons, **common}, handle, indent=2)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
