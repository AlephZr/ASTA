#!/usr/bin/env python3
"""Select the ASTA subset from step-level answer/history utilities.

Paper mapping (Sample-Level Aggregation and Budgeted Selection):
1) Load step-level score dataset (from comp_score_proxy.py output).
2) Fuse two score dimensions into a single step score.
3) Perform step-level filtering within each sample.
4) Aggregate selected step scores into sample-level scores.
5) Perform sample-level filtering.
6) Export selected original samples plus selection manifests.
"""

import argparse
import json
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset, load_from_disk
from swift.utils import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-score filtering for original dataset selection")

    parser.add_argument("--score_dataset_path", type=str, required=True, help="Path to score dataset saved by comp_score_proxy.py")
    parser.add_argument("--original_data_path", type=str, required=True, help="Path to original data: .json/.jsonl or HF dataset dir")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")

    parser.add_argument("--score_col_a", type=str, default="hist_tracin_weighted", help="First step score column")
    parser.add_argument("--score_col_b", type=str, default="final_tracin_weighted", help="Second step score column")
    parser.add_argument("--score_weight_a", type=float, default=0.5, help="Weight for score_col_a")
    parser.add_argument("--score_weight_b", type=float, default=0.5, help="Weight for score_col_b")

    parser.add_argument(
        "--step_select_mode",
        type=str,
        default="top_ratio",
        choices=["topk", "top_ratio", "threshold"],
        help="Step-level selection mode inside each sample",
    )
    parser.add_argument("--step_topk", type=int, default=3, help="Used when step_select_mode=topk")
    parser.add_argument("--step_top_ratio", type=float, default=0.5, help="Used when step_select_mode=top_ratio")
    parser.add_argument("--step_threshold", type=float, default=0.0, help="Used when step_select_mode=threshold")
    parser.add_argument("--step_min_keep", type=int, default=1, help="Minimum kept steps per sample if valid steps exist")

    parser.add_argument(
        "--sample_agg",
        type=str,
        default="mean",
        choices=["mean", "max", "sum", "topk_mean"],
        help="How to aggregate selected step scores into one sample score",
    )
    parser.add_argument("--sample_agg_topk", type=int, default=3, help="Used when sample_agg=topk_mean")

    parser.add_argument(
        "--sample_select_mode",
        type=str,
        default="top_ratio",
        choices=["topk", "top_ratio", "threshold"],
        help="Sample-level selection mode",
    )
    parser.add_argument("--sample_topk", type=int, default=1000, help="Used when sample_select_mode=topk")
    parser.add_argument("--sample_top_ratio", type=float, default=0.2, help="Used when sample_select_mode=top_ratio")
    parser.add_argument("--sample_threshold", type=float, default=0.0, help="Used when sample_select_mode=threshold")
    parser.add_argument("--sample_min_selected_steps", type=int, default=1, help="Minimum selected CoT steps for a sample to be eligible; does not count answer steps")

    parser.add_argument(
        "--output_original_format",
        type=str,
        default="jsonl",
        choices=["json", "jsonl", "dataset"],
        help="Selected original data output format",
    )
    parser.add_argument(
        "--postprocess_mode",
        type=str,
        default="preserve",
        choices=["preserve", "reconstruct_steps"],
        help="Postprocess selected original rows: preserve as-is or reconstruct assistant steps",
    )
    parser.add_argument(
        "--reconstruct_keep_answer",
        type=str,
        default="always",
        choices=["always", "if_selected", "never"],
        help="Answer retention policy in reconstruct_steps mode",
    )
    parser.add_argument(
        "--no_reconstruct_step_renumber",
        action="store_true",
        help="Disable renumbering kept steps to Step 1/2/3... in reconstruct_steps mode",
    )

    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.score_weight_a < 0 or args.score_weight_b < 0:
        raise ValueError("score weights must be non-negative")
    if args.score_weight_a + args.score_weight_b <= 0:
        raise ValueError("sum of score weights must be > 0")

    if args.step_select_mode == "topk" and args.step_topk <= 0:
        raise ValueError("step_topk must be > 0")
    if args.step_select_mode == "top_ratio" and not (0 < args.step_top_ratio <= 1):
        raise ValueError("step_top_ratio must be in (0, 1]")
    if args.step_min_keep < 0:
        raise ValueError("step_min_keep must be >= 0")

    if args.sample_select_mode == "topk" and args.sample_topk <= 0:
        raise ValueError("sample_topk must be > 0")
    if args.sample_select_mode == "top_ratio" and not (0 < args.sample_top_ratio <= 1):
        raise ValueError("sample_top_ratio must be in (0, 1]")
    if args.sample_agg == "topk_mean" and args.sample_agg_topk <= 0:
        raise ValueError("sample_agg_topk must be > 0")
    if args.sample_min_selected_steps < 0:
        raise ValueError("sample_min_selected_steps must be >= 0")


def _is_nan(v: Any) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _to_float_or_none(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv):
        return None
    return fv


def _fuse_two_scores(a: Any, b: Any, wa: float, wb: float) -> Optional[float]:
    va = _to_float_or_none(a)
    vb = _to_float_or_none(b)

    weighted_sum = 0.0
    weight_sum = 0.0

    if va is not None:
        weighted_sum += wa * va
        weight_sum += wa
    if vb is not None:
        weighted_sum += wb * vb
        weight_sum += wb

    if weight_sum <= 0:
        return None
    return weighted_sum / weight_sum


def _load_original_data(path: str) -> Tuple[List[Dict[str, Any]], str]:
    if os.path.isdir(path):
        ds = load_from_disk(path)
        if not isinstance(ds, Dataset):
            raise ValueError(f"Only single Dataset is supported for directory input: {path}")
        rows = [ds[i] for i in range(len(ds))]
        return rows, "dataset"

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of samples")
        return data, "json"

    if path.endswith(".jsonl"):
        rows: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e
                if not isinstance(obj, dict):
                    raise ValueError(f"JSONL row must be an object at line {line_no}")
                rows.append(obj)
        return rows, "jsonl"

    raise ValueError("original_data_path must be .json/.jsonl or a Dataset directory")


def _extract_assistant_text(messages: List[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return m.get("content") or ""
    return ""


def _extract_think_block(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""

    think_match = re.search(r"<think>\s*(.*?)\s*</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if think_match:
        think_text = think_match.group(1).strip()
        tail = text[think_match.end():].strip()
        return think_text, tail

    if "†Answer:" in text:
        reasoning, answer = text.split("†Answer:", 1)
        return reasoning.strip(), "†Answer:" + answer.strip()

    return text.strip(), ""


def _split_steps(think_text: str) -> List[str]:
    if not think_text:
        return []
    step_pattern = r"(?:^|\n)\s*(?=Step\s+\d+:\s)"
    if re.search(step_pattern, think_text, re.IGNORECASE):
        parts = re.split(step_pattern, think_text.strip())
        return [p.strip() for p in parts if p.strip()]
    parts = re.split(r"\n\s*\n+", think_text.strip())
    return [p.strip() for p in parts if p.strip()]


def _renumber_step_prefix(step_text: str, new_idx: int) -> str:
    text = step_text.strip()
    if not text:
        return text
    # Rewrite first line Step marker if present, otherwise prepend one.
    updated = re.sub(r"^\s*Step\s+\d+\s*:\s*", f"Step {new_idx}: ", text, count=1, flags=re.IGNORECASE)
    if updated == text:
        return f"Step {new_idx}: {text}"
    return updated


def _build_assistant_content(steps: List[str], include_answer: bool, answer_text: str) -> str:
    think_block = ""
    if steps:
        think_block = "<think>\n" + "\n\n".join(steps) + "\n</think>"

    if include_answer and answer_text:
        if think_block:
            return think_block + "\n\n" + answer_text.strip()
        return answer_text.strip()

    return think_block


def _reconstruct_row_by_selected_steps(
    row: Dict[str, Any],
    selected_non_answer_step_ids: Sequence[int],
    selected_answer: bool,
    keep_answer_mode: str,
    renumber_steps: bool,
) -> Dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return row

    assistant_text = _extract_assistant_text(messages)
    if not assistant_text:
        return row

    think_text, answer_text = _extract_think_block(assistant_text)
    original_steps = _split_steps(think_text)

    if not original_steps and not answer_text:
        return row

    kept_ids = sorted({int(i) for i in selected_non_answer_step_ids if 0 <= int(i) < len(original_steps)})
    kept_steps = [original_steps[i] for i in kept_ids]
    if renumber_steps:
        kept_steps = [_renumber_step_prefix(s, idx + 1) for idx, s in enumerate(kept_steps)]

    if keep_answer_mode == "always":
        include_answer = bool(answer_text)
    elif keep_answer_mode == "if_selected":
        include_answer = bool(answer_text) and selected_answer
    elif keep_answer_mode == "never":
        include_answer = False
    else:
        raise ValueError(f"Unknown reconstruct_keep_answer: {keep_answer_mode}")

    new_assistant = _build_assistant_content(kept_steps, include_answer, answer_text)
    if not new_assistant.strip():
        return row

    new_row = dict(row)
    new_messages = [dict(m) if isinstance(m, dict) else m for m in messages]
    for m in reversed(new_messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            m["content"] = new_assistant
            break
    new_row["messages"] = new_messages
    return new_row


def _select_positions_by_mode(scores_desc: List[Tuple[int, float]], mode: str, topk: int, top_ratio: float, threshold: float) -> List[int]:
    if not scores_desc:
        return []

    if mode == "topk":
        k = min(topk, len(scores_desc))
        return [idx for idx, _ in scores_desc[:k]]

    if mode == "top_ratio":
        k = max(1, int(math.ceil(top_ratio * len(scores_desc))))
        return [idx for idx, _ in scores_desc[:k]]

    if mode == "threshold":
        return [idx for idx, score in scores_desc if score >= threshold]

    raise ValueError(f"Unknown selection mode: {mode}")


def _aggregate_sample_score(values: Sequence[float], agg: str, topk: int) -> Optional[float]:
    if not values:
        return None
    if agg == "mean":
        return float(sum(values) / len(values))
    if agg == "max":
        return float(max(values))
    if agg == "sum":
        return float(sum(values))
    if agg == "topk_mean":
        s = sorted(values, reverse=True)
        k = min(topk, len(s))
        return float(sum(s[:k]) / k)
    raise ValueError(f"Unknown sample aggregation: {agg}")





def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_selected_original_data(selected_rows: List[Dict[str, Any]], output_dir: str, out_format: str) -> None:
    if out_format == "json":
        out = os.path.join(output_dir, "selected_original_data.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(selected_rows, f, ensure_ascii=False, indent=2)
        return

    if out_format == "jsonl":
        out = os.path.join(output_dir, "selected_original_data.jsonl")
        save_jsonl(out, selected_rows)
        return

    if out_format == "dataset":
        if not selected_rows:
            ds = Dataset.from_dict({"_empty": []})
        else:
            keys = list(selected_rows[0].keys())
            ds = Dataset.from_dict({k: [row.get(k) for row in selected_rows] for k in keys})
        ds.save_to_disk(os.path.join(output_dir, "selected_original_data_dataset"))
        return

    raise ValueError(f"Unknown output_original_format: {out_format}")


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    score_ds = load_from_disk(args.score_dataset_path)
    if not isinstance(score_ds, Dataset):
        raise ValueError("score_dataset_path must point to a single Dataset")

    needed_cols = ["sample_id", "step_id", "step_name", args.score_col_a, args.score_col_b]
    missing = [c for c in needed_cols if c not in score_ds.column_names]
    if missing:
        raise ValueError(f"Missing required score columns: {missing}; available={score_ds.column_names}")

    rows = [score_ds[i] for i in range(len(score_ds))]
    logger.info("Loaded score rows: %d", len(rows))

    by_sample: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = int(r["sample_id"])
        fused = _fuse_two_scores(r.get(args.score_col_a), r.get(args.score_col_b), args.score_weight_a, args.score_weight_b)
        item = {
            "sample_id": sid,
            "step_id": int(r.get("step_id", -1)),
            "step_name": str(r.get("step_name", "")),
            "score_a": _to_float_or_none(r.get(args.score_col_a)),
            "score_b": _to_float_or_none(r.get(args.score_col_b)),
            "fused_step_score": fused,
        }
        by_sample[sid].append(item)

    step_selected_rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []

    for sid, srows in by_sample.items():
        # Answer steps are always retained; only CoT steps participate in step filtering.
        answer_pos_set = {i for i, it in enumerate(srows) if str(it.get("step_name", "")) == "answer"}
        cot_valid = [
            (i, it["fused_step_score"])
            for i, it in enumerate(srows)
            if i not in answer_pos_set and it["fused_step_score"] is not None
        ]
        cot_valid_sorted = sorted(cot_valid, key=lambda x: x[1], reverse=True)

        selected_cot_pos = _select_positions_by_mode(
            scores_desc=cot_valid_sorted,
            mode=args.step_select_mode,
            topk=args.step_topk,
            top_ratio=args.step_top_ratio,
            threshold=args.step_threshold,
        )

        # Ensure minimum retained CoT steps if valid CoT steps exist.
        if cot_valid_sorted and len(selected_cot_pos) < args.step_min_keep:
            min_keep = min(args.step_min_keep, len(cot_valid_sorted))
            selected_cot_pos = [idx for idx, _ in cot_valid_sorted[:min_keep]]

        selected_cot_pos_set = set(selected_cot_pos)
        cot_scores: List[float] = []
        for pos, row in enumerate(srows):
            row_out = dict(row)
            is_answer = pos in answer_pos_set
            row_out["selected_step"] = is_answer or (pos in selected_cot_pos_set)
            if pos in selected_cot_pos_set and row_out["fused_step_score"] is not None:
                cot_scores.append(float(row_out["fused_step_score"]))
            step_selected_rows.append(row_out)

        sample_score = _aggregate_sample_score(cot_scores, args.sample_agg, args.sample_agg_topk)
        sample_rows.append(
            {
                "sample_id": sid,
                "num_total_steps": len(srows),
                "num_valid_cot_steps": len(cot_valid_sorted),
                "num_selected_cot_steps": len(cot_scores),
                "sample_score": sample_score,
            }
        )

    sample_candidates = [
        (i, float(r["sample_score"]))
        for i, r in enumerate(sample_rows)
        if r["sample_score"] is not None and int(r["num_selected_cot_steps"]) >= args.sample_min_selected_steps
    ]
    sample_candidates.sort(key=lambda x: x[1], reverse=True)

    selected_sample_pos = _select_positions_by_mode(
        scores_desc=sample_candidates,
        mode=args.sample_select_mode,
        topk=args.sample_topk,
        top_ratio=args.sample_top_ratio,
        threshold=args.sample_threshold,
    )
    selected_sample_pos_set = set(selected_sample_pos)

    selected_sample_rows: List[Dict[str, Any]] = []
    selected_sample_ids: List[int] = []
    for i, r in enumerate(sample_rows):
        is_selected = i in selected_sample_pos_set
        out = dict(r)
        out["selected_sample"] = is_selected
        selected_sample_rows.append(out)
        if is_selected:
            selected_sample_ids.append(int(r["sample_id"]))

    selected_sample_ids = sorted(set(selected_sample_ids))

    original_rows, original_format = _load_original_data(args.original_data_path)
    logger.info("Loaded original rows: %d (format=%s)", len(original_rows), original_format)

    valid_selected_ids = [sid for sid in selected_sample_ids if 0 <= sid < len(original_rows)]
    dropped_out_of_range = len(selected_sample_ids) - len(valid_selected_ids)

    # Build selected original rows first, then optional postprocess reconstruction.
    selected_original_rows = [original_rows[sid] for sid in valid_selected_ids]
    if args.postprocess_mode == "reconstruct_steps":
        sample_to_keep_steps: Dict[int, List[int]] = defaultdict(list)
        sample_to_answer_selected: Dict[int, bool] = defaultdict(bool)
        for r in step_selected_rows:
            if not r.get("selected_step", False):
                continue
            sid = int(r.get("sample_id", -1))
            step_name = str(r.get("step_name", ""))
            if step_name == "answer":
                sample_to_answer_selected[sid] = True
            else:
                sample_to_keep_steps[sid].append(int(r.get("step_id", -1)))

        renumber_steps = not args.no_reconstruct_step_renumber
        rebuilt_rows: List[Dict[str, Any]] = []
        for sid, row in zip(valid_selected_ids, selected_original_rows):
            rebuilt_rows.append(
                _reconstruct_row_by_selected_steps(
                    row=row,
                    selected_non_answer_step_ids=sample_to_keep_steps.get(sid, []),
                    selected_answer=sample_to_answer_selected.get(sid, False),
                    keep_answer_mode=args.reconstruct_keep_answer,
                    renumber_steps=renumber_steps,
                )
            )
        selected_original_rows = rebuilt_rows

    save_jsonl(os.path.join(args.output_dir, "step_selection_manifest.jsonl"), step_selected_rows)
    save_jsonl(os.path.join(args.output_dir, "sample_selection_manifest.jsonl"), selected_sample_rows)
    save_jsonl(
        os.path.join(args.output_dir, "selected_sample_ids.jsonl"),
        [{"sample_id": sid} for sid in valid_selected_ids],
    )
    save_selected_original_data(selected_rows=selected_original_rows, output_dir=args.output_dir, out_format=args.output_original_format)

    summary = {
        "score_dataset_path": args.score_dataset_path,
        "original_data_path": args.original_data_path,
        "score_fusion": {
            "score_col_a": args.score_col_a,
            "score_col_b": args.score_col_b,
            "score_weight_a": args.score_weight_a,
            "score_weight_b": args.score_weight_b,
        },
        "step_selection": {
            "mode": args.step_select_mode,
            "step_topk": args.step_topk,
            "step_top_ratio": args.step_top_ratio,
            "step_threshold": args.step_threshold,
            "step_min_keep": args.step_min_keep,
        },
        "sample_aggregation": {
            "sample_agg": args.sample_agg,
            "sample_agg_topk": args.sample_agg_topk,
            "sample_min_selected_cot_steps": args.sample_min_selected_steps,
        },
        "sample_selection": {
            "mode": args.sample_select_mode,
            "sample_topk": args.sample_topk,
            "sample_top_ratio": args.sample_top_ratio,
            "sample_threshold": args.sample_threshold,
        },
        "postprocess": {
            "postprocess_mode": args.postprocess_mode,
            "reconstruct_keep_answer": args.reconstruct_keep_answer,
            "reconstruct_step_renumber": (not args.no_reconstruct_step_renumber),
        },
        "num_step_rows": len(step_selected_rows),
        "num_samples_in_score": len(sample_rows),
        "num_selected_samples_before_range_check": len(selected_sample_ids),
        "num_selected_samples": len(valid_selected_ids),
        "num_selected_original_rows": len(valid_selected_ids),
        "dropped_selected_samples_out_of_original_range": dropped_out_of_range,
        "output_original_format": args.output_original_format,
    }

    with open(os.path.join(args.output_dir, "selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Selection finished: selected_samples=%d", len(valid_selected_ids))
    logger.info("Outputs saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
