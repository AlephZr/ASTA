"""Compute ASTA step utilities from saved forward-only proxy vectors.

Paper mapping (Step-Utility Estimation):
- compare each step with the answer reference
- compare each noninitial step with its ordered history reference
- fuse answer and history signals downstream during sample selection

Implementation options used by the hyperparameter studies:
- final reference as answer/cot_answer/suffix
- multi-checkpoint weighted fusion
- cumulative, sliding-window, or exponential history aggregation
"""

import argparse
import json
import os
import sys
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import torch
from datasets import Dataset
from swift.utils import get_logger

logger = get_logger()


class HistoryAggregator:
    def __init__(self, strategy: str, window: int = 4, ema_alpha: float = 0.9):
        self.strategy = strategy
        self.window = window
        self.ema_alpha = ema_alpha
        self.count: int = 0
        self.sum_vec: Optional[torch.Tensor] = None
        self.ema_vec: Optional[torch.Tensor] = None
        self.window_queue: deque[torch.Tensor] = deque()
        self.reset()

    def reset(self):
        self.count = 0
        self.sum_vec: Optional[torch.Tensor] = None
        self.ema_vec: Optional[torch.Tensor] = None
        self.window_queue: deque[torch.Tensor] = deque()

    def get(self) -> Optional[torch.Tensor]:
        if self.count == 0:
            return None
        if self.strategy == "cumulative_mean":
            return self.sum_vec / self.count
        if self.strategy == "window_mean":
            return self.sum_vec / self.count
        if self.strategy == "ema":
            return self.ema_vec
        raise ValueError(f"Unknown history strategy: {self.strategy}")

    def update(self, vec: torch.Tensor):
        if self.strategy == "ema":
            if self.ema_vec is None:
                self.ema_vec = vec.clone()
            else:
                self.ema_vec = self.ema_alpha * self.ema_vec + (1.0 - self.ema_alpha) * vec
            self.count += 1
            return

        if self.strategy == "window_mean":
            if self.sum_vec is None:
                self.sum_vec = vec.clone()
            else:
                self.sum_vec = self.sum_vec + vec
            self.window_queue.append(vec)
            self.count += 1
            if self.count > self.window:
                oldest = self.window_queue.popleft()
                self.sum_vec = self.sum_vec - oldest
                self.count -= 1
            return

        if self.strategy == "cumulative_mean":
            if self.sum_vec is None:
                self.sum_vec = vec.clone()
            else:
                self.sum_vec = self.sum_vec + vec
            self.count += 1
            return

        raise ValueError(f"Unknown history strategy: {self.strategy}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Compute TracIn scores for proxy step vectors")
    parser.add_argument("--proxy_dir", type=str, default="", help="Single checkpoint proxy directory")
    parser.add_argument("--proxy_dirs", type=str, nargs="+", default=None, help="Multiple checkpoint proxy directories")
    parser.add_argument("--ckpt_labels", type=str, nargs="+", default=None, help="Checkpoint labels for output columns")
    parser.add_argument("--checkpoint_weights", type=float, nargs="+", default=None, help="Weights for checkpoint fusion")
    parser.add_argument("--output_path", type=str, required=True, help="Output dataset directory")
    parser.add_argument("--history_agg", type=str, default="cumulative_mean", choices=["cumulative_mean", "window_mean", "ema"], help="Historical aggregation strategy")
    parser.add_argument("--history_window", type=int, default=4, help="Window size for window_mean")
    parser.add_argument("--history_ema_alpha", type=float, default=0.9, help="EMA alpha for ema")
    parser.add_argument(
        "--final_step_choice",
        type=str,
        default="answer",
        choices=["answer", "cot_answer", "suffix"],
        help="Final reference: answer, cot_answer, or suffix (token-weighted mean over future steps j>k)",
    )
    parser.add_argument(
        "--score_answer_final",
        action="store_true",
        help="Also compute final_tracin for answer rows (default keeps NaN for answer rows)",
    )
    args = parser.parse_args()
    _validate_args(args)
    return args


def _validate_args(args: argparse.Namespace) -> None:
    if args.proxy_dirs is None:
        if not args.proxy_dir:
            raise ValueError("Provide either --proxy_dir or --proxy_dirs")
        args.proxy_dirs = [args.proxy_dir]

    if not args.proxy_dirs:
        raise ValueError("proxy_dirs cannot be empty")

    if args.ckpt_labels is None:
        args.ckpt_labels = [f"ckpt_{i}" for i in range(len(args.proxy_dirs))]
    if len(args.ckpt_labels) != len(args.proxy_dirs):
        raise ValueError("Length of --ckpt_labels must match number of --proxy_dirs")

    if args.checkpoint_weights is None:
        args.checkpoint_weights = [1.0 / len(args.proxy_dirs)] * len(args.proxy_dirs)
    if len(args.checkpoint_weights) != len(args.proxy_dirs):
        raise ValueError("Length of --checkpoint_weights must match number of --proxy_dirs")

    s = float(sum(args.checkpoint_weights))
    if s <= 0:
        raise ValueError("Sum of checkpoint weights must be > 0")
    args.checkpoint_weights = [w / s for w in args.checkpoint_weights]


def _load_proxy_records(records_path: str) -> List[Dict]:
    records: List[Dict] = []
    with open(records_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {records_path}:{line_no}: {e}") from e
    return records


def _validate_and_sort_records(records: List[Dict], vectors: torch.Tensor) -> List[Dict]:
    indexed = list(enumerate(records))
    indexed.sort(key=lambda x: (int(x[1].get("sample_id", -1)), int(x[1].get("step_id", -1))))
    sorted_records = [row for _, row in indexed]

    vec_rows = int(vectors.shape[0])
    for idx, row in enumerate(sorted_records):
        vidx = row.get("vector_idx")
        if vidx is None:
            continue
        vidx = int(vidx)
        if vidx < 0 or vidx >= vec_rows:
            raise ValueError(
                f"Invalid vector_idx={vidx} at row {idx} (sample_id={row.get('sample_id')}, step_id={row.get('step_id')}); tensor rows={vec_rows}"
            )
    return sorted_records


def _load_proxy_checkpoint(proxy_dir: str) -> Tuple[List[Dict], torch.Tensor]:
    records_path = os.path.join(proxy_dir, "step_proxy_records.jsonl")
    tensor_path = os.path.join(proxy_dir, "step_proxy_tensor.pt")

    if not os.path.exists(records_path):
        raise FileNotFoundError(f"Records file not found: {records_path}")
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"Tensor file not found: {tensor_path}")

    records = _load_proxy_records(records_path)
    vectors = torch.load(tensor_path, map_location="cpu")
    if not torch.is_tensor(vectors):
        vectors = torch.tensor(vectors)
    vectors = vectors.float().cpu()
    records = _validate_and_sort_records(records, vectors)
    return records, vectors


def _assert_record_alignment(base_records: List[Dict], other_records: List[Dict], label: str) -> None:
    if len(base_records) != len(other_records):
        raise ValueError(f"Record length mismatch for {label}: {len(other_records)} vs {len(base_records)}")
    fields = ("sample_id", "step_id", "step_name")
    for i, (a, b) in enumerate(zip(base_records, other_records)):
        if any(a.get(f) != b.get(f) for f in fields):
            raise ValueError(
                f"Record alignment mismatch for {label} at row {i}: "
                f"base=({a.get('sample_id')},{a.get('step_id')},{a.get('step_name')}) "
                f"other=({b.get('sample_id')},{b.get('step_id')},{b.get('step_name')})"
            )


def _choose_final_reference(
    group_positions: List[int],
    records: List[Dict],
    vectors: torch.Tensor,
    choice: str,
) -> Tuple[Optional[torch.Tensor], Optional[int]]:
    valid_positions = [
        p for p in group_positions
        if records[p].get("vector_idx") is not None and 0 <= int(records[p].get("vector_idx")) < int(vectors.shape[0])
    ]
    if not valid_positions:
        return None, None

    if choice == "cot_answer":
        vecs: List[torch.Tensor] = []
        weights: List[float] = []
        for p in valid_positions:
            vidx = int(records[p]["vector_idx"])
            vecs.append(vectors[vidx])
            ntok = int(records[p].get("num_tokens", 0))
            weights.append(float(ntok if ntok > 0 else 1))
        w = torch.tensor(weights, dtype=torch.float32)
        mat = torch.stack(vecs, dim=0)
        final_vec = (mat * w[:, None]).sum(dim=0) / w.sum()
        return final_vec, None

    if choice != "answer":
        raise ValueError(f"Unknown final_step_choice: {choice}")

    answer_positions = [p for p in valid_positions if str(records[p].get("step_name", "")) == "answer"]
    final_pos = answer_positions[-1] if answer_positions else valid_positions[-1]

    final_vidx = int(records[final_pos]["vector_idx"])
    return vectors[final_vidx], final_pos


def _build_suffix_references(
    group_positions: List[int],
    records: List[Dict],
    vectors: torch.Tensor,
) -> Dict[int, Optional[torch.Tensor]]:
    refs: Dict[int, Optional[torch.Tensor]] = {}

    vec_dim = int(vectors.shape[1])
    suffix_sum = torch.zeros((vec_dim,), dtype=vectors.dtype)
    suffix_weight_sum = 0.0

    # Reverse scan so each step uses strictly future positions as suffix target.
    for pos in reversed(group_positions):
        refs[pos] = (suffix_sum / suffix_weight_sum) if suffix_weight_sum > 0 else None

        row = records[pos]
        vidx = row.get("vector_idx")
        if vidx is None:
            continue
        vidx = int(vidx)
        if vidx < 0 or vidx >= int(vectors.shape[0]):
            continue

        ntok = int(row.get("num_tokens", 0))
        weight = float(ntok if ntok > 0 else 1)
        suffix_sum = suffix_sum + vectors[vidx] * weight
        suffix_weight_sum += weight

    return refs


def compute_proxy_scores(
    records: List[Dict],
    vectors: torch.Tensor,
    history_agg: str,
    history_window: int,
    history_ema_alpha: float,
    final_step_choice: str,
    score_answer_final: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    total = len(records)
    hist_scores = torch.full((total,), float("nan"), dtype=torch.float32)
    final_scores = torch.full((total,), float("nan"), dtype=torch.float32)

    groups: Dict[int, List[int]] = defaultdict(list)
    for pos, row in enumerate(records):
        groups[int(row.get("sample_id", -1))].append(pos)

    for _, positions in groups.items():
        final_vec: Optional[torch.Tensor] = None
        final_pos: Optional[int] = None
        suffix_refs: Optional[Dict[int, Optional[torch.Tensor]]] = None

        if final_step_choice == "suffix":
            suffix_refs = _build_suffix_references(positions, records, vectors)
        else:
            final_vec, final_pos = _choose_final_reference(positions, records, vectors, final_step_choice)

        aggregator = HistoryAggregator(history_agg, history_window, history_ema_alpha)

        for pos in positions:
            row = records[pos]
            vidx = row.get("vector_idx")
            if vidx is None:
                continue
            cur_vec = vectors[int(vidx)]
            is_answer = str(row.get("step_name", "")) == "answer"

            hist_vec = aggregator.get()
            if hist_vec is not None:
                hist_scores[pos] = torch.dot(cur_vec, hist_vec)

            if final_vec is not None:
                skip_self_ref = final_pos is not None and pos == final_pos
                if (not skip_self_ref) and ((not is_answer) or score_answer_final):
                    final_scores[pos] = torch.dot(cur_vec, final_vec)

            if suffix_refs is not None:
                suffix_vec = suffix_refs.get(pos)
                if suffix_vec is not None and ((not is_answer) or score_answer_final):
                    final_scores[pos] = torch.dot(cur_vec, suffix_vec)

            if not is_answer:
                aggregator.update(cur_vec)

    return hist_scores, final_scores


def _weighted_nan_sum(score_list: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    weighted = torch.zeros_like(score_list[0])
    any_valid = torch.zeros_like(score_list[0], dtype=torch.bool)
    for score, weight in zip(score_list, weights):
        valid = ~torch.isnan(score)
        any_valid |= valid
        weighted[valid] += score[valid] * float(weight)
    weighted[~any_valid] = float("nan")
    return weighted


def save_results(
    records: List[Dict],
    per_ckpt_hist: Dict[str, torch.Tensor],
    per_ckpt_final: Dict[str, torch.Tensor],
    checkpoint_weights: Dict[str, float],
    output_path: str,
    final_step_choice: str,
) -> None:
    os.makedirs(output_path, exist_ok=True)

    labels = list(per_ckpt_hist.keys())
    hist_weighted = _weighted_nan_sum([per_ckpt_hist[l] for l in labels], [checkpoint_weights[l] for l in labels])
    final_weighted = _weighted_nan_sum([per_ckpt_final[l] for l in labels], [checkpoint_weights[l] for l in labels])

    dataset_dict = {
        "sample_id": [int(r.get("sample_id", -1)) for r in records],
        "step_id": [int(r.get("step_id", -1)) for r in records],
        "step_name": [str(r.get("step_name", "")) for r in records],
        "match_type": [str(r.get("match_type", "none")) for r in records],
        "num_tokens": [int(r.get("num_tokens", 0)) for r in records],
        "vector_idx": [(-1 if r.get("vector_idx") is None else int(r.get("vector_idx"))) for r in records],
        "hist_tracin": hist_weighted.cpu().numpy(),
        "final_tracin": final_weighted.cpu().numpy(),
        "hist_tracin_weighted": hist_weighted.cpu().numpy(),
        "final_tracin_weighted": final_weighted.cpu().numpy(),
    }

    for label in labels:
        dataset_dict[f"{label}-hist_tracin"] = per_ckpt_hist[label].cpu().numpy()
        dataset_dict[f"{label}-final_tracin"] = per_ckpt_final[label].cpu().numpy()

    dataset = Dataset.from_dict(dataset_dict)
    dataset.save_to_disk(output_path)

    summary = {
        "num_records": len(records),
        "final_step_choice": final_step_choice,
        "checkpoints": [{"label": l, "weight": float(checkpoint_weights[l])} for l in labels],
        "num_hist_non_nan": int(torch.sum(~torch.isnan(hist_weighted)).item()),
        "num_final_non_nan": int(torch.sum(~torch.isnan(final_weighted)).item()),
    }
    with open(os.path.join(output_path, "meta_proxy_score.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Proxy score dataset saved to %s", output_path)
    logger.info("Summary: %s", summary)


def main() -> None:
    args = parse_args()

    base_records: Optional[List[Dict]] = None
    per_ckpt_hist: Dict[str, torch.Tensor] = {}
    per_ckpt_final: Dict[str, torch.Tensor] = {}
    weights_map: Dict[str, float] = {}

    for proxy_dir, label, weight in zip(args.proxy_dirs, args.ckpt_labels, args.checkpoint_weights):
        records, vectors = _load_proxy_checkpoint(proxy_dir)
        if base_records is None:
            base_records = records
        else:
            _assert_record_alignment(base_records, records, label)

        hist_scores, final_scores = compute_proxy_scores(
            records=records,
            vectors=vectors,
            history_agg=args.history_agg,
            history_window=args.history_window,
            history_ema_alpha=args.history_ema_alpha,
            final_step_choice=args.final_step_choice,
            score_answer_final=args.score_answer_final,
        )

        per_ckpt_hist[label] = hist_scores
        per_ckpt_final[label] = final_scores
        weights_map[label] = float(weight)

        logger.info("Computed proxy scores for %s (%s)", label, proxy_dir)

    if base_records is None:
        raise ValueError("No records loaded from proxy directories")

    save_results(
        records=base_records,
        per_ckpt_hist=per_ckpt_hist,
        per_ckpt_final=per_ckpt_final,
        checkpoint_weights=weights_map,
        output_path=args.output_path,
        final_step_choice=args.final_step_choice,
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as e:
        logger.error("Failed to compute proxy scores: %s", e, exc_info=True)
        sys.exit(1)
