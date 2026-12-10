#!/usr/bin/env python3
"""Build reproducible appendix statistics, case candidates, and score plots."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset, load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_dataset", required=True)
    parser.add_argument("--selection_manifest", required=True)
    parser.add_argument("--original_data", required=True)
    parser.add_argument("--full_data", required=True)
    parser.add_argument("--warmup_data", required=True)
    parser.add_argument("--variant_summary", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--answer_weight", type=float, default=0.7)
    return parser.parse_args()


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def count_nonempty_lines(path: str) -> int:
    count = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            count += bool(line.strip())
    return count


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical_digest(row: Dict[str, Any]) -> str:
    payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fused_score(row: Dict[str, Any], answer_weight: float) -> float | None:
    history = finite(row.get("hist_tracin_weighted"))
    answer = finite(row.get("final_tracin_weighted"))
    terms = []
    if history is not None:
        terms.append((1.0 - answer_weight, history))
    if answer is not None:
        terms.append((answer_weight, answer))
    denominator = sum(weight for weight, _ in terms)
    if denominator <= 0:
        return None
    return sum(weight * value for weight, value in terms) / denominator


def percentile_ranks(values: Sequence[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)
    order = np.argsort(values_array, kind="mergesort")
    ranks = np.empty(len(values_array), dtype=np.float64)
    ranks[order] = np.arange(len(values_array), dtype=np.float64)
    if len(values_array) <= 1:
        return np.ones(len(values_array), dtype=np.float64)
    return ranks / (len(values_array) - 1)


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values)
    probabilities = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    return sorted_values, probabilities


def extract_steps(text: str) -> List[str]:
    think_match = re.search(r"<think>\s*(.*?)\s*</think>", text, flags=re.DOTALL)
    reasoning = think_match.group(1) if think_match else text
    matches = list(re.finditer(r"(?im)^\s*Step\s+\d+\s*:\s*", reasoning))
    if not matches:
        return [reasoning.strip()] if reasoning.strip() else []
    steps = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(reasoning)
        steps.append(reasoning[start:end].strip())
    return steps


def summarize_array(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "max": float(np.max(array)),
    }


def choose_case_ids(sample_rows: Sequence[Dict[str, Any]]) -> List[tuple[str, int]]:
    selected = [row for row in sample_rows if row["selected"]]
    rejected = [row for row in sample_rows if not row["selected"]]
    choices = [
        ("high_value_low_dispersion", max(selected, key=lambda row: row["mean"] - row["std"])),
        ("selected_with_heterogeneous_steps", max(selected, key=lambda row: row["std"])),
        ("rejected_with_one_strong_step", max(rejected, key=lambda row: row["maximum"] - row["mean"])),
        ("low_value_trace", min(rejected, key=lambda row: row["mean"])),
    ]
    return [(label, int(row["sample_id"])) for label, row in choices]


def plot_distributions(
    step_percentiles: np.ndarray,
    step_selected: np.ndarray,
    output_dir: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.16,
            "grid.linestyle": "-",
            "lines.linewidth": 2.2,
        }
    )
    colors = {"ASTA-selected": "#D55E00", "Unselected": "#0072B2"}
    fig, ax = plt.subplots(figsize=(4.0, 2.75))

    series = (
        ("ASTA-selected", step_selected, "-"),
        ("Unselected", ~step_selected, "--"),
    )
    for label, mask, linestyle in series:
        x, y = empirical_cdf(step_percentiles[mask])
        ax.plot(
            x,
            y,
            label=label,
            color=colors[label],
            linewidth=2.2,
            linestyle=linestyle,
        )
    ax.set_xlabel("Global step-utility percentile")
    ax.set_ylabel("Empirical CDF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)

    ax.axhline(
        0.5,
        color="#777777",
        linewidth=0.9,
        linestyle=(0, (4, 3)),
        alpha=0.45,
        zorder=0,
    )
    ax.text(
        0.985,
        0.485,
        r"$F(x)=0.5$",
        color="#666666",
        fontsize=7,
        ha="right",
        va="top",
    )
    medians = (
        (
            "Unselected",
            float(np.median(step_percentiles[~step_selected])),
            "right",
            (-4, 6),
            "bottom",
        ),
        (
            "ASTA-selected",
            float(np.median(step_percentiles[step_selected])),
            "left",
            (6, -14),
            "top",
        ),
    )
    for label, median, alignment, text_offset, vertical_alignment in medians:
        ax.vlines(
            median,
            ymin=0,
            ymax=0.5,
            color=colors[label],
            linewidth=1.2,
            linestyle=":",
            alpha=0.85,
            zorder=1,
        )
        ax.plot(median, 0.5, marker="o", markersize=3.5, color=colors[label], zorder=3)
        ax.annotate(
            f"{label} {median:.3f}",
            xy=(median, 0.5),
            xytext=text_offset,
            textcoords="offset points",
            color=colors[label],
            fontsize=7,
            ha=alignment,
            va=vertical_alignment,
        )

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig_step_score_distribution.pdf"))
    fig.savefig(os.path.join(output_dir, "fig_step_score_distribution.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    score_dataset = load_from_disk(args.score_dataset)
    if not isinstance(score_dataset, Dataset):
        raise ValueError("score_dataset must contain one Dataset")
    original_rows = read_jsonl(args.original_data)
    warmup_rows = read_jsonl(args.warmup_data)
    manifest_rows = read_jsonl(args.selection_manifest)
    selected_ids = {
        int(row["sample_id"])
        for row in manifest_rows
        if bool(row.get("selected_sample", False))
    }

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    match_types: Dict[str, int] = defaultdict(int)
    for row in score_dataset:
        if str(row.get("step_name", "")) == "answer":
            continue
        value = fused_score(row, args.answer_weight)
        if value is None:
            continue
        grouped[int(row["sample_id"])].append(
            {
                "step_id": int(row["step_id"]),
                "step_name": str(row["step_name"]),
                "match_type": str(row.get("match_type", "")),
                "num_tokens": int(row.get("num_tokens", 0)),
                "history": finite(row.get("hist_tracin_weighted")),
                "answer": finite(row.get("final_tracin_weighted")),
                "score": value,
            }
        )
        match_types[str(row.get("match_type", "unknown"))] += 1

    sample_rows: List[Dict[str, Any]] = []
    all_step_scores: List[float] = []
    all_step_selected: List[bool] = []
    total_reasoning_steps = sum(len(steps) for steps in grouped.values())
    for sample_id in sorted(grouped):
        steps = sorted(grouped[sample_id], key=lambda row: row["step_id"])
        retained_steps = [row for row in steps if row["score"] >= 0.0]
        if not retained_steps:
            retained_steps = [max(steps, key=lambda row: row["score"])]
        retained_ids = {row["step_id"] for row in retained_steps}
        for row in steps:
            row["retained_for_aggregation"] = row["step_id"] in retained_ids
        values = np.asarray([row["score"] for row in retained_steps], dtype=np.float64)
        all_values = np.asarray([row["score"] for row in steps], dtype=np.float64)
        selected = sample_id in selected_ids
        sample_rows.append(
            {
                "sample_id": sample_id,
                "selected": selected,
                "num_steps": len(steps),
                "num_retained_steps": len(retained_steps),
                "num_step_tokens": int(sum(row["num_tokens"] for row in steps)),
                "mean": float(np.mean(values)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "std": float(np.std(values)),
                "all_step_std": float(np.std(all_values)),
            }
        )
        all_step_scores.extend(all_values.tolist())
        all_step_selected.extend([selected] * len(all_values))

    step_percentiles = percentile_ranks(all_step_scores)
    step_selected = np.asarray(all_step_selected, dtype=bool)

    warmup_digests = {canonical_digest(row) for row in warmup_rows}
    selected_digests = {
        canonical_digest(original_rows[sample_id])
        for sample_id in selected_ids
        if 0 <= sample_id < len(original_rows)
    }
    selected_steps = [row["num_steps"] for row in sample_rows if row["selected"]]
    remaining_steps = [row["num_steps"] for row in sample_rows if not row["selected"]]
    selected_tokens = [row["num_step_tokens"] for row in sample_rows if row["selected"]]
    remaining_tokens = [row["num_step_tokens"] for row in sample_rows if not row["selected"]]

    with open(args.variant_summary, "r", encoding="utf-8") as handle:
        variant_summary = json.load(handle)

    pool_size = len(original_rows)
    full_size = count_nonempty_lines(args.full_data)
    summary = {
        "full_mmathcot_samples": full_size,
        "candidate_pool_samples": pool_size,
        "candidate_pool_fraction_of_full": pool_size / full_size,
        "num_reasoning_steps": total_reasoning_steps,
        "mean_steps_per_trace": total_reasoning_steps / pool_size,
        "num_scored_reasoning_steps": len(all_step_scores),
        "selection_budgets": {
            f"{int(ratio * 100)}%": int(math.ceil(ratio * pool_size))
            for ratio in (0.05, 0.10, 0.15, 0.20)
        },
        "selected_samples": len(selected_ids),
        "warmup_samples": len(warmup_rows),
        "warmup_selected_overlap": len(warmup_digests & selected_digests),
        "warmup_selected_overlap_fraction": len(warmup_digests & selected_digests)
        / max(1, len(warmup_digests)),
        "step_match_types": dict(sorted(match_types.items())),
        "selected_step_count": summarize_array(selected_steps),
        "remaining_step_count": summarize_array(remaining_steps),
        "selected_step_tokens": summarize_array(selected_tokens),
        "remaining_step_tokens": summarize_array(remaining_tokens),
        "selected_step_utility_percentile": summarize_array(step_percentiles[step_selected]),
        "remaining_step_utility_percentile": summarize_array(step_percentiles[~step_selected]),
        "aggregation_and_trace_comparisons": variant_summary,
    }
    with open(os.path.join(args.output_dir, "appendix_statistics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    case_rows = []
    for label, sample_id in choose_case_ids(sample_rows):
        source = original_rows[sample_id]
        assistant_text = str(source["messages"][-1]["content"])
        step_texts = extract_steps(assistant_text)
        steps = sorted(grouped[sample_id], key=lambda row: row["step_id"])
        case_rows.append(
            {
                "case_type": label,
                "sample_id": sample_id,
                "selected": sample_id in selected_ids,
                "question": source["messages"][0]["content"],
                "answer": assistant_text.split("</think>")[-1].strip(),
                "steps": [
                    {
                        **step,
                        "text": step_texts[index] if index < len(step_texts) else "",
                    }
                    for index, step in enumerate(steps)
                ],
            }
        )
    write_jsonl(os.path.join(args.output_dir, "case_candidates.jsonl"), case_rows)
    write_jsonl(os.path.join(args.output_dir, "sample_statistics.jsonl"), sample_rows)

    plot_distributions(
        step_percentiles,
        step_selected,
        args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
