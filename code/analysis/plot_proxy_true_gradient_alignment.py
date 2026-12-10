#!/usr/bin/env python3
"""Plot rank agreement between proxy and exact-gradient utilities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step_pairs", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--basename",
        default="fig_proxy_true_gradient_alignment",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def finite_pairs(
    rows: Sequence[Dict[str, Any]], first: str, second: str
) -> tuple[np.ndarray, np.ndarray]:
    pairs: List[tuple[float, float]] = []
    for row in rows:
        left = float(row[first])
        right = float(row[second])
        if math.isfinite(left) and math.isfinite(right):
            pairs.append((left, right))
    if len(pairs) < 2:
        raise ValueError(f"Need at least two finite {first}/{second} pairs")
    array = np.asarray(pairs, dtype=np.float64)
    return array[:, 0], array[:, 1]


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def style_axis(ax: plt.Axes) -> None:
    ax.plot(
        [0, 1],
        [0, 1],
        color="#777777",
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        alpha=0.65,
        zorder=0,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Proxy utility rank percentile")
    ax.set_ylabel("Exact-gradient utility rank percentile")


def main() -> None:
    args = parse_args()
    step_rows = list(read_jsonl(args.step_pairs))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    trace_rows = metrics["trace_level"]["trace_scores"]

    step_proxy, step_true = finite_pairs(
        step_rows, "proxy_utility", "true_utility"
    )
    trace_proxy, trace_true = finite_pairs(
        trace_rows, "proxy_score", "true_score"
    )
    step_proxy_rank = percentile_ranks(step_proxy)
    step_true_rank = percentile_ranks(step_true)
    trace_proxy_rank = percentile_ranks(trace_proxy)
    trace_true_rank = percentile_ranks(trace_true)

    global_metrics = metrics["global"]
    trace_metrics = metrics["trace_level"]["matched_threshold_aggregation"]
    if len(step_proxy) != int(global_metrics["num_steps"]):
        raise ValueError("Step-pair count does not match summary.json")
    if len(trace_proxy) != int(metrics["trace_level"]["num_traces"]):
        raise ValueError("Trace count does not match summary.json")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.12,
        }
    )

    fig = plt.figure(figsize=(7.1, 2.85))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=(1.0, 0.045, 0.14, 1.0),
        wspace=0.28,
    )
    step_ax = fig.add_subplot(grid[0, 0])
    color_ax = fig.add_subplot(grid[0, 1])
    trace_ax = fig.add_subplot(grid[0, 3])

    density = step_ax.hexbin(
        step_proxy_rank,
        step_true_rank,
        gridsize=18,
        extent=(0, 1, 0, 1),
        mincnt=1,
        cmap="Blues",
        linewidths=0.15,
    )
    colorbar = fig.colorbar(density, cax=color_ax)
    colorbar.set_label("Step count", fontsize=8)
    colorbar.ax.yaxis.set_label_position("left")
    colorbar.ax.tick_params(labelsize=7)
    trace_ax.scatter(
        trace_proxy_rank,
        trace_true_rank,
        s=24,
        color="#D55E00",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.82,
        zorder=2,
    )

    for ax in (step_ax, trace_ax):
        style_axis(ax)
    trace_ax.set_ylabel("")
    step_ax.set_title("(a) Step level")
    trace_ax.set_title("(b) Sample level")
    step_ax.text(
        0.04,
        0.96,
        f"n={len(step_proxy):,}\nSpearman $\\rho$={global_metrics['spearman']:.3f}",
        transform=step_ax.transAxes,
        ha="left",
        va="top",
    )
    trace_ax.text(
        0.04,
        0.96,
        f"n={len(trace_proxy):,}\nSpearman $\\rho$={trace_metrics['spearman']:.3f}",
        transform=trace_ax.transAxes,
        ha="left",
        va="top",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / f"{args.basename}.pdf")
    fig.savefig(args.output_dir / f"{args.basename}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
