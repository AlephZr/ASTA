#!/usr/bin/env python3
"""Benchmark forward-only proxy extraction against exact step gradients."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_proxy_grad import (  # noqa: E402
    _aggregate_step_proxy,
    _build_dataset_and_collator,
    _build_token_proxy,
    _init_model_for_proxy,
    _load_swift_args,
    _resolve_effective_lm_head_weight,
)
from analysis.validate_proxy_true_gradients import (  # noqa: E402
    exact_segment_gradients,
    load_sampled_source_rows,
    model_inputs_and_labels,
    read_jsonl,
    realign_records_to_batch,
    select_last_language_lora_parameters,
)
from utils.load_model_data import SwiftInstantiator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--input_file")
    parser.add_argument("--model_path")
    parser.add_argument("--proxy_dir")
    parser.add_argument("--num_traces", type=int, default=100)
    parser.add_argument("--warmup_traces", type=int, default=5)
    return parser.parse_args()


def load_proxy_records_only(
    proxy_dir: Path, sample_ids: Sequence[int]
) -> Dict[int, List[Dict[str, Any]]]:
    wanted = set(sample_ids)
    grouped: Dict[int, List[Dict[str, Any]]] = {sample_id: [] for sample_id in wanted}
    for row in read_jsonl(proxy_dir / "step_proxy_records.jsonl"):
        sample_id = int(row["sample_id"])
        if sample_id in wanted:
            grouped[sample_id].append(row)
    missing = [sample_id for sample_id, rows in grouped.items() if not rows]
    if missing:
        raise ValueError(f"Missing proxy records: {missing}")
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["step_id"]))
    return grouped


def assistant_text(row: Mapping[str, Any]) -> str:
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def run_proxy(
    model: torch.nn.Module,
    template: Any,
    batch: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    lm_head_weight: torch.Tensor,
) -> int:
    device = next(model.parameters()).device
    inputs, labels = model_inputs_and_labels(batch, device)
    attention_mask = inputs.get("attention_mask")
    template.register_post_encode_hook([model])
    try:
        with torch.no_grad():
            outputs = model(**inputs, use_cache=False)
            token_proxy = _build_token_proxy(
                logits=outputs.logits[0],
                labels=labels[0],
                lm_head_weight=lm_head_weight,
                attention_mask=(attention_mask[0] if attention_mask is not None else None),
            )
            steps = _aggregate_step_proxy(
                token_proxy=token_proxy,
                labels=labels[0],
                spans=[
                    {
                        "name": row["step_name"],
                        "span": row["span"],
                        "match_type": row.get("gradient_match_type", row.get("match_type")),
                    }
                    for row in records
                ],
                mode="mean",
                attention_mask=(attention_mask[0] if attention_mask is not None else None),
            )
    finally:
        template.remove_post_encode_hook()
    count = sum(step.get("vector") is not None for step in steps)
    if count == 0:
        raise ValueError("Proxy benchmark produced no valid step vectors")
    return count


def run_exact(
    model: torch.nn.Module,
    template: Any,
    batch: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    parameters: Sequence[torch.nn.Parameter],
) -> int:
    gradients, _ = exact_segment_gradients(
        model, template, batch, records, parameters
    )
    if not gradients:
        raise ValueError("Exact benchmark produced no gradients")
    return len(gradients)


def timed_cuda_call(device: torch.device, operation: Any) -> Dict[str, float]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = int(torch.cuda.memory_allocated(device))
    start = time.perf_counter()
    count = int(operation())
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    peak = int(torch.cuda.max_memory_allocated(device))
    return {
        "seconds": seconds,
        "segments": count,
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak,
        "incremental_peak_bytes": max(0, peak - baseline),
    }


def summarize_measurements(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    if not rows:
        raise ValueError("At least one measurement is required")
    seconds = [float(row["seconds"]) for row in rows]
    peaks = [float(row["incremental_peak_bytes"]) for row in rows]
    return {
        "count": len(rows),
        "total_seconds": sum(seconds),
        "mean_seconds": statistics.fmean(seconds),
        "median_seconds": statistics.median(seconds),
        "p90_seconds": float(np.quantile(seconds, 0.9)),
        "sample_std_seconds": statistics.stdev(seconds) if len(seconds) > 1 else 0.0,
        "traces_per_second": len(rows) / sum(seconds),
        "max_incremental_peak_bytes": max(peaks),
        "mean_incremental_peak_bytes": statistics.fmean(peaks),
    }


def render_markdown(summary: Mapping[str, Any]) -> str:
    proxy = summary["methods"]["proxy"]
    exact = summary["methods"]["exact"]
    return "\n".join(
        [
            "# Proxy Efficiency Benchmark",
            "",
            f"Measured traces: {summary['num_measured_traces']} after "
            f"{summary['warmup_traces']} unreported warm-up traces.",
            "",
            "| Method | Total s | Mean s/trace | Median | P90 | Traces/s | Max incremental GiB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| Forward-only proxy | {proxy['total_seconds']:.4f} | "
                f"{proxy['mean_seconds']:.4f} | {proxy['median_seconds']:.4f} | "
                f"{proxy['p90_seconds']:.4f} | {proxy['traces_per_second']:.4f} | "
                f"{proxy['max_incremental_peak_bytes'] / 2**30:.4f} |"
            ),
            (
                f"| Exact step gradients | {exact['total_seconds']:.4f} | "
                f"{exact['mean_seconds']:.4f} | {exact['median_seconds']:.4f} | "
                f"{exact['p90_seconds']:.4f} | {exact['traces_per_second']:.4f} | "
                f"{exact['max_incremental_peak_bytes'] / 2**30:.4f} |"
            ),
            "",
            f"Mean-time speedup: {summary['speedup_exact_over_proxy_mean']:.4f}x.",
            f"Median-time speedup: {summary['speedup_exact_over_proxy_median']:.4f}x.",
            "",
        ]
    )


def render_latex(summary: Mapping[str, Any]) -> str:
    proxy = summary["methods"]["proxy"]
    exact = summary["methods"]["exact"]
    return "\n".join(
        [
            "% Generated by analysis/benchmark_proxy_efficiency.py.",
            r"\paragraph{Measured proxy efficiency.}",
            (
                f"On the same {summary['num_measured_traces']} traces used for "
                "calibration (after five unreported warm-up traces), the "
                f"forward-only proxy is {summary['speedup_exact_over_proxy_mean']:.2f}$\\times$ "
                "faster on mean per-trace wall time than exact segment gradients. "
                "The exact calculation is restricted to the last language-layer "
                "LoRA parameters, making this a conservative comparison with "
                "full-parameter per-step backpropagation."
            ),
            "",
            r"\begin{table}[tbp]",
            r"\centering",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Method & Mean s/trace & Median & P90 & Peak GiB \\ ",
            r"\midrule",
            (
                f"Forward-only proxy & {proxy['mean_seconds']:.3f} & "
                f"{proxy['median_seconds']:.3f} & {proxy['p90_seconds']:.3f} & "
                f"{proxy['max_incremental_peak_bytes'] / 2**30:.2f} \\\\"
            ),
            (
                f"Exact step gradients & {exact['mean_seconds']:.3f} & "
                f"{exact['median_seconds']:.3f} & {exact['p90_seconds']:.3f} & "
                f"{exact['max_incremental_peak_bytes'] / 2**30:.2f} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Controlled efficiency comparison at batch size one. "
                r"CUDA synchronization brackets every measurement; model loading, "
                r"data encoding, and five warm-up traces are excluded. Peak memory "
                r"is incremental allocated memory above the loaded model.}"
            ),
            r"\label{tab:app_proxy_efficiency}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.sample_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    input_file = Path(args.input_file or manifest["input_file"])
    model_path = Path(args.model_path or manifest["model_path"])
    proxy_dir = Path(args.proxy_dir or manifest["proxy_dir"])
    chosen = manifest["samples"][: args.num_traces]
    sample_ids = [int(row["sample_id"]) for row in chosen]
    if len(sample_ids) <= args.warmup_traces:
        raise ValueError("num_traces must exceed warmup_traces")

    source_rows = load_sampled_source_rows(input_file, sample_ids)
    proxy_records = load_proxy_records_only(proxy_dir, sample_ids)
    ordered_raw_data = [source_rows[sample_id] for sample_id in sample_ids]
    swift_args = _load_swift_args(str(model_path))
    swift_args.data_seed = int(manifest.get("seed", 2027))
    swift_instance = SwiftInstantiator(swift_args)
    dataset, collator = _build_dataset_and_collator(
        swift_args=swift_args,
        template=swift_instance.template,
        raw_data=ordered_raw_data,
    )
    model = _init_model_for_proxy(swift_instance, dataset, use_prepare_model=True)
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    last_layer, parameter_names, parameters = select_last_language_lora_parameters(model)
    lm_head_weight = _resolve_effective_lm_head_weight(model.get_output_embeddings())
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Efficiency benchmark requires CUDA")

    measurements: Dict[str, List[Dict[str, float]]] = {"proxy": [], "exact": []}
    per_trace: List[Dict[str, Any]] = []
    for index, sample_id in enumerate(sample_ids):
        batch = collator([dataset[index]])
        aligned = realign_records_to_batch(
            proxy_records[sample_id],
            batch,
            swift_instance.tokenizer,
            assistant_text(source_rows[sample_id]),
        )
        operations = {
            "proxy": lambda: run_proxy(
                model, swift_instance.template, batch, aligned, lm_head_weight
            ),
            "exact": lambda: run_exact(
                model, swift_instance.template, batch, aligned, parameters
            ),
        }
        order = ("proxy", "exact") if index % 2 == 0 else ("exact", "proxy")
        trace_row: Dict[str, Any] = {"sample_id": sample_id, "order": list(order)}
        for method in order:
            result = timed_cuda_call(device, operations[method])
            trace_row[method] = result
            if index >= args.warmup_traces:
                measurements[method].append(result)
        trace_row["warmup"] = index < args.warmup_traces
        per_trace.append(trace_row)

    methods = {
        method: summarize_measurements(rows) for method, rows in measurements.items()
    }
    summary = {
        "sample_manifest": str(manifest_path.resolve()),
        "input_file": str(input_file.resolve()),
        "model_path": str(model_path.resolve()),
        "proxy_dir": str(proxy_dir.resolve()),
        "num_requested_traces": len(sample_ids),
        "warmup_traces": args.warmup_traces,
        "num_measured_traces": len(sample_ids) - args.warmup_traces,
        "batch_size": 1,
        "parameter_scope": {
            "last_language_layer": last_layer,
            "parameter_count": sum(parameter.numel() for parameter in parameters),
            "parameter_names": parameter_names,
        },
        "timing_protocol": {
            "alternating_order": True,
            "cuda_synchronize": True,
            "excludes_model_loading_and_encoding": True,
            "peak_memory": "incremental allocated bytes above loaded model",
        },
        "methods": methods,
        "speedup_exact_over_proxy_mean": (
            methods["exact"]["mean_seconds"] / methods["proxy"]["mean_seconds"]
        ),
        "speedup_exact_over_proxy_median": (
            methods["exact"]["median_seconds"] / methods["proxy"]["median_seconds"]
        ),
        "per_trace": per_trace,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "proxy_efficiency.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "proxy_efficiency.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    (output_dir / "proxy_efficiency.tex").write_text(
        render_latex(summary), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "per_trace"}, indent=2))


if __name__ == "__main__":
    main()
