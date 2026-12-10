#!/usr/bin/env python3
"""Calibrate ASTA step proxies against exact local parameter gradients.

Paper mapping (Proxy/Exact-Gradient Consistency): this module samples a fixed
set of reasoning samples, computes exact gradients in the declared local LoRA
parameter subspace, and reports step- and sample-level ranking agreement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_proxy_grad import (
    _build_dataset_and_collator,
    _init_model_for_proxy,
    _load_swift_args,
)
from utils.cot_masking import find_all_step_spans_reverse
from utils.load_model_data import SwiftInstantiator


IGNORE_INDEX = -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--proxy_dir", required=True)
    parser.add_argument("--selection_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_traces", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--answer_weight", type=float, default=0.7)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--max_gpu_hours", type=float, default=2.0)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def choose_stratified_samples(
    rows: Sequence[Mapping[str, Any]], num_traces: int, seed: int
) -> List[Dict[str, Any]]:
    if num_traces <= 0:
        raise ValueError("num_traces must be positive")
    buckets: Dict[Tuple[bool, int], List[Dict[str, Any]]] = defaultdict(list)
    for selected in (True, False):
        group = sorted(
            (
                row
                for row in rows
                if bool(row.get("selected_sample", False)) is selected
            ),
            key=lambda row: (float(row["sample_score"]), int(row["sample_id"])),
        )
        for rank, row in enumerate(group):
            quartile = min(3, int(4 * rank / max(1, len(group))))
            buckets[(selected, quartile)].append(dict(row))

    rng = random.Random(seed)
    bucket_order = [
        (selected, quartile)
        for quartile in range(4)
        for selected in (True, False)
    ]
    for bucket in buckets.values():
        rng.shuffle(bucket)

    chosen: List[Dict[str, Any]] = []
    offsets = defaultdict(int)
    while len(chosen) < num_traces:
        progress = False
        for key in bucket_order:
            offset = offsets[key]
            bucket = buckets.get(key, [])
            if offset >= len(bucket):
                continue
            row = dict(bucket[offset])
            row["stratum_selected"] = key[0]
            row["stratum_quartile"] = key[1]
            chosen.append(row)
            offsets[key] += 1
            progress = True
            if len(chosen) == num_traces:
                break
        if not progress:
            raise ValueError(
                f"Only {len(chosen)} samples available for requested {num_traces}"
            )
    return chosen


def load_sampled_source_rows(
    input_file: Path, sample_ids: Sequence[int]
) -> Dict[int, Dict[str, Any]]:
    wanted = set(sample_ids)
    result: Dict[int, Dict[str, Any]] = {}
    for sample_id, row in enumerate(read_jsonl(input_file)):
        if sample_id in wanted:
            result[sample_id] = row
        if len(result) == len(wanted):
            break
    missing = wanted.difference(result)
    if missing:
        raise ValueError(f"Sample IDs missing from input data: {sorted(missing)}")
    return result


def load_sampled_proxy_records(
    proxy_dir: Path, sample_ids: Sequence[int]
) -> Tuple[Dict[int, List[Dict[str, Any]]], torch.Tensor]:
    wanted = set(sample_ids)
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(proxy_dir / "step_proxy_records.jsonl"):
        sample_id = int(row["sample_id"])
        if sample_id in wanted:
            grouped[sample_id].append(row)
    missing = wanted.difference(grouped)
    if missing:
        raise ValueError(f"Sample IDs missing from proxy records: {sorted(missing)}")
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["step_id"]))

    try:
        vectors = torch.load(
            proxy_dir / "step_proxy_tensor.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
    except TypeError:
        vectors = torch.load(proxy_dir / "step_proxy_tensor.pt", map_location="cpu")
    if not torch.is_tensor(vectors):
        raise TypeError("step_proxy_tensor.pt must contain one tensor")
    return grouped, vectors


def proxy_step_utilities(
    records: Sequence[Mapping[str, Any]],
    vectors: torch.Tensor,
    answer_weight: float,
) -> Dict[int, Dict[str, float]]:
    reasoning = [
        row
        for row in records
        if str(row.get("step_name")) != "answer"
        and row.get("vector_idx") is not None
    ]
    answers = [
        row
        for row in records
        if str(row.get("step_name")) == "answer"
        and row.get("vector_idx") is not None
    ]
    if not reasoning or not answers:
        raise ValueError("Every sampled trace needs reasoning and answer proxy vectors")
    answer = vectors[int(answers[-1]["vector_idx"])].float()
    history: List[torch.Tensor] = []
    result: Dict[int, Dict[str, float]] = {}
    for row in reasoning:
        current = vectors[int(row["vector_idx"])].float()
        answer_score = float(torch.dot(current, answer).item())
        history_score = None
        if history:
            history_mean = torch.stack(history).mean(dim=0)
            history_score = float(torch.dot(current, history_mean).item())
            utility = (
                answer_weight * answer_score
                + (1.0 - answer_weight) * history_score
            )
        else:
            utility = answer_score
        result[int(row["step_id"])] = {
            "proxy_answer": answer_score,
            "proxy_history": history_score,
            "proxy_utility": utility,
        }
        history.append(current)
    return result


def select_last_language_lora_parameters(
    model: torch.nn.Module,
) -> Tuple[int, List[str], List[torch.nn.Parameter]]:
    pattern = re.compile(r"language_model\.layers\.(\d+)\.")
    layer_ids = []
    for name, _ in model.named_parameters():
        match = pattern.search(name)
        if match and "lora_" in name:
            layer_ids.append(int(match.group(1)))
    if not layer_ids:
        raise ValueError("No language-model LoRA parameters found")
    last_layer = max(layer_ids)

    names: List[str] = []
    parameters: List[torch.nn.Parameter] = []
    marker = f"language_model.layers.{last_layer}."
    for name, parameter in model.named_parameters():
        keep = marker in name and "lora_" in name
        parameter.requires_grad_(keep)
        if keep:
            names.append(name)
            parameters.append(parameter)
    if not parameters:
        raise ValueError(f"No LoRA parameters found in language layer {last_layer}")
    return last_layer, names, parameters


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def model_inputs_and_labels(
    batch: Mapping[str, Any], device: torch.device
) -> Tuple[Dict[str, Any], torch.Tensor]:
    inputs = move_to_device(dict(batch), device)
    inputs.pop("sample_id", None)
    labels = inputs.pop("labels")
    inputs.pop("compute_loss_func", None)
    inputs.pop("loss_scale", None)
    inputs.pop("text_position_ids", None)
    inputs.pop("channel", None)
    return inputs, labels


def realign_records_to_batch(
    records: Sequence[Mapping[str, Any]],
    batch: Mapping[str, Any],
    tokenizer: Any,
    assistant_text: str,
) -> List[Dict[str, Any]]:
    input_ids = batch["input_ids"][0].detach().cpu().tolist()
    labels = batch["labels"][0].detach().cpu().tolist()
    fresh_spans = find_all_step_spans_reverse(
        tokenizer=tokenizer,
        encoded={"input_ids": input_ids, "labels": labels},
        assistant_text=assistant_text,
        include_answer=True,
    )
    fresh_by_name = {str(row["name"]): row for row in fresh_spans}
    aligned: List[Dict[str, Any]] = []
    for record in records:
        name = str(record["step_name"])
        fresh = fresh_by_name.get(name)
        if fresh is None or not fresh.get("span"):
            raise ValueError(f"Unable to realign segment {name}")
        updated = dict(record)
        updated["span"] = [int(value) for value in fresh["span"]]
        updated["gradient_match_type"] = str(fresh.get("match_type", "none"))
        aligned.append(updated)
    return aligned


def segment_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    records: Sequence[Mapping[str, Any]],
) -> List[Tuple[Mapping[str, Any], torch.Tensor, int]]:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    token_losses = F.cross_entropy(
        shift_logits.transpose(1, 2),
        shift_labels,
        reduction="none",
        ignore_index=IGNORE_INDEX,
    )
    output: List[Tuple[Mapping[str, Any], torch.Tensor, int]] = []
    for row in records:
        span = row.get("span")
        if not span or row.get("vector_idx") is None:
            continue
        start, end = int(span[0]), int(span[1])
        loss_start = max(0, start - 1)
        loss_end = min(token_losses.shape[1], max(loss_start, end - 1))
        valid = shift_labels[:, loss_start:loss_end].ne(IGNORE_INDEX)
        count = int(valid.sum().item())
        if count == 0:
            continue
        values = token_losses[:, loss_start:loss_end][valid]
        output.append((row, values.mean(), count))
    return output


def flatten_gradients(
    gradients: Sequence[torch.Tensor | None],
    parameters: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    pieces = [
        (
            torch.zeros_like(parameter)
            if gradient is None
            else gradient.detach()
        )
        .reshape(-1)
        .float()
        .cpu()
        for gradient, parameter in zip(gradients, parameters)
    ]
    return torch.cat(pieces)


def exact_segment_gradients(
    model: torch.nn.Module,
    template: Any,
    batch: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    parameters: Sequence[torch.nn.Parameter],
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[str, Any]]]:
    device = next(model.parameters()).device
    inputs, labels = model_inputs_and_labels(batch, device)
    template.register_post_encode_hook([model])
    try:
        outputs = model(**inputs, use_cache=False)
    finally:
        template.remove_post_encode_hook()
    losses = segment_losses(outputs.logits, labels, records)
    gradients: Dict[int, torch.Tensor] = {}
    metadata: Dict[int, Dict[str, Any]] = {}
    for index, (row, loss, token_count) in enumerate(losses):
        values = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=index + 1 < len(losses),
            allow_unused=True,
        )
        step_id = int(row["step_id"])
        gradients[step_id] = flatten_gradients(values, parameters)
        metadata[step_id] = {
            "step_name": str(row["step_name"]),
            "gradient_token_count": token_count,
            "segment_loss": float(loss.detach().item()),
        }
    return gradients, metadata


def true_step_utilities(
    records: Sequence[Mapping[str, Any]],
    gradients: Mapping[int, torch.Tensor],
    answer_weight: float,
) -> Dict[int, Dict[str, float]]:
    reasoning = [
        row
        for row in records
        if str(row.get("step_name")) != "answer"
        and int(row["step_id"]) in gradients
    ]
    answers = [
        row
        for row in records
        if str(row.get("step_name")) == "answer"
        and int(row["step_id"]) in gradients
    ]
    if not reasoning or not answers:
        raise ValueError("Every sampled trace needs reasoning and answer gradients")
    answer = gradients[int(answers[-1]["step_id"])]
    history: List[torch.Tensor] = []
    output: Dict[int, Dict[str, float]] = {}
    for row in reasoning:
        step_id = int(row["step_id"])
        current = gradients[step_id]
        answer_score = float(torch.dot(current, answer).item())
        history_score = None
        if history:
            history_mean = torch.stack(history).mean(dim=0)
            history_score = float(torch.dot(current, history_mean).item())
            utility = (
                answer_weight * answer_score
                + (1.0 - answer_weight) * history_score
            )
        else:
            utility = answer_score
        output[step_id] = {
            "true_answer": answer_score,
            "true_history": history_score,
            "true_utility": utility,
        }
        history.append(current)
    return output


def finite_pair(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    pairs = [
        (float(row["proxy_utility"]), float(row["true_utility"]))
        for row in rows
        if math.isfinite(float(row["proxy_utility"]))
        and math.isfinite(float(row["true_utility"]))
    ]
    if len(pairs) < 2:
        raise ValueError("At least two finite paired utilities are required")
    return np.asarray([x for x, _ in pairs]), np.asarray([y for _, y in pairs])


def safe_statistic(result: Any) -> float:
    value = float(result.statistic)
    return value if math.isfinite(value) else float("nan")


def paired_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    proxy, true = finite_pair(rows)
    count = len(proxy)
    top_count = max(1, int(math.ceil(0.2 * count)))
    proxy_top = set(np.argsort(proxy, kind="mergesort")[-top_count:].tolist())
    true_top = set(np.argsort(true, kind="mergesort")[-top_count:].tolist())
    union = proxy_top | true_top
    return {
        "num_steps": count,
        "pearson": safe_statistic(pearsonr(proxy, true)),
        "spearman": safe_statistic(spearmanr(proxy, true)),
        "kendall_tau_b": safe_statistic(kendalltau(proxy, true, variant="b")),
        "sign_agreement": float(np.mean(np.sign(proxy) == np.sign(true))),
        "top20_intersection": len(proxy_top & true_top),
        "top20_jaccard": len(proxy_top & true_top) / len(union),
    }


def bootstrap_by_trace(
    rows: Sequence[Mapping[str, Any]], samples: int, seed: int
) -> Dict[str, Dict[str, float]]:
    grouped: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["sample_id"])].append(row)
    trace_ids = sorted(grouped)
    if len(trace_ids) < 2 or samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values: Dict[str, List[float]] = defaultdict(list)
    for _ in range(samples):
        sampled_ids = rng.choice(trace_ids, size=len(trace_ids), replace=True)
        sampled_rows = [
            row
            for sample_id in sampled_ids
            for row in grouped[int(sample_id)]
        ]
        metrics = paired_metrics(sampled_rows)
        for name in ("pearson", "spearman", "kendall_tau_b", "sign_agreement"):
            if math.isfinite(metrics[name]):
                values[name].append(metrics[name])
    return {
        name: {
            "lower_95": float(np.quantile(metric_values, 0.025)),
            "median": float(np.quantile(metric_values, 0.5)),
            "upper_95": float(np.quantile(metric_values, 0.975)),
        }
        for name, metric_values in values.items()
        if metric_values
    }


def thresholded_mean(
    rows: Sequence[Mapping[str, Any]],
    value_key: str,
    support_key: str | None = None,
) -> float:
    if not rows:
        raise ValueError("Cannot aggregate an empty trace")
    support = support_key or value_key
    retained = [row for row in rows if float(row[support]) >= 0.0]
    if not retained:
        retained = [max(rows, key=lambda row: float(row[support]))]
    return float(np.mean([float(row[value_key]) for row in retained]))


def trace_level_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["sample_id"])].append(row)
    trace_pairs = [
        {
            "sample_id": sample_id,
            "manifest_score": float(trace_rows[0]["sample_score"]),
            "proxy_score": thresholded_mean(trace_rows, "proxy_utility"),
            "true_score": thresholded_mean(trace_rows, "true_utility"),
            "true_score_on_proxy_support": thresholded_mean(
                trace_rows,
                "true_utility",
                support_key="proxy_utility",
            ),
        }
        for sample_id, trace_rows in sorted(grouped.items())
    ]
    proxy = np.asarray([row["proxy_score"] for row in trace_pairs])
    true = np.asarray([row["true_score"] for row in trace_pairs])
    true_on_proxy_support = np.asarray(
        [row["true_score_on_proxy_support"] for row in trace_pairs]
    )
    manifest = np.asarray([row["manifest_score"] for row in trace_pairs])

    def correlation_pair(left: np.ndarray, right: np.ndarray) -> Dict[str, float]:
        if len(left) < 2:
            return {"spearman": float("nan"), "kendall_tau_b": float("nan")}
        return {
            "spearman": safe_statistic(spearmanr(left, right)),
            "kendall_tau_b": safe_statistic(
                kendalltau(left, right, variant="b")
            ),
        }

    return {
        "num_traces": len(trace_pairs),
        "matched_threshold_aggregation": correlation_pair(proxy, true),
        "fixed_proxy_support": correlation_pair(
            proxy, true_on_proxy_support
        ),
        "manifest_reconstruction": {
            **correlation_pair(proxy, manifest),
            "max_abs_error": (
                float(np.max(np.abs(proxy - manifest)))
                if len(trace_pairs)
                else float("nan")
            ),
        },
        "aggregation_rule": (
            "mean values >= 0; if none, use the maximum value"
        ),
        "trace_scores": trace_pairs,
    }


def build_summary(
    rows: Sequence[Mapping[str, Any]],
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    global_metrics = paired_metrics(rows)
    per_trace = []
    grouped: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["sample_id"])].append(row)
    for sample_id, trace_rows in sorted(grouped.items()):
        metrics = paired_metrics(trace_rows)
        per_trace.append({"sample_id": sample_id, **metrics})
    return {
        "global": global_metrics,
        "trace_level": trace_level_metrics(rows),
        "per_trace": per_trace,
        "per_trace_spearman_median": float(
            np.nanmedian([row["spearman"] for row in per_trace])
        ),
        "trace_bootstrap_95": bootstrap_by_trace(
            rows, samples=bootstrap_samples, seed=seed
        ),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.answer_weight <= 1.0:
        raise ValueError("answer_weight must be in [0, 1]")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "step_pairs.jsonl"
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / "sample_manifest.json"
    summary_path = output_dir / "summary.json"

    manifest_rows = list(read_jsonl(Path(args.selection_manifest)))
    chosen = choose_stratified_samples(manifest_rows, args.num_traces, args.seed)
    sample_ids = [int(row["sample_id"]) for row in chosen]
    source_rows = load_sampled_source_rows(Path(args.input_file), sample_ids)
    proxy_records, proxy_vectors = load_sampled_proxy_records(
        Path(args.proxy_dir), sample_ids
    )
    sample_path.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "num_traces": args.num_traces,
                "input_file": str(Path(args.input_file).resolve()),
                "model_path": str(Path(args.model_path).resolve()),
                "proxy_dir": str(Path(args.proxy_dir).resolve()),
                "selection_manifest": str(Path(args.selection_manifest).resolve()),
                "samples": chosen,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    completed = {
        int(path.stem.removeprefix("sample_"))
        for path in trace_dir.glob("sample_*.json")
    }
    ordered_pending = [sample_id for sample_id in sample_ids if sample_id not in completed]

    if ordered_pending:
        raw_data = [source_rows[sample_id] for sample_id in ordered_pending]
        swift_args = _load_swift_args(args.model_path)
        swift_args.data_seed = args.seed
        swift_instance = SwiftInstantiator(swift_args)
        dataset, collator = _build_dataset_and_collator(
            swift_args=swift_args,
            template=swift_instance.template,
            raw_data=raw_data,
        )
        model = _init_model_for_proxy(swift_instance, dataset, use_prepare_model=True)
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        last_layer, parameter_names, parameters = (
            select_last_language_lora_parameters(model)
        )
        parameter_count = sum(parameter.numel() for parameter in parameters)
        write_json_atomic(
            output_dir / "parameter_scope.json",
            {
                "last_language_layer": last_layer,
                "parameter_count": parameter_count,
                "parameter_names": parameter_names,
            },
        )
        used_gpu_hours = 0.0
        for trace_path in trace_dir.glob("sample_*.json"):
            trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
            used_gpu_hours += float(trace_payload.get("trace_seconds", 0.0)) / 3600.0
        start_time = time.monotonic()

        for local_index, sample_id in enumerate(ordered_pending):
            elapsed_gpu_hours = used_gpu_hours + (
                time.monotonic() - start_time
            ) / 3600.0
            if elapsed_gpu_hours >= args.max_gpu_hours:
                break
            trace_start = time.monotonic()
            batch = collator([dataset[local_index]])
            records = proxy_records[sample_id]
            source_messages = source_rows[sample_id].get("messages", [])
            assistant_text = next(
                (
                    str(message.get("content", ""))
                    for message in reversed(source_messages)
                    if message.get("role") == "assistant"
                ),
                "",
            )
            aligned_records = realign_records_to_batch(
                records,
                batch,
                swift_instance.tokenizer,
                assistant_text,
            )
            proxy_values = proxy_step_utilities(
                records, proxy_vectors, args.answer_weight
            )
            gradients, gradient_metadata = exact_segment_gradients(
                model,
                swift_instance.template,
                batch,
                aligned_records,
                parameters,
            )
            true_values = true_step_utilities(
                aligned_records, gradients, args.answer_weight
            )
            stratum = next(
                row for row in chosen if int(row["sample_id"]) == sample_id
            )
            trace_seconds = time.monotonic() - trace_start
            paired_rows = []
            for row in aligned_records:
                step_id = int(row["step_id"])
                if step_id not in proxy_values or step_id not in true_values:
                    continue
                paired_rows.append(
                    {
                        "sample_id": sample_id,
                        "step_id": step_id,
                        "step_name": str(row["step_name"]),
                        "selected_sample": bool(stratum["selected_sample"]),
                        "stratum_quartile": int(stratum["stratum_quartile"]),
                        "sample_score": float(stratum["sample_score"]),
                        "proxy_tokens": int(row.get("num_tokens", 0)),
                        "gradient_match_type": row["gradient_match_type"],
                        **gradient_metadata[step_id],
                        **proxy_values[step_id],
                        **true_values[step_id],
                        "trace_seconds": trace_seconds,
                        "last_language_layer": last_layer,
                        "parameter_count": parameter_count,
                    },
                )
            write_json_atomic(
                trace_dir / f"sample_{sample_id}.json",
                {
                    "sample_id": sample_id,
                    "trace_seconds": trace_seconds,
                    "rows": paired_rows,
                },
            )
            del gradients, batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result_rows = []
    for sample_id in sample_ids:
        trace_path = trace_dir / f"sample_{sample_id}.json"
        if trace_path.exists():
            result_rows.extend(json.loads(trace_path.read_text(encoding="utf-8"))["rows"])
    write_jsonl(result_path, result_rows)
    completed_ids = sorted({int(row["sample_id"]) for row in result_rows})
    trace_seconds = []
    for sample_id in completed_ids:
        trace_path = trace_dir / f"sample_{sample_id}.json"
        trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
        trace_seconds.append(float(trace_payload.get("trace_seconds", 0.0)))
    completed_gpu_hours = sum(trace_seconds) / 3600.0
    report = {
        "requested_traces": args.num_traces,
        "completed_traces": len(completed_ids),
        "completed_sample_ids": completed_ids,
        "complete": len(completed_ids) == args.num_traces,
        "completed_gpu_hours": completed_gpu_hours,
        "mean_trace_seconds": (
            float(np.mean(trace_seconds)) if trace_seconds else None
        ),
        "stopped_by_budget": (
            len(completed_ids) < args.num_traces
            and completed_gpu_hours >= args.max_gpu_hours
        ),
        "answer_weight": args.answer_weight,
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "max_gpu_hours": args.max_gpu_hours,
        "metrics": (
            build_summary(result_rows, args.bootstrap_samples, args.seed)
            if len(completed_ids) >= 2
            else None
        ),
    }
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
