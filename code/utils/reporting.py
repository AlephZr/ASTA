"""Centralized helpers for reporting configuration.

These utilities keep run naming and reporter selection in one place so callers
don't scatter this logic across scripts.
"""
import os
from datetime import datetime
from typing import List, Optional

from swift.llm import BaseArguments
import torch
import time


def normalize_report_to(report_to: Optional[str]) -> Optional[List[str]]:
    """Normalize CLI-style report_to string to a list understood by HF/Swift.

    Returns None if no override was provided, [] if explicitly disabled.
    """
    if report_to is None:
        return None

    report_list = [item.strip() for item in report_to.split(",") if item.strip()]
    if any(item.lower() == "none" for item in report_list):
        return []
    return report_list


def derive_base_ckpt_name(lora_checkpoint: Optional[str]) -> str:
    """Extract a readable checkpoint identifier for run naming."""
    if lora_checkpoint:
        clean_path = lora_checkpoint.rstrip("/\\")
        base = os.path.basename(clean_path)
        return base or "pretrain"
    return "pretrain"


def configure_reporting(swift_args: BaseArguments, args, lora_checkpoint: Optional[str] = None, run_prefix: str = "gradcollect"):
    """Apply reporting-related settings onto swift_args in one place."""
    base_ckpt_name = derive_base_ckpt_name(lora_checkpoint)

    report_list = normalize_report_to(getattr(args, "report_to", None))
    if report_list is not None:
        swift_args.report_to = report_list

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    chunk_idx = getattr(args, "chunk_idx", 0)
    run_name_override = getattr(args, "run_name", None)
    swift_args.run_name = run_name_override or f"{run_prefix}-{base_ckpt_name}-{ts}-chunk{chunk_idx}"

    output_dir = getattr(args, "output_dir", "output_chunks")
    swift_args.logging_dir = os.path.join(output_dir, "runs")

    return swift_args


def build_grad_step_logs(batch_grads, batch_norms, batch_size: int, step_elapsed: float, elapsed_since_start: float, compute_selfin: bool, samples_total: int):
    """Assemble a metrics dict for one gradient step.

    Keeps reporting logic in one place so collectors just pass raw numbers.
    """
    proj_norms = torch.linalg.vector_norm(batch_grads.float(), dim=1).detach().cpu()
    logs = {
        "grad/proj_norm_mean": float(proj_norms.mean().item()),
        "grad/proj_norm_max": float(proj_norms.max().item()),
        "grad/proj_norm_min": float(proj_norms.min().item()),
        "data/batch_size": int(batch_size),
        "data/samples_total": int(samples_total),
        "time/step_ms": float(step_elapsed * 1000.0),
        "time/elapsed_sec": float(elapsed_since_start),
    }

    if step_elapsed > 0:
        logs["time/samples_per_sec"] = float(batch_size / step_elapsed)

    if compute_selfin and batch_norms:
        logs["grad/selfin_mean"] = float(sum(batch_norms) / len(batch_norms))

    return logs


def build_runtime_logs(total_samples: int, start_time: float):
    """Return summary runtime metrics for the entire run."""
    runtime = time.perf_counter() - start_time
    logs = {"time/runtime_sec": float(runtime)}
    if runtime > 0 and total_samples > 0:
        logs["time/avg_samples_per_sec"] = float(total_samples / runtime)
    return logs


class ReportingSession:
    """Lightweight helper to track timing and metrics during gradient collection."""

    def __init__(self, compute_selfin: bool):
        self.compute_selfin = compute_selfin
        self.start_time = time.perf_counter()
        self.total_samples = 0
        self.total_batches = 0

    def record_step(self, batch_grads, batch_norms, batch_size: int, step_elapsed: float):
        self.total_batches += 1
        self.total_samples += int(batch_size)
        elapsed_since_start = time.perf_counter() - self.start_time
        return build_grad_step_logs(
            batch_grads=batch_grads,
            batch_norms=batch_norms,
            batch_size=batch_size,
            step_elapsed=step_elapsed,
            elapsed_since_start=elapsed_since_start,
            compute_selfin=self.compute_selfin,
            samples_total=self.total_samples,
        )

    def finalize(self):
        return build_runtime_logs(self.total_samples, self.start_time)
