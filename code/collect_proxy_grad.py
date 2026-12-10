"""Collect ASTA proxy gradients with a forward-only Trainer loop.

Paper mapping (Proxy Construction and Step-Utility Estimation):
- one forward pass per sample
- reverse step span alignment (exact -> length_diff_span)
- hidden-space token proxy: g_t = (p_t - y_t) @ W_out
- step proxy: mean/sum over valid labeled tokens in each step span
"""

# The data-dependent (p-y) term comes from the standard forward pass. Because
# W_out is fixed during scoring, its multiplication can be batched after the
# token-level upstream signals have been collected.

import argparse
import hashlib
import json
import os
import tempfile
from functools import partial
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers import Trainer, TrainingArguments

from swift.llm import BaseArguments, LazyLLMDataset, load_dataset
from swift.utils import get_logger, seed_everything

from utils.load_model_data import SwiftInstantiator
from utils.cot_masking import find_all_step_spans_reverse

logger = get_logger()
IGNORE_INDEX = -100
MATCH_TYPE_TO_ID = {
    "unresolved": 0,
    "exact": 1,
    "exact_adjusted": 2,
    "length_diff_span": 3,
    "length_diff_adjusted": 4,
    "empty": 5,
    "none": 6,
}
ID_TO_MATCH_TYPE = {v: k for k, v in MATCH_TYPE_TO_ID.items()}


def parse_args():
    parser = argparse.ArgumentParser("Collect proxy gradients", add_help=True)
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--gather_flush_steps",
        type=int,
        default=32,
        help="Flush and gather step rows every N prediction steps. Set <=0 to gather only once at the end.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include_answer", action="store_true", default=True)
    parser.add_argument("--step_agg", type=str, default="mean", choices=["mean", "sum"])
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="W&B run name. If not provided, Trainer will use default naming.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help="Comma-separated Trainer report integrations (e.g. tensorboard,wandb). Use 'none' to disable.",
    )
    parser.add_argument(
        "--span_cache_dir",
        type=str,
        default="",
        help="Directory for shared step-span cache. Default: <input_file_dir>/.step_span_cache",
    )
    return parser.parse_args()


def _parse_report_to(value: str) -> List[str]:
    v = (value or "").strip()
    if not v:
        return []
    if v.lower() in {"none", "no", "false", "off", "[]"}:
        return []
    return [item.strip() for item in v.split(",") if item.strip()]


def _write_temp_jsonl(data_list: List[Dict[str, Any]]) -> str:
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".jsonl") as temp_file:
        for item in data_list:
            temp_file.write(json.dumps(item, ensure_ascii=False) + "\n")
        return temp_file.name


def _load_dataset_from_list(data_list: List[Dict[str, Any]], **kwargs):
    temp_file_path = _write_temp_jsonl(data_list)
    try:
        return load_dataset(temp_file_path, **kwargs)
    finally:
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)


def _load_swift_args(model_path: str) -> BaseArguments:
    checkpoint_args_path = os.path.join(model_path, "args.json")

    # Path A: Swift checkpoint directory with args.json.
    if os.path.exists(checkpoint_args_path):
        swift_args = BaseArguments.from_pretrained(model_path)
        swift_args.resume_from_checkpoint = model_path
        swift_args.use_hf = True
        with open(checkpoint_args_path, "r", encoding="utf-8") as f:
            checkpoint_args = json.load(f)
        swift_args.max_length = checkpoint_args.get("max_length", 8192)
        logger.info("Loaded Swift checkpoint args from: %s", checkpoint_args_path)
        return swift_args

    # Path B: official HF/ModelScope model id or local model dir without Swift args.json.
    logger.warning(
        "No checkpoint args.json found under model_path=%s; falling back to direct BaseArguments(model=...).",
        model_path,
    )
    swift_args = BaseArguments(model=model_path, use_hf=True, load_args=False)
    swift_args.resume_from_checkpoint = None
    if getattr(swift_args, "max_length", None) is None:
        swift_args.max_length = 8192
    return swift_args


def _last_assistant_text(item: Dict[str, Any]) -> str:
    messages = item.get("messages", [])
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return m.get("content", "")
    return ""


def _to_list_ids(value: Any) -> List[int]:
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, list):
        return value
    return list(value)


class IndexedLazyDataset(Dataset):
    """Wrap LazyLLMDataset to preserve sample index for stable metadata mapping."""

    def __init__(self, base_dataset: LazyLLMDataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        item["sample_id"] = idx
        return item


def _build_dataset_and_collator(swift_args, template, raw_data):
    dataset_kwargs = swift_args.get_dataset_kwargs()
    train_dataset, _ = _load_dataset_from_list(raw_data, split_dataset_ratio=0, shuffle=False, **dataset_kwargs)
    encoded_dataset = LazyLLMDataset(train_dataset, template.encode, strict=True, random_state=swift_args.data_seed)
    indexed_dataset = IndexedLazyDataset(encoded_dataset)

    base_collator = partial(template.data_collator, padding_to=None)

    def collator(features: List[Dict[str, Any]]) -> Dict[str, Any]:
        sample_ids = [int(x.pop("sample_id")) for x in features]
        batch = base_collator(features)
        batch["sample_id"] = torch.tensor(sample_ids, dtype=torch.long)
        return batch

    return indexed_dataset, collator


def _init_model_for_proxy(swift_instance: SwiftInstantiator, dataset, use_prepare_model: bool):
    """Initialize model for proxy collection.

    Two modes:
    - use_prepare_model=False: minimal forward-only path
    - use_prepare_model=True: Swift-compatible prepare_model path (LoRA/full settings)
    """
    if use_prepare_model:
        logger.info("Using swift prepare_model path for proxy collection")
        try:
            model = swift_instance.prepare_model(
                swift_instance.args,
                swift_instance.model,
                template=swift_instance.template,
                train_dataset=dataset,
            )
        except AttributeError as e:
            # HF official model args may not include tuner fields (e.g., target_modules).
            logger.warning(
                "prepare_model is incompatible with current args (%s); falling back to minimal forward-only path.",
                e,
            )
            model = swift_instance.model
    else:
        logger.info("Using minimal forward-only model path for proxy collection")
        model = swift_instance.model
    return model


def _resolve_effective_lm_head_weight(output_emb) -> torch.Tensor:
    """Return effective LM head weight used by forward.

    For plain linear heads, returns `output_emb.weight`.
    For LoRA-wrapped heads (PEFT style), if adapters are not merged, this adds
    active LoRA delta weights to base weight so proxy uses forward-consistent W_out.
    """
    if output_emb is None or not hasattr(output_emb, "weight"):
        raise ValueError("Model output embedding weight is required for proxy gradient computation")

    base_weight = output_emb.weight.detach()

    # If adapter has been merged into base weight already, weight is effective.
    merged_flag = bool(getattr(output_emb, "merged", False))
    merged_adapters = getattr(output_emb, "merged_adapters", None)
    if merged_flag or (merged_adapters and len(merged_adapters) > 0):
        return base_weight

    lora_a = getattr(output_emb, "lora_A", None)
    lora_b = getattr(output_emb, "lora_B", None)
    scaling_map = getattr(output_emb, "scaling", None)

    if lora_a is None or lora_b is None:
        return base_weight

    active_adapters = getattr(output_emb, "active_adapters", None)
    if active_adapters is None:
        active_adapter = getattr(output_emb, "active_adapter", None)
        if isinstance(active_adapter, str) and active_adapter:
            active_adapters = [active_adapter]

    if not active_adapters:
        return base_weight

    effective_weight = base_weight.clone()
    applied_adapters: List[str] = []

    for adapter_name in active_adapters:
        if adapter_name not in lora_a or adapter_name not in lora_b:
            continue

        a_layer = lora_a[adapter_name]
        b_layer = lora_b[adapter_name]
        if not hasattr(a_layer, "weight") or not hasattr(b_layer, "weight"):
            continue

        # PEFT LoRA linear delta in [out_features, in_features] layout.
        delta = torch.matmul(b_layer.weight, a_layer.weight)

        scale = 1.0
        if isinstance(scaling_map, dict):
            scale = float(scaling_map.get(adapter_name, 1.0))

        if bool(getattr(output_emb, "fan_in_fan_out", False)):
            delta = delta.transpose(0, 1)

        effective_weight = effective_weight + delta.to(dtype=effective_weight.dtype, device=effective_weight.device) * scale
        applied_adapters.append(str(adapter_name))

    if applied_adapters:
        logger.info("Resolved LM head effective weight with active LoRA adapters: %s", ",".join(applied_adapters))

    return effective_weight


def _should_disable_precompute_progress() -> bool:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return False
    return torch.distributed.get_rank() != 0


def _precompute_step_spans(
    dataset: Dataset,
    assistant_texts: List[str],
    processing_class,
    include_answer: bool,
) -> Dict[int, List[Dict[str, Any]]]:
    logger.info("Precomputing step spans for %d samples...", len(dataset))
    precomputed_spans: Dict[int, List[Dict[str, Any]]] = {}
    iterator = tqdm(
        enumerate(dataset),
        total=len(dataset),
        desc="Precomputing spans",
        disable=_should_disable_precompute_progress(),
    )

    for sample_id, item in iterator:
        try:
            sample_input_ids = _to_list_ids(item.get("input_ids", []))
            sample_labels = _to_list_ids(item.get("labels", []))
            assistant_text = assistant_texts[sample_id]

            span_list = find_all_step_spans_reverse(
                tokenizer=processing_class,
                encoded={"input_ids": sample_input_ids, "labels": sample_labels},
                assistant_text=assistant_text,
                include_answer=include_answer,
            )
            precomputed_spans[sample_id] = span_list
        except (KeyError, TypeError, ValueError, RuntimeError) as e:
            logger.warning("Failed to precompute spans for sample %d: %s", sample_id, e)
            precomputed_spans[sample_id] = []

    logger.info("Precomputed spans for %d samples", len(precomputed_spans))
    return precomputed_spans


def _build_tokenizer_fingerprint(processing_class) -> str:
    vocab_items = []
    if hasattr(processing_class, "get_vocab"):
        try:
            vocab = processing_class.get_vocab()
            if isinstance(vocab, dict):
                vocab_items = sorted((str(k), int(v)) for k, v in vocab.items())
        except (TypeError, ValueError, RuntimeError, OSError) as e:
            logger.warning("Failed to read tokenizer vocab for span cache fingerprint: %s", e)

    raw_identity = {
        "tokenizer_class": processing_class.__class__.__name__,
        "vocab_size": int(getattr(processing_class, "vocab_size", -1)),
        "special_tokens_map": getattr(processing_class, "special_tokens_map", {}),
        "added_vocab": sorted((str(k), int(v)) for k, v in getattr(processing_class, "get_added_vocab", lambda: {})().items()),
        "vocab_items": vocab_items,
    }
    payload = json.dumps(raw_identity, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_span_cache_key(
    input_file: str,
    tokenizer_fingerprint: str,
    include_answer: bool,
    num_samples: int,
) -> str:
    stat = os.stat(input_file)
    raw_key = {
        "input_file": os.path.abspath(input_file),
        "input_size": int(stat.st_size),
        "input_mtime_ns": int(stat.st_mtime_ns),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "include_answer": bool(include_answer),
        "num_samples": int(num_samples),
    }
    payload = json.dumps(raw_key, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_span_cache_file(input_file: str, span_cache_dir: str, cache_key: str) -> str:
    if span_cache_dir.strip():
        base_dir = os.path.abspath(span_cache_dir)
    else:
        input_dir = os.path.dirname(os.path.abspath(input_file))
        base_dir = os.path.join(input_dir, ".step_span_cache")
    return os.path.join(base_dir, f"{cache_key}.pt")


def _load_span_cache(cache_file: str, cache_key: str) -> Optional[Dict[int, List[Dict[str, Any]]]]:
    if not os.path.exists(cache_file):
        return None
    try:
        cached = torch.load(cache_file, map_location="cpu")
    except (OSError, RuntimeError, ValueError) as e:
        logger.warning("Failed to load span cache from %s: %s", cache_file, e)
        return None

    if not isinstance(cached, dict):
        return None
    if cached.get("cache_key") != cache_key:
        return None

    spans = cached.get("precomputed_spans")
    if not isinstance(spans, dict):
        return None
    logger.info("Loaded precomputed spans cache from %s", cache_file)
    return spans


def _save_span_cache(cache_file: str, cache_key: str, precomputed_spans: Dict[int, List[Dict[str, Any]]]) -> None:
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    payload = {
        "cache_key": cache_key,
        "precomputed_spans": precomputed_spans,
    }
    torch.save(payload, cache_file)
    logger.info("Saved precomputed spans cache to %s", cache_file)


def _precompute_step_spans_once_and_distribute(
    dataset: Dataset,
    assistant_texts: List[str],
    processing_class,
    include_answer: bool,
    cache_file: str,
    cache_key: str,
) -> Dict[int, List[Dict[str, Any]]]:
    def _compute_or_load_local() -> Dict[int, List[Dict[str, Any]]]:
        cached = _load_span_cache(cache_file=cache_file, cache_key=cache_key)
        if cached is not None:
            return cached
        computed = _precompute_step_spans(
            dataset=dataset,
            assistant_texts=assistant_texts,
            processing_class=processing_class,
            include_answer=include_answer,
        )
        _save_span_cache(cache_file=cache_file, cache_key=cache_key, precomputed_spans=computed)
        return computed

    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return _compute_or_load_local()

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    if rank == 0:
        spans_obj: Optional[Dict[int, List[Dict[str, Any]]]] = _compute_or_load_local()
        logger.info("Broadcasting precomputed spans to %d ranks", world_size)
    else:
        spans_obj = None

    payload: List[Optional[Dict[int, List[Dict[str, Any]]]]] = [spans_obj]
    torch.distributed.broadcast_object_list(payload, src=0)
    received = payload[0] if payload[0] is not None else {}
    logger.info("Rank %d received precomputed spans: %d", rank, len(received))
    return received


def _deduplicate_step_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: Dict[tuple[int, int], Dict[str, Any]] = {}

    for row in records:
        key = (int(row["sample_id"]), int(row["step_id"]))
        existing = seen.get(key)
        if existing is None:
            seen[key] = row
            deduped.append(row)
            continue

        comparable_fields = ("span", "match_type", "num_tokens", "step_name")
        has_conflict = any(existing.get(field) != row.get(field) for field in comparable_fields)
        if has_conflict:
            logger.warning(
                "Conflicting duplicate step rows detected for sample_id=%s step_id=%s; keeping first row",
                key[0],
                key[1],
            )

        if existing.get("vector_idx") is None and row.get("vector_idx") is not None:
            existing["vector_idx"] = row.get("vector_idx")

    if len(deduped) != len(records):
        logger.info("Deduplicated gathered step rows: %d -> %d", len(records), len(deduped))
    return deduped


def _align_precomputed_spans_to_batch(
    spans: List[Dict[str, Any]],
    attention_mask: Optional[torch.Tensor],
) -> List[Dict[str, Any]]:
    if attention_mask is None or not spans:
        return spans

    mask = attention_mask.detach().to(dtype=torch.bool)
    valid_positions = torch.where(mask)[0]
    if valid_positions.numel() == 0:
        return spans

    left_pad = int(valid_positions[0].item())
    if left_pad == 0:
        return spans

    shifted_spans: List[Dict[str, Any]] = []
    for span_info in spans:
        updated = dict(span_info)
        span = span_info.get("span")
        if isinstance(span, list) and len(span) == 2:
            updated["span"] = [int(span[0]) + left_pad, int(span[1]) + left_pad]
        shifted_spans.append(updated)
    return shifted_spans


def _build_token_proxy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute token proxy vectors in hidden space.

    logits: [L, V]
    labels: [L]
    lm_head_weight: [V, d]
    return: [L, d] (invalid labels are zeroed)
    
    Optimization: only compute softmax/matmul on valid label positions.
    """
    seq_len = logits.shape[0]
    vec_dim = int(lm_head_weight.shape[1])
    token_proxy = torch.zeros((seq_len, vec_dim), dtype=logits.dtype, device=logits.device)

    valid = labels != IGNORE_INDEX
    if attention_mask is not None:
        valid = valid & attention_mask.to(dtype=torch.bool, device=labels.device)
    if not torch.any(valid):
        return token_proxy

    valid_idx = torch.where(valid)[0]
    valid_logits = logits[valid_idx]
    probs_valid = torch.softmax(valid_logits, dim=-1)
    delta_valid = probs_valid
    valid_labels = labels[valid_idx].long()
    delta_valid[torch.arange(valid_labels.shape[0], device=labels.device), valid_labels] -= 1.0

    token_proxy_valid = torch.matmul(delta_valid, lm_head_weight)
    token_proxy[valid_idx] = token_proxy_valid
    return token_proxy


def _aggregate_step_proxy(
    token_proxy: torch.Tensor,
    labels: torch.Tensor,
    spans: List[Dict[str, Any]],
    mode: str,
    attention_mask: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    step_records: List[Dict[str, Any]] = []
    seq_len = token_proxy.shape[0]

    for span_info in spans:
        span = span_info.get("span")
        if not span:
            step_records.append({
                "name": span_info.get("name"),
                "match_type": span_info.get("match_type"),
                "span": None,
                "num_tokens": 0,
                "vector": None,
            })
            continue

        start, end = int(span[0]), int(span[1])
        start = max(0, min(start, seq_len))
        end = max(start, min(end, seq_len))

        if end <= start:
            step_records.append({
                "name": span_info.get("name"),
                "match_type": span_info.get("match_type"),
                "span": [start, end],
                "num_tokens": 0,
                "vector": None,
            })
            continue

        valid_mask = labels[start:end] != IGNORE_INDEX
        if attention_mask is not None:
            valid_mask = valid_mask & attention_mask[start:end].to(dtype=torch.bool, device=labels.device)
        if not torch.any(valid_mask):
            step_records.append({
                "name": span_info.get("name"),
                "match_type": span_info.get("match_type"),
                "span": [start, end],
                "num_tokens": 0,
                "vector": None,
            })
            continue

        vecs = token_proxy[start:end][valid_mask]
        if mode == "sum":
            step_vec = vecs.sum(dim=0)
        else:
            step_vec = vecs.mean(dim=0)

        step_records.append({
            "name": span_info.get("name"),
            "match_type": span_info.get("match_type"),
            "span": [start, end],
            "num_tokens": int(valid_mask.sum().item()),
            "vector": step_vec.detach().cpu(),
        })

    return step_records


class ProxyGradTrainer(Trainer):
    """Trainer subclass that collects proxy gradients in prediction_step."""

    def __init__(
        self,
        *args,
        assistant_texts: List[str],
        processing_class=None,
        include_answer: bool,
        step_agg: str,
        gather_flush_steps: int,
        precomputed_spans: Optional[Dict[int, List[Dict[str, Any]]]] = None,
        **kwargs,
    ):
        super().__init__(*args, processing_class=processing_class, **kwargs)
        self.assistant_texts = assistant_texts
        self.processing_class = processing_class
        self.include_answer = include_answer
        self.step_agg = step_agg
        self.gather_flush_steps = int(gather_flush_steps)
        self.precomputed_spans = precomputed_spans or {}
        self.records: List[Dict[str, Any]] = []
        self.vectors: List[torch.Tensor] = []
        self._lm_head_weight: Optional[torch.Tensor] = None
        self._vec_dim: Optional[int] = None
        self._pending_rows_meta: List[List[int]] = []
        self._pending_rows_vec: List[torch.Tensor] = []
        self.processed_samples = 0
        self._log_callbacks_ready = False

    def _ensure_log_callbacks_ready(self):
        # In predict-only flow, some callbacks (e.g., swift ProgressCallbackNew)
        # expect on_train_begin to initialize timing state used by on_log.
        if self._log_callbacks_ready:
            return
        if not self.args.report_to:
            return
        self.control = self.callback_handler.on_train_begin(self.args, self.state, self.control)
        self._log_callbacks_ready = True

    def ensure_log_callbacks_ready(self):
        self._ensure_log_callbacks_ready()

    @property
    def log_callbacks_ready(self) -> bool:
        return bool(self._log_callbacks_ready)

    def _gather_step_rows(
        self,
        rows_meta: List[List[int]],
        rows_vec: List[torch.Tensor],
        vec_dim: int,
    ) -> Dict[str, torch.Tensor]:
        """Gather variable-length step rows across ranks using native accelerator tensor gather."""
        device = self.accelerator.device

        if rows_meta:
            meta = torch.tensor(rows_meta, dtype=torch.long, device=device)
            vec = torch.stack(rows_vec, dim=0).to(device=device, dtype=torch.float32)
            mask = torch.ones((len(rows_meta),), dtype=torch.bool, device=device)
        else:
            meta = torch.empty((0, 8), dtype=torch.long, device=device)
            vec = torch.empty((0, vec_dim), dtype=torch.float32, device=device)
            mask = torch.empty((0,), dtype=torch.bool, device=device)

        meta = self.accelerator.pad_across_processes(meta, dim=0, pad_index=-1)
        vec = self.accelerator.pad_across_processes(vec, dim=0, pad_index=0.0)
        mask = self.accelerator.pad_across_processes(mask, dim=0, pad_index=False)

        gathered_meta = self.accelerator.gather_for_metrics(meta).detach().cpu()
        gathered_vec = self.accelerator.gather_for_metrics(vec).detach().cpu()
        gathered_mask = self.accelerator.gather_for_metrics(mask).detach().cpu()
        return {"meta": gathered_meta, "vec": gathered_vec, "mask": gathered_mask}

    def _append_gathered_rows(self, gathered: Dict[str, torch.Tensor]) -> None:
        if not self.is_world_process_zero():
            return
        g_meta = gathered["meta"]
        g_vec = gathered["vec"]
        g_mask = gathered["mask"]
        for i in range(g_meta.shape[0]):
            if not bool(g_mask[i].item()):
                continue

            sid = int(g_meta[i, 0].item())
            step_id = int(g_meta[i, 1].item())
            span_start = int(g_meta[i, 2].item())
            span_end = int(g_meta[i, 3].item())
            num_tokens = int(g_meta[i, 4].item())
            match_type_id = int(g_meta[i, 5].item())
            has_vector = int(g_meta[i, 6].item())
            is_answer = int(g_meta[i, 7].item())

            match_type = ID_TO_MATCH_TYPE.get(match_type_id, "none")
            step_name = "answer" if is_answer == 1 else f"step_{step_id + 1}"

            vector_idx: Optional[int] = None
            if has_vector == 1:
                vector_idx = len(self.vectors)
                self.vectors.append(g_vec[i].to(dtype=torch.float32, device="cpu"))

            self.records.append(
                {
                    "sample_id": sid,
                    "step_id": step_id,
                    "step_name": step_name,
                    "span": [span_start, span_end] if span_start >= 0 and span_end >= 0 else None,
                    "match_type": match_type,
                    "num_tokens": num_tokens,
                    "vector_idx": vector_idx,
                }
            )

    def flush_pending_rows(self, force: bool = False) -> None:
        if self._vec_dim is None:
            return
        should_flush = force
        if not should_flush:
            if self.gather_flush_steps > 0 and self.state.global_step % self.gather_flush_steps == 0:
                should_flush = True
        if not should_flush:
            return

        gathered = self._gather_step_rows(self._pending_rows_meta, self._pending_rows_vec, self._vec_dim)
        self._append_gathered_rows(gathered)
        self._pending_rows_meta.clear()
        self._pending_rows_vec.clear()

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        sample_ids = inputs.pop("sample_id")
        if isinstance(sample_ids, torch.Tensor):
            sample_ids_list = sample_ids.detach().cpu().tolist()
        else:
            sample_ids_list = [int(x) for x in sample_ids]

        labels = inputs["labels"]
        attention_mask = inputs.get("attention_mask")

        with torch.no_grad():
            outputs = model(**inputs, use_cache=False)
            logits = outputs.logits

        if self._lm_head_weight is None:
            output_emb = model.get_output_embeddings()
            self._lm_head_weight = _resolve_effective_lm_head_weight(output_emb)
        lm_head_weight = self._lm_head_weight

        if self.processing_class is None:
            raise ValueError("processing_class is required for span matching")
        vec_dim = int(lm_head_weight.shape[1])
        if self._vec_dim is None:
            self._vec_dim = vec_dim
        rows_meta: List[List[int]] = []
        rows_vec: List[torch.Tensor] = []
        local_sample_count = 0
        for b in range(logits.shape[0]):
            sid = int(sample_ids_list[b])
            if sid < 0 or sid >= len(self.assistant_texts):
                continue
            local_sample_count += 1

            assistant_text = self.assistant_texts[sid]
            sample_input_ids = _to_list_ids(inputs["input_ids"][b].detach().cpu())
            sample_labels = _to_list_ids(labels[b].detach().cpu())

            # Use precomputed spans if available; fall back to on-the-fly computation
            if sid in self.precomputed_spans:
                spans = _align_precomputed_spans_to_batch(self.precomputed_spans[sid], attention_mask[b] if attention_mask is not None else None)
            else:
                spans = find_all_step_spans_reverse(
                    tokenizer=self.processing_class,
                    encoded={"input_ids": sample_input_ids, "labels": sample_labels},
                    assistant_text=assistant_text,
                    include_answer=self.include_answer,
                )

            for span_info in spans:
                if span_info.get("match_type") != "unresolved":
                    continue

                target_text = str(span_info.get("text") or "")
                target_text = target_text[:200] + ("..." if len(target_text) > 200 else "")
                debug_info = span_info.get("debug") if isinstance(span_info.get("debug"), dict) else {}
                assistant_snippet = str(debug_info.get("assistant_text_snippet") or "")
                assistant_snippet = assistant_snippet[:200] + ("..." if len(assistant_snippet) > 200 else "")

                logger.warning(
                    "Unresolved span match: sample_id=%s step_name=%s target=%r snippet=%r",
                    sid,
                    span_info.get("name"),
                    target_text,
                    assistant_snippet,
                )

            sample_attention_mask = attention_mask[b] if attention_mask is not None else None
            token_proxy = _build_token_proxy(
                logits=logits[b],
                labels=labels[b],
                lm_head_weight=lm_head_weight,
                attention_mask=sample_attention_mask,
            )
            step_records = _aggregate_step_proxy(
                token_proxy=token_proxy,
                labels=labels[b],
                spans=spans,
                mode=self.step_agg,
                attention_mask=sample_attention_mask,
            )

            for sidx, step in enumerate(step_records):
                step_name = str(step.get("name") or "")
                span = step.get("span") or [-1, -1]
                if isinstance(span, list) and len(span) == 2:
                    span_start, span_end = int(span[0]), int(span[1])
                else:
                    span_start, span_end = -1, -1
                match_type = str(step.get("match_type") or "none")
                match_type_id = MATCH_TYPE_TO_ID.get(match_type, MATCH_TYPE_TO_ID["none"])
                num_tokens = int(step.get("num_tokens", 0))
                vector = step.get("vector")
                has_vector = 1 if vector is not None else 0
                is_answer = 1 if step_name == "answer" else 0

                rows_meta.append([
                    int(sid),
                    int(sidx),
                    int(span_start),
                    int(span_end),
                    int(num_tokens),
                    int(match_type_id),
                    int(has_vector),
                    int(is_answer),
                ])
                rows_vec.append(
                    vector.to(dtype=torch.float32, device="cpu")
                    if isinstance(vector, torch.Tensor)
                    else torch.zeros((vec_dim,), dtype=torch.float32)
                )

        self.processed_samples += local_sample_count
        self.state.global_step += 1
        if self.args.report_to and self.state.global_step % max(1, int(self.args.logging_steps)) == 0:
            self._ensure_log_callbacks_ready()
            self.log(
                {
                    "proxy/processed_samples": int(self.processed_samples),
                    "proxy/global_step": int(self.state.global_step),
                }
            )

        self._pending_rows_meta.extend(rows_meta)
        self._pending_rows_vec.extend(rows_vec)
        self.flush_pending_rows(force=False)

        return (None, None, None)


def main():
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    report_to = _parse_report_to(args.report_to)

    # Load raw input for metadata and assistant text alignment.
    with open(args.input_file, "r", encoding="utf-8") as f:
        raw_data = [json.loads(line) for line in f if line.strip()]
    assistant_texts = [_last_assistant_text(item) for item in raw_data]

    swift_args = _load_swift_args(args.model_path)
    swift_instance = SwiftInstantiator(swift_args)
    template = swift_instance.template
    processing_class = template.tokenizer

    dataset, collator = _build_dataset_and_collator(swift_args=swift_args, template=template, raw_data=raw_data)

    # Auto policy:
    # - checkpoint path (resume_from_checkpoint exists): use prepare_model for Swift compatibility
    # - HF official model path: use minimal pure-forward path
    use_prepare_model = bool(getattr(swift_args, "resume_from_checkpoint", None))
    model = _init_model_for_proxy(swift_instance, dataset, use_prepare_model)

    # Use Trainer for batching/distribution; keep algorithmic logic in prediction_step.
    # Explicitly use run_name from command-line argument (cleaner than env var).
    if args.run_name:
        logger.info("Using --run_name from CLI: %s", args.run_name)
    else:
        logger.info("--run_name not provided; Trainer will use default naming")
    
    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "trainer_tmp"),
        run_name=args.run_name,
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.num_workers > 0,
        do_train=False,
        do_eval=False,
        do_predict=True,
        remove_unused_columns=False,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=report_to,
        logging_strategy="steps" if report_to else "no",
        logging_steps=5,
        disable_tqdm=False,
    )

    tokenizer_fingerprint = _build_tokenizer_fingerprint(processing_class)
    cache_key = _build_span_cache_key(
        input_file=args.input_file,
        tokenizer_fingerprint=tokenizer_fingerprint,
        include_answer=args.include_answer,
        num_samples=len(raw_data),
    )
    cache_file = _resolve_span_cache_file(
        input_file=args.input_file,
        span_cache_dir=args.span_cache_dir,
        cache_key=cache_key,
    )

    precomputed_spans = _precompute_step_spans_once_and_distribute(
        dataset=dataset,
        assistant_texts=assistant_texts,
        processing_class=processing_class,
        include_answer=args.include_answer,
        cache_file=cache_file,
        cache_key=cache_key,
    )

    trainer = ProxyGradTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        assistant_texts=assistant_texts,
        processing_class=processing_class,
        include_answer=args.include_answer,
        step_agg=args.step_agg,
        gather_flush_steps=args.gather_flush_steps,
        precomputed_spans=precomputed_spans,
    )

    model.eval()
    trainer.predict(dataset)
    trainer.flush_pending_rows(force=True)

    records = trainer.records if trainer.is_world_process_zero() else []
    all_vectors = trainer.vectors if trainer.is_world_process_zero() else []

    tensor_file = os.path.join(args.output_dir, "step_proxy_tensor.pt")
    records_file = os.path.join(args.output_dir, "step_proxy_records.jsonl")
    meta_file = os.path.join(args.output_dir, "step_proxy_meta.json")

    if trainer.is_world_process_zero():
        # Sort for deterministic output.
        records.sort(key=lambda x: (x["sample_id"], x["step_id"]))
        records = _deduplicate_step_records(records)

        # Rebuild vector tensor in sorted-record order and remap vector_idx.
        # This guarantees records and tensor rows stay strictly aligned even in multi-GPU gather mode.
        sorted_vectors: List[torch.Tensor] = []
        for row in records:
            old_idx = row.get("vector_idx")
            if old_idx is None:
                continue
            old_idx = int(old_idx)
            if old_idx < 0 or old_idx >= len(all_vectors):
                logger.warning("Invalid vector_idx=%s for sample_id=%s step_id=%s; dropping vector reference", old_idx, row.get("sample_id"), row.get("step_id"))
                row["vector_idx"] = None
                continue
            row["vector_idx"] = len(sorted_vectors)
            sorted_vectors.append(all_vectors[old_idx])

        if sorted_vectors:
            stacked = torch.stack(sorted_vectors, dim=0)
        else:
            output_emb = model.get_output_embeddings()
            vec_dim = int(output_emb.weight.shape[1]) if output_emb is not None and hasattr(output_emb, "weight") else 0
            stacked = torch.empty((0, vec_dim), dtype=torch.float32)
        torch.save(stacked, tensor_file)

        with open(records_file, "w", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        num_steps = len(records)
        num_valid = sum(1 for r in records if r.get("vector_idx") is not None)
        meta = {
            "input_file": args.input_file,
            "model_path": args.model_path,
            "num_samples": len(raw_data),
            "num_step_records": num_steps,
            "num_valid_step_vectors": num_valid,
            "step_agg": args.step_agg,
            "include_answer": args.include_answer,
            "vector_dim": int(stacked.shape[1]) if stacked.ndim == 2 else 0,
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        logger.info("Proxy gradient collection complete")
        logger.info("  records: %s", records_file)
        logger.info("  tensor: %s", tensor_file)
        logger.info("  meta: %s", meta_file)

    if trainer.is_world_process_zero() and trainer.args.report_to:
        trainer.ensure_log_callbacks_ready()
        trainer.log(
            {
                "proxy/processed_samples_total": int(trainer.processed_samples),
                "proxy/num_step_records": int(len(records)),
                "proxy/num_valid_step_vectors": int(sum(1 for r in records if r.get("vector_idx") is not None)),
            }
        )

    if trainer.log_callbacks_ready:
        trainer.control = trainer.callback_handler.on_train_end(trainer.args, trainer.state, trainer.control)


if __name__ == "__main__":
    main()
