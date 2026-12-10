"""Utilities to mask labels to the last CoT step or answer."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from swift.utils import get_logger

logger = get_logger()

IGNORE_INDEX = -100


def _last_assistant_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    for message in reversed(messages or []):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return None


def _extract_think_and_answer(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""

    think_match = re.search(r"<think>\s*(.*?)\s*</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if think_match:
        think_text = think_match.group(1).strip()
        tail = text[think_match.end():].strip()
        return think_text, tail

    # If only <think> without closing, treat the rest as think
    if "<think>" in text and "</think>" not in text:
        think_text = text.split("<think>", 1)[1].strip()
        return think_text, ""

    if "†Answer:" in text:
        reasoning, answer = text.split("†Answer:", 1)
        return reasoning.strip(), "†Answer:" + answer.strip()

    return text.strip(), ""


def _split_steps(think_text: str) -> List[str]:
    """Split reasoning steps by Step markers (primary) or blank lines (fallback).
    
    Supports two formats:
    1. Step-marker separated: "Step 1: ...\n\nStep 2: ...\n\nStep 3: ..." (PRIMARY)
       - use line-initial ``Step N:`` markers as boundaries
       - allow indentation before a marker
       - ignore inline references containing the word ``Step``
    2. Double newline separated: "step1\n\nstep2\n\nstep3" (FALLBACK)
       - use only when normalized step markers are absent
    """
    if not think_text:
        return []
    
    # Require a line boundary, optional indentation, a ``Step N:`` marker, and
    # following whitespace. This excludes inline references such as
    # ``Step 2 of ...`` because only line-initial markers are recognized.
    step_pattern = r'(?:^|\n)\s*(?=Step\s+\d+:\s)'
    if re.search(step_pattern, think_text, re.IGNORECASE):
        # Split before each marker while keeping the marker with its step.
        parts = re.split(step_pattern, think_text.strip())
        return [p.strip() for p in parts if p.strip()]
    
    # Fallback to double newline splitting (for non-normalized text without Step markers)
    parts = re.split(r"\n\s*\n+", think_text.strip())
    return [p.strip() for p in parts if p.strip()]


def _normalize(text: str) -> str:
    """Normalize text for comparison: handle Unicode composition and whitespace.
    
    Uses NFC (Composed) form to handle combining characters like x̄ (x + combining overline).
    This ensures that different Unicode representations of the same character compare equal.
    """
    # Normalize to NFC form (composed): combines base character + combining marks
    text = unicodedata.normalize('NFC', text)
    # Normalize whitespace: collapse multiple spaces/tabs/newlines to single space
    text = re.sub(r"\s+", " ", text.strip())
    return text


def _is_tolerable_trailing_suffix(suffix: str) -> bool:
    """Allow tiny trailing punctuation/markup losses from tokenizer boundaries."""
    if not suffix:
        return False
    if len(suffix) > 3:
        return False

    allowed_chars = set(".!,?;:)]}>'\"`*$%\\")
    return all(ch in allowed_chars for ch in suffix)


def _to_list_ids(value: Any) -> List[int]:
    if isinstance(value, torch.Tensor):
        if value.dim() == 2:
            value = value[0]
        return value.tolist()
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return value[0]
        return value
    return list(value)


def _find_last_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> Optional[Tuple[int, int]]:
    if not needle or not haystack:
        return None
    n = len(needle)
    if n > len(haystack):
        return None
    for i in range(len(haystack) - n, -1, -1):
        if haystack[i:i + n] == list(needle):
            return i, i + n
    return None


def _span_text_matches(tokenizer, input_ids: Sequence[int], span: Tuple[int, int], target_text: str) -> bool:
    start, end = span
    if start < 0 or end > len(input_ids) or start >= end:
        return False
    decoded = tokenizer.decode(input_ids[start:end], skip_special_tokens=True)
    norm_decoded = _normalize(decoded)
    norm_target = _normalize(target_text)

    if norm_decoded == norm_target:
        return True

    if norm_target.startswith(norm_decoded):
        suffix = norm_target[len(norm_decoded):]
        if _is_tolerable_trailing_suffix(suffix):
            return True

    return False


def _try_adjust_span_boundaries(
    tokenizer,
    input_ids: Sequence[int],
    target_text: str,
    base_span: Tuple[int, int],
    right_bound: Optional[int] = None,
    max_delta: int = 2,
) -> Optional[Tuple[int, int]]:
    """Try small local boundary shifts around a candidate span to absorb tokenizer boundary drift."""
    seq_len = len(input_ids)
    rb = seq_len if right_bound is None else max(0, min(seq_len, int(right_bound)))
    s0, e0 = int(base_span[0]), int(base_span[1])

    # Conservative search order:
    # 1) end expansion first (most common boundary miss)
    # 2) tiny end shrink
    # 3) tiny start shifts only as last resort
    candidates: List[Tuple[int, int, int, int]] = []
    for de in range(1, max_delta + 1):
        candidates.append((de, 0, 0, de))
    for de in range(-1, -max_delta - 1, -1):
        candidates.append((abs(de) + 10, abs(de), 0, de))
    for ds in (1, -1):
        for de in range(-1, max_delta + 1):
            if de == 0:
                continue
            score = abs(ds) + abs(de) + 20
            candidates.append((score, abs(de), ds, de))
    candidates.sort()

    for _, _, ds, de in candidates:
        s = s0 + ds
        e = e0 + de
        s = max(0, min(s, rb))
        e = max(s, min(e, rb))
        if e <= s:
            continue
        if _span_text_matches(tokenizer, input_ids, (s, e), target_text):
            return s, e

    return None


def _apply_label_mask(encoded: Dict[str, Any], span: Tuple[int, int]) -> Dict[str, Any]:
    labels = encoded.get("labels")
    if labels is None:
        return encoded

    labels_list = _to_list_ids(labels)
    start, end = span
    start = max(0, min(start, len(labels_list)))
    end = max(start, min(end, len(labels_list)))

    new_labels = [IGNORE_INDEX] * len(labels_list)
    for i in range(start, end):
        if labels_list[i] != IGNORE_INDEX:
            new_labels[i] = labels_list[i]

    encoded["labels"] = new_labels

    loss_scale = encoded.get("loss_scale")
    if isinstance(loss_scale, list) and len(loss_scale) == len(labels_list):
        new_loss_scale = [0] * len(loss_scale)
        for i in range(start, end):
            if labels_list[i] != IGNORE_INDEX:
                new_loss_scale[i] = loss_scale[i]
        encoded["loss_scale"] = new_loss_scale

    return encoded


def _fallback_last_labeled_span(labels: List[int]) -> Optional[Tuple[int, int]]:
    last = None
    for i, v in enumerate(labels):
        if v != IGNORE_INDEX:
            last = i
    if last is None:
        return None
    start = last
    while start > 0 and labels[start - 1] != IGNORE_INDEX:
        start -= 1
    return start, last + 1


def _resolve_anchor_span(
    labels: Optional[Sequence[int]] = None,
    input_ids: Optional[Sequence[int]] = None,
    prefer_labeled_span: bool = True,
) -> Optional[Tuple[int, int]]:
    """Resolve alignment anchor span.

    - prefer_labeled_span=True: use assistant labeled span first; fallback to full input span.
    - prefer_labeled_span=False: use full input span first; fallback to assistant labeled span.
    """
    labeled_span: Optional[Tuple[int, int]] = None
    if labels is not None:
        labeled_span = _fallback_last_labeled_span(_to_list_ids(labels))

    input_span: Optional[Tuple[int, int]] = None
    if input_ids is not None:
        ids_list = _to_list_ids(input_ids)
        if ids_list:
            input_span = (0, len(ids_list))

    if prefer_labeled_span:
        return labeled_span or input_span
    return input_span or labeled_span


def _length_diff_span(
    tokenizer,
    prefix_text: str,
    target_text: str,
    labels: Optional[Sequence[int]] = None,
    input_ids: Optional[Sequence[int]] = None,
    prefer_labeled_span: bool = True,
) -> Optional[Tuple[int, int]]:
    anchor_span = _resolve_anchor_span(
        labels=labels,
        input_ids=input_ids,
        prefer_labeled_span=prefer_labeled_span,
    )
    if anchor_span is None:
        return None

    anchor_start, anchor_end = anchor_span
    anchor_len = anchor_end - anchor_start

    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prefix_text + target_text, add_special_tokens=False)

    if len(full_ids) < len(prefix_ids):
        return None

    span_len = len(full_ids) - len(prefix_ids)
    if span_len <= 0:
        return None

    if len(full_ids) > anchor_len:
        return None

    span_start = anchor_start + len(prefix_ids)
    span_end = anchor_start + len(full_ids)
    return span_start, span_end


def make_last_target_encode_wrapper(template):
    """Wrap template.encode to mask labels to the last step or answer only."""
    tokenizer = template.tokenizer

    def _encode(sample: Dict[str, Any], *args, **kwargs):
        encoded = template.encode(sample, *args, **kwargs)

        messages = sample.get("messages") if isinstance(sample, dict) else None
        if not messages:
            return encoded

        assistant_text = _last_assistant_message(messages)
        if not assistant_text:
            return encoded

        think_text, tail_text = _extract_think_and_answer(assistant_text)
        steps = _split_steps(think_text)

        if tail_text:
            # if answer exists, supervise answer
            target_text = tail_text.strip()
        elif steps:
            target_text = steps[-1]
        else:
            return encoded

        input_ids = _to_list_ids(encoded.get("input_ids"))
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)

        span = None
        if target_ids:
            span = _find_last_subsequence(input_ids, target_ids)
            if span is not None:
                if not _span_text_matches(tokenizer, input_ids, span, target_text):
                    adjusted = _try_adjust_span_boundaries(
                        tokenizer,
                        input_ids,
                        target_text,
                        span,
                    )
                    span = adjusted

        if span is None:
            pos = assistant_text.rfind(target_text)
            prefix_text = assistant_text[:pos] if pos != -1 else ""
            span = _length_diff_span(
                tokenizer,
                prefix_text,
                target_text,
                labels=encoded.get("labels"),
                input_ids=input_ids,
                prefer_labeled_span=True,
            )
            if span is not None and not _span_text_matches(tokenizer, input_ids, span, target_text):
                adjusted = _try_adjust_span_boundaries(
                    tokenizer,
                    input_ids,
                    target_text,
                    span,
                )
                span = adjusted

        if span is None:
            labels_list = _to_list_ids(encoded.get("labels") or [])
            span = _fallback_last_labeled_span(labels_list)

        if span is None:
            logger.warning("Failed to locate target span; keep original labels.")
            return encoded

        return _apply_label_mask(encoded, span)

    return _encode


def extract_step_targets(assistant_text: str, include_answer: bool = True) -> List[Dict[str, str]]:
    """Extract ordered step targets from assistant text.

    Returns a list in forward order:
      [{"name": "step_1", "text": ...}, ..., {"name": "answer", "text": ...}]
    """
    think_text, tail_text = _extract_think_and_answer(assistant_text or "")
    steps = _split_steps(think_text)

    targets: List[Dict[str, str]] = []
    for i, step_text in enumerate(steps, start=1):
        targets.append({"name": f"step_{i}", "text": step_text})

    if include_answer and tail_text:
        targets.append({"name": "answer", "text": tail_text.strip()})

    return targets


def _find_last_subsequence_in_window(
    haystack: Sequence[int],
    needle: Sequence[int],
    right_bound: int,
) -> Optional[Tuple[int, int]]:
    if not needle or not haystack:
        return None
    n = len(needle)
    right = max(0, min(len(haystack), right_bound))
    if n > right:
        return None
    start_max = right - n
    for i in range(start_max, -1, -1):
        if haystack[i:i + n] == list(needle):
            return i, i + n
    return None


def find_all_step_spans_reverse(
    tokenizer,
    encoded: Dict[str, Any],
    assistant_text: str,
    include_answer: bool = True,
) -> List[Dict[str, Any]]:
    """Find all step spans using reverse recursive matching.

    Matching order: answer -> step_K -> ... -> step_1
    Strategy per segment:
      1) exact subsequence match in current token window
      2) length_diff_span fallback, validated by window constraints
      3) unresolved if both fail
    """
    input_ids = _to_list_ids(encoded.get("input_ids") or [])
    labels = _to_list_ids(encoded.get("labels") or [])
    targets = extract_step_targets(assistant_text, include_answer=include_answer)

    if not targets:
        return []

    right_bound = len(input_ids)
    text_right = len(assistant_text or "")
    reversed_results: List[Dict[str, Any]] = []

    for target in reversed(targets):
        target_text = target["text"].strip()
        exact_candidate_span: Optional[Tuple[int, int]] = None
        exact_candidate_decoded: Optional[str] = None
        length_candidate_span: Optional[Tuple[int, int]] = None
        length_candidate_decoded: Optional[str] = None
        segment_text = (assistant_text or "")[:text_right]
        target_pos_in_segment = segment_text.rfind(target_text) if target_text else -1

        if not target_text:
            reversed_results.append({
                "name": target["name"],
                "text": target_text,
                "span": None,
                "match_type": "empty",
                "success": False,
            })
            continue

        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        span = None
        match_type = "none"

        if target_ids:
            span = _find_last_subsequence_in_window(input_ids, target_ids, right_bound)
            if span is not None:
                exact_candidate_span = (int(span[0]), int(span[1]))
                exact_candidate_decoded = tokenizer.decode(input_ids[span[0]:span[1]], skip_special_tokens=True)
                if _span_text_matches(tokenizer, input_ids, span, target_text):
                    match_type = "exact"
                else:
                    adjusted = _try_adjust_span_boundaries(
                        tokenizer,
                        input_ids,
                        target_text,
                        span,
                        right_bound=right_bound,
                    )
                    if adjusted is not None:
                        span = adjusted
                        match_type = "exact_adjusted"
                    else:
                        span = None

        if span is None:
            pos = segment_text.rfind(target_text)
            if pos != -1:
                prefix_text = segment_text[:pos]
                candidate = _length_diff_span(
                    tokenizer,
                    prefix_text,
                    target_text,
                    labels=labels,
                    input_ids=input_ids,
                    prefer_labeled_span=True,
                )
                if candidate is not None:
                    length_candidate_span = (int(candidate[0]), int(candidate[1]))
                    length_candidate_decoded = tokenizer.decode(
                        input_ids[candidate[0]:candidate[1]],
                        skip_special_tokens=True,
                    )
                if (
                    candidate is not None
                    and candidate[1] <= right_bound
                    and _span_text_matches(tokenizer, input_ids, candidate, target_text)
                ):
                    span = candidate
                    match_type = "length_diff_span"
                    text_right = pos
                elif candidate is not None and candidate[1] <= right_bound:
                    adjusted = _try_adjust_span_boundaries(
                        tokenizer,
                        input_ids,
                        target_text,
                        candidate,
                        right_bound=right_bound,
                    )
                    if adjusted is not None:
                        span = adjusted
                        match_type = "length_diff_adjusted"
                        text_right = pos

        if span is None:
            if target_pos_in_segment == -1:
                assistant_snippet = segment_text[-300:]
            else:
                snippet_start = max(0, target_pos_in_segment - 120)
                snippet_end = min(len(segment_text), target_pos_in_segment + len(target_text) + 120)
                assistant_snippet = segment_text[snippet_start:snippet_end]
            reversed_results.append({
                "name": target["name"],
                "text": target_text,
                "span": None,
                "match_type": "unresolved",
                "success": False,
                "debug": {
                    "target_text": target_text,
                    "target_text_normalized": _normalize(target_text),
                    "text_right": int(text_right),
                    "target_pos_in_segment": int(target_pos_in_segment),
                    "assistant_text_snippet": assistant_snippet,
                    "exact_candidate_span": list(exact_candidate_span) if exact_candidate_span is not None else None,
                    "exact_candidate_decoded": exact_candidate_decoded,
                    "exact_candidate_decoded_normalized": (
                        _normalize(exact_candidate_decoded) if exact_candidate_decoded is not None else None
                    ),
                    "length_diff_candidate_span": (
                        list(length_candidate_span) if length_candidate_span is not None else None
                    ),
                    "length_diff_candidate_decoded": length_candidate_decoded,
                    "length_diff_candidate_decoded_normalized": (
                        _normalize(length_candidate_decoded) if length_candidate_decoded is not None else None
                    ),
                },
            })
            continue

        right_bound = span[0]
        reversed_results.append({
            "name": target["name"],
            "text": target_text,
            "span": [int(span[0]), int(span[1])],
            "match_type": match_type,
            "success": True,
        })

    return list(reversed(reversed_results))
