# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Built-in verifiable reward functions for Studio GRPO training.

All reward functions follow TRL ``GRPOTrainer``'s signature ``(prompts, completions, **kwargs)``
and support both plain-string completions and conversational completions
(``[{"role": "assistant", "content": "..."}]``) emitted when the dataset ``prompt`` is conversational.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

GRPO_REWARD_PRESETS = (
    "answer_match",
    "answer_format",
    "reasoning_format",
    "reasoning_depth",
    "conciseness",
)

DEFAULT_GRPO_REWARD_FUNCS = ("answer_match", "answer_format")

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_REASONING_TAG_RE = re.compile(
    r"<(?:think|reasoning)>(.*?)</(?:think|reasoning)>", re.IGNORECASE | re.DOTALL
)
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
_TARGET_KWARG_KEYS = (
    "answer",
    "solution",
    "ground_truth",
    "expected_answer",
    "final_answer",
    "target",
    "reference",
)


def extract_thinking_and_content(completion: Any) -> Tuple[str, str]:
    """Extract optional structured ``thinking`` and visible ``content`` from a completion."""
    if isinstance(completion, (list, tuple)):
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        for item in completion:
            if isinstance(item, dict):
                thinking = item.get("thinking")
                if thinking is not None and str(thinking).strip():
                    thinking_parts.append(str(thinking).strip())
                content = item.get("content", item.get("value", ""))
                if content is not None:
                    content_parts.append(str(content))
            elif isinstance(item, str):
                content_parts.append(item)
        return "\n".join(thinking_parts), "\n".join(content_parts)
    if isinstance(completion, dict):
        thinking = completion.get("thinking")
        content = completion.get("content", completion.get("value", ""))
        return (
            str(thinking).strip() if thinking is not None else "",
            str(content) if content is not None else "",
        )
    return "", str(completion or "")


def extract_completion_text(completion: Any) -> str:
    """Normalize a TRL completion (plain string or conversational message list) to text."""
    _, content = extract_thinking_and_content(completion)
    return content


def _extract_boxed(text: str) -> Optional[str]:
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def extract_answer(text: str) -> str:
    """Extract the final answer from ``<answer>...</answer>``, ``\\boxed{...}``, or ``#### ...``."""
    tag_matches = _ANSWER_TAG_RE.findall(text)
    if tag_matches:
        return tag_matches[-1].strip()
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed
    hash_matches = _HASH_ANSWER_RE.findall(text)
    if hash_matches:
        return hash_matches[-1].strip()
    return text.strip()


def _normalize_answer(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"^\(([^()]+)\)$", r"\1", text).strip()
    text = re.sub(r"^([A-Za-z0-9]+)[).:]$", r"\1", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def _resolve_targets(count: int, kwargs: Dict[str, Any]) -> Optional[Sequence[Any]]:
    for key in _TARGET_KWARG_KEYS:
        values = kwargs.get(key)
        if isinstance(values, (list, tuple)) and len(values) == count:
            return values
    return None


def answer_match_reward(
    prompts: Any = None,
    completions: Sequence[Any] = (),
    **kwargs: Any,
) -> List[float]:
    """Reward 1.0 when the extracted completion answer matches the ground-truth target, else 0.0."""
    del prompts
    targets = _resolve_targets(len(completions), kwargs)
    if targets is None:
        return [0.0 for _ in completions]

    rewards: List[float] = []
    for completion, target in zip(completions, targets):
        text = extract_completion_text(completion)
        predicted = _normalize_answer(extract_answer(text))
        expected = _normalize_answer(extract_answer(str(target)))
        if predicted and expected and predicted == expected:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def answer_format_reward(
    prompts: Any = None,
    completions: Sequence[Any] = (),
    **kwargs: Any,
) -> List[float]:
    """Reward valid ``<answer>...</answer>`` tags (0.5 full match, 0.35 repeated, 0.1 partial, 0.0 missing)."""
    del prompts, kwargs
    rewards: List[float] = []
    for completion in completions:
        text = extract_completion_text(completion)
        matches = _ANSWER_TAG_RE.findall(text)
        if matches and matches[-1].strip():
            rewards.append(0.5 if len(matches) == 1 else 0.35)
        elif "<answer>" in text.lower() or "</answer>" in text.lower():
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def compile_reasoning_tag_regex(
    open_tag: Optional[str] = None,
    close_tag: Optional[str] = None,
) -> re.Pattern[str]:
    """Compile a reasoning-block regex from custom tags, or return the default ``<think>``/``<reasoning>`` pattern."""
    open_val = (open_tag or "").strip()
    close_val = (close_tag or "").strip()
    if not open_val and not close_val:
        return _REASONING_TAG_RE
    if not open_val or not close_val:
        raise ValueError(
            "Both grpo_reasoning_open_tag and grpo_reasoning_close_tag must be provided together."
        )
    return re.compile(
        f"{re.escape(open_val)}(.*?){re.escape(close_val)}",
        re.IGNORECASE | re.DOTALL,
    )


def _coerce_ids_batch(completion_ids: Any) -> Optional[List[Any]]:
    if completion_ids is None:
        return None
    if isinstance(completion_ids, (list, tuple)):
        return list(completion_ids)
    try:
        return list(completion_ids)
    except TypeError:
        return None


def _decode_raw_completion(tokenizer: Any, ids: Any) -> str:
    """Decode ``completion_ids`` with ``skip_special_tokens=False`` so special reasoning tags survive."""
    if tokenizer is None or ids is None or not hasattr(tokenizer, "decode"):
        return ""
    try:
        token_list = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        decoded = tokenizer.decode(token_list, skip_special_tokens = False)
        return decoded if isinstance(decoded, str) else ""
    except Exception:
        return ""


def _extract_reasoning_trace(
    prompt: Any,
    completion: Any,
    pattern: re.Pattern[str],
    open_val: str,
    close_val: str,
    raw_text: str = "",
) -> Tuple[str, str]:
    """Return ``(reasoning_trace, visible_text)`` handling structured thinking, tags, raw ids, and prefilled prompts."""
    thinking_field, text = extract_thinking_and_content(completion)
    if thinking_field:
        return thinking_field, text
    for candidate in (text, raw_text):
        if not candidate:
            continue
        match = pattern.search(candidate)
        if match:
            return match.group(1).strip(), text
    if open_val and close_val and prompt is not None:
        prompt_text = extract_completion_text(prompt)
        if open_val in prompt_text:
            for candidate in (text, raw_text):
                if candidate and close_val in candidate:
                    before_close = candidate.partition(close_val)[0].strip()
                    if before_close:
                        return before_close, text
    return "", text


def reasoning_format_reward(
    prompts: Any = None,
    completions: Sequence[Any] = (),
    reasoning_tag_re: Optional[re.Pattern[str]] = None,
    reasoning_open_tag: Optional[str] = None,
    reasoning_close_tag: Optional[str] = None,
    tokenizer: Any = None,
    completion_ids: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> List[float]:
    """Reward structured ``<think>...</think>`` (or custom reasoning tags / ``thinking`` field) + ``<answer>``."""
    del kwargs
    pattern = reasoning_tag_re or _REASONING_TAG_RE
    open_val = (reasoning_open_tag or "").strip()
    close_val = (reasoning_close_tag or "").strip()
    prompt_list = list(prompts) if isinstance(prompts, (list, tuple)) else None
    ids_list = _coerce_ids_batch(completion_ids)
    rewards: List[float] = []
    for idx, completion in enumerate(completions):
        prompt = prompt_list[idx] if prompt_list is not None and idx < len(prompt_list) else None
        raw_text = (
            _decode_raw_completion(tokenizer, ids_list[idx])
            if ids_list is not None and idx < len(ids_list)
            else ""
        )
        trace, text = _extract_reasoning_trace(
            prompt, completion, pattern, open_val, close_val, raw_text = raw_text
        )
        has_reasoning = bool(trace)
        has_answer = bool(_ANSWER_TAG_RE.search(text))
        if has_reasoning and has_answer:
            rewards.append(0.5)
        elif has_reasoning or has_answer:
            rewards.append(0.2)
        else:
            rewards.append(0.0)
    return rewards


def reasoning_depth_reward(
    prompts: Any = None,
    completions: Sequence[Any] = (),
    reasoning_tag_re: Optional[re.Pattern[str]] = None,
    reasoning_open_tag: Optional[str] = None,
    reasoning_close_tag: Optional[str] = None,
    min_words: int = 20,
    tokenizer: Any = None,
    completion_ids: Optional[Sequence[Any]] = None,
    **kwargs: Any,
) -> List[float]:
    """Penalize missing or trivial short-answer thinking; reward substantive non-repetitive reasoning."""
    del kwargs
    pattern = reasoning_tag_re or _REASONING_TAG_RE
    open_val = (reasoning_open_tag or "").strip()
    close_val = (reasoning_close_tag or "").strip()
    prompt_list = list(prompts) if isinstance(prompts, (list, tuple)) else None
    ids_list = _coerce_ids_batch(completion_ids)
    rewards: List[float] = []
    for idx, completion in enumerate(completions):
        prompt = prompt_list[idx] if prompt_list is not None and idx < len(prompt_list) else None
        raw_text = (
            _decode_raw_completion(tokenizer, ids_list[idx])
            if ids_list is not None and idx < len(ids_list)
            else ""
        )
        trace, _ = _extract_reasoning_trace(
            prompt, completion, pattern, open_val, close_val, raw_text = raw_text
        )
        words = trace.split()
        word_count = len(words)
        unique_ratio = (len(set(words)) / word_count) if word_count > 0 else 0.0
        if word_count >= min_words and unique_ratio >= 0.35:
            rewards.append(0.25)
        elif word_count >= 8 and unique_ratio >= 0.35:
            rewards.append(-0.25)
        else:
            rewards.append(-0.75)
    return rewards


def conciseness_reward(
    prompts: Any = None,
    completions: Sequence[Any] = (),
    **kwargs: Any,
) -> List[float]:
    """Reward non-empty completions without runaway repetition."""
    del prompts, kwargs
    rewards: List[float] = []
    for completion in completions:
        text = extract_completion_text(completion).strip()
        if not text:
            rewards.append(0.0)
            continue
        words = text.split()
        if not words:
            rewards.append(0.0)
            continue
        unique_ratio = len(set(words)) / len(words)
        rewards.append(round(0.25 * min(1.0, unique_ratio * 1.25), 4))
    return rewards


_REWARD_REGISTRY: Dict[str, Callable[..., List[float]]] = {
    "answer_match": answer_match_reward,
    "answer_format": answer_format_reward,
    "reasoning_format": reasoning_format_reward,
    "reasoning_depth": reasoning_depth_reward,
    "conciseness": conciseness_reward,
}


def resolve_grpo_reward_funcs(
    reward_names: Optional[Sequence[str]] = None,
    reward_weights: Optional[Sequence[float]] = None,
    reasoning_open_tag: Optional[str] = None,
    reasoning_close_tag: Optional[str] = None,
    tokenizer: Any = None,
    tracer: Any = None,
) -> Tuple[List[Callable[..., List[float]]], Optional[List[float]]]:
    """Resolve preset names into TRL-compatible reward callables and optional weights."""
    names = [
        str(name).strip().lower()
        for name in (reward_names or DEFAULT_GRPO_REWARD_FUNCS)
        if str(name).strip()
    ]
    if not names:
        names = list(DEFAULT_GRPO_REWARD_FUNCS)

    open_val = (reasoning_open_tag or "").strip()
    close_val = (reasoning_close_tag or "").strip()
    custom_reasoning_re: Optional[re.Pattern[str]] = None
    if open_val or close_val:
        custom_reasoning_re = compile_reasoning_tag_regex(open_val, close_val)

    funcs: List[Callable[..., List[float]]] = []
    for name in names:
        if name == "reasoning_format" and custom_reasoning_re is not None:
            tag_re = custom_reasoning_re

            def _custom_reasoning_format_reward(
                prompts: Any = None,
                completions: Sequence[Any] = (),
                _tag_re: re.Pattern[str] = tag_re,
                _open_tag: str = open_val,
                _close_tag: str = close_val,
                _tokenizer: Any = tokenizer,
                **kwargs: Any,
            ) -> List[float]:
                return reasoning_format_reward(
                    prompts = prompts,
                    completions = completions,
                    reasoning_tag_re = _tag_re,
                    reasoning_open_tag = _open_tag,
                    reasoning_close_tag = _close_tag,
                    tokenizer = _tokenizer,
                    **kwargs,
                )

            _custom_reasoning_format_reward.__name__ = "reasoning_format_reward"
            funcs.append(_custom_reasoning_format_reward)
            continue
        if name == "reasoning_depth" and custom_reasoning_re is not None:
            tag_re = custom_reasoning_re

            def _custom_reasoning_depth_reward(
                prompts: Any = None,
                completions: Sequence[Any] = (),
                _tag_re: re.Pattern[str] = tag_re,
                _open_tag: str = open_val,
                _close_tag: str = close_val,
                _tokenizer: Any = tokenizer,
                **kwargs: Any,
            ) -> List[float]:
                return reasoning_depth_reward(
                    prompts = prompts,
                    completions = completions,
                    reasoning_tag_re = _tag_re,
                    reasoning_open_tag = _open_tag,
                    reasoning_close_tag = _close_tag,
                    tokenizer = _tokenizer,
                    **kwargs,
                )

            _custom_reasoning_depth_reward.__name__ = "reasoning_depth_reward"
            funcs.append(_custom_reasoning_depth_reward)
            continue
        fn = _REWARD_REGISTRY.get(name)
        if fn is None:
            raise ValueError(
                f"Unknown GRPO reward function {name!r}; expected one of {', '.join(GRPO_REWARD_PRESETS)}."
            )
        funcs.append(fn)

    if tracer is not None:
        funcs = [
            tracer.wrap(
                name,
                fn,
                reasoning_tag_re = custom_reasoning_re,
                reasoning_open_tag = open_val,
                reasoning_close_tag = close_val,
                tokenizer = tokenizer,
            )
            for name, fn in zip(names, funcs)
        ]

    weights: Optional[List[float]] = None
    if reward_weights is not None:
        weights = [float(w) for w in reward_weights]
        if len(weights) != len(funcs):
            raise ValueError(
                f"grpo_reward_weights length ({len(weights)}) must match grpo_reward_funcs ({len(funcs)})."
            )

    return funcs, weights