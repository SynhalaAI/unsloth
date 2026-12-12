# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lightweight per-step and sample-level reward score tracing for Studio GRPO."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from loggers import get_logger

logger = get_logger(__name__)

try:
    from transformers import TrainerCallback as _TrainerCallbackBase
except Exception:  # noqa: BLE001

    class _TrainerCallbackBase:  # type: ignore[no-redef]
        pass


def _clip(text: str, limit: int = 60) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


class GrpoRewardTracer:
    """Captures per-rule batch averages and a sample-0 breakdown of how GRPO rewards were scored."""

    def __init__(self) -> None:
        self.batch_scores: Dict[str, List[float]] = {}
        self.sample_scores: Dict[str, float] = {}
        self.sample_meta: Dict[str, Any] = {}

    def record_batch(
        self,
        rule_name: str,
        scores: Sequence[float],
        prompts: Any = None,
        completions: Sequence[Any] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        reasoning_tag_re: Optional[re.Pattern[str]] = None,
        reasoning_open_tag: Optional[str] = None,
        reasoning_close_tag: Optional[str] = None,
        tokenizer: Any = None,
    ) -> None:
        score_list = [float(s) for s in scores]
        self.batch_scores[rule_name] = score_list
        if not score_list:
            return
        self.sample_scores[rule_name] = score_list[0]
        if not completions:
            return

        from core.training.grpo_rewards import (
            _ANSWER_TAG_RE,
            _REASONING_TAG_RE,
            _coerce_ids_batch,
            _decode_raw_completion,
            _extract_reasoning_trace,
            _resolve_targets,
            extract_answer,
            extract_completion_text,
        )

        comp0 = completions[0]
        prompt0 = (
            prompts[0]
            if isinstance(prompts, (list, tuple)) and len(prompts) > 0
            else None
        )
        ids_batch = _coerce_ids_batch((kwargs or {}).get("completion_ids"))
        raw_text = (
            _decode_raw_completion(tokenizer, ids_batch[0])
            if ids_batch is not None and len(ids_batch) > 0
            else ""
        )
        text0 = extract_completion_text(comp0)
        pattern = reasoning_tag_re or _REASONING_TAG_RE
        trace0, _ = _extract_reasoning_trace(
            prompt0,
            comp0,
            pattern,
            (reasoning_open_tag or "").strip(),
            (reasoning_close_tag or "").strip(),
            raw_text = raw_text,
        )
        words = trace0.split()
        word_count = len(words)
        unique_ratio = round(len(set(words)) / word_count, 2) if word_count > 0 else 0.0
        targets = _resolve_targets(len(completions), kwargs or {})
        expected0 = extract_answer(str(targets[0])) if targets else ""

        self.sample_meta = {
            "pred": _clip(extract_answer(text0)),
            "exp": _clip(expected0) if expected0 else None,
            "ans_tag": bool(_ANSWER_TAG_RE.search(text0)),
            "reason": bool(trace0),
            "reason_words": word_count,
            "reason_uniq": unique_ratio,
            "raw_head": _clip(raw_text or text0, limit = 160),
        }

    def wrap(
        self,
        rule_name: str,
        fn: Callable[..., List[float]],
        reasoning_tag_re: Optional[re.Pattern[str]] = None,
        reasoning_open_tag: Optional[str] = None,
        reasoning_close_tag: Optional[str] = None,
        tokenizer: Any = None,
    ) -> Callable[..., List[float]]:
        @functools.wraps(fn)
        def _traced(
            prompts: Any = None,
            completions: Sequence[Any] = (),
            **kwargs: Any,
        ) -> List[float]:
            scores = fn(prompts = prompts, completions = completions, **kwargs)
            self.record_batch(
                rule_name = rule_name,
                scores = scores,
                prompts = prompts,
                completions = completions,
                kwargs = kwargs,
                reasoning_tag_re = reasoning_tag_re,
                reasoning_open_tag = reasoning_open_tag,
                reasoning_close_tag = reasoning_close_tag,
                tokenizer = tokenizer,
            )
            return scores

        _traced.__name__ = getattr(fn, "__name__", rule_name)
        return _traced

    def build_step_trace(
        self,
        step: int,
        logs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rule_means: Dict[str, float] = {}
        for name, values in self.batch_scores.items():
            if values:
                rule_means[name] = round(sum(values) / len(values), 4)

        sample_total = round(sum(self.sample_scores.values()), 4)
        mean_reward = None
        reward_std = None
        if isinstance(logs, dict):
            raw_mean = logs.get("reward", logs.get("rewards/mean"))
            raw_std = logs.get("reward_std", logs.get("rewards/std"))
            if raw_mean is not None:
                try:
                    mean_reward = round(float(raw_mean), 4)
                except (TypeError, ValueError):
                    pass
            if raw_std is not None:
                try:
                    reward_std = round(float(raw_std), 4)
                except (TypeError, ValueError):
                    pass

        return {
            "step": int(step),
            "mean_reward": mean_reward,
            "reward_std": reward_std,
            "rule_means": rule_means,
            "sample0": {
                **self.sample_meta,
                "scores": dict(self.sample_scores),
                "total": sample_total,
            },
        }

    def format_log_line(self, trace: Dict[str, Any]) -> str:
        rules_str = ", ".join(
            f"{k}={v:.3f}" for k, v in (trace.get("rule_means") or {}).items()
        )
        s0 = trace.get("sample0") or {}
        mean_val = trace.get("mean_reward")
        std_val = trace.get("reward_std")
        header = f"GRPO score trace [step={trace.get('step', 0)}]:"
        if mean_val is not None:
            header += f" mean={mean_val:.4f}"
        if std_val is not None:
            header += f" std={std_val:.4f}"
        sample_parts = [f"total={s0.get('total', 0):.2f}"]
        if s0.get("pred") is not None:
            sample_parts.append(f"pred={s0['pred']!r}")
        if s0.get("exp") is not None:
            sample_parts.append(f"exp={s0['exp']!r}")
        sample_parts.append(f"ans_tag={s0.get('ans_tag')}")
        sample_parts.append(
            f"reason={s0.get('reason')} ({s0.get('reason_words', 0)}w, uniq={s0.get('reason_uniq', 0):.2f})"
        )
        if s0.get("raw_head"):
            sample_parts.append(f"raw={s0['raw_head']!r}")
        return f"{header} | rules={{{rules_str}}} | sample0={{{', '.join(sample_parts)}}}"


class GrpoRewardTraceCallback(_TrainerCallbackBase):
    """Logs per-rule GRPO reward traces on each trainer log step and appends JSONL to output_dir."""

    def __init__(
        self,
        tracer: GrpoRewardTracer,
        output_dir: Optional[str] = None,
    ) -> None:
        self.tracer = tracer
        self.trace_path = (
            Path(output_dir) / "grpo_reward_trace.jsonl" if output_dir else None
        )

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Any = None,
        **kwargs: Any,
    ) -> Any:
        del args, kwargs
        if not isinstance(logs, dict):
            return control
        has_reward_log = (
            "reward" in logs
            or "rewards/mean" in logs
            or any(isinstance(k, str) and k.startswith("rewards/") for k in logs)
        )
        if not has_reward_log and not self.tracer.batch_scores:
            return control

        step = int(getattr(state, "global_step", 0) or 0)
        trace = self.tracer.build_step_trace(step, logs)
        logger.info(f"{self.tracer.format_log_line(trace)}\n")

        if self.trace_path is not None:
            try:
                self.trace_path.parent.mkdir(parents = True, exist_ok = True)
                with self.trace_path.open("a", encoding = "utf-8") as fh:
                    fh.write(json.dumps(trace, ensure_ascii = False) + "\n")
            except OSError:
                pass
        return control
