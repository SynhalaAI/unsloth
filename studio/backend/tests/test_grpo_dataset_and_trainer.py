# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import dataclasses
from typing import Any, Optional

import pytest

from core.training import grpo_rewards as gr
from core.training import grpo_trainer as gt
from utils.datasets.format_detection import detect_dataset_format
from utils.datasets.grpo import (
    detect_grpo_columns,
    is_grpo_dataset,
    standardize_grpo_dataset,
)


class _FakeDataset:
    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = [dict(r) for r in rows]
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._rows[idx]

    def __iter__(self):
        return iter(self._rows)

    def rename_columns(self, mapping: dict[str, str]) -> "_FakeDataset":
        return _FakeDataset(
            [{mapping.get(k, k): v for k, v in row.items()} for row in self._rows]
        )

    def map(self, fn, num_proc=None, desc=None) -> "_FakeDataset":
        del num_proc, desc
        return _FakeDataset([fn(row) for row in self._rows])


SINHALA_MCQ_ROW = {
    "prompt": [
        {
            "role": "user",
            "content": (
                "Samanya kathana Sinhalayedi 'handamin' (crying) kiyana likhitha padaya "
                "wenuwata swabhawikawa kiyanne kohomada?\n"
                "A) Walapemin\nB) Anda anda\nC) Shoka wemin\nD) Handa nagamin\n"
                "Niweradi wikalpa akura pamanak <answer>...</answer> athule liyanna."
            ),
        }
    ],
    "answer": "B",
}


def test_detect_conversational_prompt_answer_grpo_format():
    ds = _FakeDataset([SINHALA_MCQ_ROW])
    fmt = detect_dataset_format(ds)
    assert fmt["format"] == "grpo"
    assert fmt["grpo_columns"] == {"prompt": "prompt", "answer": "answer", "system": None}
    assert is_grpo_dataset(ds) is True

    standardized = standardize_grpo_dataset(ds)
    assert standardized[0]["prompt"] == SINHALA_MCQ_ROW["prompt"]
    assert standardized[0]["answer"] == "B"


def test_detect_plaintext_question_answer_and_standardize():
    ds = _FakeDataset([{"question": "What is 2 + 2?", "solution": "4"}])
    fmt = detect_dataset_format(ds)
    assert fmt["format"] == "grpo"
    assert fmt["grpo_columns"] == {"prompt": "question", "answer": "solution", "system": None}

    standardized = standardize_grpo_dataset(ds)
    assert standardized[0]["prompt"] == "What is 2 + 2?"
    assert standardized[0]["answer"] == "4"


def test_grpo_detection_does_not_steal_sft_or_preference_datasets():
    pref = _FakeDataset([{"prompt": "hi", "chosen": "hello", "rejected": "bye"}])
    assert detect_dataset_format(pref)["format"] == "preference_dpo"
    assert is_grpo_dataset(pref) is False

    alpaca = _FakeDataset([{"instruction": "Say hi", "input": "", "output": "Hi!"}])
    assert detect_dataset_format(alpaca)["format"] == "alpaca"
    assert is_grpo_dataset(alpaca) is False

    chatml = _FakeDataset(
        [
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                ]
            }
        ]
    )
    assert detect_dataset_format(chatml)["format"] == "chatml"
    assert is_grpo_dataset(chatml) is False

    # A prompt column containing an assistant turn must not be treated as GRPO.
    prompt_with_assistant = _FakeDataset(
        [
            {
                "prompt": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ],
                "answer": "B",
            }
        ]
    )
    assert detect_grpo_columns(["prompt", "answer"], [prompt_with_assistant[0]]) is None


def test_answer_match_and_format_rewards_for_conversational_and_string_completions():
    completions = [
        [{"role": "assistant", "content": "<answer>B</answer>"}],
        [{"role": "assistant", "content": "The answer is <answer> b </answer>"}],
        [{"role": "assistant", "content": "<answer>C</answer>"}],
        "<answer>B)</answer>",
        "No tags at all",
    ]
    answers = ["B", "B", "B", "B", "B"]

    match_scores = gr.answer_match_reward(completions = completions, answer = answers)
    assert match_scores == [1.0, 1.0, 0.0, 1.0, 0.0]

    format_scores = gr.answer_format_reward(completions = completions)
    assert format_scores == [0.5, 0.5, 0.5, 0.5, 0.0]

    reasoning_scores = gr.reasoning_format_reward(
        completions = [
            "<think>Let me think.</think><answer>B</answer>",
            "<answer>B</answer>",
            "plain",
        ]
    )
    assert reasoning_scores == [0.5, 0.2, 0.0]


def test_setup_grpo_trainer_patches_and_configures_trl(monkeypatch):
    events: list[str] = []

    @dataclasses.dataclass
    class _FakeGRPOConfig:
        output_dir: str = "out"
        per_device_train_batch_size: int = 1
        num_generations: int = 4
        generation_batch_size: Optional[int] = None
        max_prompt_length: int = 512
        max_completion_length: int = 512
        beta: float = 0.04
        temperature: float = 0.9
        epsilon: float = 0.2
        num_iterations: int = 1
        loss_type: str = "grpo"
        use_vllm: bool = False
        remove_unused_columns: bool = True

    class _FakeGRPOTrainer:
        def __init__(self, model, reward_funcs, args, train_dataset, processing_class, eval_dataset=None):
            self.model = model
            self.reward_funcs = reward_funcs
            self.args = args
            self.train_dataset = train_dataset
            self.processing_class = processing_class
            self.eval_dataset = eval_dataset

    def _fake_patch():
        events.append("patch")

    def _fake_import():
        events.append("import")
        return _FakeGRPOTrainer, _FakeGRPOConfig

    monkeypatch.setattr(gt, "_apply_unsloth_patch", _fake_patch)
    monkeypatch.setattr(gt, "_import_grpo_classes", _fake_import)

    class _FakeTokenizer:
        pad_token_id = None
        eos_token = "<eos>"
        pad_token = None
        padding_side = "right"
        chat_template = "{{ messages }}"

    class _FakeModel:
        max_seq_length = 1024

    ds = _FakeDataset([SINHALA_MCQ_ROW])
    tok = _FakeTokenizer()
    trainer = gt.setup_grpo_trainer(
        model = _FakeModel(),
        processing_class = tok,
        train_dataset = ds,
        config_args = {
            "output_dir": "runs/grpo",
            "per_device_train_batch_size": 1,
            "packing": True,
            "dataset_text_field": "text",
        },
        num_generations = 4,
        max_prompt_length = 768,
        max_completion_length = 512,
        max_seq_length = 2048,
        beta = 0.02,
        temperature = 0.8,
        loss_type = "dr_grpo",
        reward_funcs = ["answer_match", "answer_format"],
    )

    assert events == ["patch", "import"]
    assert tok.pad_token == "<eos>"
    assert tok.padding_side == "left"
    assert trainer.args.max_prompt_length == 768
    # Clamped to model.max_seq_length (1024) - prompt (768) = 256
    assert trainer.args.max_completion_length == 256
    assert trainer.args.generation_batch_size == 4
    assert trainer.args.remove_unused_columns is False
    assert trainer.args.loss_type == "dr_grpo"
    assert len(trainer.reward_funcs) == 2


def test_grpo_kl_early_stopping_patience_and_reset():
    class _State:
        global_step = 0

    class _Control:
        should_training_stop = False

    reasons: list[str] = []
    cb = gt.GrpoKlEarlyStoppingCallback(
        threshold = 0.5,
        patience = 3,
        on_trigger = reasons.append,
    )
    state, control = _State(), _Control()

    for step, kl in [(1, 0.6), (2, 0.7), (3, 0.2), (4, 0.8), (5, 0.9)]:
        state.global_step = step
        cb.on_log(None, state, control, logs = {"kl": kl})
        assert control.should_training_stop is False

    # 3rd consecutive step above 0.5 triggers stop.
    state.global_step = 6
    cb.on_log(None, state, control, logs = {"kl": 0.95})
    assert control.should_training_stop is True
    assert cb.triggered is True
    assert len(reasons) == 1
    assert "step 6" in reasons[0]


def test_grpo_kl_early_stopping_immediate_on_nan():
    class _State:
        global_step = 12

    class _Control:
        should_training_stop = False

    cb = gt.GrpoKlEarlyStoppingCallback(threshold = 0.5, patience = 5)
    state, control = _State(), _Control()
    cb.on_log(None, state, control, logs = {"kl": float("nan")})
    assert control.should_training_stop is True
    assert cb.triggered is True


def test_grpo_stop_strings_ignores_prompt_and_stops_on_completion():
    import torch

    vocab = {1: "Pick ", 2: "</answer>", 3: " now", 4: "<answer>B", 5: "</answer>"}

    class _Tok:
        def decode(self, ids, skip_special_tokens=False):
            del skip_special_tokens
            return "".join(vocab.get(int(i), "") for i in ids)

    # Prompt (3 tokens) contains `</answer>` at token index 1; must NOT stop yet.
    criteria = gt._StopOnStringsCriteria(_Tok(), ["</answer>"], prompt_len = 3)
    step0 = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    res0 = criteria(step0)
    assert res0.tolist() == [False, False]

    # Row 0 emits `</answer>`, row 1 does not yet.
    step1 = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 3]])
    res1 = criteria(step1)
    assert res1.tolist() == [True, False]

    # Row 1 emits `</answer>` too -> both stopped.
    step2 = torch.tensor([[1, 2, 3, 4, 5, 3], [1, 2, 3, 4, 3, 5]])
    res2 = criteria(step2)
    assert res2.tolist() == [True, True]


def test_reasoning_format_reward_supports_custom_gemma_tags():
    funcs, _ = gr.resolve_grpo_reward_funcs(
        ["reasoning_format"],
        reasoning_open_tag = "<|channel>thought",
        reasoning_close_tag = "<channel|>",
    )
    assert len(funcs) == 1
    assert funcs[0].__name__ == "reasoning_format_reward"

    scores = funcs[0](
        completions = [
            "<|channel>thought\nStep 1\n<channel|><answer>42</answer>",
            "<|channel>thought\nOnly thought<channel|>",
            "<think>Default tag should not match custom</think><answer>42</answer>",
            "No tags",
        ]
    )
    assert scores == [0.5, 0.2, 0.2, 0.0]

    # Prompt-prefilled open tag (Gemma 4 chat template) and structured msg["thinking"] field
    prefill_scores = funcs[0](
        prompts = [
            [{"role": "user", "content": "2+2?"}],
            [{"role": "user", "content": "<|channel>thought"}],
            [{"role": "user", "content": "<|channel>thought"}],
        ],
        completions = [
            [{"role": "assistant", "thinking": "2+2 is 4", "content": "<answer>4</answer>"}],
            "Step 1\n<channel|><answer>4</answer>",
            "<channel|><answer>4</answer>",
        ],
    )
    assert prefill_scores == [0.5, 0.5, 0.2]


def test_reasoning_depth_reward_penalizes_short_answers_and_rewards_real_thinking():
    funcs, _ = gr.resolve_grpo_reward_funcs(
        ["reasoning_depth"],
        reasoning_open_tag = "<|channel>thought",
        reasoning_close_tag = "<channel|>",
    )
    assert funcs[0].__name__ == "reasoning_depth_reward"

    real_thinking = " ".join(f"step{i}" for i in range(24))
    repetitive_thinking = " ".join(["ok"] * 25)
    scores = funcs[0](
        completions = [
            f"<|channel>thought\n{real_thinking}\n<channel|><answer>42</answer>",
            "<|channel>thought\nshort note\n<channel|><answer>42</answer>",
            "<answer>42</answer>",
            f"<|channel>thought\n{repetitive_thinking}\n<channel|><answer>42</answer>",
        ]
    )
    assert scores == [0.25, -0.75, -0.75, -0.75]


def test_reasoning_rewards_recover_stripped_special_tokens_from_completion_ids():
    class _GemmaTok:
        def decode(self, ids, skip_special_tokens = False):
            tokens = {
                100: "<|channel>",
                101: "<channel|>",
                102: "thought\n" + " ".join(f"w{i}" for i in range(25)) + "\n",
                103: "<answer>42</answer>",
            }
            if skip_special_tokens:
                return "".join(tokens[i] for i in ids if i not in (100, 101))
            return "".join(tokens[i] for i in ids)

    tok = _GemmaTok()
    funcs, _ = gr.resolve_grpo_reward_funcs(
        ["reasoning_format", "reasoning_depth"],
        reasoning_open_tag = "<|channel>thought",
        reasoning_close_tag = "<channel|>",
        tokenizer = tok,
    )
    stripped_text = tok.decode([100, 102, 101, 103], skip_special_tokens = True)
    assert "<|channel>" not in stripped_text
    assert "<channel|>" not in stripped_text

    fmt_scores = funcs[0](completions = [stripped_text], completion_ids = [[100, 102, 101, 103]])
    depth_scores = funcs[1](completions = [stripped_text], completion_ids = [[100, 102, 101, 103]])
    assert fmt_scores == [0.5]
    assert depth_scores == [0.25]


def test_reasoning_format_reward_requires_both_custom_tags():
    with pytest.raises(ValueError, match = "Both grpo_reasoning_open_tag and grpo_reasoning_close_tag"):
        gr.resolve_grpo_reward_funcs(
            ["reasoning_format"],
            reasoning_open_tag = "<|channel>thought",
            reasoning_close_tag = "",
        )


def test_setup_grpo_trainer_forwards_enable_thinking_to_chat_template_kwargs(monkeypatch):
    @dataclasses.dataclass
    class _FakeGRPOConfig:
        output_dir: str = "out"
        per_device_train_batch_size: int = 1
        num_generations: int = 4
        generation_batch_size: Optional[int] = None
        max_prompt_length: int = 512
        max_completion_length: int = 512
        beta: float = 0.04
        temperature: float = 0.9
        epsilon: float = 0.2
        num_iterations: int = 1
        loss_type: str = "grpo"
        use_vllm: bool = False
        remove_unused_columns: bool = True
        chat_template_kwargs: Optional[dict] = None

    class _FakeGRPOTrainer:
        def __init__(self, model, reward_funcs, args, train_dataset, processing_class, eval_dataset=None):
            self.args = args

    monkeypatch.setattr(gt, "_apply_unsloth_patch", lambda: None)
    monkeypatch.setattr(gt, "_import_grpo_classes", lambda: (_FakeGRPOTrainer, _FakeGRPOConfig))

    class _FakeTok:
        pad_token_id = 0
        eos_token = "<eos>"
        pad_token = "<eos>"
        padding_side = "left"
        chat_template = None

    class _FakeModel:
        pass

    trainer_on = gt.setup_grpo_trainer(
        model = _FakeModel(),
        processing_class = _FakeTok(),
        train_dataset = [{"prompt": "2+2?"}],
        enable_thinking = True,
    )
    assert trainer_on.args.chat_template_kwargs == {"enable_thinking": True}

    trainer_default = gt.setup_grpo_trainer(
        model = _FakeModel(),
        processing_class = _FakeTok(),
        train_dataset = [{"prompt": "2+2?"}],
        enable_thinking = None,
    )
    assert trainer_default.args.chat_template_kwargs is None


def test_grpo_reward_tracer_records_rule_means_and_writes_jsonl(tmp_path):
    from core.training.grpo_reward_trace import GrpoRewardTraceCallback, GrpoRewardTracer

    tracer = GrpoRewardTracer()
    funcs, _ = gr.resolve_grpo_reward_funcs(
        ["answer_match", "answer_format", "reasoning_depth"],
        reasoning_open_tag = "<|channel>thought",
        reasoning_close_tag = "<channel|>",
        tracer = tracer,
    )
    assert [fn.__name__ for fn in funcs] == [
        "answer_match_reward",
        "answer_format_reward",
        "reasoning_depth_reward",
    ]

    words = " ".join(f"step{i}" for i in range(22))
    completions = [
        f"<|channel>thought\n{words}\n<channel|><answer>42</answer>",
        "<answer>99</answer>",
    ]
    answers = ["42", "42"]
    for fn in funcs:
        fn(completions = completions, answer = answers)

    class _State:
        global_step = 5

    cb = GrpoRewardTraceCallback(tracer, output_dir = str(tmp_path))
    cb.on_log(None, _State(), None, logs = {"reward": 0.875, "reward_std": 0.25})

    trace_file = tmp_path / "grpo_reward_trace.jsonl"
    assert trace_file.exists()
    import json

    record = json.loads(trace_file.read_text(encoding = "utf-8").strip())
    assert record["step"] == 5
    assert record["mean_reward"] == 0.875
    assert record["rule_means"]["answer_match"] == 0.5
    assert record["rule_means"]["answer_format"] == 0.5
    assert record["rule_means"]["reasoning_depth"] == -0.25
    assert record["sample0"]["pred"] == "42"
    assert record["sample0"]["exp"] == "42"
    assert record["sample0"]["ans_tag"] is True
    assert record["sample0"]["reason"] is True
    assert record["sample0"]["reason_words"] == 22
    assert record["sample0"]["total"] == 1.75


