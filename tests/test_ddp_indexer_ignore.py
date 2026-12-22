# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Full finetuning of Qwen4 MoE under DDP: the QSA indexer only picks top-k indices and gets no gradient, so
DDP without unused-parameter search raised "Expected to have finished reduction in the prior iteration".
A one-rank gloo DDP raises it too, so no second process is needed."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")
import torch.distributed as dist  # noqa: E402

HELPER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_ddp_defaults.py"


def _helper():
    spec = importlib.util.spec_from_file_location("_unsloth_ddp_defaults_indexer", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def one_rank(tmp_path):
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs its own process group")
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
    yield
    dist.destroy_process_group()


class ToyIndexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.proj(x).topk(4, dim = -1).indices


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.indexer = ToyIndexer()
        self.out = torch.nn.Linear(4, 1)

    def forward(self, x):
        return self.out(x.gather(-1, self.indexer(x))).mean()


def _qwen4_moe():
    if not hasattr(transformers, "Qwen4MoeForCausalLM"):
        pytest.skip("transformers without Qwen4 MoE")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    config = Qwen4MoeTextConfig(
        vocab_size = 64,
        hidden_size = 32,
        num_hidden_layers = 8,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        linear_key_head_dim = 8,
        linear_value_head_dim = 8,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        moe_intermediate_size = 16,
        shared_expert_intermediate_size = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        hc_count = 2,
        hc_lowrank = 8,
        indexer_n_heads = 2,
        indexer_head_dim = 16,
        indexer_budget = 8,
        indexer_compress_ratio = 4,
    )
    return transformers.Qwen4MoeForCausalLM(config)


def _steps(model):
    ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters = False)
    for seed in range(3):
        torch.manual_seed(seed)
        if isinstance(model, Toy):
            loss = ddp(torch.randn(2, 8))
        else:
            ids = torch.randint(0, 64, (2, 24))
            loss = ddp(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()


@pytest.mark.parametrize("build", [Toy, _qwen4_moe])
def test_indexer_is_the_only_thing_excluded_and_ddp_trains(one_rank, build):
    model = build().train()
    with pytest.raises(RuntimeError, match = "Expected to have finished reduction"):
        _steps(model)
    model.zero_grad(set_to_none = True)

    helper = _helper()
    expected = {n for n, _ in model.named_parameters() if "indexer." in n}
    assert helper._exclude_indexers_from_ddp(model) == len(expected) > 0
    assert set(model._ddp_params_and_buffers_to_ignore) == expected
    assert helper._exclude_indexers_from_ddp(model) == 0  # idempotent

    _steps(model)
    assert {n for n, p in model.named_parameters() if p.grad is None} == expected


def test_prepare_ddp_handler_applies_it_and_keeps_earlier_ignores():
    model = Toy()
    model._ddp_params_and_buffers_to_ignore = ["out.bias"]
    _helper()._prepare_ddp_handler(SimpleNamespace(ddp_handler = None), model)
    assert model._ddp_params_and_buffers_to_ignore == [
        "out.bias",
        "indexer.proj.weight",
        "indexer.proj.bias",
    ]


def test_models_without_an_indexer_are_untouched():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    assert _helper()._exclude_indexers_from_ddp(model) == 0
    assert not hasattr(model, "_ddp_params_and_buffers_to_ignore")
