# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DSpark drafter aliases the target embedding / LM head.

Port of upstream vllm-project/vllm#54820 (AMD) to the Ascend DSpark model:
no transient full-vocabulary placeholder modules are allocated at startup.
"""

from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest
import torch
from vllm.model_executor.model_loader.reload import layerwise

from vllm_ascend.models.deepseek_v4 import dspark as dspark_v4_module
from vllm_ascend.models.deepseek_v4.dspark import DSparkDeepseekV4ForCausalLM
from vllm_ascend.models.deepseek_v41 import dspark as dspark_module
from vllm_ascend.models.deepseek_v41.dspark import (
    DeepseekV41DSparkModel,
    DSparkDeepseekV41ForCausalLM,
)


def test_draft_declares_shared_vocab():
    assert DSparkDeepseekV41ForCausalLM.has_own_embed_tokens is False
    assert DSparkDeepseekV41ForCausalLM.has_own_lm_head is False


def test_load_weights_skips_target_only_embed_and_head(monkeypatch):
    load_calls = []

    def weight_loader(param, loaded_weight, shard_id=None):
        load_calls.append((param, loaded_weight, shard_id))

    original_param = torch.nn.Parameter(torch.empty(4))
    original_param.weight_loader = weight_loader
    merged_param = torch.nn.Parameter(torch.empty(4))
    merged_param.weight_loader = weight_loader
    params = {
        "model.layers.40.self_attn.wkv.weight": original_param,
        "model.context_wkv_proj.weight": merged_param,
    }
    layers = torch.nn.ModuleDict({"40": torch.nn.Module()})
    model = SimpleNamespace(
        model=SimpleNamespace(
            num_dspark_layers=1,
            get_expert_mapping=lambda: [],
            layers=layers,
            vllm_config=SimpleNamespace(attention_config=SimpleNamespace(backend=None)),
        ),
        config=SimpleNamespace(num_attention_heads=1),
        rotation_path=None,
        has_own_embed_tokens=False,
        has_own_lm_head=False,
        named_parameters=lambda: params.items(),
    )

    def remap(name):
        if name.startswith("context_wkv_proj."):
            return f"model.{name}"
        return "model.layers.40.self_attn.wkv.weight"

    model._remap_dspark_name = remap
    monkeypatch.setattr(dspark_module, "process_eagle_weight", lambda *_: None)
    monkeypatch.setattr(dspark_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(dspark_module, "get_tensor_model_parallel_rank", lambda: 0)

    w = torch.arange(4)
    loaded_params = DSparkDeepseekV41ForCausalLM.load_weights(
        model,
        [
            ("embed.weight", w),
            ("head.weight", w),
            ("mtp.0.attn.wkv.weight", w),
        ],
    )
    assert loaded_params == set(params)
    assert [call[2] for call in load_calls] == [None, 0]


def test_forward_requires_shared_embedding():
    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.embed_tokens = None
    with pytest.raises(AssertionError):
        model.forward(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))


def test_compute_logits_requires_shared_lm_head():
    draft = SimpleNamespace(lm_head=None)
    with pytest.raises(AssertionError):
        DSparkDeepseekV41ForCausalLM.compute_logits(draft, torch.zeros(1, 1))


class _FakeVocabModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.prefix = kwargs["prefix"]
        self.weight = torch.nn.Parameter(torch.zeros(2, 2))


@pytest.mark.parametrize(
    "module,cls",
    [
        (dspark_module, DSparkDeepseekV41ForCausalLM),
        (dspark_v4_module, DSparkDeepseekV4ForCausalLM),
    ],
)
@pytest.mark.parametrize("prefix", ["", "draft", "model.draft"])
def test_draft_specific_vocab_weights_lazily_create_own_modules(monkeypatch, module, cls, prefix):
    """Checkpoints that ship mtp.* embed/head weights still get own modules."""
    # Reload initialization installs loaders that retain the test layers.
    monkeypatch.setattr(layerwise, "LAYERWISE_INFO", WeakKeyDictionary())
    monkeypatch.setattr(module, "VocabParallelEmbedding", _FakeVocabModule)
    monkeypatch.setattr(module, "ParallelLMHead", _FakeVocabModule)

    draft = cls.__new__(cls)
    torch.nn.Module.__init__(draft)
    draft._vocab_prefix = prefix
    root = f"{prefix}." if prefix else ""
    draft.config = SimpleNamespace(vocab_size=4, hidden_size=4)
    draft.lm_head = None
    draft.model = torch.nn.Module()
    draft.model.config = SimpleNamespace(vocab_size=4, hidden_size=4)
    draft.model.vllm_config = SimpleNamespace(
        quant_config=None,
        kernel_config=SimpleNamespace(linear_backend="native"),
        attention_config=SimpleNamespace(backend=None),
    )
    draft.model.embed_tokens = None
    # Simulate loading outside the device context used for model construction.
    draft.model.norm = torch.nn.LayerNorm(4, device="meta")

    draft._ensure_own_vocab_module("model.embed_tokens.weight")
    first_embed = draft.model.embed_tokens
    assert isinstance(first_embed, _FakeVocabModule)
    assert first_embed.prefix == f"{root}model.embed_tokens"
    assert first_embed.weight.device == draft.model.norm.weight.device
    assert draft.has_own_embed_tokens is True
    assert draft.model.embed_tokens is first_embed
    draft._ensure_own_vocab_module("model.embed_tokens.weight")
    assert draft.model.embed_tokens is first_embed

    assert draft.lm_head is None
    draft._ensure_own_vocab_module("lm_head.weight")
    assert isinstance(draft.lm_head, _FakeVocabModule)
    assert draft.lm_head.prefix == f"{root}lm_head"
    assert draft.lm_head.weight.device == draft.model.norm.weight.device
    assert draft.has_own_lm_head is True

    names = set(dict(draft.named_parameters()))
    assert {"model.embed_tokens.weight", "lm_head.weight"} <= names

    # Lazy modules miss the metadata snapshot taken at model construction.
    for layer in (first_embed, draft.lm_head):
        layerwise.initialize_layerwise_reload(layer)
        assert "weight" in dict(layer.named_parameters())
