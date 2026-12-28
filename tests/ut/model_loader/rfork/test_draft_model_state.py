# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import typing
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
import torch
from safetensors import safe_open
from torch.nn import Module
from vllm.model_executor.models.utils import WeightsMapper

from .rfork_test_support import MODELS_ROOT, _exec_source_definitions, _stub

_DEEPSEEK_DSPARK_CLASSES = {
    "deepseek_v4": "DSparkDeepseekV4ForCausalLM",
    "deepseek_v41": "DSparkDeepseekV41ForCausalLM",
}

_DEEPSEEK_DSPARK_CHECKPOINT_WITHOUT_OWN_HEADS = {
    "embed.weight",
    "head.weight",
    "hc_head_fn",
    "layers.0.attn.wkv.weight",
    "mtp.0.main_proj.weight",
    "mtp.0.attn.wkv.weight",
    "mtp.1.attn.wkv.weight",
    "mtp.0.attn.attn_sink",
    "mtp.0.hc_head_fn",
    "mtp.1.ffn.experts.0.w1.weight",
    "mtp.1.ffn.gate.e_score_correction_bias_vl",
    "mtp.2.markov_head.embed.weight",
    "mtp.2.markov_head.head.weight",
    "mtp.2.confidence_head.weight",
    "mtp.2.norm.weight",
}


class _AcceptingParams(dict):
    def __missing__(self, name):
        return SimpleNamespace(weight_loader=lambda *args, **kwargs: True, copy_=lambda *args: None)


def _process_eagle_weight(model, name):
    if "embed_tokens" in name:
        model.has_own_embed_tokens = True
    if "lm_head" in name:
        model.has_own_lm_head = True


def _metadata_configs():
    return SimpleNamespace(model="draft", revision=None), SimpleNamespace(
        load_format="rfork", model_loader_extra_config={}
    )


@pytest.fixture
def eagle_utils(monkeypatch):
    _stub(monkeypatch, "vllm.model_executor.models", __path__=[])
    _stub(monkeypatch, "vllm.model_executor.models.utils", process_eagle_weight=_process_eagle_weight)


@pytest.fixture(params=sorted(_DEEPSEEK_DSPARK_CLASSES))
def deepseek_dspark(request, monkeypatch, eagle_utils, tmp_path):
    metadata = {
        "Path": Path,
        "json": json,
        "safe_open": safe_open,
        "VllmConfig": SimpleNamespace,
        "get_draft_load_config": lambda config: config.load_config,
    }
    _exec_source_definitions(MODELS_ROOT / "deepseek_v4" / "dspark.py", {"get_dspark_vocab_info"}, metadata)
    family = request.param
    class_name = _DEEPSEEK_DSPARK_CLASSES[family]
    namespace = {
        "Iterable": Iterable,
        "typing": typing,
        "torch": torch,
        "re": re,
        "process_eagle_weight": _process_eagle_weight,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tensor_model_parallel_world_size": lambda: 1,
        "default_weight_loader": lambda param, weight: param.data.copy_(weight),
        "logger": SimpleNamespace(info_once=lambda *args: None),
        "dict": _AcceptingParams,
    }
    _exec_source_definitions(
        MODELS_ROOT / "deepseek_v4" / "dspark.py", {"_CONTEXT_WKV_RE", "_duplicate_context_wkv_weights"}, namespace
    )
    definitions = {"load_weights", "_remap_dspark_name"}
    if family == "deepseek_v4":
        # Include the real mapper and its target-model dependency, not just methods.
        namespace["WeightsMapper"] = WeightsMapper
        _exec_source_definitions(
            MODELS_ROOT / family / "model.py",
            {"hf_to_vllm_mapper"},
            namespace,
            "AscendDeepseekV4ForCausalLM",
        )
        namespace["AscendDeepseekV4ForCausalLM"] = SimpleNamespace(hf_to_vllm_mapper=namespace.pop("hf_to_vllm_mapper"))
        definitions.add("hf_to_vllm_mapper")
    if family == "deepseek_v41":
        namespace["AttentionBackendEnum"] = SimpleNamespace(FLASHMLA_MEGA_ATTN_DSV41=object())
        definitions.add("_remap_checkpoint_name")
    _exec_source_definitions(MODELS_ROOT / family / "dspark.py", definitions, namespace, class_name)

    class DraftModel(Module):
        has_own_embed_tokens = False
        has_own_lm_head = False
        num_redundant_experts = 0

        def __init__(self, rotation_path, layers, names=()):
            super().__init__()
            self.rotation_path = rotation_path
            self.config = SimpleNamespace(num_attention_heads=1, num_hidden_layers=3)
            self.model = Module()
            self.model.vllm_config = SimpleNamespace(attention_config=SimpleNamespace(backend=None))
            self.model.num_dspark_layers = layers
            self.model.get_expert_mapping = lambda **kwargs: []
            index = tmp_path / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(names, "a.safetensors")}))
            config = SimpleNamespace(
                speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(model=str(tmp_path))),
                load_config=SimpleNamespace(load_format="rfork"),
            )
            inspect_vocab = metadata["get_dspark_vocab_info"]
            assert callable(inspect_vocab)
            self.has_own_embed_tokens, self.has_own_lm_head = inspect_vocab(config, layers)
            self.model.embed_tokens = torch.nn.Embedding(2, 2) if self.has_own_embed_tokens else None
            self.lm_head = torch.nn.Linear(2, 2, bias=False) if self.has_own_lm_head else None

    for name in definitions:
        setattr(DraftModel, name, namespace[name])
    _stub(monkeypatch, f"vllm_ascend.models.{family}.dspark", **{class_name: DraftModel})
    return DraftModel


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("embed.weight", "model.embed_tokens.weight"),
        ("model.embed.weight", "model.embed_tokens.weight"),
        ("model.layers.5.markov_head.embed.weight", "model.layers.5.markov_head.embed.weight"),
        ("model.layers.4.embed.weight", "model.layers.4.embed.weight"),
    ],
)
@pytest.mark.parametrize("deepseek_dspark", ["deepseek_v4"], indirect=True)
def test_deepseek_v4_mapper_preserves_nested_embeddings(deepseek_dspark, name, expected):
    model = deepseek_dspark("rotation", 3)

    assert model.hf_to_vllm_mapper._map_name(name) == expected


@pytest.mark.parametrize(
    ("names", "rotation", "layers", "expected"),
    [
        ({"mtp.0.embed.weight", "mtp.2.head.weight"}, "rotation", 3, (True, True)),
        ({"mtp.0.embed.weight"}, "rotation", 3, (True, False)),
        ({"mtp.2.head.weight"}, "rotation", 3, (False, True)),
        ({"unrelated.weight"}, "rotation", 3, (False, False)),
        ({"embed.weight", "head.weight"}, None, 3, (False, False)),
        ({"embed.weight", "head.weight"}, "rotation", 3, (False, False)),
        ({"mtp.0.embed.weight", "mtp.3.head.weight"}, "rotation", 4, (True, True)),
        ({"mtp.1.embed.weight", "mtp.1.head.weight"}, "rotation", 3, (False, False)),
        (_DEEPSEEK_DSPARK_CHECKPOINT_WITHOUT_OWN_HEADS, "rotation", 3, (False, False)),
        (_DEEPSEEK_DSPARK_CHECKPOINT_WITHOUT_OWN_HEADS, None, 3, (False, False)),
        (_DEEPSEEK_DSPARK_CHECKPOINT_WITHOUT_OWN_HEADS - {"embed.weight"}, None, 3, (False, False)),
        (
            _DEEPSEEK_DSPARK_CHECKPOINT_WITHOUT_OWN_HEADS | {"mtp.0.embed.weight", "mtp.2.head.weight"},
            "rotation",
            3,
            (True, True),
        ),
    ],
)
def test_deepseek_dspark_preparation_matches_local_loading(
    rfork_helpers, deepseek_dspark, monkeypatch, names, rotation, layers, expected
):
    local = deepseek_dspark(rotation, layers, names)
    receiver = deepseek_dspark(rotation, layers, names)
    receiver.register_parameter("sentinel", torch.nn.Parameter(torch.zeros(1)))
    local.register_parameter("sentinel", torch.nn.Parameter(torch.zeros(1)))
    before = {name: param.detach().clone() for name, param in receiver.named_parameters()}
    local.load_weights((name, torch.ones(2, 2)) for name in names)
    monkeypatch.setattr(
        rfork_helpers.loader,
        "_get_checkpoint_weight_names",
        lambda *args: pytest.fail("unexpected second metadata scan"),
    )

    rfork_helpers.loader._prepare_rfork_model_state(receiver, SimpleNamespace(), SimpleNamespace())

    assert (local.has_own_embed_tokens, local.has_own_lm_head) == expected
    assert (receiver.has_own_embed_tokens, receiver.has_own_lm_head) == expected
    assert (receiver.model.embed_tokens is not None, receiver.lm_head is not None) == expected
    assert set(dict(receiver.named_parameters())) == set(dict(local.named_parameters()))
    for name, value in before.items():
        torch.testing.assert_close(dict(receiver.named_parameters())[name], value)


def test_checkpoint_names_require_safetensors(rfork_helpers, deepseek_dspark, checkpoint_loader):
    checkpoint_loader.selections["draft"] = (["model.bin"], False)
    with pytest.raises(ValueError, match="requires safetensors checkpoint metadata"):
        rfork_helpers.loader._get_checkpoint_weight_names(deepseek_dspark(None, 3), *_metadata_configs())


def test_model_state_preparation_ignores_unregistered_dspark_lookalike(rfork_helpers, monkeypatch):
    class Lookalike(Module):
        has_own_embed_tokens = False
        has_own_lm_head = False
        rotation_path = None

        def _remap_dspark_name(self, name):
            return "lm_head.weight"

    monkeypatch.setattr(
        rfork_helpers.loader,
        "_get_checkpoint_weight_names",
        lambda *args: pytest.fail("non-DSpark models must not read checkpoint metadata"),
    )
    model = Lookalike()

    rfork_helpers.loader._prepare_rfork_model_state(model, SimpleNamespace(), SimpleNamespace())

    assert (model.has_own_embed_tokens, model.has_own_lm_head) == (False, False)
