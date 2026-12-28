# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DSpark drafter aliases the target embedding / LM head.

Port of upstream vllm-project/vllm#54820 (AMD) to the Ascend DSpark model:
no transient full-vocabulary placeholder modules are allocated at startup.
"""

import json
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from vllm.config import LoadConfig
from vllm.model_executor.model_loader import default_loader
from vllm.model_executor.model_loader.reload import layerwise

from vllm_ascend.models.deepseek_v4 import dspark as dspark_v4_module
from vllm_ascend.models.deepseek_v4.dspark import DSparkDeepseekV4ForCausalLM
from vllm_ascend.models.deepseek_v41 import dspark as dspark_module
from vllm_ascend.models.deepseek_v41.dspark import (
    DeepseekV41DSparkModel,
    DSparkDeepseekV41ForCausalLM,
)
from vllm_ascend.models.dspark_vocab import _inspect_vocab, get_dspark_vocab_info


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


def _config(path, fmt="safetensors"):
    config = SimpleNamespace(vocab_size=4, hidden_size=4)
    draft = SimpleNamespace(model=str(path), revision=None, hf_config=config, hf_text_config=config)
    return SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=draft, draft_load_config=None),
        load_config=LoadConfig(load_format=fmt),
        quant_config=None,
        kernel_config=SimpleNamespace(linear_backend="native"),
    )


@pytest.mark.parametrize(
    "module,cls",
    [
        (dspark_module, DSparkDeepseekV41ForCausalLM),
        (dspark_v4_module, DSparkDeepseekV4ForCausalLM),
    ],
)
@pytest.mark.parametrize(
    "prefix,embed,head,missing",
    [
        *((p, e, h, False) for p in ("", "draft", "model.draft") for e in (True, False) for h in (True, False)),
        ("", False, False, True),
        ("", True, False, True),
        ("", False, True, True),
    ],
)
def test_vocab_constructed_with_draft(monkeypatch, tmp_path, module, cls, prefix, embed, head, missing):
    monkeypatch.setattr(layerwise, "LAYERWISE_INFO", WeakKeyDictionary())
    monkeypatch.setattr(module, "VocabParallelEmbedding", _FakeVocabModule)
    monkeypatch.setattr(module, "ParallelLMHead", _FakeVocabModule)
    monkeypatch.setattr(cls, "set_moe_parameters", lambda self: None)
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", lambda kind: None)
    weights = {"embed.weight": "a.safetensors", "head.weight": "a.safetensors"}
    if embed:
        weights["mtp.0.embed.weight"] = "a.safetensors"
    if head:
        weights["mtp.2.head.weight"] = "b.safetensors"
    for shard in set(weights.values()):
        save_file({k: torch.zeros(1) for k, v in weights.items() if v == shard}, str(tmp_path / shard))
    if missing:
        weights.update({"mtp.0.embed.weight": "a.safetensors", "mtp.2.head.weight": "b.safetensors"})
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    vllm_config = _config(tmp_path)
    config = vllm_config.speculative_config.draft_model_config.hf_config
    inner = torch.nn.Module()
    inner.config = config
    inner.num_dspark_layers = 3
    inner.embed_tokens = None
    inner_name = "DeepseekV41DSparkModel" if module is dspark_module else "DeepseekV4DSparkModel"
    monkeypatch.setattr(module, inner_name, lambda **kwargs: inner)
    if missing:
        with pytest.raises(ValueError, match="DSpark vocabulary missing from selected shards"):
            cls(vllm_config=vllm_config, prefix=prefix)
        assert inner.embed_tokens is None
        return
    with torch.device("cpu"):
        draft = cls(vllm_config=vllm_config, prefix=prefix)
    assert (draft.has_own_embed_tokens, draft.has_own_lm_head) == (embed, head)
    assert (inner.embed_tokens is not None, draft.lm_head is not None) == (embed, head)
    root = f"{prefix}." if prefix else ""
    # initialize_model takes one metadata snapshot for the entire model.
    layerwise.record_metadata_for_reloading(draft)
    for layer, name in ((inner.embed_tokens, "model.embed_tokens"), (draft.lm_head, "lm_head")):
        if layer is not None:
            assert layer.prefix == root + name
            assert layer.weight.device.type == "cpu"
            layerwise.initialize_layerwise_reload(layer)
            assert "weight" in dict(layer.named_parameters())


def test_vocab_header_fallback(tmp_path):
    save_file({"mtp.0.embed.weight": torch.zeros(1)}, str(tmp_path / "a.safetensors"))
    save_file({"mtp.3.head.weight": torch.zeros(1)}, str(tmp_path / "b.safetensors"))
    assert get_dspark_vocab_info(_config(tmp_path), 4) == (True, True)
    assert get_dspark_vocab_info(_config(tmp_path), 3) == (True, False)


@pytest.mark.parametrize("model_index_owns_heads", [True, False])
def test_vocab_prefers_standard_index(tmp_path, model_index_owns_heads):
    for name, own in (("model", model_index_owns_heads), ("consolidated", not model_index_owns_heads)):
        keys = ("mtp.0.embed.weight", "mtp.2.head.weight") if own else ("embed.weight", "head.weight")
        shard = f"{name}.safetensors"
        save_file({k: torch.zeros(1) for k in keys}, str(tmp_path / shard))
        (tmp_path / f"{name}.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(keys, shard)}))
    assert get_dspark_vocab_info(_config(tmp_path), 3) == (model_index_owns_heads, model_index_owns_heads)


def test_invalid_vocab_index(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text('{"weight_map": []}')
    with pytest.raises(ValueError, match="invalid weight_map"):
        _inspect_vocab([], index, 3)


def test_vocab_resolves_model_id(monkeypatch, tmp_path):
    save_file({"mtp.2.head.weight": torch.zeros(1)}, str(tmp_path / "a.safetensors"))
    monkeypatch.setattr(default_loader, "maybe_download_from_modelscope", lambda *a, **kw: None)
    monkeypatch.setattr(default_loader, "download_weights_from_hf", lambda *a, **kw: str(tmp_path))
    assert get_dspark_vocab_info(_config("offline/model-id"), 3) == (False, True)


def test_pt_vocab(tmp_path):
    torch.save({"mtp.0.embed.weight": torch.zeros(1)}, tmp_path / "a.pt")
    save_file({"mtp.2.head.weight": torch.zeros(1)}, str(tmp_path / "ignored.safetensors"))
    assert get_dspark_vocab_info(_config(tmp_path, "pt"), 3) == (True, False)


def test_vocab_in_extra_quantized_shard(tmp_path):
    save_file({"head.weight": torch.zeros(1)}, str(tmp_path / "a.safetensors"))
    save_file({"mtp.2.head.weight": torch.zeros(1)}, str(tmp_path / "b.safetensors"))
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"head.weight": "a.safetensors"}})
    )
    assert get_dspark_vocab_info(_config(tmp_path), 3) == (False, True)


@pytest.mark.parametrize("fmt", ["auto", "rfork"])
def test_auto_selection_uses_consolidated_weights(tmp_path, fmt):
    save_file({"mtp.0.embed.weight": torch.zeros(1)}, str(tmp_path / "consolidated.safetensors"))
    save_file({"mtp.2.head.weight": torch.zeros(1)}, str(tmp_path / "ignored.safetensors"))
    config = _config(tmp_path, "auto")
    config.load_config.load_format = fmt
    extra = {"session": "test"} if fmt == "rfork" else {}
    config.load_config.model_loader_extra_config = extra
    assert get_dspark_vocab_info(config, 3) == (True, False)
    assert config.load_config.load_format == fmt
    assert config.load_config.model_loader_extra_config is extra


def test_vocab_checks_declared_shards_first(monkeypatch, tmp_path):
    from vllm_ascend.models import dspark_vocab

    names = {"mtp.0.embed.weight": "b.safetensors", "mtp.2.head.weight": "c.safetensors"}
    for name, shard in names.items():
        save_file({name: torch.zeros(1)}, str(tmp_path / shard))
    index = tmp_path / "quant_model_weights.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": names}))
    opened = []

    def track_open(path, **kwargs):
        opened.append(path)
        return safe_open(path, **kwargs)

    monkeypatch.setattr(dspark_vocab, "safe_open", track_open)
    files = [str(tmp_path / shard) for shard in ("a.safetensors", *names.values())]
    assert _inspect_vocab(files, index, 3) == (True, True)
    assert opened == files[1:]
