# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for Qwen4 MoE (`qwen4_moe`) Ascend config and model wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers
from transformers import CONFIG_MAPPING
from vllm import ModelRegistry
from vllm.config import vllm as vllm_config_module
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    CACHE_REUSE_POLICIES,
)
from vllm_ascend.models import register_model
from vllm_ascend.models.qwen4_exp import cpu_length_sync
from vllm_ascend.patch.platform import patch_qwen4_moe_config as patch_mod


def _write_qwen4_moe_config(tmp_path: Path) -> Path:
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "ple_layer_ids": [],
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "out_hidden_size": 256,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def test_qwen4_moe_config_and_runtime_wiring(tmp_path: Path) -> None:
    qwen4_exp_cls = getattr(transformers, "Qwen4ExpConfig", None)
    if qwen4_exp_cls is None:
        pytest.skip("Installed transformers does not define Qwen4ExpConfig")

    patch_mod.apply_qwen4_moe_config_patch()
    register_model()

    model_dir = _write_qwen4_moe_config(tmp_path)
    cfg = get_config(str(model_dir), trust_remote_code=False)

    assert type(cfg) is qwen4_exp_cls
    assert cfg.model_type == "qwen4_exp"
    assert cfg.text_config.model_type == "qwen4_exp_text"
    assert cfg.vision_config.model_type == "qwen4_exp_vision"
    assert cfg.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert cfg._name_or_path == str(model_dir)
    assert type(cfg) in transformers.models.auto.processing_auto.PROCESSOR_MAPPING

    cfg_override = get_config(
        str(model_dir),
        trust_remote_code=False,
        hf_overrides_kw={"tie_word_embeddings": True},
    )
    assert type(cfg_override) is qwen4_exp_cls
    assert cfg_override.tie_word_embeddings is True

    assert MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"] is Qwen4ExpForConditionalGenerationConfig
    assert "Qwen4MoeForConditionalGeneration" in vllm_config_module.default_breakable_cudagraph_architectures()
    assert "Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs()
    assert CACHE_REUSE_POLICIES["qwen4_moe"] == CACHE_REUSE_POLICIES["qwen4_exp"]
    assert CACHE_REUSE_POLICIES["qwen4_moe_text"] == CACHE_REUSE_POLICIES["qwen4_exp_text"]


def test_patch_preserves_existing_upstream_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_cfg = object()
    sentinel_model_cfg = object()

    fake_config_registry = {"qwen4_moe": sentinel_cfg}
    fake_models_map = {"Qwen4MoeForConditionalGeneration": sentinel_model_cfg}
    fake_vllm_mod = SimpleNamespace(
        DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES=frozenset({"Qwen4MoeForConditionalGeneration"}),
        default_breakable_cudagraph_architectures=SimpleNamespace(cache_clear=lambda: None),
    )

    monkeypatch.setattr(patch_mod, "_CONFIG_REGISTRY", fake_config_registry)
    monkeypatch.setattr(patch_mod, "MODELS_CONFIG_MAP", fake_models_map)
    monkeypatch.setattr(patch_mod, "vllm_config_module", fake_vllm_mod)
    monkeypatch.setattr(patch_mod, "CONFIG_MAPPING", {})

    patch_mod.apply_qwen4_moe_config_patch()

    assert fake_config_registry["qwen4_moe"] is sentinel_cfg
    assert fake_models_map["Qwen4MoeForConditionalGeneration"] is sentinel_model_cfg
    assert "qwen4_moe" in _CONFIG_REGISTRY or "qwen4_moe" in CONFIG_MAPPING


def test_patch_skips_when_qwen4_exp_config_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_config_registry: dict[str, object] = {}
    fake_models_map: dict[str, object] = {}
    initial_breakable: frozenset[str] = frozenset()
    fake_vllm_mod = SimpleNamespace(
        DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES=initial_breakable,
        default_breakable_cudagraph_architectures=SimpleNamespace(cache_clear=lambda: None),
    )

    monkeypatch.setattr(patch_mod, "Qwen4ExpForConditionalGenerationConfig", None)
    monkeypatch.setattr(patch_mod, "_CONFIG_REGISTRY", fake_config_registry)
    monkeypatch.setattr(patch_mod, "MODELS_CONFIG_MAP", fake_models_map)
    monkeypatch.setattr(patch_mod, "vllm_config_module", fake_vllm_mod)
    monkeypatch.setattr(patch_mod, "CONFIG_MAPPING", {})

    patch_mod.apply_qwen4_moe_config_patch()

    assert fake_config_registry == {}
    assert fake_models_map == {}
    assert fake_vllm_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES is initial_breakable


def test_cpu_length_sync_accepts_qwen4_moe_architecture() -> None:
    try:
        from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
        from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAMetadataBuilder
        from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator
    except ModuleNotFoundError as exc:
        if exc.name == "vllm.models.qwen4_exp" or (exc.name or "").startswith("vllm.models.qwen4_exp."):
            pytest.skip("This vLLM version does not provide Qwen4Exp.")
        raise

    group = SimpleNamespace(
        backend=AscendQSABackend,
        get_metadata_builder=lambda _: object.__new__(AscendQSAMetadataBuilder),
    )
    draft = object.__new__(AscendMTPSpeculator)
    draft.attn_groups = [[group]]
    draft.attn_architecture, draft.attn_backend = "QSA", AscendQSABackend
    runner = SimpleNamespace(
        model_state=object.__new__(AscendQwen4ExpModelState),
        model_config=SimpleNamespace(architecture="Qwen4MoeForConditionalGeneration"),
        ascend_config=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        speculator=draft,
        attn_groups=[[group]],
        supports_mm_inputs=False,
    )
    assert cpu_length_sync.can_skip_qwen_cpu_length_sync(runner) is True
