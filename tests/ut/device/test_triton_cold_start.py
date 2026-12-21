# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Exercise real vLLM ModelConfig and registry with an empty model-info cache."""

import inspect
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def cold_registry(monkeypatch, tmp_path):
    from vllm.model_executor.models import registry as registry_module

    from vllm_ascend.device import triton_gate
    from vllm_ascend.models import register_model

    registry = registry_module.ModelRegistry
    registry_type = type(registry)
    for name in ("inspect_model_cls", "_try_inspect_model_cls", "resolve_model_cls", "_try_load_model_cls"):
        monkeypatch.setattr(registry_type, name, inspect.unwrap(getattr(registry_type, name)))
    monkeypatch.setattr(registry, "models", dict(registry.models))
    registry_module._try_inspect_model_cls.cache_clear()
    registry_module._try_load_model_cls.cache_clear()
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(
        triton_gate,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda capability: False),
    )
    # General plugin registration also installs the gate in registry subprocesses.
    register_model()
    yield registry_module
    registry_module._try_inspect_model_cls.cache_clear()
    registry_module._try_load_model_cls.cache_clear()


def make_model_config(tmp_path, architectures, **kwargs):
    from vllm.config import ModelConfig

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": architectures,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 128,
                "max_position_embeddings": 128,
            }
        )
    )
    return ModelConfig(model=str(tmp_path), tokenizer=str(tmp_path), dtype="float16", max_model_len=64, **kwargs)


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen4ExpForCausalLM",
        "Step5ForCausalLM",
        "Glm5NextForCausalLM",
        "DeepseekV41ForCausalLM",
        "MiniMaxM3SparseForCausalLM",
        "DSparkMiniMaxDraftModel",
    ],
)
def test_cold_model_config_rejects_before_lazy_registry_import(monkeypatch, tmp_path, cold_registry, architecture):
    from vllm_ascend.platform import NPUPlatform

    lazy_inspect = Mock(side_effect=AssertionError("Cold startup reached a model-module import"))
    monkeypatch.setattr(cold_registry._LazyRegisteredModel, "inspect_model_cls", lazy_inspect)
    later_hook = Mock(side_effect=AssertionError("The late config hook must not be needed"))
    monkeypatch.setattr(NPUPlatform, "check_and_update_config", later_hook)

    with pytest.raises(ValueError, match=rf"requires Triton-Ascend.*{architecture}.*native 310P implementation"):
        make_model_config(tmp_path, [architecture])

    lazy_load = Mock(side_effect=AssertionError("Cold worker reached a model-module import"))
    monkeypatch.setattr(cold_registry._LazyRegisteredModel, "load_model_cls", lazy_load)
    with pytest.raises(ValueError, match="requires Triton-Ascend"):
        cold_registry.ModelRegistry.resolve_model_cls([architecture], SimpleNamespace(model_impl="vllm"))
    lazy_inspect.assert_not_called()
    lazy_load.assert_not_called()
    later_hook.assert_not_called()
    assert not (tmp_path / "cache" / "modelinfos").exists()


def make_native_model():
    import torch

    class NativeModel(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()

        def embed_input_ids(self, input_ids):
            raise AssertionError("Model execution is not part of config inspection")

        def forward(self, input_ids, positions):
            raise AssertionError("Model execution is not part of config inspection")

        def compute_logits(self, *args, **kwargs):
            raise AssertionError("Model execution is not part of config inspection")

    return NativeModel


@pytest.mark.parametrize("selection", ["native-first", "triton-first", "native-override"])
def test_cold_model_config_selects_native_through_worker_loading(monkeypatch, tmp_path, cold_registry, selection):
    from vllm.model_executor.model_loader.utils import _get_model_architecture

    from vllm_ascend.device.triton_gate import validate_model_triton_compatibility

    NativeModel = make_native_model()

    info = cold_registry._ModelInfo.from_model_cls(NativeModel)
    native_entry = cold_registry.ModelRegistry.models["Qwen2ForCausalLM"]
    target_module = "test_native_override_" + tmp_path.name.replace("-", "_")
    inspected, loaded = [], []

    def check_entry(entry):
        if selection == "native-override":
            assert (entry.module_name, entry.class_name) == (target_module, "NativeModel")
        else:
            assert entry is native_entry, "Triton-only candidate reached its module hook"

    def inspect_native(entry):
        check_entry(entry)
        inspected.append(entry)
        return info

    def load_native(entry):
        check_entry(entry)
        loaded.append(entry)
        return NativeModel

    monkeypatch.setattr(cold_registry._LazyRegisteredModel, "inspect_model_cls", inspect_native)
    monkeypatch.setattr(cold_registry._LazyRegisteredModel, "load_model_cls", load_native)
    architectures = ["Qwen2ForCausalLM", "Qwen4ExpForCausalLM"]
    overrides = {}
    if selection == "triton-first":
        architectures.reverse()
    elif selection == "native-override":
        architectures = ["Qwen4ExpForCausalLM"]
        overrides = {architectures[0]: f"{target_module}:NativeModel"}
    config = make_model_config(tmp_path, architectures, model_class_overrides=overrides)

    selected = "Qwen4ExpForCausalLM" if overrides else "Qwen2ForCausalLM"
    assert config.architecture == selected
    # Validate the selection without changing the original HF candidate list.
    validate_model_triton_compatibility(config)
    assert _get_model_architecture(config) == (NativeModel, selected)
    assert inspected
    assert loaded == [config.registry.models[selected]]
