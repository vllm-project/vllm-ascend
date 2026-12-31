# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify hooks on the model classes actually selected by the Ascend plugin."""

from importlib import import_module
from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import vllm
from vllm.model_executor.models.interfaces import supports_kv_cache_grouping
from vllm.v1.worker.gpu.spec_decode import speculator_config

from vllm_ascend import models
from vllm_ascend.models.common.kv_cache import get_cache_reuse_policy, resolve_cache_model_cls


@pytest.fixture(scope="module")
def registry():
    # Exercise lazy imports and the final registration for each architecture.
    # Isolate both the registry and the plugin's DFly config update.
    registry = type(vllm.ModelRegistry)()
    with (
        patch.object(vllm, "ModelRegistry", registry),
        patch.object(speculator_config, "_CONFIG_BY_TARGET_MODEL_TYPE", {}, create=True),
    ):
        models.register_model()
    return registry


@pytest.mark.parametrize(
    "architecture, family, wrapper",
    [
        ("DeepseekV4ForCausalLM", "deepseek_v4", "AscendDeepseekV4ForCausalLM"),
        ("DeepseekV4ForConditionalGeneration", "deepseek_v4", "AscendDeepseekV4ForConditionalGeneration"),
        ("DeepseekV41ForCausalLM", "deepseek_v41", "AscendDeepseekV41ForCausalLM"),
        ("Glm5NextForCausalLM", "glm5next", "Glm5NextForCausalLM"),
        ("Glm5NextForConditionalGeneration", "glm5next", "Glm5NextForConditionalGeneration"),
        ("Step5ForCausalLM", "step5", "AscendStep5ForCausalLM"),
        ("Step5ForConditionalGeneration", "step5", "AscendStep5ForConditionalGeneration"),
        ("Qwen4ExpForCausalLM", "qwen4_exp", "AscendQwen4ExpForCausalLM"),
        ("Qwen4ExpForConditionalGeneration", "qwen4_exp", "AscendQwen4ExpForConditionalGeneration"),
        ("Qwen4MoeForConditionalGeneration", "qwen4_exp", "AscendQwen4ExpForConditionalGeneration"),
        ("KimiK3ForConditionalGeneration", "kimi_k3", "AscendKimiK3ForConditionalGeneration"),
        ("KimiK31ForConditionalGeneration", "kimi_k3", "AscendKimiK3ForConditionalGeneration"),
        ("HYV4FlashForCausalLM", "hy_v4_flash", "AscendHYV4FlashForCausalLM"),
        ("HYV4FlashVLForConditionalGeneration", "hy_v4_flash", "HYV4FlashVLForConditionalGeneration"),
    ],
)
def test_registered_cache_hooks(registry, architecture, family, wrapper):
    model = SimpleNamespace(registry=registry, architectures=[architecture], model_impl="vllm")
    cls, _ = registry.resolve_model_cls(model.architectures, model)
    assert cls.__name__ == wrapper
    if architecture == "HYV4FlashForCausalLM":
        # The native registration overrides a same-named class in model.py.
        assert cls.__module__ == "vllm_ascend.models.hy_v4_flash.native_model"
    model.supports_kv_cache_grouping = supports_kv_cache_grouping(cls)
    assert resolve_cache_model_cls(SimpleNamespace(model_config=model)) is cls

    policy = get_cache_reuse_policy(SimpleNamespace(model_config=model))
    if family in {"deepseek_v4", "glm5next", "kimi_k3", "qwen4_exp"}:
        assert policy is import_module(f"vllm_ascend.models.{family}").get_cache_reuse_policy()
    else:
        assert policy is None

    package = f"vllm_ascend.models.{family}."
    assert cls.get_kv_cache_groups.__module__.startswith(package)
    signature(cls.get_kv_cache_groups).bind(model, {})
    place = getattr(cls, "get_ascend_kv_cache_config", None)
    if family == "hy_v4_flash":
        # HY4 uses Core placement and accounts for extra pages through its spec.
        assert place is None
    else:
        assert callable(place) and place.__module__.startswith(package)
        signature(place).bind(model, [], 1)
    assert getattr(cls, "supports_ascend_hisparse_grouping", False) is (family in {"kimi_k3", "glm5next", "qwen4_exp"})
    sparse_place = getattr(cls, "place_ascend_hisparse_cache", None)
    assert callable(sparse_place) is (family == "qwen4_exp")
    if sparse_place is not None:
        signature(sparse_place).bind(model, [], 1, object())


@pytest.mark.parametrize("architecture, expected", [("Qwen4ExpForCausalLM", True), ("KimiLinearForCausalLM", False)])
def test_inspected_grouping_capability(registry, architecture, expected, monkeypatch, tmp_path):
    from vllm.model_executor.models import registry as core_registry

    # Inspect the registered model in-process so UT import patches apply,
    # without reading or updating the user's on-disk model metadata.
    monkeypatch.setattr(core_registry, "_run_in_subprocess", lambda fn: fn())
    monkeypatch.setattr(core_registry._LazyRegisteredModel, "_get_cache_dir", staticmethod(lambda: tmp_path))
    model = SimpleNamespace(registry=registry, architectures=[architecture], model_impl="vllm")
    info, selected = registry.inspect_model_cls(model.architectures, model)
    assert selected == architecture
    assert info.supports_kv_cache_grouping is expected
    model.supports_kv_cache_grouping = info.supports_kv_cache_grouping
    resolved = resolve_cache_model_cls(SimpleNamespace(model_config=model))
    if expected:
        assert resolved is registry.resolve_model_cls(model.architectures, model)[0]
    else:
        assert resolved is None


@pytest.mark.parametrize(
    "architecture, family, wrapper",
    [
        ("KimiLinearForCausalLM", "kimi_k3", "AscendKimiLinearForCausalLM"),
        ("KimiK3ForCausalLM", "kimi_k3", "AscendKimiLinearForCausalLM"),
        ("GlmMoeDsaForCausalLM", "glm5next", "AscendGlmMoeDsaForCausalLM"),
    ],
)
def test_reuse_with_native_grouping(registry, architecture, family, wrapper):
    model = SimpleNamespace(registry=registry, architectures=[architecture], model_impl="vllm")
    cls, _ = registry.resolve_model_cls(model.architectures, model)
    model.supports_kv_cache_grouping = supports_kv_cache_grouping(cls)
    runtime = SimpleNamespace(model_config=model)
    assert resolve_cache_model_cls(runtime) is None
    assert cls.__name__ == wrapper
    assert not hasattr(cls, "get_ascend_kv_cache_config")
    package = import_module(f"vllm_ascend.models.{family}")
    assert get_cache_reuse_policy(runtime) is package.get_cache_reuse_policy()


@pytest.mark.parametrize("grouping", [True, False])
def test_reuse_follows_registry_override_not_text_type(grouping):
    class Target:
        pass

    model = SimpleNamespace(
        registry=SimpleNamespace(resolve_model_cls=lambda *_: (Target, "Target")),
        architectures=["Target"],
        supports_kv_cache_grouping=grouping,
        hf_text_config=SimpleNamespace(model_type="glm5_next"),
    )
    assert get_cache_reuse_policy(SimpleNamespace(model_config=model)) is None
