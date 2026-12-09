# SPDX-License-Identifier: Apache-2.0

"""The Bailing adapter owns its KDA registration and capability declarations.

Shared worker and attention code must not carry Bailing architecture checks, so
these tests pin the adapter contract consumed by ``vllm_ascend.models``.
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import utils as ascend_utils
from vllm_ascend.models import bailing_moe_v3 as adapter
from vllm_ascend.models import (
    gated_attention_output_width,
    get_model_adapter,
    model_declares_recurrent_layers,
    register_lazy_model_ops,
)


def make_config(**overrides):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"],
            hf_config=SimpleNamespace(layer_types=[]),
            hf_text_config=SimpleNamespace(head_dim=adapter.KDA_HEAD_DIM),
            dtype=torch.bfloat16,
        ),
        quant_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        speculative_config=None,
        kv_transfer_config=None,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def make_unowned_config():
    return make_config(model_config=SimpleNamespace(architectures=["LlamaForCausalLM"], layer_types=[]))


@pytest.fixture(autouse=True)
def a3_device(monkeypatch):
    monkeypatch.setattr(adapter, "get_ascend_device_type", lambda: adapter.AscendDeviceType.A3)


def test_supports_kda_accepts_bf16_a3_with_kda_head_width():
    assert adapter.supports_kda(make_config())


@pytest.mark.parametrize(
    "overrides",
    [
        {"quant_config": object()},
        {"speculative_config": object()},
        {"kv_transfer_config": object()},
        {"parallel_config": SimpleNamespace(prefill_context_parallel_size=2, decode_context_parallel_size=1)},
        {"parallel_config": SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=2)},
    ],
)
def test_supports_kda_rejects_unsupported_parallel_and_feature_configs(overrides):
    assert not adapter.supports_kda(make_config(**overrides))


def test_supports_kda_rejects_other_dtypes_and_head_widths():
    non_bf16 = make_config()
    non_bf16.model_config.dtype = torch.float16
    assert not adapter.supports_kda(non_bf16)

    narrow_head = make_config()
    narrow_head.model_config.hf_text_config = SimpleNamespace(head_dim=adapter.KDA_HEAD_DIM // 2)
    assert not adapter.supports_kda(narrow_head)


def test_supports_kda_rejects_non_a3_devices(monkeypatch):
    monkeypatch.setattr(adapter, "get_ascend_device_type", lambda: adapter.AscendDeviceType.A2)
    assert not adapter.supports_kda(make_config())


def test_register_lazy_ops_imports_the_kda_module_only_when_supported(monkeypatch):
    imported = []

    def fake_import(name):
        imported.append(name)
        return ModuleType(name)

    monkeypatch.setattr(adapter.importlib, "import_module", fake_import)

    adapter.register_lazy_ops(make_config())
    assert imported == [adapter._KDA_OPS_MODULE]

    imported.clear()
    adapter.register_lazy_ops(make_config(quant_config=object()))
    assert imported == []


def test_gated_attention_output_width_uses_the_upstream_head_gate(monkeypatch):
    class _IdentityProjection(torch.nn.Module):
        pass

    upstream = ModuleType("vllm.model_executor.models.bailing_moe_v3")
    upstream._IdentityProjection = _IdentityProjection
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)

    config = make_config()
    assert adapter.gated_attention_output_width(config, _IdentityProjection(), 4, 128) == 512
    assert adapter.gated_attention_output_width(config, torch.nn.Identity(), 4, 128) is None


def test_gated_attention_output_width_is_inert_without_kda_support():
    class _IdentityProjection(torch.nn.Module):
        pass

    unsupported = make_config(quant_config=object())
    assert adapter.gated_attention_output_width(unsupported, _IdentityProjection(), 4, 128) is None


def test_get_model_adapter_resolves_declared_architectures():
    assert get_model_adapter(make_config()) is adapter
    assert get_model_adapter(make_unowned_config()) is None
    assert get_model_adapter(SimpleNamespace()) is None


def test_register_lazy_model_ops_delegates_to_the_owning_adapter(monkeypatch):
    register = Mock()
    monkeypatch.setattr(adapter, "register_lazy_ops", register)

    config = make_config()
    register_lazy_model_ops(config)
    register.assert_called_once_with(config)

    register.reset_mock()
    register_lazy_model_ops(make_unowned_config())
    register.assert_not_called()


def test_recurrent_layer_capability_comes_from_the_adapter():
    config = make_config()
    assert model_declares_recurrent_layers(config)
    assert ascend_utils.check_gdn_layer(config) is True

    unowned = make_unowned_config()
    assert not model_declares_recurrent_layers(unowned)
    assert ascend_utils.check_gdn_layer(unowned) is False


def test_gated_attention_output_width_dispatches_to_the_owning_adapter(monkeypatch):
    delegated = Mock(return_value=512)
    monkeypatch.setattr(adapter, "gated_attention_output_width", delegated)

    config = make_config()
    o_proj = object()
    assert gated_attention_output_width(config, o_proj, 4, 128) == 512
    delegated.assert_called_once_with(config, o_proj, 4, 128)

    assert gated_attention_output_width(make_unowned_config(), o_proj, 4, 128) is None
