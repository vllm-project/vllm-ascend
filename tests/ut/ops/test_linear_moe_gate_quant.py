# SPDX-License-Identifier: Apache-2.0
"""Tests for resolving a MoE shared-expert gate quantization config in AscendReplicatedLinear."""

import types

import pytest
import torch

import vllm_ascend.ops.linear as ascend_linear
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig

_GATE_PREFIX = "mtp.layers.0.mlp.shared_expert_gate"
_LAYER = object()


class _ModelSlimStub(AscendModelSlimConfig):
    """ModelSlim stand-in whose per-tensor answer is given by the test."""

    def __init__(self, quantized_prefixes=()):
        # Skip ``AscendModelSlimConfig.__init__``: it parses a real checkpoint
        # description, while these tests only exercise the resolver.
        self._quantized_prefixes = frozenset(quantized_prefixes)
        self.layer = None
        self.prefix = None

    def get_quant_method(self, layer, prefix):
        self.layer = layer
        self.prefix = prefix
        if prefix in self._quantized_prefixes:
            return object()  # stands in for the quantized linear method
        return ascend_linear.AscendUnquantizedLinearMethod()


class _FakeQuantConfig:
    """Stand-in for a quantization backend that is not ModelSlim."""

    def __init__(self, name="fp8"):
        self._name = name

    def get_name(self):
        return self._name


def _vllm_config(quant_config):
    return types.SimpleNamespace(quant_config=quant_config)


def _patch_current_config(monkeypatch, config):
    monkeypatch.setattr(ascend_linear, "get_current_vllm_config_or_none", lambda: config)


@pytest.mark.parametrize("model_type", ["qwen3_5_moe", "qwen3_next", "llama"])
def test_shared_expert_gate_inherits_block_quant_config(monkeypatch, model_type):
    """No model family is whitelisted: the checkpoint description decides."""
    del model_type
    block_quant_config = _ModelSlimStub([_GATE_PREFIX])
    _patch_current_config(monkeypatch, _vllm_config(block_quant_config))

    resolved = ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None)

    assert resolved is block_quant_config
    # The config is asked about the very layer being built.
    assert block_quant_config.layer is _LAYER
    assert block_quant_config.prefix == _GATE_PREFIX


def test_gate_the_checkpoint_keeps_in_floating_point_stays_unquantized(monkeypatch):
    """The fallback supplies information, it never forces quantization."""
    block_quant_config = _ModelSlimStub(["model.layers.0.mlp.shared_expert_gate"])
    _patch_current_config(monkeypatch, _vllm_config(block_quant_config))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is None


@pytest.mark.parametrize("method", ["compressed-tensors", "fp8", "mxfp8"])
def test_other_quantization_methods_are_not_touched(monkeypatch, method):
    """Only ModelSlim is in scope; other backends keep the upstream behaviour."""
    _patch_current_config(monkeypatch, _vllm_config(_FakeQuantConfig(method)))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is None


def test_explicit_quant_config_is_not_overridden(monkeypatch):
    explicit = object()
    _patch_current_config(monkeypatch, _vllm_config(_ModelSlimStub([_GATE_PREFIX])))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, explicit) is explicit


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate_proj",
        "model.layers.0.self_attn.qkv_proj",
    ],
)
def test_other_prefixes_are_not_touched(monkeypatch, prefix):
    block_quant_config = _ModelSlimStub([_GATE_PREFIX])
    _patch_current_config(monkeypatch, _vllm_config(block_quant_config))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, prefix, None) is None
    assert block_quant_config.prefix is None


def test_without_current_vllm_config(monkeypatch):
    _patch_current_config(monkeypatch, None)

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is None


def test_without_quant_config(monkeypatch):
    _patch_current_config(monkeypatch, _vllm_config(None))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is None


def test_mtp_draft_excluded_from_quantization_stays_unquantized(monkeypatch):
    """A draft head the checkpoint excludes from quantization keeps an unquantized gate."""
    _patch_current_config(monkeypatch, _vllm_config(None))

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is None


def test_resolution_follows_the_model_being_built(monkeypatch):
    """The config is read per construction, so the MTP draft may differ from the target."""
    target_config = _ModelSlimStub([_GATE_PREFIX])
    draft_config = _ModelSlimStub([_GATE_PREFIX])
    current = [_vllm_config(target_config)]
    monkeypatch.setattr(ascend_linear, "get_current_vllm_config_or_none", lambda: current[0])

    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is target_config

    current[0] = _vllm_config(draft_config)
    assert ascend_linear._resolve_moe_shared_expert_gate_quant_config(_LAYER, _GATE_PREFIX, None) is draft_config


def test_replicated_linear_allocates_gate_with_block_quant_config(monkeypatch):
    """The wiring: AscendReplicatedLinear hands the resolved config to the quant method."""
    block_quant_config = _ModelSlimStub([_GATE_PREFIX])
    captured = {}

    _patch_current_config(monkeypatch, _vllm_config(block_quant_config))
    monkeypatch.setattr(ascend_linear, "get_replicated_op", lambda disable_tp, prefix, owner: (None, 0, 1))

    def fake_base_init(self, input_size, output_size, skip_bias_add, params_dtype, quant_config, **kwargs):
        del skip_bias_add, kwargs
        torch.nn.Module.__init__(self)
        captured["quant_config"] = quant_config
        self.input_size = input_size
        self.output_size = output_size
        self.params_dtype = params_dtype
        self.weight_loader = lambda *args, **kw: None
        self.quant_method = types.SimpleNamespace(create_weights=lambda *args, **kw: None)

    monkeypatch.setattr(ascend_linear.AscendLinearBase, "__init__", fake_base_init)

    layer = ascend_linear.AscendReplicatedLinear(
        input_size=8,
        output_size=1,
        bias=False,
        quant_config=None,
        prefix=_GATE_PREFIX,
    )

    assert captured["quant_config"] is block_quant_config
    # The resolver runs before the linear layer is initialised, so it must hand
    # over the layer object itself rather than wait for its parameters.
    assert block_quant_config.layer is layer
