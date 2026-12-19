# SPDX-License-Identifier: Apache-2.0
"""Regression tests for quantized Qwen3.5 shared-expert gates."""

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.patch.worker import patch_qwen3_5

_MODEL_MODULE = "vllm.model_executor.models.qwen3_next"
_PREFIX = "model.layers.0.mlp"


class _QuantConfig:
    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name


def _construct_block(vllm_config, *, fail=False):
    model_module = importlib.import_module(_MODEL_MODULE)
    calls = {}

    def record_linear(*args, **kwargs):
        calls[kwargs["prefix"]] = kwargs["quant_config"]
        return object()

    def original_init(self, config, prefix="", reduce_results=True):
        del self, config, reduce_results
        model_module.ReplicatedLinear(8, 1, quant_config=None, prefix=f"{prefix}.shared_expert_gate")
        model_module.ReplicatedLinear(8, 8, quant_config=None, prefix=f"{prefix}.other_linear")
        if fail:
            raise RuntimeError("construction failed")

    with (
        patch.object(patch_qwen3_5, "_QWEN3_NEXT_MOE_ORIGINAL_INIT", original_init),
        patch.object(model_module, "ReplicatedLinear", record_linear),
    ):
        if fail:
            with pytest.raises(RuntimeError, match="construction failed"):
                patch_qwen3_5._qwen3_next_moe_init_with_ascend_gate_quant(object(), vllm_config, prefix=_PREFIX)
        else:
            patch_qwen3_5._qwen3_next_moe_init_with_ascend_gate_quant(object(), vllm_config, prefix=_PREFIX)
        assert model_module.ReplicatedLinear is record_linear

    return calls


def test_ascend_quantizes_only_shared_expert_gate():
    quant_config = _QuantConfig("ascend")
    calls = _construct_block(SimpleNamespace(quant_config=quant_config))
    assert calls[f"{_PREFIX}.shared_expert_gate"] is quant_config
    assert calls[f"{_PREFIX}.other_linear"] is None


@pytest.mark.parametrize("quant_config", [None, _QuantConfig("other")])
def test_non_ascend_gate_keeps_upstream_behavior(quant_config):
    calls = _construct_block(SimpleNamespace(quant_config=quant_config))
    assert calls[f"{_PREFIX}.shared_expert_gate"] is None


def test_missing_vllm_config_keeps_upstream_behavior():
    calls = _construct_block(None)
    assert calls[f"{_PREFIX}.shared_expert_gate"] is None


def test_linear_constructor_restored_after_failure():
    _construct_block(SimpleNamespace(quant_config=_QuantConfig("ascend")), fail=True)
