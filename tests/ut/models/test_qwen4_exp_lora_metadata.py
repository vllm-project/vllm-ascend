# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression tests for Qwen4Exp 3D MoE and embedding LoRA metadata."""

import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.lora import utils as lora_utils
from vllm.lora.model_manager import LoRAModelManager
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.models.qwen4_exp import model as qwen4

QWEN4_EXP_WRAPPERS = (
    qwen4.AscendQwen4ExpForCausalLM,
    qwen4.AscendQwen4ExpForConditionalGeneration,
)


def _make_stub_wrapper(model_cls: Any) -> torch.nn.Module:
    model: torch.nn.Module = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    return model


@pytest.mark.parametrize("model_cls", QWEN4_EXP_WRAPPERS)
def test_qwen4_exp_wrappers_expose_3d_moe_and_embedding_lora_metadata(model_cls: Any) -> None:
    assert model_cls.is_3d_moe_weight is True
    assert model_cls.embedding_modules == Qwen3_5ForCausalLMBase.embedding_modules
    assert model_cls.embedding_modules["embed_tokens"] == "input_embeddings"
    assert model_cls.embedding_modules["lm_head"] == "output_embeddings"

    supported = lora_utils.get_supported_lora_modules(_make_stub_wrapper(model_cls))
    assert "embed_tokens" in supported
    assert "lm_head" in supported


@pytest.mark.parametrize("model_cls", QWEN4_EXP_WRAPPERS)
def test_qwen4_exp_packed_modules_mapping_supports_3d_default_and_2d_mixed_format(model_cls: Any) -> None:
    stub = _make_stub_wrapper(model_cls)
    expert_mapping = [
        ("experts.w13_weight", "experts.0.gate_proj.", 0, "w1"),
        ("experts.w13_weight", "experts.0.up_proj.", 0, "w3"),
        ("experts.w2_weight", "experts.0.down_proj.", 0, "w2"),
    ]
    params = inspect.signature(lora_utils.process_packed_modules_mapping).parameters

    with (
        patch.object(lora_utils, "is_moe_model", return_value=True),
        patch.object(lora_utils, "get_moe_expert_mapping", return_value=expert_mapping),
    ):
        default_mapping = lora_utils.process_packed_modules_mapping(stub)
        assert "experts" not in default_mapping

        if "force_2d_moe" in params:
            mixed_mapping = lora_utils.process_packed_modules_mapping(stub, force_2d_moe=True)
            assert mixed_mapping["experts"] == [
                "experts.0.gate_proj",
                "experts.0.up_proj",
                "experts.0.down_proj",
            ]


def test_qwen4_exp_validate_moe_lora_format_accepts_2d_and_3d_adapters() -> None:
    if not hasattr(LoRAModelManager, "_validate_moe_lora_format"):
        pytest.skip("LoRAModelManager._validate_moe_lora_format not available in this vLLM version")

    module_name = "model.layers.0.mlp.experts"
    adapter_2d = SimpleNamespace(id=1, is_3d_lora_weight=False)
    adapter_3d = SimpleNamespace(id=2, is_3d_lora_weight=True)
    weights_by_id = {
        1: SimpleNamespace(lora_a=[torch.zeros(4, 8), torch.zeros(4, 8), torch.zeros(4, 8)]),
        2: SimpleNamespace(lora_a=torch.zeros(2, 4, 8)),
    }

    def _make_manager(wrapper_cls: type, *, enable_mixed: bool) -> LoRAModelManager:
        manager = object.__new__(LoRAModelManager)
        manager._enable_mixed_moe_lora_format = enable_mixed
        manager.modules = {module_name: object.__new__(wrapper_cls)}
        return manager

    def _lookup_weights(lora_model: SimpleNamespace, name: str) -> SimpleNamespace | None:
        return weights_by_id[lora_model.id] if name == module_name else None

    with patch.object(LoRAModelManager, "_get_lora_layer_weights", side_effect=_lookup_weights):
        # Default 3D wrapper (is_3d_moe_weight=True) accepts fused 3D adapters.
        manager_3d = _make_manager(AscendFusedMoE3DWithLoRA, enable_mixed=False)
        manager_3d._validate_moe_lora_format(adapter_3d)

        # Mixed-format mode (universal 2D wrapper + enable_mixed_moe_lora_format=True)
        # accepts both per-expert 2D and fused 3D adapters in the same deployment.
        manager_mixed = _make_manager(AscendFusedMoEWithLoRA, enable_mixed=True)
        manager_mixed._validate_moe_lora_format(adapter_2d)
        manager_mixed._validate_moe_lora_format(adapter_3d)

        # Without mixed-format enabled, a 2D wrapper rejects fused 3D weights.
        manager_2d_only = _make_manager(AscendFusedMoEWithLoRA, enable_mixed=False)
        with pytest.raises(ValueError, match="enable_mixed_moe_lora_format"):
            manager_2d_only._validate_moe_lora_format(adapter_3d)
