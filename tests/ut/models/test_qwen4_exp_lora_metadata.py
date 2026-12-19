# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression tests for Qwen4Exp 3D MoE and embedding LoRA metadata."""

import inspect
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.lora import utils as lora_utils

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
def test_qwen4_exp_lora_metadata_exposes_embeddings_and_3d_moe_mapping(model_cls: Any) -> None:
    stub = _make_stub_wrapper(model_cls)
    supported = lora_utils.get_supported_lora_modules(stub)
    assert "embed_tokens" in supported
    assert "lm_head" in supported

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
