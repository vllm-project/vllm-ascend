# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.lora.utils as lora_utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.model_manager import LoRAModelManager

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    refresh_all_lora_classes,
)
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.ops.linear_op import OProjRowParallelOp


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (sentinel,)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendRowParallelLinearWithLoRA,
            AscendColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearWithLoRA,
            AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes[: len(expected_prefix)] == expected_prefix
        assert classes[-1] is sentinel
        # Upstream model_manager still matches the GPU class names.
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


@pytest.mark.parametrize(
    "finegrained_tp,target_modules,expect_error",
    [
        pytest.param(True, ["o_proj"], True, id="finegrained-o-proj-selected"),
        pytest.param(True, ["q_b_proj"], False, id="finegrained-o-proj-excluded"),
        pytest.param(False, ["o_proj"], False, id="regular-tp-o-proj-selected"),
    ],
)
def test_o_proj_lora_tp_compatibility(monkeypatch, finegrained_tp, target_modules, expect_error) -> None:
    monkeypatch.setattr(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes)
    refresh_all_lora_classes()
    layer = object.__new__(AscendRowParallelLinear)
    nn.Module.__init__(layer)
    layer.custom_op = OProjRowParallelOp(layer) if finegrained_tp else None
    layer.input_size = 8
    layer.output_size = 8
    layer.tp_size = 2
    layer.tp_rank = 0
    layer.input_size_per_partition = layer.input_size // layer.tp_size
    layer.weight = nn.Parameter(torch.zeros(layer.output_size, layer.input_size_per_partition))
    model = nn.Module()
    model.config = PretrainedConfig()
    model.supports_lora = True
    model.packed_modules_mapping = {}
    model.embedding_modules = {}
    model.attn = nn.Module()
    model.attn.o_proj = layer
    lora_config = LoRAConfig(
        max_loras=1,
        max_cpu_loras=1,
        max_lora_rank=8,
        lora_dtype=torch.float32,
        target_modules=target_modules,
    )
    config = SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=False))
    expected = (
        pytest.raises(ValueError, match="LoRA on o_proj.*oproj_tensor_parallel_size > 1")
        if expect_error
        else nullcontext()
    )
    with (
        patch("vllm.lora.model_manager.get_punica_wrapper"),
        patch("vllm_ascend.lora.utils.maybe_get_oot_by_class", return_value=type(layer)),
        patch("vllm.lora.layers.base_linear.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False),
        expected,
    ):
        manager = LoRAModelManager(
            model=model,
            max_num_seqs=1,
            max_num_batched_tokens=8,
            vocab_size=16,
            lora_config=lora_config,
            device=torch.device("cpu"),
            vllm_config=config,
        )

    if expect_error:
        assert model.attn.o_proj is layer
    elif finegrained_tp:
        assert model.attn.o_proj is layer
        assert not manager.modules
    else:
        wrapper = model.attn.o_proj
        assert isinstance(wrapper, AscendRowParallelLinearWithLoRA)
        assert wrapper.base_layer is layer
        assert wrapper.tp_size == layer.tp_size
        assert manager.modules == {"attn.o_proj": wrapper}
