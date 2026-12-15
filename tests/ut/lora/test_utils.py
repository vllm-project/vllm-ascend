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

from unittest.mock import patch

import pytest
import torch
import vllm.lora.utils as lora_utils
from torch import nn
from vllm.config import LoRAConfig
from vllm.model_executor.layers.linear import MergedColumnParallelLinear

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    AscendUnshardedMergedSubclassWithLoRA,
    AscendVariableSliceWithLoRA,
    refresh_all_lora_classes,
)


def test_kda_lora_load_preserves_replicated_b() -> None:
    tp_size, tp_rank, rank, input_size = 4, 3, 8, 4
    source_sizes = (8, 8, 8, 4, 4, 4)
    replicated = (4, 5)
    # KDA scales replicated output_sizes so the upstream TP division retains
    # their complete width on every rank. Avoid distributed layer allocation.
    base = object.__new__(MergedColumnParallelLinear)
    nn.Module.__init__(base)
    base.input_size, base.tp_size, base.tp_rank = input_size, tp_size, tp_rank
    base.replicated_shard_ids = replicated
    base.output_sizes = [size * tp_size if i in replicated else size for i, size in enumerate(source_sizes)]
    base.output_size_per_partition = sum(base.output_sizes) // tp_size
    base.weight = nn.Parameter(torch.zeros(base.output_size_per_partition, input_size))
    config = LoRAConfig(max_loras=1, max_lora_rank=rank, lora_dtype=torch.float32)
    with patch("vllm.lora.layers.base_linear.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False):
        wrapper = AscendVariableSliceWithLoRA(base)
        wrapper.create_lora_weights(1, config)
    a = [torch.full((rank, input_size), float(i + 1)) for i in range(len(source_sizes))]
    b = [
        torch.arange(size * rank, dtype=torch.float32).reshape(size, rank) + (i + 1) * 1000
        for i, size in enumerate(source_sizes)
    ]

    wrapper.set_lora(0, a, b)

    for i, source in enumerate(b):
        expected = source if i in replicated else source.chunk(tp_size)[tp_rank]
        torch.testing.assert_close(wrapper.lora_b_stacked[i][0, 0], expected, rtol=0, atol=0)
        torch.testing.assert_close(wrapper.lora_a_stacked[i][0, 0], a[i], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["kda", "mla"])
def test_fused_subclasses_get_lora_wrapper(kind: str) -> None:
    # Both model projections derive from the core class, not the platform's
    # separately registered OOT replacement. Keep their CPU weights real.
    source_type = type(f"{kind.upper()}Projection", (MergedColumnParallelLinear,), {})
    platform_type = type("PlatformMerged", (MergedColumnParallelLinear,), {})
    base = object.__new__(source_type)
    nn.Module.__init__(base)
    base.input_size = 4
    base.tp_size, base.tp_rank = (2, 1) if kind == "kda" else (1, 0)
    if kind == "kda":
        base.replicated_shard_ids = (4, 5)
        base.output_sizes = [8, 8, 8, 2, 8, 8]
        targets = ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
        expected_type = AscendVariableSliceWithLoRA
    else:
        base.output_sizes = [6, 4]
        targets = ["q_a_proj", "kv_a_proj_with_mqa"]
        expected_type = AscendUnshardedMergedSubclassWithLoRA
    base.output_size_per_partition = sum(base.output_sizes) // base.tp_size
    base.weight = nn.Parameter(torch.zeros(base.output_size_per_partition, base.input_size))
    assert isinstance(base, MergedColumnParallelLinear)
    assert not isinstance(base, platform_type)
    config = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.float32)
    original = lora_utils._all_lora_classes
    try:
        refresh_all_lora_classes()
        with (
            patch(
                "vllm.lora.layers.column_parallel_linear.maybe_get_oot_by_class",
                side_effect=lambda cls: platform_type if cls is MergedColumnParallelLinear else cls,
            ),
            patch(
                "vllm_ascend.lora.utils.maybe_get_oot_by_class",
                side_effect=lambda cls: platform_type if cls is MergedColumnParallelLinear else cls,
            ),
            patch("vllm.lora.layers.base_linear.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False),
        ):
            wrapper = lora_utils.from_layer(base, 1, config, targets)
        assert type(wrapper) is expected_type
        assert wrapper.base_layer is base
        assert wrapper.output_slices == tuple(size // base.tp_size for size in base.output_sizes)
        for size, a, b in zip(wrapper.output_slices, wrapper.lora_a_stacked, wrapper.lora_b_stacked):
            assert a.shape == (1, 1, config.max_lora_rank, base.input_size)
            assert b.shape == (1, 1, size, config.max_lora_rank)
            assert a.device == b.device == torch.device("cpu")
    finally:
        lora_utils._all_lora_classes = original


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (sentinel,)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendVariableSliceWithLoRA,
            AscendUnshardedMergedSubclassWithLoRA,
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
