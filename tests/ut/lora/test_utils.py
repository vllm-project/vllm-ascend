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

from types import SimpleNamespace

import pytest
import torch
import vllm.lora.utils as lora_utils
from vllm.model_executor.layers.linear import MergedColumnParallelLinear

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendMergedColumnParallelLinearVariableSliceWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendReplicatedMergedVariableSliceWithLoRA,
    AscendRowParallelLinearWithLoRA,
    refresh_all_lora_classes,
)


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
            AscendMergedColumnParallelLinearVariableSliceWithLoRA,
            AscendReplicatedMergedVariableSliceWithLoRA,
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


def test_variable_slice_wrapper_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMerged(MergedColumnParallelLinear):
        def __init__(self, tp_size: int) -> None:
            torch.nn.Module.__init__(self)
            self.output_sizes = [256, 4, 12]
            self.tp_size = tp_size

    monkeypatch.setattr("vllm_ascend.lora.utils.maybe_get_oot_by_class", lambda _cls: _FakeMerged)
    monkeypatch.setattr("vllm.lora.layers.column_parallel_linear.maybe_get_oot_by_class", lambda _cls: _FakeMerged)

    layer = _FakeMerged(tp_size=1)
    packed = ["slice_a", "slice_b", "slice_c"]

    cfg_single = SimpleNamespace(max_loras=1, fully_sharded_loras=False)
    assert AscendMergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_single,  # type: ignore[arg-type]
        packed_modules_list=packed,
        model_config=None,
    )
    assert not AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_single,  # type: ignore[arg-type]
        packed_modules_list=packed,
        model_config=None,
    )

    cfg_sharded = SimpleNamespace(max_loras=2, fully_sharded_loras=True)
    assert not AscendMergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_sharded,  # type: ignore[arg-type]
        packed_modules_list=packed,
        model_config=None,
    )
    assert AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_sharded,  # type: ignore[arg-type]
        packed_modules_list=packed,
        model_config=None,
    )
    assert not AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=_FakeMerged(tp_size=4),
        lora_config=cfg_sharded,  # type: ignore[arg-type]
        packed_modules_list=packed,
        model_config=None,
    )
