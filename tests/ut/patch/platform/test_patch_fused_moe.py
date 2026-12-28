# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType

from vllm_ascend.patch.platform import patch_fused_moe


def test_fused_moe_config_allows_nongated_relu2_only_on_npu():
    npu_platform = SimpleNamespace(
        device_type="npu", is_cuda_alike=lambda: False, is_xpu=lambda: False, is_cpu=lambda: False
    )
    other_oot_platform = SimpleNamespace(
        device_type="other", is_cuda_alike=lambda: False, is_xpu=lambda: False, is_cpu=lambda: False
    )
    config_kwargs = dict(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=64,
        num_local_experts=4,
        num_logical_experts=4,
        activation=MoEActivation.RELU2_NO_MUL,
        device="npu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )

    patch_fused_moe._patch_fused_moe_config()
    with (
        patch.object(patch_fused_moe, "current_platform", npu_platform),
        patch("vllm.model_executor.layers.fused_moe.config.current_platform", npu_platform),
    ):
        config = FusedMoEConfig(**config_kwargs)
        assert not config.is_act_and_mul
        assert config.w13_num_shards == 1
        assert config.intermediate_size_per_partition == 64
        with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
            FusedMoEConfig(**{**config_kwargs, "activation": MoEActivation.SILU_NO_MUL})

    with (
        patch.object(patch_fused_moe, "current_platform", other_oot_platform),
        patch("vllm.model_executor.layers.fused_moe.config.current_platform", other_oot_platform),
        pytest.raises(NotImplementedError, match="is_act_and_mul=False"),
    ):
        FusedMoEConfig(**config_kwargs)
