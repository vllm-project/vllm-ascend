# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.patch.platform import patch_fused_moe
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is


def test_fused_moe_config_allows_nongated_relu2_only_on_npu():
    assert NPUPlatform.supports_non_gated_moe() is True
    npu_platform = SimpleNamespace(
        device_type="npu",
        is_cuda_alike=lambda: False,
        is_xpu=lambda: False,
        is_cpu=lambda: False,
        supports_non_gated_moe=NPUPlatform.supports_non_gated_moe,
    )
    other_oot_platform = SimpleNamespace(
        device_type="other",
        is_cuda_alike=lambda: False,
        is_xpu=lambda: False,
        is_cpu=lambda: False,
        supports_non_gated_moe=lambda: False,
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
    is_v036 = vllm_version_is("0.36.0")
    assert getattr(FusedMoEConfig.__post_init__, patch_fused_moe._PATCH_MARKER, False) is is_v036

    with (
        patch.object(patch_fused_moe, "current_platform", npu_platform),
        patch("vllm.model_executor.layers.fused_moe.config.current_platform", npu_platform),
    ):
        config = FusedMoEConfig(**config_kwargs)
        assert not config.is_act_and_mul
        assert config.w13_num_shards == 1
        assert config.intermediate_size_per_partition == 64
        if is_v036:
            with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
                FusedMoEConfig(**{**config_kwargs, "activation": MoEActivation.SILU_NO_MUL})
        else:
            unsupported = FusedMoEConfig(**{**config_kwargs, "activation": MoEActivation.SILU_NO_MUL})
            scheme = SimpleNamespace(supported_non_gated_activations={MoEActivation.RELU2_NO_MUL.value})
            layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
            with patch.object(RoutedExperts, "_get_quant_method", return_value=scheme):
                assert layer._get_quant_method("experts", None, config) is scheme
                with pytest.raises(NotImplementedError, match="does not support non-gated activation silu_no_mul"):
                    layer._get_quant_method("experts", None, unsupported)

    with (
        patch.object(patch_fused_moe, "current_platform", other_oot_platform),
        patch("vllm.model_executor.layers.fused_moe.config.current_platform", other_oot_platform),
        pytest.raises(NotImplementedError, match="is_act_and_mul=False"),
    ):
        FusedMoEConfig(**config_kwargs)


def test_fasteep_factory_allocates_redundant_slots_only_for_fasteep():
    def factory(num_experts, enable_eplb=False, num_redundant_experts=0):
        return num_experts, enable_eplb, num_redundant_experts

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_extension_cls="vllm_ascend.distributed.fasteep.runtime.FastEEPWorkerExtension"
        )
    )
    ascend = SimpleNamespace(fasteep=SimpleNamespace(num_redundant_experts=2))
    with (
        patch.object(patch_fused_moe, "_original_factory", factory),
        patch.object(patch_fused_moe, "get_current_vllm_config_or_none", return_value=config) as current,
        patch("vllm_ascend.ascend_config.get_ascend_config", return_value=ascend),
    ):
        assert patch_fused_moe._fasteep_factory(8) == (8, True, 2)
        assert patch_fused_moe._fasteep_factory(8, False, 2) == (8, True, 2)
        with pytest.raises(ValueError, match="Conflicting FastEEP"):
            patch_fused_moe._fasteep_factory(8, num_redundant_experts=1)
        current.return_value = None
        assert patch_fused_moe._fasteep_factory(8) == (8, False, 0)
        assert patch_fused_moe._fasteep_factory(8, True, 1) == (8, True, 1)
