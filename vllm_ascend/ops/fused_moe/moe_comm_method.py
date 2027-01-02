# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast

import torch
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager

from vllm_ascend.ascend_config import (
    get_ascend_config,
    is_deepgemm_mega_moe_requested,
    is_mega_moe_supported,
    is_optimized_deepgemm_mega_moe_requested,
)
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.ops.fused_moe import moe_utils
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput, build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights, deepgemm_device_supported
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp, maybe_record_event
from vllm_ascend.ops.fused_moe.prepare_finalize import (
    PrepareAndFinalize,
    PrepareAndFinalizeWithAll2All,
    PrepareAndFinalizeWithAllGather,
    PrepareAndFinalizeWithMC2,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    MoETokenDispatcher,
    TokenDispatcherWithAll2AllV,
    TokenDispatcherWithAllGather,
    TokenDispatcherWithMC2,
)
from vllm_ascend.quantization.quant_type import QuantType

_SMALL_M_W4A8_AIV_GMM1_MAX_TOKENS = 4
_SMALL_M_W4A8_AIV_GMM2_MAX_TOKENS = 4
_SMALL_M_W4A8_AIV_MAX_TOPK = 16
_SMALL_M_W4A8_AIV_MAX_K = 2048
_SMALL_M_W4A8_AIV_K_ALIGN = 512
_SMALL_M_W4A8_AIV_MAX_INTER = 1024
_SMALL_M_W4A8_AIV_INTER_ALIGN = 128
_SMALL_M_W4A8_AIV_N_ALIGN = 64


def _get_small_m_w4a8_aiv_ops():
    ascend_ops = getattr(torch.ops, "_C_ascend", None)
    if ascend_ops is None:
        return None
    if not (
        hasattr(ascend_ops, "w4a8_small_m_gmm1_swiglu")
        and hasattr(ascend_ops, "w4a8_small_m_gmm2_unpermute_f32")
        and hasattr(ascend_ops, "w4a8_small_m_gmm2_unpermute")
    ):
        return None
    return ascend_ops


def _small_m_w4a8_aiv_common_ok(comm_impl, fused_experts_input: MoEFusedExpertsInput, quant_method) -> bool:
    if not isinstance(comm_impl, AllGatherCommImpl) or quant_method is None:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.SMALL_M_W4A8_AIV_MOE):
        return False
    if not fused_experts_input.quant.use_w4a8_per_channel_gmm_swiglu:
        return False
    if fused_experts_input.layer is None or fused_experts_input.lora_context is not None:
        return False
    if getattr(quant_method, "use_expert_weight_list", False):
        return False
    if fused_experts_input.routing.apply_router_weight_on_input:
        return False
    if (
        fused_experts_input.routing.expert_map is not None
        or fused_experts_input.routing.global_redundant_expert_num != 0
    ):
        return False
    hidden_size = fused_experts_input.hidden_states.shape[-1]
    if hidden_size <= 0 or (hidden_size % _SMALL_M_W4A8_AIV_N_ALIGN) != 0:
        return False
    inter_size = getattr(comm_impl.moe_config, "intermediate_size_per_partition", None)
    if inter_size is None or inter_size <= 0 or inter_size > _SMALL_M_W4A8_AIV_MAX_INTER:
        return False
    if (inter_size % _SMALL_M_W4A8_AIV_INTER_ALIGN) != 0:
        return False
    topk_ids = fused_experts_input.topk_ids
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] <= 0
        or topk_ids.shape[1] <= 0
        or topk_ids.shape[1] > _SMALL_M_W4A8_AIV_MAX_TOPK
    ):
        return False
    return _get_small_m_w4a8_aiv_ops() is not None


def _can_use_small_m_w4a8_aiv_full_moe(comm_impl, fused_experts_input: MoEFusedExpertsInput, quant_method) -> bool:
    if _SMALL_M_W4A8_AIV_GMM1_MAX_TOKENS <= 0:
        return False
    if not _small_m_w4a8_aiv_common_ok(comm_impl, fused_experts_input, quant_method):
        return False
    if fused_experts_input.topk_ids.shape[0] > _SMALL_M_W4A8_AIV_GMM1_MAX_TOKENS:
        return False
    hidden_states = fused_experts_input.hidden_states
    if (
        hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[-1] > _SMALL_M_W4A8_AIV_MAX_K
        or (hidden_states.shape[-1] % _SMALL_M_W4A8_AIV_K_ALIGN) != 0
    ):
        return False
    if hidden_states.numel() // hidden_states.shape[-1] != fused_experts_input.topk_ids.shape[0]:
        return False
    router = getattr(fused_experts_input.layer, "router", None)
    if router is not None and getattr(router, "eplb_state", None) is not None:
        return False
    activation = fused_experts_input.activation
    if activation != MoEActivation.SILU and str(activation).lower() != "silu":
        return False
    if (getattr(comm_impl.moe_config, "swiglu_limit", None) or 0.0) > 0.0:
        return False
    swiglu_alpha = getattr(comm_impl.moe_config, "swiglu_alpha", None)
    if swiglu_alpha is not None and swiglu_alpha != 1.0:
        return False
    swiglu_beta = getattr(comm_impl.moe_config, "swiglu_beta", None)
    return swiglu_beta is None or swiglu_beta == 0.0


def _can_use_small_m_w4a8_aiv_gmm2_only(
    comm_impl,
    fused_experts_input: MoEFusedExpertsInput,
    token_dispatch_output,
    mlp_compute_input: MoEMlpComputeInput,
    quant_method,
) -> bool:
    if _SMALL_M_W4A8_AIV_GMM2_MAX_TOKENS <= 0:
        return False
    if not _small_m_w4a8_aiv_common_ok(comm_impl, fused_experts_input, quant_method):
        return False
    if fused_experts_input.topk_ids.shape[0] > _SMALL_M_W4A8_AIV_GMM2_MAX_TOKENS:
        return False
    if not quant_method.supports_fused_activation(mlp_compute_input.activation):
        return False
    return hasattr(token_dispatch_output.combine_metadata, "expanded_row_idx")


def _run_small_m_w4a8_aiv_full_moe(fused_experts_input: MoEFusedExpertsInput, quant_method) -> FusedExpertsResult:
    assert _EXTRA_CTX.moe_comm_method is not None, "Missing communication context"
    before_dispatch_evt = maybe_record_event()
    ascend_ops = _get_small_m_w4a8_aiv_ops()
    assert ascend_ops is not None
    w1_list, w1_scale_list, w2_list, w2_scale_list = quant_method._get_mlp_weights(fused_experts_input.layer)
    x_in = fused_experts_input.hidden_states
    orig_shape = x_in.shape
    x_2d = x_in if x_in.ndim == 2 else x_in.reshape(-1, orig_shape[-1])
    topk_ids = fused_experts_input.topk_ids
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_ids = topk_ids.contiguous()
    act_f32 = ascend_ops.w4a8_small_m_gmm1_swiglu(x_2d.contiguous(), w1_list[0], w1_scale_list[0], topk_ids)
    before_gmm2_evt = maybe_record_event()
    routed_out = ascend_ops.w4a8_small_m_gmm2_unpermute_f32(
        act_f32, w2_list[0], w2_scale_list[0], topk_ids, fused_experts_input.topk_weights
    )
    if len(orig_shape) != 2:
        routed_out = routed_out.view(orig_shape)
    before_combine_evt = maybe_record_event()
    return FusedExpertsResult(
        routed_out=routed_out,
        before_dispatch_evt=before_dispatch_evt,
        before_gmm2_evt=before_gmm2_evt,
        before_combine_evt=before_combine_evt,
        shared_activation_overlap_start_evt=before_gmm2_evt,
        group_list_type=1,
        expert_tokens=None,
    )


def _run_small_m_w4a8_aiv_gmm2_only(
    comm_impl: AllGatherCommImpl, fused_experts_input: MoEFusedExpertsInput, quant_method
) -> FusedExpertsResult:
    assert _EXTRA_CTX.moe_comm_method is not None, "Missing communication context"
    before_dispatch_evt = maybe_record_event()
    token_dispatch_input = build_token_dispatch_input(fused_experts_input=fused_experts_input)
    token_dispatch_output = comm_impl.token_dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)
    mlp_compute_input = build_mlp_compute_input(
        fused_experts_input=fused_experts_input,
        token_dispatch_output=token_dispatch_output,
        moe_config=comm_impl.moe_config,
    )
    if _can_use_small_m_w4a8_aiv_gmm2_only(
        comm_impl, fused_experts_input, token_dispatch_output, mlp_compute_input, quant_method
    ):
        ascend_ops = _get_small_m_w4a8_aiv_ops()
        assert ascend_ops is not None
        gmm1_out, act_out_scale = quant_method.apply_gmm1_act_quant(mlp_compute_input)
        before_gmm2_evt = maybe_record_event()
        _, _, w2_list, w2_scale_list = quant_method._get_mlp_weights(mlp_compute_input.layer)
        topk_ids = fused_experts_input.topk_ids
        if topk_ids.dtype != torch.int32:
            topk_ids = topk_ids.to(torch.int32)
        expanded_row_idx = token_dispatch_output.combine_metadata.expanded_row_idx
        if expanded_row_idx.dtype != torch.int32:
            expanded_row_idx = expanded_row_idx.to(torch.int32)
        routed_out = ascend_ops.w4a8_small_m_gmm2_unpermute(
            gmm1_out,
            act_out_scale,
            w2_list[0],
            w2_scale_list[0],
            topk_ids.contiguous(),
            expanded_row_idx.contiguous(),
            token_dispatch_output.combine_metadata.topk_weights,
        )
        if len(token_dispatch_output.combine_metadata.restore_shape) == 3:
            routed_out = routed_out.view(token_dispatch_output.combine_metadata.restore_shape)
        before_combine_evt = maybe_record_event()
    else:
        mlp_output, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, quant_method)
        before_combine_evt = maybe_record_event()
        routed_out = comm_impl.token_dispatcher.token_combine(
            hidden_states=mlp_output,
            combine_metadata=token_dispatch_output.combine_metadata,
        )
    return FusedExpertsResult(
        routed_out=routed_out,
        before_dispatch_evt=before_dispatch_evt,
        before_gmm2_evt=before_gmm2_evt,
        before_combine_evt=before_combine_evt,
        shared_activation_overlap_start_evt=before_gmm2_evt,
        group_list_type=token_dispatch_output.group_list_type,
        expert_tokens=token_dispatch_output.group_list,
    )


_MoECommMethods: dict[tuple[MoECommType | None, tuple[int, ...]], MoECommMethod] = {}


def _moe_config_key(
    moe_comm_type: MoECommType | None, moe_config: FusedMoEConfig | None
) -> tuple[MoECommType | None, tuple[int, ...]]:
    """Return the execution shape that owns mutable MoE comm state."""
    _CONFIG_KEY_FIELDS = ("num_experts", "num_local_experts", "deepgemm_mega_moe")
    return (moe_comm_type, tuple(int(getattr(moe_config, field, 0) or 0) for field in _CONFIG_KEY_FIELDS))


def get_moe_comm_method(
    moe_comm_type: MoECommType | None,
    moe_config: FusedMoEConfig | None = None,
) -> MoECommMethod | None:
    return _MoECommMethods.get(_moe_config_key(moe_comm_type, moe_config))


def setup_moe_comm_method(
    moe_config, quant_type=QuantType.NONE, *, packed_weights: DeepGemmPackedWeights | None = None
):
    moe_config.deepgemm_packed_weights = packed_weights
    # The weight loader and the model's communication snapshot must agree per layer.
    moe_config.deepgemm_mega_moe = (
        moe_config.ep_size > 1
        and quant_type in (QuantType.W4A8MXFP, QuantType.W8A8MXFP)
        and packed_weights is not None
        and is_deepgemm_mega_moe_requested()
        and not (is_optimized_deepgemm_mega_moe_requested() and packed_weights.mma_type != "fp8xfp4")
        and get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE)
        and deepgemm_device_supported(moe_config.ep_group)
    )
    if moe_config.ep_size > 1:
        _MoECommMethods[_moe_config_key(MoECommType.ALLTOALL, moe_config)] = AlltoAllCommImpl(moe_config)
        _MoECommMethods[_moe_config_key(MoECommType.ALLGATHER, moe_config)] = AllGatherCommImpl(moe_config)
        _MoECommMethods[_moe_config_key(MoECommType.MC2, moe_config)] = MC2CommImpl(moe_config)
        fused_mc2 = DeepGemmFusedMC2CommImpl if moe_config.deepgemm_mega_moe else FusedMC2CommImpl
        _MoECommMethods[_moe_config_key(MoECommType.FUSED_MC2, moe_config)] = fused_mc2(moe_config)
    else:
        _MoECommMethods[_moe_config_key(MoECommType.ALLGATHER, moe_config)] = AllGatherCommImpl(moe_config)

    # Model constructors snapshot the most recently registered methods without
    # a layer config. Preserve that API as well as shape-specific lookup used
    # by routed experts; target snapshots must survive draft initialization.
    for kind in MoECommType:
        method = get_moe_comm_method(kind, moe_config)
        if method is not None:
            _MoECommMethods[_moe_config_key(kind, None)] = method
        else:
            _MoECommMethods.pop(_moe_config_key(kind, None), None)


@dataclass
class FusedExpertsResult:
    routed_out: torch.Tensor
    # This field is for shared experts and should be set by the MoE
    # communication method that supports shared experts in parallel with routed
    # experts.
    before_dispatch_evt: torch.npu.Event | None = None
    before_gmm2_evt: torch.npu.Event | None = None
    before_combine_evt: torch.npu.Event | None = None
    shared_activation_overlap_start_evt: torch.npu.Event | None = None
    # For EPLB load recording
    group_list_type: int = 1
    expert_tokens: torch.Tensor | None = None


class MoECommMethod(ABC):
    """Base class for MoE communication methods."""

    def __init__(self, moe_config: FusedMoEConfig):
        self.moe_config = moe_config

        self.token_dispatcher = self._get_token_dispatcher()
        self.prepare_finalize = self._get_prepare_finalize()
        self.lora_context = None

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context
        self.prepare_finalize.set_lora_context(lora_context)
        self.token_dispatcher.set_lora_context(lora_context)

    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type: QuantType = QuantType.NONE,
    ) -> MoEPrepareOutput:
        return self.prepare_finalize.prepare(
            hidden_states=hidden_states,
            router_logits=router_logits,
            replace_allreduce=replace_allreduce,
            quant_type=quant_type,
        )

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        hidden_states = self.prepare_finalize.finalize(hidden_states, reduce_results, padded_hidden_states_shape)
        return hidden_states

    def fused_experts(
        self,
        fused_experts_input: MoEFusedExpertsInput,
        quant_method=None,
    ):
        # Check constraints
        assert fused_experts_input.hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int8,
            torch.float8_e4m3fn,
            torch.uint8,
        ], f"Unsupported hidden_states dtype: {fused_experts_input.hidden_states.dtype}"

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        assert moe_comm_method is not None, "Missing communication context"

        before_dispatch_evt = maybe_record_event()

        token_dispatch_input = build_token_dispatch_input(
            fused_experts_input=fused_experts_input,
        )
        token_dispatch_output = self.token_dispatcher.token_dispatch(token_dispatch_input=token_dispatch_input)

        mlp_compute_input = build_mlp_compute_input(
            fused_experts_input=fused_experts_input,
            token_dispatch_output=token_dispatch_output,
            moe_config=self.moe_config,
        )
        if quant_method is None:
            # Legacy path (310P): the comm method overrides ``_apply_mlp`` with
            # its own MLP implementation.
            mlp_output, before_gmm2_evt = self._apply_mlp(mlp_compute_input)
        else:
            mlp_output, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, quant_method)

        before_combine_evt = maybe_record_event()
        routed_out = self.token_dispatcher.token_combine(
            hidden_states=mlp_output,
            combine_metadata=token_dispatch_output.combine_metadata,
        )

        return FusedExpertsResult(
            routed_out=routed_out,
            before_dispatch_evt=before_dispatch_evt,
            before_gmm2_evt=before_gmm2_evt,
            before_combine_evt=before_combine_evt,
            # Shared activation/quantization must follow all routed GMM1
            # Vector work, including fused kernels, on every staged backend.
            shared_activation_overlap_start_evt=before_gmm2_evt,
            group_list_type=token_dispatch_output.group_list_type,
            expert_tokens=token_dispatch_output.group_list,
        )

    def _apply_mlp(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        raise NotImplementedError(
            "Comm method must either override _apply_mlp or receive a quant_method "
            "so the MLP stage can be orchestrated by MoeActionMethod."
        )

    @abstractmethod
    def _get_token_dispatcher(self) -> MoETokenDispatcher:
        raise NotImplementedError("_get_token_dispatcher function not implemented.")

    @abstractmethod
    def _get_prepare_finalize(self) -> PrepareAndFinalize:
        raise NotImplementedError("_get_prepare_finalize function not implemented.")


class AllGatherCommImpl(MoECommMethod):
    """This implementation is the same as NativeAllGatherCommImpl,
    but uses NPU-specific ops for better performance.

    This implementation should be compatible with all scenarios, and
    thus it is the default implementation for MoE communication methods.
    It uses `torch_npu.npu_moe_init_routing_v2` for pre-processing
    and `torch_npu.npu_moe_token_unpermute` for post-processing
    to handle the token-to-expert mapping and communication efficiently.

    NOTE(Yizhou): TBH, it is really weird that we were supposed to use
    `torch_npu.npu_moe_init_routing_v2` and `torch_npu.npu_moe_finalize_routing`
    or `torch_npu.npu_moe_token_permute` and `torch_npu.npu_moe_token_unpermute`
    for pre-processing and post-processing, respectively.
    But `npu_moe_finalize_routing` will lead to accuracy issues so we have to
    use `torch_npu.npu_moe_token_unpermute` instead.
    This is a workaround and should be removed after the issue is fixed.
    """

    def fused_experts(
        self,
        fused_experts_input: MoEFusedExpertsInput,
        quant_method=None,
    ):
        # Delegate immediately when the W4A8 small-M AIV path is inactive so
        # non-W4A8 callers (and AST-isolated unit tests) stay on MoECommMethod.
        if not getattr(fused_experts_input.quant, "use_w4a8_per_channel_gmm_swiglu", False):
            return super().fused_experts(fused_experts_input, quant_method=quant_method)

        if _can_use_small_m_w4a8_aiv_full_moe(self, fused_experts_input, quant_method):
            return _run_small_m_w4a8_aiv_full_moe(fused_experts_input, quant_method)

        if not (
            _SMALL_M_W4A8_AIV_GMM2_MAX_TOKENS > 0
            and _small_m_w4a8_aiv_common_ok(self, fused_experts_input, quant_method)
            and fused_experts_input.topk_ids.shape[0] <= _SMALL_M_W4A8_AIV_GMM2_MAX_TOKENS
        ):
            return super().fused_experts(fused_experts_input, quant_method=quant_method)

        return _run_small_m_w4a8_aiv_gmm2_only(self, fused_experts_input, quant_method)

    def _get_token_dispatcher(self):
        return TokenDispatcherWithAllGather(
            top_k=self.moe_config.experts_per_token,
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
        )

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAllGather(self.moe_config)


class MC2CommImpl(MoECommMethod):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_moe_distribute_dispatch` and `npu_moe_distribute_combine` are available.
    3. `enable_expert_parallel=False` is not supported.

    This implementation uses the MC2 communication method, which is optimized for
    Communication and Computation parallelism on Ascend devices.
    """

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithMC2()

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithMC2(self.moe_config)


class AlltoAllCommImpl(MoECommMethod):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_grouped_matmul` is available.

    This implementation uses all-to-all communication to exchange tokens
    between data parallel ranks before and after the MLP computation. It should
    have better performance than AllGatherCommImpl when DP size > 1.
    """

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithAll2AllV(
            top_k=self.moe_config.experts_per_token,
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
        )

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAll2All(self.moe_config)


class DeepGemmFusedMC2CommImpl(MC2CommImpl):
    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAll2All(self.moe_config)

    def prepare(self, hidden_states, router_logits, replace_allreduce=False, quant_type=QuantType.NONE):
        # The fused kernel dispatches the rank's own rows, including zero on an idle rank.
        return super().prepare(hidden_states, router_logits, replace_allreduce=True, quant_type=quant_type)

    def fused_experts(self, fused_experts_input: MoEFusedExpertsInput, quant_method=None):
        layer = cast(torch.nn.Module, fused_experts_input.layer)
        return layer._deepgemm_mega_moe.apply(
            layer, fused_experts_input.hidden_states, fused_experts_input.topk_weights, fused_experts_input.topk_ids
        )


class FusedMC2CommImpl(MC2CommImpl):
    """This implementation is for the scenarios listed below:
    1. `enable_expert_parallel=True`.
    2. `npu_moe_distribute_dispatch` and `npu_moe_distribute_combine` are available.
    3. `enable_expert_parallel=False` is not supported.

    This implementation uses the MC2 communication method, which is optimized for
    Communication and Computation parallelism on Ascend devices.
    """

    token_dispatcher: TokenDispatcherWithMC2

    def __init__(self, moe_config):
        super().__init__(moe_config)
        self._mega_moe_hccl_state_stale = False
        self.enable_fused_mc2 = get_ascend_config().enable_fused_mc2
        if self.enable_fused_mc2 == 1 and is_mega_moe_supported():
            self.mega_moe_symm_buffer = None
            self.get_symm_buffer_for_mega_moe, self.mega_moe = moe_utils.load_cann_mega_moe_ops()
            # TODO(ZT-AIA): Different CANN versions accept a different set of
            # shared-expert kwargs, so snapshot the installed signature and drop
            # the unsupported ones at call time. Remove this ABI filter (and
            # _mega_moe_supported_kwargs) once every supported CANN build
            # exposes these knobs (expected by end of November 2026).
            # Newer CANN adds shared-expert ABI knobs (shared_expert_quant_out_dtype,
            # shared_weight1_type/shared_weight2_type) that older operator builds
            # reject outright. Snapshot the accepted kwarg names once so the
            # forward path can filter the shared-expert payload per ABI.
            import inspect as _inspect

            self._mega_moe_supported_kwargs = frozenset(_inspect.signature(self.mega_moe).parameters)
            # Resolve the Python ABI once, before the first collective/capture.
            # The activation and its scalar parameters belong to FusedMoEConfig.
            self.mega_moe_activation_kwargs = moe_utils.select_mega_moe_activation_kwargs(
                self.mega_moe,
                activation=moe_config.activation,
                activation_clamp=moe_config.swiglu_limit if (moe_config.swiglu_limit or 0.0) > 0 else None,
                swiglu_alpha=1.0 if moe_config.swiglu_alpha is None else moe_config.swiglu_alpha,
                swiglu_beta=0.0 if moe_config.swiglu_beta is None else moe_config.swiglu_beta,
                situ_beta=moe_config.activation_situ_beta,
                situ_linear_beta=moe_config.activation_situ_linear_beta,
            )
        if self.enable_fused_mc2 == 1:
            self.expert_token_nums = torch.zeros([self.moe_config.num_local_experts], dtype=torch.int32, device="npu")
        else:
            self.expert_token_nums = None

        self.swiglu_limit = 0.0 if moe_config.swiglu_limit is None else moe_config.swiglu_limit
        self.swiglu_alpha = 1.0 if moe_config.swiglu_alpha is None else moe_config.swiglu_alpha
        self.swiglu_beta = 0.0 if moe_config.swiglu_beta is None else moe_config.swiglu_beta

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithMC2(fused_mc2=True)

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithMC2(self.moe_config)

    def prepare_hccl_teardown(self) -> bool:
        """Invalidate the MegaMoe context before its MC2 group is destroyed."""
        symm_buffer = getattr(self, "mega_moe_symm_buffer", None)
        if symm_buffer is None:
            return True

        if getattr(self, "_shared_mega_moe_buffer", None) is not None:
            self._mega_moe_hccl_state_stale = True
            return True

        context_manager = getattr(symm_buffer, "_ctx_manager", None)
        update_group = getattr(context_manager, "update_group", None)
        if not callable(update_group):
            raise RuntimeError(
                "The installed cann_ops_transformer MegaMoe context manager "
                "does not expose update_group(); refusing to tear down its HCCL group."
            )

        self._mega_moe_hccl_state_stale = True
        logger.info("Marked MegaMoe HCCL runtime context stale before MC2 group teardown.")
        return True

    def refresh_hccl_runtime_state(self) -> bool:
        """Rebind a stale MegaMoe context to the restored MC2 communicator."""
        shared_buffer = getattr(self, "_shared_mega_moe_buffer", None)
        if shared_buffer is not None:
            # Even an already-published rank must participate in a peer's retry.
            shared_buffer.restore(get_mc2_group())
            self._mega_moe_hccl_state_stale = False
            return True

        symm_buffer = getattr(self, "mega_moe_symm_buffer", None)
        if symm_buffer is None or not self._mega_moe_hccl_state_stale:
            return True

        device_group = get_mc2_group().device_group
        local_rank = torch.distributed.get_rank(group=device_group)
        backend = device_group._get_backend(torch.device("npu"))
        group_name = backend.get_hccl_comm_name(local_rank)
        context_manager = symm_buffer._ctx_manager

        # The context tensor was created under inference mode during model
        # initialization. CANN updates it in place, so preserve that mode here.
        with torch.inference_mode():
            context_manager.update_group(group_name, symm_buffer.context)
        symm_buffer.group = device_group
        symm_buffer.rank_id = local_rank
        symm_buffer.group_name = group_name
        symm_buffer.ep_world_size = torch.distributed.get_world_size(group=device_group)
        symm_buffer.ccl_buffer_size = context_manager.ccl_buffer_size
        torch.distributed.barrier(
            group=device_group,
            device_ids=[torch.npu.current_device()],
        )
        self._mega_moe_hccl_state_stale = False
        logger.info(
            "Refreshed MegaMoe HCCL runtime context after MC2 group restore: rank=%d, world_size=%d.",
            local_rank,
            symm_buffer.ep_world_size,
        )
        return True

    def _init_mega_moe_symm_buffer(
        self,
        dispatch_quant_mode: int = 0,
        dispatch_quant_out_dtype: torch.dtype | None = None,
        *,
        is_decode_only_node: bool,
    ):
        params = self.mega_moe_buffer_params(dispatch_quant_mode, dispatch_quant_out_dtype)
        mc2_group = get_mc2_group()
        # A5 has no MegaMoe rank mask and fault-tolerant scale-down is blocked.
        rank_mask_enabled = self.token_dispatcher.fault_tolerance_enabled and not is_950()
        if rank_mask_enabled and mc2_group.ranks != get_ep_group().ranks:
            raise ValueError("[FT] MegaMoe requires the EP and MC2 groups to have identical rank order.")
        buffer = self.get_symm_buffer_for_mega_moe(
            mc2_group.device_group,
            params.pop("num_experts"),
            params.pop("num_max_tokens_per_rank"),
            params.pop("num_topk"),
            **params,
        )
        if rank_mask_enabled:
            try:
                get_ep_all2all_manager().bind_mega_moe_buffer(buffer)
            except Exception:
                try:
                    buffer.destroy()
                except Exception:
                    logger.exception("Failed to release the MegaMoe buffer after fault-tolerance setup failed.")
                raise
        return buffer

    def mega_moe_buffer_params(self, dispatch_quant_mode, dispatch_quant_out_dtype):
        # FusedMC2CommImpl always builds a TokenDispatcherWithMC2 (see
        # setup_moe_comm_method), which is where global_bs / ep_world_size live.
        # Assert it so mypy resolves those attributes off the base dispatcher.
        assert isinstance(self.token_dispatcher, TokenDispatcherWithMC2)
        # The sym buffer is allocated by get_symm_buffer_for_mega_moe, a
        # collective handshake over the EP (mc2) group. Its shape params —
        # especially num_max_tokens_per_rank — MUST be identical on every EP
        # rank, otherwise ranks allocate mismatched buffers / at different
        # times and HCCL aborts (SUSPECT REMOTE ERROR 507057). So this value
        # must be derived ONLY from rank-invariant, compile-time config,
        # NEVER from the current forward's per-rank token count.
        if self.token_dispatcher.global_bs > 0:
            # global_bs = num_tokens_per_tp_rank * ep_world_size (compile-time).
            num_max_tokens_per_rank = max(
                1,
                int(self.token_dispatcher.global_bs // self.token_dispatcher.ep_world_size),
            )
        else:
            # num_tokens_per_tp_rank, set once in TokenDispatcherWithMC2.__init__
            # from scheduler/graph config — rank-invariant.
            rank_invariant_cap = getattr(self.token_dispatcher, "max_num_tokens_per_rank", 0)
            num_max_tokens_per_rank = max(1, int(rank_invariant_cap))
        num_topk = self.moe_config.experts_per_token
        num_experts = self.moe_config.num_experts
        expert_per_rank = max(1, num_experts // int(self.token_dispatcher.ep_world_size))
        absolute_safe_max_recv_token_num = max(
            1,
            num_max_tokens_per_rank * int(self.token_dispatcher.ep_world_size) * min(num_topk, expert_per_rank),
        )

        # 0 (default) lets the operator auto-compute the receive capacity with
        # the formula of absolute_safe_max_recv_token_num; a configured value
        # keeps the memory/performance tradeoff for prefill-heavy workloads.
        # Node roles do not matter: every node just forwards 0 or its config.
        configured_max_recv_token_num = get_ascend_config().mega_moe_max_tokens
        if configured_max_recv_token_num > 0:
            # absolute_safe_max_recv_token_num is the max value required by mega moe api
            max_recv_token_num = min(configured_max_recv_token_num, absolute_safe_max_recv_token_num)
            logger.warning_once(
                "MegaMoe symm buffer: max_recv_token_num is capped at %d from "
                "mega_moe_max_tokens=%d (reference value). If the actual "
                "per-rank received token count after dispatch exceeds this "
                "value, precision degradation will occur; the absolute safe "
                "upper bound is %d. Leave mega_moe_max_tokens unset (0) to "
                "let the operator auto-compute it (see the next info log for "
                "the resolved capacity).",
                max_recv_token_num,
                configured_max_recv_token_num,
                absolute_safe_max_recv_token_num,
            )
        else:
            max_recv_token_num = 0
        # Surface the effective receive capacity. When 0 is passed, the
        # operator auto-computes it with the exact formula of
        # absolute_safe_max_recv_token_num, so log that resolved value.
        logger.info(
            "CANN MegaMoe sym buffer max_recv_token_num=%d%s (num_max_tokens_per_rank=%d, ep_world_size=%d, "
            "num_topk=%d, expert_per_rank=%d).",
            max_recv_token_num if max_recv_token_num > 0 else absolute_safe_max_recv_token_num,
            "" if max_recv_token_num > 0 else " (auto-computed by the operator)",
            num_max_tokens_per_rank,
            int(self.token_dispatcher.ep_world_size),
            num_topk,
            expert_per_rank,
        )

        logger.info(
            "CANN MegaMoe sym-buffer alloc (must match across all EP ranks): ep_rank=%s ep_world=%s global_bs=%s",
            getattr(self.token_dispatcher, "ep_rank_id", "?"),
            getattr(self.token_dispatcher, "ep_world_size", "?"),
            self.token_dispatcher.global_bs,
        )

        return dict(
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=self.moe_config.hidden_dim,
            # Per the operator's contract, intermediate_hidden is the
            # post-activation width (half of the l1 output width). The
            # intermediate_size_per_partition is exactly that: gate and up
            # each take half of the 2x-intermediate l1 output. Passing 2x
            # over-reserves the GMM1 segment of the symm buffer.
            intermediate_hidden=self.moe_config.intermediate_size_per_partition,
            max_recv_token_num=max_recv_token_num,
            dispatch_quant_mode=dispatch_quant_mode,
            dispatch_quant_out_dtype=dispatch_quant_out_dtype,
        )

    def _apply_cann_mega_moe(
        self,
        fused_experts_input: MoEFusedExpertsInput,
        weights,
        is_decode_only_node: bool = False,
    ):
        # TokenDispatcherWithMC2 carries global_bs (used below for the mc2_mask
        # branch); assert the subtype so mypy resolves it off the base class.
        assert isinstance(self.token_dispatcher, TokenDispatcherWithMC2)
        num_tokens = fused_experts_input.hidden_states.shape[0]
        num_max_tokens = self.token_dispatcher.max_num_tokens_per_rank
        if num_tokens > num_max_tokens:
            raise ValueError(
                f"MegaMoe received {num_tokens} tokens per rank, but its symmetric buffer "
                f"was allocated for at most {num_max_tokens}. Increase max_num_batched_tokens "
                "or disable fused MC2."
            )

        def to_list(x):
            return x if isinstance(x, list) else [x]

        weight1 = to_list(weights.w1)
        weight2 = to_list(weights.w2)
        # A8W4-INT MegaMoe reads N from weight1.storageShape.lastDim treated as int8 (N = lastDim*2)
        # and checks weight2.dim0 == N/2, so the weights MUST be int8-shaped (two int4 per byte), NOT
        # the eight-int4-per-int32 packing (that makes the op read N four times too small and fail
        # CheckWeight2Input). The op prototype also REQUIRES FRACTAL_NZ per expert. The W4A8 quant
        # method therefore builds per-expert int8 + FRACTAL_NZ lists (cann_mega_moe_*_weight_list) and
        # they are passed through as-is here. W8A8 weights are already int8 + FRACTAL_NZ, also as-is.
        weight_scales1 = weights.w1_scale
        weight_scales2 = weights.w2_scale
        dispatch_quant_mode, dispatch_quant_out_dtype, weight_type = moe_utils._get_cann_mega_moe_quant_settings(
            fused_experts_input.quant.quant_type
        )

        if self.mega_moe_symm_buffer is None:
            self.mega_moe_symm_buffer = self._init_mega_moe_symm_buffer(
                dispatch_quant_mode,
                dispatch_quant_out_dtype,
                is_decode_only_node=is_decode_only_node,
            )
        else:
            self.mega_moe_symm_buffer.dispatch_quant_mode = dispatch_quant_mode
            self.mega_moe_symm_buffer.dispatch_quant_out_dtype = dispatch_quant_out_dtype

        x_active_mask = None
        # Ascend 950 (A5) MegaMoe only support a null x_active_mask, and it
        # must be passed as None. But on A2/A3 it must be valid.
        if get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
            x_active_mask = None
        else:
            if self.token_dispatcher.global_bs == 0 and fused_experts_input.routing.mc2_mask is not None:
                # mc2_mask comes from the reserved bool buffer in
                # ascend_forward_context.set_mc2_mask. MegaMoe wants int8 as
                # the per-token active mask, so cast only when the dtype does
                # not already match — saves the kernel launch when an upstream
                # change ever flips the reserved buffer to int8.
                raw_mask = fused_experts_input.routing.mc2_mask
                if raw_mask.dtype == torch.int8:
                    x_active_mask = raw_mask.contiguous()
                else:
                    x_active_mask = raw_mask.to(torch.int8).contiguous()
        # A8W4-INT precision-compensation biases B1/B2 (l1_bias/l2_bias).
        l1_bias = weights.w1_scale_bias
        l2_bias = weights.w2_scale_bias
        # Quant methods supply the routed layer, whose activation was bound at
        # initialization. The shared communicator may belong to a later layer.
        layer = cast(torch.nn.Module, fused_experts_input.layer)
        activation_kwargs = getattr(layer, "mega_moe_activation_kwargs", None)
        if activation_kwargs is None:
            activation_kwargs = getattr(self, "mega_moe_activation_kwargs", {}) or {}

        # Shared experts fused into the MegaMoe operator (A5 MXFP and A3 INT8):
        # their GMM1 + activation + GMM2 runs inside the kernel on the local
        # tokens, so no Dispatch/Combine traffic is involved. The caller skips
        # the separate shared-expert forward when this payload is present.
        shared_kwargs: dict = {}
        # Live payload installed by AscendMoERunner; its fields are filled in
        # when the shared linears finish loading.
        shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None)
        if weights.shared_w1 is not None:
            # The shared expert may be quantized differently from the routed
            # experts (W4A4C8: MXFP4 routed + MXFP8 shared). The quant settings
            # below live in the same payload as the fused shared weights, so no
            # fallback mirroring of the routed activation dtype is needed here.
            shared_kwargs = dict(
                shared_l1_weights=weights.shared_w1,
                shared_l2_weights=weights.shared_w2,
                shared_l1_weights_sf=weights.shared_w1_scale,
                shared_l2_weights_sf=weights.shared_w2_scale,
                shared_expert_quant_out_dtype=getattr(shared_fusion, "quant_out_dtype", None),
            )
            # Mixed quantization: declare the shared weight dtype explicitly,
            # otherwise the operator inherits the routed weight type for the
            # shared descriptors and resolves the wrong shared GMM mode. The
            # payload carries the descriptor family resolved from the shared
            # linear's own quant type when its weights were rebuilt.
            shared_weight_type = getattr(shared_fusion, "weight_type", None)
            if shared_weight_type is not None:
                shared_kwargs["shared_weight1_type"] = shared_weight_type
                shared_kwargs["shared_weight2_type"] = shared_weight_type
        # Older CANN MegaMoe ABI lacks the shared-quant-out-dtype /
        # shared-weight-type knobs; dropping them is safe on such builds
        # because the operator infers the shared GMM mode from the shared
        # weight dtypes themselves.
        # TODO(ZT-AIA): This ABI filter is retired together with
        # _mega_moe_supported_kwargs once all CANN builds accept the knobs
        # (expected by end of November 2026).
        dropped = [k for k in shared_kwargs if k not in self._mega_moe_supported_kwargs]
        if dropped:
            # warning_once caches on *args (must be hashable); format up front.
            logger.warning_once(
                "CANN MegaMoe op does not accept shared-expert knobs %s; skipping them.",
                ",".join(sorted(dropped)),
            )
            shared_kwargs = {k: v for k, v in shared_kwargs.items() if k in self._mega_moe_supported_kwargs}

        topk_weights = fused_experts_input.topk_weights.to(torch.float32)
        if weights.shared_w1 is not None:
            # When the shared expert runs inside MegaMoe, the operator output
            # contains routed + shared combined. The runner's output-side
            # routed_scaling_factor would scale the shared contribution too,
            # so the factor has to be on the topk weights before the call.
            # Normally the runner hands it to the router's gating kernel
            # (``npu_moe_gating_top_k(routed_scaling_factor=...)``) and leaves
            # ``ascend_megamoe_fold_scale`` at 1.0, so no multiply is emitted
            # here. This block is the fallback for routers without a
            # gating-kernel factor, where the runner leaves the real value on
            # the layer instead. With apply_routed_scale_to_output=True (e.g.
            # GLM MoE models on NPU) the router and the routed-experts layer
            # both hold 1.0 and only the runner keeps the real value.
            routed_scaling_factor = getattr(layer, "ascend_megamoe_fold_scale", None)
            if routed_scaling_factor is None:
                routed_scaling_factor = getattr(layer, "routed_scaling_factor", None)
            if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
                topk_weights = topk_weights * routed_scaling_factor
        out, expert_tokens = self.mega_moe(
            fused_experts_input.hidden_states,
            fused_experts_input.topk_ids.to(torch.int32),
            topk_weights,
            weight1,
            weight2,
            self.mega_moe_symm_buffer,
            l1_weights_sf=weight_scales1,
            l2_weights_sf=weight_scales2,
            l1_bias=l1_bias,
            l2_bias=l2_bias,
            x_active_mask=x_active_mask,
            weight1_type=weight_type,
            weight2_type=weight_type,
            **shared_kwargs,
            **activation_kwargs,
        )
        # NOTE: self.expert_token_nums is only used by the
        # mega_moe path (enable_fused_mc2 == 1) as a
        # pre-allocated in/out buffer. The MegaMoe op returns a fresh
        # expert_tokens tensor that is consumed by the caller via the
        # return value, so there is nothing to keep on the instance.
        return out, expert_tokens

    def fused_experts(
        self,
        fused_experts_input: MoEFusedExpertsInput,
        quant_method=None,
    ):
        if quant_method is not None:
            weights = quant_method.get_fused_mc2_weights(fused_experts_input.layer)
        else:
            # Backward-compatible fallback for legacy callers that still build
            # the weight payload through build_fused_experts_input.
            weights = fused_experts_input.weights

        assert isinstance(self.token_dispatcher, TokenDispatcherWithMC2), (
            "token_dispatcher must be an instance of TokenDispatcherWithMC2."
        )

        expert_tokens = None
        if self.enable_fused_mc2 == 1:
            if _EXTRA_CTX.use_mega_moe:
                out, expert_tokens = self._apply_cann_mega_moe(
                    fused_experts_input, weights, is_decode_only_node=_EXTRA_CTX.is_decode_only_node
                )
            else:
                assert not (weights.w1_scale_bias is None or weights.w2_scale_bias is None), (
                    "w1_scale_bias and w2_scale_bias cannot be None when enable_fused_mc2=1."
                )

                out = torch.empty_like(fused_experts_input.hidden_states)
                # The plain-MC2 dispatch_ffn_combine kernel has no auto mode:
                # keep its historical fixed output capacity. It must NOT read
                # mega_moe_max_tokens, whose 0 now means "operator
                # auto-compute" for the MegaMoe symm buffer only.
                max_output_size = 65536
                torch.ops._C_ascend.dispatch_ffn_combine(  # type: ignore
                    x=fused_experts_input.hidden_states,
                    weight1=weights.w1,
                    weight2=weights.w2,
                    expert_idx=fused_experts_input.topk_ids,
                    scale1=weights.w1_scale,
                    scale2=weights.w2_scale,
                    bias1=weights.w1_scale_bias,
                    bias2=weights.w2_scale_bias,
                    probs=fused_experts_input.topk_weights.to(torch.float32),
                    group=self.token_dispatcher.moe_all_to_all_group_name,
                    max_output_size=max_output_size,
                    swiglu_limit=self.swiglu_limit,
                    world_size=self.token_dispatcher.ep_world_size,
                    x_active_mask=fused_experts_input.routing.mc2_mask,
                    out=out,
                    expert_token_nums=self.expert_token_nums,
                )
                expert_tokens = self.expert_token_nums
        else:
            raise ValueError(f"Wrong value of {self.enable_fused_mc2=}")
        return FusedExpertsResult(
            routed_out=out,
            expert_tokens=expert_tokens,
        )
