# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024; NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
# Copyright 2023 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
from abc import ABC, abstractmethod
from typing import Generic

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.parallel_state import get_ep_group
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_mc2_tokens_capacity, get_standard_mc2_capacity
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.lora.fused_moe import (
    all2all_lora_indices,
    has_lora,
    postprocess_lora_indices,
    preprocess_lora_indices,
)
from vllm_ascend.lora.moe_dp import lora_ids_to_slots, lora_slots_to_ids
from vllm_ascend.lora.quant_moe import validate_quant_moe_lora_activation_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    MoEAllToAllCombineMetadata,
    MoEDeviceAllToAllCombineMetadata,
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
    TMoECombineMetadata,
)
from vllm_ascend.ops.fused_moe.device_counts import counts_and_offsets, expert_permutation, receive_capacity
from vllm_ascend.ops.fused_moe.moe_utils import async_all_to_all, gather_from_sequence_parallel_region
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg, get_dynamic_mx_quant_scale_alg
from vllm_ascend.utils import requires_lmhead_dp_sync, should_skip_allreduce_across_dp_group

EXPERT_TOKEN_NUMS_TYPE_CUMSUM = 0
EXPERT_TOKEN_NUMS_TYPE_COUNT = 1


def _get_expert_token_nums_type(token_dispatch_input: MoETokenDispatchInput) -> int:
    # grouped_matmul_swiglu_quant_v2 consumes per-expert counts; existing
    # MC2 grouped-matmul paths consume prefix sums.
    if token_dispatch_input.quant.use_w4a8_per_channel_gmm_swiglu:
        return EXPERT_TOKEN_NUMS_TYPE_COUNT
    return EXPERT_TOKEN_NUMS_TYPE_CUMSUM


class MoETokenDispatcher(ABC, Generic[TMoECombineMetadata]):
    def __init__(self, **kwargs) -> None:
        """
        Initialize the MoE Token Dispatcher.
        """
        self.top_k = kwargs.get("top_k", 0)
        self.num_experts = kwargs.get("num_experts", 0)
        self.lora_context = None

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context

    @property
    def ep_group(self):
        """Get expert model parallel group."""
        return get_ep_group().device_group

    @property
    def ep_rank(self):
        return get_ep_group().rank_in_group

    @property
    def ep_size(self):
        return get_ep_group().world_size

    @abstractmethod
    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ) -> MoETokenDispatchOutput[TMoECombineMetadata]:
        raise NotImplementedError("Dispatch function not implemented.")

    @abstractmethod
    def token_combine(
        self,
        hidden_states: torch.Tensor,
        combine_metadata: TMoECombineMetadata,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Combine function not implemented.")


class TokenDispatcherWithMC2(MoETokenDispatcher[MoEMC2CombineMetadata]):
    def __init__(self, *, fused_mc2: bool = False, **kwargs):
        super().__init__(**kwargs)
        device_group = get_mc2_group().device_group
        # TODO: Try local_rank = ep_group.rank_in_group
        local_rank = torch.distributed.get_rank(group=device_group)
        backend = device_group._get_backend(torch.device("npu"))
        self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)
        self.ep_rank_id = get_mc2_group().rank_in_group
        self.ep_world_size = get_mc2_group().world_size
        profile = get_current_hardware_profile()
        self.need_extra_args = profile.supports(HardwareCapability.MOE_DISPATCH_EXTRA_ARGS)
        self.need_shared_expert_args = profile.supports(HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS)
        self.mc2_comm_alg = get_ascend_config().get_mc2_comm_alg()

        # When enable hierarchical communication or A5 case, param `expert_scales` need to be passed in.
        self.need_expert_scale = self.mc2_comm_alg == "hierarchy"

        # Here we need to calculate the global_bs = max_bs_per_rank * ep_world_size to execute
        # dispatch & combine operators with different input num_tokens per rank.
        vllm_config = get_current_vllm_config()
        self.dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        mc2_tokens_capacity = get_mc2_tokens_capacity() if fused_mc2 else get_standard_mc2_capacity(tp_size)
        num_tokens_per_tp_rank = mc2_tokens_capacity // tp_size
        # Surface the per-rank capacity for CANN MegaMoe's get_symm_buffer
        # sizing (used by FusedMC2CommImpl._get_cann_symm_buffer). Without
        # this, MegaMoe falls back to hidden_states.shape[0] which jitters
        # under eager mode and forces sym-buffer rebuilds every step.
        self.max_num_tokens_per_rank = num_tokens_per_tp_rank
        _max_global_bs = num_tokens_per_tp_rank * self.ep_world_size

        # When allreduce across DP is not skipped, tokens are uniform across ranks:
        # use global_bs=0 (uniform mode) and pass mc2_mask.
        # When allreduce is skipped, tokens may differ per rank:
        # use the real global_bs and do NOT pass mc2_mask.
        # Keep the MC2 mode and masks aligned with the V2 runner's LMHead override.
        # TODO: Merge the requires_lmhead_dp_sync interface into
        # should_skip_allreduce_across_dp_group in a future refactor.
        skip_dp_sync = should_skip_allreduce_across_dp_group(vllm_config) and not requires_lmhead_dp_sync(vllm_config)
        self.global_bs = _max_global_bs if skip_dp_sync else 0

        # Fault tolerance: the dead-rank mask is passed to the MC2 operators
        # as an explicit elastic_info tensor on every call; dead ranks are
        # excluded purely via elastic_info.
        self.fault_tolerance_enabled = vllm_config.parallel_config.enable_fault_tolerance

    def refresh_hccl_group(self) -> None:
        """Refresh MC2 communicator metadata after HCCL groups are recreated."""
        device_group = get_mc2_group().device_group
        local_rank = torch.distributed.get_rank(group=device_group)
        backend = device_group._get_backend(torch.device("npu"))
        self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)

    def get_dispatch_mc2_kwargs(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ):
        hidden_states = token_dispatch_input.hidden_states
        topk_weights = token_dispatch_input.topk_weights
        topk_ids = token_dispatch_input.topk_ids
        expert_map = token_dispatch_input.routing.expert_map
        global_redundant_expert_num = token_dispatch_input.routing.global_redundant_expert_num
        comm_quant_mode = token_dispatch_input.quant.comm_quant_mode

        assert expert_map is not None, "expert_map is required for MC2 token dispatch."
        # NOTE: quant_mode differs by quant feature:
        # - Legacy int communication quantization uses quant_mode=2.
        # - A5 MXFP communication uses quant_mode=4.
        if comm_quant_mode is not None:
            quant_mode = comm_quant_mode
        elif token_dispatch_input.quant.dispatch_with_quant:
            quant_mode = 4 if self.need_shared_expert_args and token_dispatch_input.quant.is_mxfp else 2
        else:
            quant_mode = 0
        self.moe_expert_num = len(expert_map) + global_redundant_expert_num
        expert_token_nums_type = _get_expert_token_nums_type(token_dispatch_input)
        kwargs_mc2 = {
            "x": hidden_states,
            "expert_ids": topk_ids,
            "expert_shard_type": 0,
            "shared_expert_rank_num": 0,
            "moe_expert_num": self.moe_expert_num,
            "global_bs": self.global_bs,
            "expert_token_nums_type": expert_token_nums_type,
        }
        if self.fault_tolerance_enabled:
            kwargs_mc2["elastic_info"] = get_ep_all2all_manager().get_elastic_info()
        if self.global_bs == 0:
            kwargs_mc2["x_active_mask"] = token_dispatch_input.routing.mc2_mask

        stage1_kwargs = {
            "scales": None,
            "quant_mode": quant_mode,
            "group_ep": self.moe_all_to_all_group_name,
            "ep_world_size": self.ep_world_size,
            "ep_rank_id": self.ep_rank_id,
            "comm_alg": self.mc2_comm_alg,
        }
        if self.need_extra_args:
            stage1_kwargs.update(
                {
                    "group_tp": self.moe_all_to_all_group_name,
                    "tp_world_size": 1,
                    "tp_rank_id": 0,
                }
            )
        # Only dispatch-enabled MXFP paths pass y_dtype through MC2.
        if (
            self.need_shared_expert_args
            and (token_dispatch_input.quant.is_mxfp or token_dispatch_input.quant.is_fp8)
            and token_dispatch_input.quant.dispatch_with_quant
        ):
            y_dtype = torch.float8_e4m3fn
            if (
                token_dispatch_input.quant.mxfp is not None
                and token_dispatch_input.quant.mxfp.act_quant_type is not None
            ):
                y_dtype = token_dispatch_input.quant.mxfp.act_quant_type
            stage1_kwargs.update({"tp_world_size": 1, "tp_rank_id": 0, "y_dtype": y_dtype})
        if self.need_expert_scale:
            stage1_kwargs.update(
                {
                    "expert_scales": topk_weights.to(torch.float32),
                }
            )

        kwargs_mc2.update(stage1_kwargs)
        if (
            quant_mode == 4
            and token_dispatch_input.quant.quant_type == QuantType.W8A8MXFP
            and self.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.CEIL
        ):
            quantized, scales = torch_npu.npu_dynamic_mx_quant(
                hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=self.dynamic_mx_quant_scale_alg
            )
            kwargs_mc2.update(
                x=quantized,
                scales=scales.reshape(scales.shape[0], -1).view(torch.float8_e8m0fnu),
                quant_mode=0,
            )
        return kwargs_mc2

    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ):
        kwargs_mc2 = self.get_dispatch_mc2_kwargs(token_dispatch_input)
        output = torch_npu.npu_moe_distribute_dispatch_v2(**kwargs_mc2)
        # comm_stream.wait_stream(torch.npu.current_stream())
        (
            expand_x,
            dynamic_scale,
            assist_info_for_combine,
            expert_token_nums,
            ep_recv_counts,
            tp_recv_counts,
            expand_scales,
        ) = output[0:7]

        group_list_type = kwargs_mc2["expert_token_nums_type"]
        return MoETokenDispatchOutput(
            hidden_states=expand_x,
            dynamic_scale=dynamic_scale,
            group_list=expert_token_nums,
            group_list_type=group_list_type,
            combine_metadata=MoEMC2CombineMetadata(
                topk_ids=token_dispatch_input.topk_ids,
                topk_weights=token_dispatch_input.topk_weights,
                expert_map=token_dispatch_input.routing.expert_map,
                ep_recv_counts=ep_recv_counts,
                tp_recv_counts=tp_recv_counts,
                assist_info_for_combine=assist_info_for_combine,
                expand_scales=expand_scales,
                quant=token_dispatch_input.quant,
                mc2_mask=token_dispatch_input.routing.mc2_mask if self.global_bs == 0 else None,
            ),
        )

    def get_combine_mc_kwargs(self, hidden_states: torch.Tensor, combine_metadata: MoEMC2CombineMetadata):
        expert_map = combine_metadata.expert_map
        topk_ids = combine_metadata.topk_ids
        topk_weights = combine_metadata.topk_weights
        ep_recv_counts = combine_metadata.ep_recv_counts
        tp_recv_counts = combine_metadata.tp_recv_counts
        assist_info_for_combine = combine_metadata.assist_info_for_combine
        expand_scales = combine_metadata.expand_scales
        quant_type = combine_metadata.quant.quant_type
        comm_quant_mode = combine_metadata.quant.comm_quant_mode

        assert expert_map is not None
        # NOTE: quant_mode differs by quant features:
        # - additional_config.combine_quant_mode, when non-zero, forces quant_mode
        #   to that value regardless of quant_type
        # - A5 MXFP communication uses quant_mode=4 only for W8A8MXFP currently.
        combine_quant_mode = get_ascend_config().combine_quant_mode
        if combine_quant_mode:
            quant_mode = combine_quant_mode
        elif comm_quant_mode is not None:
            quant_mode = comm_quant_mode
        elif quant_type == QuantType.W8A8MXFP:
            # The down projection already produces BF16. Avoid an additional
            # lossy communication quantizer for models using ceil MX scales.
            quant_mode = 0 if self.dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.CEIL else 4
        else:
            quant_mode = 0
        kwargs_mc2 = {
            "expand_x": hidden_states,
            "expert_ids": topk_ids,
            "expert_scales": topk_weights.to(torch.float32),
            "expert_shard_type": 0,
            "shared_expert_rank_num": 0,
            "moe_expert_num": self.moe_expert_num,
            "global_bs": self.global_bs,
        }
        if self.fault_tolerance_enabled:
            # The combine's alltoallv spans the same EP group and must
            # exclude dead ranks with the identical elastic_info tensor.
            kwargs_mc2["elastic_info"] = get_ep_all2all_manager().get_elastic_info()
        if self.global_bs == 0:
            kwargs_mc2["x_active_mask"] = combine_metadata.mc2_mask

        if combine_metadata.quant.dispatch_with_quant:
            tp_recv_counts = torch.empty(1, dtype=torch.int32, device=hidden_states.device)

        stage3_kwargs = {
            "ep_send_counts": ep_recv_counts,
            "group_ep": self.moe_all_to_all_group_name,
            "ep_world_size": self.ep_world_size,
            "ep_rank_id": self.ep_rank_id,
            "expand_scales": expand_scales,
            "comm_quant_mode": quant_mode,
            "comm_alg": self.mc2_comm_alg,
            "assist_info_for_combine": assist_info_for_combine,
        }

        if self.need_extra_args:
            stage3_kwargs.update(
                {
                    "tp_send_counts": tp_recv_counts,
                    "group_tp": self.moe_all_to_all_group_name,
                    "tp_world_size": 1,
                    "tp_rank_id": 0,
                }
            )

        kwargs_mc2.update(stage3_kwargs)
        return kwargs_mc2

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        assert bias is None, "Bias is not supported in MoEAlltoAllvTokenDispatcher."

        kwargs_mc2 = self.get_combine_mc_kwargs(hidden_states, combine_metadata)
        combined_output = torch_npu.npu_moe_distribute_combine_v2(**kwargs_mc2)

        return combined_output


class TokenDispatcherWithAllGather(MoETokenDispatcher[MoEAllGatherCombineMetadata]):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_num_tokens = kwargs.get("max_num_tokens")
        num_experts_local = kwargs.get("num_local_experts", 0)
        self.num_experts_local = (
            num_experts_local.item() if torch.is_tensor(num_experts_local) else int(num_experts_local)
        )

    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ):
        quant_type = token_dispatch_input.quant.quant_type
        dynamic_scale = token_dispatch_input.routing.pertoken_scale
        unquantized_mxfp4_dispatch = quant_type == QuantType.W4A4MXFP and dynamic_scale is None
        # Without prepare-stage scales, MXFP4 stays unquantized in dispatch and
        # is quantized again inside the MLP path.
        with_quant = token_dispatch_input.quant.dispatch_with_quant and quant_type != QuantType.W8A8FP
        with_quant = with_quant and not unquantized_mxfp4_dispatch
        if has_lora(self.lora_context) and token_dispatch_input.quant.is_quant:
            validate_quant_moe_lora_activation_input(
                quant_type=quant_type,
                hidden_states=token_dispatch_input.hidden_states,
                dynamic_scale=dynamic_scale,
            )
            with_quant = False
        is_mxfp = token_dispatch_input.quant.is_mxfp
        hidden_states = token_dispatch_input.hidden_states
        topk_weights = token_dispatch_input.topk_weights
        topk_ids = token_dispatch_input.topk_ids
        expert_map = token_dispatch_input.routing.expert_map
        act_quant_type = (
            token_dispatch_input.quant.mxfp.act_quant_type
            if token_dispatch_input.quant.mxfp is not None and not unquantized_mxfp4_dispatch
            else None
        )
        global_redundant_expert_num = token_dispatch_input.routing.global_redundant_expert_num
        restore_shape = hidden_states.shape
        num_tokens = hidden_states.shape[:-1].numel()
        apply_router_weight_on_input = token_dispatch_input.routing.apply_router_weight_on_input
        if apply_router_weight_on_input:
            assert topk_weights.dim() == 2, "`topk_weights` should be in shape (num_tokens, topk)"
            _, topk = topk_weights.shape
            assert topk == 1, "Only support topk=1 when `apply_router_weight_on_input` is True"
            hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
        if (
            with_quant
            and dynamic_scale is None
            and quant_type == QuantType.W8A8MXFP
            and get_dynamic_mx_quant_scale_alg() == DynamicMXQuantScaleAlg.CEIL
        ):
            # init_routing's fused quantizer does not expose scale_alg.
            hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
                hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.CEIL
            )
        # Fuse the first dynamic quant of moe_mlp into initrouting when
        # dispatch_with_quant is on but got a None dynamic_scale.
        if with_quant and dynamic_scale is None:
            if quant_type == QuantType.W4A4MXFP:
                quant_mode = 9
            else:
                quant_mode = 3 if is_mxfp else 1
        else:
            quant_mode = -1

        if expert_map is not None:
            global_num_experts = len(expert_map) + global_redundant_expert_num
            mask = expert_map[topk_ids] != -1
            topk_weights = topk_weights * mask
            first_expert_idx = get_ep_group().rank_in_group * self.num_experts_local
            last_expert_idx = first_expert_idx + self.num_experts_local
        else:
            first_expert_idx = 0
            last_expert_idx = self.num_experts_local
            global_num_experts = self.num_experts_local
        sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = DeviceOperator.npu_moe_init_routing(
            hidden_states,
            topk_ids,
            scale=dynamic_scale,
            active_num=num_tokens * self.top_k,
            expert_num=global_num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[first_expert_idx, last_expert_idx],
            quant_mode=quant_mode,
            act_quant_type=act_quant_type,
        )
        expert_tokens = expert_tokens.to(torch.int64)
        group_list_type = 1  # `count` mode

        return MoETokenDispatchOutput(
            hidden_states=sorted_hidden_states,
            dynamic_scale=dynamic_scale if with_quant else None,
            group_list=expert_tokens,
            group_list_type=group_list_type,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=topk_weights,
                expanded_row_idx=expanded_row_idx,
                restore_shape=restore_shape,
            ),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
            permuted_tokens=hidden_states,
            sorted_indices=combine_metadata.expanded_row_idx,
            probs=combine_metadata.topk_weights.to(hidden_states.dtype),
        )
        if len(combine_metadata.restore_shape) == 3:
            final_hidden_states = final_hidden_states.view(combine_metadata.restore_shape)

        # these values are no longer used, so they need to be set to None for memory release.
        return final_hidden_states


class TokenDispatcherWithAll2AllV(MoETokenDispatcher[MoEAllToAllCombineMetadata]):
    """
    The implementation of the AlltoAll-based token dispatcher, which handles token
    dispatching on the sequence level instead of token level. The core of this implementation
    lies in each device dispatching on the entire sequence, with the hidden state being partitioned.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_local_experts = kwargs.get("num_local_experts", 0)
        self._input_splits_staging: torch.Tensor | None = None
        self._output_splits_staging: torch.Tensor | None = None
        self._splits_copy_done: torch.npu.Event | None = None

        assert self.num_local_experts > 0, "Expected at least one expert"
        if self.num_local_experts > 1:
            self.expert_ids_per_ep_rank = torch.tensor(
                [i % self.num_local_experts for i in range(self.num_experts)],
                dtype=torch.int32,
                device=torch.npu.current_device(),
            )

        local_expert_indices_offset = self.ep_rank * self.num_local_experts

        self.local_expert_indices = [local_expert_indices_offset + i for i in range(self.num_local_experts)]
        assert len(self.local_expert_indices) == self.num_local_experts, "Invalid local expert indices"
        for i in range(len(self.local_expert_indices) - 1):
            assert self.local_expert_indices[i] == self.local_expert_indices[i + 1] - 1, (
                "local_expert_indices must be continuous"
            )

        # TODO: Try local_rank = ep_group.rank_in_group
        local_rank = torch.distributed.get_rank(group=self.ep_group)
        backend = self.ep_group._get_backend(torch.device("npu"))
        self.moe_all_to_all_group_name = backend.get_hccl_comm_name(local_rank)

    def _get_split_copy_state(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.npu.Event]:
        if (
            self._input_splits_staging is None
            or self._output_splits_staging is None
            or self._input_splits_staging.dtype != dtype
        ):
            # A pageable destination makes Tensor.copy_(non_blocking=True)
            # effectively synchronous. Reuse pinned staging buffers so both
            # split copies are true async D2H transfers.
            self._input_splits_staging = torch.empty(
                self.ep_size,
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            )
            self._output_splits_staging = torch.empty(
                self.ep_size,
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            )
            self._splits_copy_done = torch.npu.Event()
        assert self._input_splits_staging is not None
        assert self._output_splits_staging is not None
        assert self._splits_copy_done is not None
        return self._input_splits_staging, self._output_splits_staging, self._splits_copy_done

    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ):
        use_mxfp_quant = token_dispatch_input.quant.is_mxfp
        with_quant = token_dispatch_input.quant.dispatch_with_quant
        if has_lora(self.lora_context) and token_dispatch_input.quant.is_quant:
            validate_quant_moe_lora_activation_input(
                quant_type=token_dispatch_input.quant.quant_type,
                hidden_states=token_dispatch_input.hidden_states,
                dynamic_scale=token_dispatch_input.routing.pertoken_scale,
            )
            # LoRA A requires the original BF16/FP16 activations. The W8A8
            # LoRA backend performs dynamic quantization immediately before
            # each local expert GMM, after the AlltoAll exchange.
            with_quant = False
        dst_type = token_dispatch_input.quant.get_dst_type
        hidden_states = token_dispatch_input.hidden_states
        topk_weights = token_dispatch_input.topk_weights
        topk_ids = token_dispatch_input.topk_ids

        (
            permutated_local_input_tokens,
            reversed_local_input_permutation_mapping,
            tokens_per_expert,
            input_splits,
            output_splits,
            global_input_tokens_local_experts_indices,
            hidden_shape,
            hidden_shape_before_permute,
        ) = self._dispatch_preprocess(hidden_states, topk_ids)

        dynamic_scale_after_all2all = None
        if with_quant:
            permutated_local_input_tokens, dynamic_scale = DeviceOperator.npu_dynamic_quant(
                permutated_local_input_tokens, act_quant_type=dst_type, use_mxfp_quant=use_mxfp_quant
            )
            _, dynamic_scale_after_all2all, permute2_ep_all_to_all_handle = async_all_to_all(
                dynamic_scale, output_splits, input_splits, self.ep_group
            )
            permute2_ep_all_to_all_handle.wait()
            dynamic_scale.untyped_storage().resize_(0)

        _, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(
            permutated_local_input_tokens, output_splits, input_splits, self.ep_group
        )
        permute1_ep_all_to_all_handle.wait()
        permutated_local_input_tokens.untyped_storage().resize_(0)

        if self.lora_context is not None:
            all2all_lora_indices(
                self.lora_context,
                output_splits=output_splits,
                input_splits=input_splits,
                ep_group=self.ep_group,
            )

        # Postprocess
        global_input_tokens, dynamic_scale_final, reversed_global_input_permutation_mapping = (
            self._dispatch_postprocess(
                global_input_tokens,
                dynamic_scale_after_all2all,
                global_input_tokens_local_experts_indices,
                with_quant,
                dst_type,
            )
        )

        return MoETokenDispatchOutput(
            hidden_states=global_input_tokens,
            dynamic_scale=dynamic_scale_final,
            group_list=tokens_per_expert,
            group_list_type=1,
            combine_metadata=MoEAllToAllCombineMetadata(
                input_splits=input_splits,
                output_splits=output_splits,
                topk_weights=topk_weights,
                reversed_local_input_permutation_mapping=reversed_local_input_permutation_mapping,
                reversed_global_input_permutation_mapping=reversed_global_input_permutation_mapping,
                hidden_shape=hidden_shape,
                hidden_shape_before_permute=hidden_shape_before_permute,
            ),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        assert bias is None, "Bias is not supported in MoEAlltoAllvTokenDispatcher."

        # 1. Preprocess using metadata
        hidden_states = self._combine_preprocess(hidden_states, combine_metadata)

        # 2. AllToAll
        _, permutated_local_input_tokens, handle = async_all_to_all(
            hidden_states,
            combine_metadata.input_splits,
            combine_metadata.output_splits,
            self.ep_group,
        )
        handle.wait()
        hidden_states.untyped_storage().resize_(0)

        # 3. Postprocess using metadata
        output = self._combine_postprocess(permutated_local_input_tokens, combine_metadata)

        return output

    def _dispatch_preprocess(self, hidden_states, topk_ids):
        hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        (
            tokens_per_expert,
            input_splits_cpu,
            output_splits_cpu,
            num_global_tokens_per_local_expert,
            splits_copy_done,
            num_out_tokens,
        ) = self._preprocess(topk_ids)
        hidden_shape_before_permute = hidden_states.shape

        # The first permute only depends on host-known shapes. Enqueue it
        # before waiting for the split D2H copies so the device stays busy.
        permutated_local_input_tokens, reversed_local_input_permutation_mapping = torch_npu.npu_moe_token_permute(
            tokens=hidden_states,
            indices=topk_ids,
            num_out_tokens=num_out_tokens,
        )

        if self.lora_context is not None:
            preprocess_lora_indices(
                self.lora_context,
                topk_ids=topk_ids,
                reversed_permutation_mapping=reversed_local_input_permutation_mapping,
            )

        splits_copy_done.synchronize()
        # The staging buffers are reused by the next dispatch. Copy the small
        # split arrays so this dispatch retains ownership of its metadata.
        input_splits = input_splits_cpu.numpy().copy()
        output_splits = output_splits_cpu.numpy().copy()

        global_input_tokens_local_experts_indices = None
        if self.num_local_experts > 1:
            # An explicit host-side output_size prevents repeat_interleave from
            # reading the device-side repeats to infer its output length.
            global_input_tokens_local_experts_indices = torch.repeat_interleave(
                self.expert_ids_per_ep_rank,
                num_global_tokens_per_local_expert.ravel(),
                output_size=int(output_splits.sum()),
            )

        return (
            permutated_local_input_tokens,
            reversed_local_input_permutation_mapping,
            tokens_per_expert,
            input_splits,
            output_splits,
            global_input_tokens_local_experts_indices,
            hidden_shape,
            hidden_shape_before_permute,
        )

    def _preprocess(self, topk_ids: torch.Tensor):
        """Build AllToAllV dispatch metadata without blocking in this method.

        The caller must synchronize ``splits_copy_done`` after enqueueing any
        independent device work and before reading the staging tensors.
        """
        num_local_tokens_per_expert = torch.histc(topk_ids, bins=self.num_experts, min=0, max=self.num_experts)

        ep_size = self.ep_size
        num_out_tokens = topk_ids.numel()

        # [ep_size]: tokens this rank sends to each EP rank.
        input_splits_dev = num_local_tokens_per_expert.reshape(ep_size, self.num_local_experts).sum(axis=1)

        num_global_tokens_per_expert = gather_from_sequence_parallel_region(
            num_local_tokens_per_expert, group=self.ep_group
        ).reshape(ep_size, self.num_experts)
        # [ep_size, num_local_experts]: tokens each EP rank sends to each of
        # this rank's local experts.
        num_global_tokens_per_local_expert = num_global_tokens_per_expert[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ]

        # [ep_size]: tokens this rank receives from each EP rank.
        output_splits_dev = num_global_tokens_per_local_expert.sum(axis=-1)
        # [num_local_experts]: tokens each local expert has to compute.
        num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(axis=0)

        input_splits_cpu, output_splits_cpu, splits_copy_done = self._get_split_copy_state(input_splits_dev.dtype)
        input_splits_cpu.copy_(input_splits_dev, non_blocking=True)
        output_splits_cpu.copy_(output_splits_dev, non_blocking=True)
        splits_copy_done.record()

        return (
            num_tokens_per_local_expert,
            input_splits_cpu,
            output_splits_cpu,
            num_global_tokens_per_local_expert,
            splits_copy_done,
            num_out_tokens,
        )

    def _dispatch_postprocess(
        self,
        global_input_tokens,
        dynamic_scale_after_all2all,
        global_input_tokens_local_experts_indices,
        with_quant,
        dst_type,
    ):
        # Early return if no local experts or no tokens
        if self.num_local_experts <= 1:
            return global_input_tokens, dynamic_scale_after_all2all, None

        assert global_input_tokens_local_experts_indices is not None, (
            "global_input_tokens_local_experts_indices must be provided"
        )

        if with_quant:
            global_input_tokens, reversed_global_input_permutation_mapping, _, dynamic_scale_after_all2all = (
                torch_npu.npu_moe_init_routing_v2(
                    global_input_tokens,
                    global_input_tokens_local_experts_indices.unsqueeze(-1),
                    scale=dynamic_scale_after_all2all,
                    expert_num=self.num_experts,
                    expert_tokens_num_flag=True,
                    active_expert_range=[0, self.num_local_experts],
                    x_dtype=dst_type,
                )
            )
        else:
            global_input_tokens, reversed_global_input_permutation_mapping = torch_npu.npu_moe_token_permute(
                global_input_tokens, global_input_tokens_local_experts_indices
            )
        if self.lora_context is not None:
            postprocess_lora_indices(
                self.lora_context,
                reversed_permutation_mapping=reversed_global_input_permutation_mapping,
            )
        return global_input_tokens, dynamic_scale_after_all2all, reversed_global_input_permutation_mapping

    def _combine_preprocess(
        self, hidden_states: torch.Tensor, combine_metadata: MoEAllToAllCombineMetadata
    ) -> torch.Tensor:
        # Unpermutation 2: expert output to AlltoAll input
        rev_global = combine_metadata.reversed_global_input_permutation_mapping
        if hidden_states.shape[0] > 0 and self.num_local_experts > 1 and rev_global is not None:
            hidden_states = torch_npu.npu_moe_token_unpermute(hidden_states, rev_global)
        return hidden_states

    def _combine_postprocess(
        self,
        permutated_local_input_tokens: torch.Tensor,
        combine_metadata: MoEAllToAllCombineMetadata,
    ) -> torch.Tensor:
        # Unpermutation 1: AlltoAll output to output
        output = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=permutated_local_input_tokens,
            sorted_indices=combine_metadata.reversed_local_input_permutation_mapping.to(torch.int32),
            probs=combine_metadata.topk_weights.to(permutated_local_input_tokens.dtype),
            restore_shape=combine_metadata.hidden_shape_before_permute,
        )
        output = output.view(combine_metadata.hidden_shape)
        return output


class TokenDispatcherWithDeviceCounts(TokenDispatcherWithAll2AllV):
    """AlltoAllV with graph-sized storage and device-sized communication.

    Selection is fixed by the shared model configuration, so eager prefill,
    captured decode and locally idle ranks use the same wire protocol.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.attention_tp_size = get_current_vllm_config().parallel_config.tensor_parallel_size
        if not hasattr(torch.ops._C_ascend, "device_all_to_all_v"):
            raise RuntimeError("Device-count AlltoAllV requires rebuilding the vLLM-Ascend custom operators.")

    def token_dispatch(self, token_dispatch_input: MoETokenDispatchInput):
        if token_dispatch_input.quant.is_quant:
            raise NotImplementedError("Device-count AlltoAllV FULL graphs currently support unquantized MoE weights.")
        hidden = token_dispatch_input.hidden_states
        topk_ids = token_dispatch_input.topk_ids
        # This CPU bucket metadata is coordinated before model execution;
        # no layer reads NPU routing counts to establish receive capacity.
        max_tokens = _EXTRA_CTX.max_tokens_across_dp
        if max_tokens is None:
            raise RuntimeError("Device-count AlltoAllV requires a coordinated DP token bucket.")
        max_source_tokens = max(hidden.shape[0], (max_tokens + self.attention_tp_size - 1) // self.attention_tp_size)
        capacity = receive_capacity(max_source_tokens, self.ep_size, self.top_k, self.num_local_experts)
        histogram = torch.histc(topk_ids, bins=self.num_experts, min=0, max=self.num_experts).to(torch.int64)
        histograms = gather_from_sequence_parallel_region(histogram, group=self.ep_group).reshape(
            self.ep_size, self.num_experts
        )
        counts, local_counts = counts_and_offsets(histograms, self.ep_rank, self.num_local_experts)
        if topk_ids.numel() > 0:
            send, local_inverse = torch_npu.npu_moe_token_permute(
                hidden.reshape(-1, hidden.shape[-1]), topk_ids, num_out_tokens=topk_ids.numel()
            )
        else:
            send = hidden.new_empty((1, hidden.shape[-1]))
            local_inverse = torch.empty(0, dtype=torch.int32, device=hidden.device)
        recv = hidden.new_empty((capacity, hidden.shape[-1]))
        torch.ops._C_ascend.device_all_to_all_v(send, counts, recv, self.moe_all_to_all_group_name, self.ep_size)
        order, valid = expert_permutation(local_counts, capacity)
        recv = torch.where(valid.unsqueeze(1), recv, 0)[order]

        if self.lora_context is not None:
            split = self.lora_context.split_lora_indices
            if split is None or split.numel() != hidden.shape[0]:
                raise AssertionError("LoRA token metadata must match the source hidden-state rows.")
            slot_ids = getattr(self.lora_context.punica_wrapper, "moe_lora_slot_ids", None)
            if self.ep_size > self.attention_tp_size and slot_ids is None:
                raise RuntimeError("Cross-DP AlltoAllV requires the MoE LoRA residency coordinator.")
            source_rows = torch.argsort(local_inverse.reshape(-1).long()) // self.top_k
            wire = lora_slots_to_ids(split, slot_ids)[source_rows].reshape(-1, 1).contiguous()
            if wire.shape[0] == 0:
                wire = torch.full((1, 1), -1, dtype=torch.int64, device=hidden.device)
            received_ids = torch.empty((capacity, 1), dtype=torch.int64, device=hidden.device)
            torch.ops._C_ascend.device_all_to_all_v(
                wire, counts, received_ids, self.moe_all_to_all_group_name, self.ep_size
            )
            received_ids = torch.where(valid, received_ids.reshape(-1), -1)
            self.lora_context.exchanged_lora_indices = lora_ids_to_slots(received_ids, slot_ids)[order]
            self.lora_context.capacity_lora_indices = True

        return MoETokenDispatchOutput(
            hidden_states=recv,
            group_list=local_counts.sum(dim=0),
            group_list_type=1,
            combine_metadata=MoEDeviceAllToAllCombineMetadata(
                counts_and_offsets=counts,
                local_inverse=local_inverse,
                expert_inverse=torch.argsort(order),
                valid_rows=valid,
                topk_weights=token_dispatch_input.topk_weights,
                hidden_shape=hidden.shape,
            ),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        assert bias is None, "Bias is not supported in device-count AlltoAllV."
        hidden = hidden_states[combine_metadata.expert_inverse]
        hidden = torch.where(combine_metadata.valid_rows.unsqueeze(1), hidden, 0)
        counts = combine_metadata.counts_and_offsets
        reverse_counts = torch.cat((counts[2:], counts[:2]))
        local_rows = combine_metadata.local_inverse.numel()
        recv = hidden.new_empty((max(1, local_rows), hidden.shape[-1]))
        torch.ops._C_ascend.device_all_to_all_v(
            hidden, reverse_counts, recv, self.moe_all_to_all_group_name, self.ep_size
        )
        if local_rows == 0:
            return recv[:0].reshape(combine_metadata.hidden_shape)
        output = torch_npu.npu_moe_token_unpermute(
            recv[:local_rows],
            combine_metadata.local_inverse.to(torch.int32),
            probs=combine_metadata.topk_weights.to(recv.dtype),
            restore_shape=combine_metadata.hidden_shape,
        )
        return output.reshape(combine_metadata.hidden_shape)
