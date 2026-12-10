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

from abc import ABC, abstractmethod

import torch
import torch.distributed as dist
import torch.nn as nn
import torch_npu
from vllm import envs as vllm_envs
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

# Registers torch.ops.vllm.ascend_sp_padding_mask_impl.
import vllm_ascend.models.common.ops.sequence_parallel  # noqa: F401
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.lora.fused_moe import prepare_lora_indices
from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
from vllm_ascend.ops.fused_moe.moe_utils import _pad_and_split_tokens, _pad_tokens_with_cat
from vllm_ascend.ops.recurrent_pcp_context import is_pcp_block_replicated
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg, get_dynamic_mx_quant_scale_alg

# ForwardContext.additional_kwargs key for the per-forward MC2 mask cache.
_MC2_RUNNER_PADDING_MASK_KEY = "ascend_mc2_runner_padding_mask"


class PrepareAndFinalize(ABC):
    """
    Abstract base class for MoE (Mixture-of-Experts) tensor preparation and finalization
    in distributed environments. Subclasses implement specific communication strategies
    (e.g., AllGather, All2All, MC2) to handle tensor padding, slicing,
    broadcasting, and reduction across TP/DP/EP groups.

    Attributes:
        moe_config (FusedMoEConfig): Configuration object containing TP/DP/EP group info,
                                     sizes, ranks, and communication settings.
    """

    def __init__(self, moe_config: FusedMoEConfig):
        self.moe_config = moe_config
        self.lora_context = None
        self.dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg()

    def set_lora_context(self, lora_context) -> None:
        self.lora_context = lora_context

    @abstractmethod
    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type: QuantType = QuantType.NONE,
    ) -> MoEPrepareOutput:
        """
        Prepare tensors before MoE computation. May involve:
          - Padding to align communication boundaries
          - Slicing across tensor-parallel ranks
          - Broadcasting across data-parallel ranks

        Args:
            hidden_states (torch.Tensor): Input features, shape [num_tokens, hidden_size]
            router_logits (torch.Tensor): Router outputs, shape [num_tokens, num_experts]
            replace_allreduce (bool): Bypass default all-reduce behavior
            quant_type: none, w8a8, w4a8, mxfp8, or mxfp4

        Returns:
            MoEPrepareOutput:
                - processed hidden_states (may be padded/sliced/broadcasted)
                - processed router_logits (may be recomputed or broadcasted)
                - optional communication mask (e.g., mc2_mask for sparse ops)
                - optional padded hidden state shape for finalization
                - optional per-token scale for quantized path
        """
        raise NotImplementedError("Prepare not implemented.")

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        """
        Finalize MoE output. May involve:
          - Gathering sliced tensors across TP ranks
          - Reducing or scattering across DP ranks
          - Unpadding to original token count
          - Applying all-reduce across TP/EP if requested

        Args:
            hidden_states (torch.Tensor): MoE layer output, possibly padded or sliced
            reduce_results (bool): Whether to apply all-reduce across TP/EP groups

        Returns:
            torch.Tensor: Final output with shape [original_num_tokens, hidden_size]
        """
        raise NotImplementedError("Finalize function not implemented.")


class PrepareAndFinalizeWithAll2All(PrepareAndFinalize):
    """
    MoE communication strategy using All-to-All style slicing.
    Similar to MC2 but does not use mc2_mask; instead pads to TP size for uniform slicing.
    Will be used when num_tokens exceed mc2's limitation (512 tokens/rank).
    """

    def __init__(self, moe_config: FusedMoEConfig):
        super().__init__(moe_config)
        self._restore_tp_across_dp()

    def _restore_tp_across_dp(self):
        """Restore original TP configuration (same as MC2)."""
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type=QuantType.NONE,
    ) -> MoEPrepareOutput:
        """
        Preparation steps:
          1. Pad hidden_states and router_logits to next multiple of TP size.
          2. If TP > 1, split along token dim and select current TP rank's slice.
          3. Save splits for later all-gather in finalize.

        Skips if `replace_allreduce` is True.

        Returns:
            MoEPrepareOutput where `mc2_mask` is None for All2All path.
        """
        self.replace_allreduce = replace_allreduce

        padded_hidden_states_shape = hidden_states.shape
        if not self.replace_allreduce:
            self.num_tokens, _ = hidden_states.shape
            pad_size = self.tp_size - self.num_tokens  # Pad to TP size (cyclic)
            if self.lora_context is not None:
                prepare_lora_indices(
                    self.lora_context,
                    num_tokens=self.num_tokens,
                    pad_size=pad_size,
                    tp_size=self.tp_size,
                    tp_rank=self.tp_rank,
                )

            if pad_size > 0:
                hidden_states = _pad_tokens_with_cat(hidden_states, self.num_tokens + pad_size)
                router_logits = _pad_tokens_with_cat(router_logits, self.num_tokens + pad_size)
                padded_hidden_states_shape = hidden_states.shape

            if self.tp_size > 1:
                split_hidden_states = torch.tensor_split(hidden_states, self.tp_size, dim=0)
                split_router_logits = torch.tensor_split(router_logits, self.tp_size, dim=0)

                hidden_states = split_hidden_states[self.tp_rank]
                router_logits = split_router_logits[self.tp_rank]

        return MoEPrepareOutput(
            hidden_states=hidden_states,
            router_logits=router_logits,
            mc2_mask=None,
            padded_hidden_states_shape=padded_hidden_states_shape,
            pertoken_scale=None,
        )

    def pad_and_split_input_ids(
        self,
        input_ids,
    ):
        if not self.replace_allreduce:
            pad_size = self.tp_size - self.num_tokens
            if pad_size > 0:
                input_ids = nn.functional.pad(input_ids, (0, pad_size))

            if self.tp_size > 1:
                input_ids = torch.tensor_split(input_ids, self.tp_size, dim=0)
                input_ids = input_ids[self.tp_rank]
        return input_ids

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        """
        Finalization steps:
          1. If TP > 1, all-gather slices to reconstruct full tensor.
          2. Unpad to original token count.
          3. Return [original_num_tokens, hidden_size] tensor.

        Skips if `replace_allreduce` is True.
        """

        if not self.replace_allreduce:
            if self.tp_size > 1:
                assert padded_hidden_states_shape is not None
                # Cannot reuse `split_hidden_states` from prepare phase as it
                # may share memory with original hidden_states. Since shared
                # experts may use the original tensor, reusing it would cause
                # in-place modification during all_gather, corrupting the data.
                gathered_hidden_states = torch.empty(
                    padded_hidden_states_shape, device=hidden_states.device, dtype=hidden_states.dtype
                )
                split_hidden_states = torch.tensor_split(gathered_hidden_states, self.tp_size, dim=0)
                dist.all_gather(list(split_hidden_states), hidden_states, self.moe_config.tp_group.device_group)
                hidden_states = gathered_hidden_states

            if self.num_tokens < hidden_states.shape[0]:
                hidden_states = hidden_states[: self.num_tokens]

        return hidden_states


class PrepareAndFinalizeWithMC2(PrepareAndFinalizeWithAll2All):
    """
    MoE communication strategy using MC2, based on All2All with additional
    DP-wide padding and unpadding for sequence-parallel inputs.
    Designed for Ascend or environments requiring explicit padding and slicing control.
    Relies on `mc2_mask` and `padded_num_tokens` from forward_context for alignment.
    """

    def __init__(self, moe_config: FusedMoEConfig):
        super().__init__(moe_config)
        self._restore_tp_across_dp()

    def _restore_tp_across_dp(self):
        """
        Restore original TP configuration.
        vLLM flattens TP and DP into a single dimension; this method recovers
        the true TP world size and rank for correct tensor slicing.
        """
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

    def _prepare_pcp_replicas(self, hidden_states, router_logits):
        """Assign disjoint contiguous source rows without reordering HC tokens.

        The block retains live logical rows only. The runner's MC2 mask describes
        the original physical PCP shard, so it cannot mask this temporary slice.
        Equal slices (including empty owners) keep the output gather collective
        uniform inside each PCP group; EP peers may have different live counts.
        """
        if not _EXTRA_CTX.use_mega_moe:
            raise ValueError("Replicated PCP MC2 requires CANN MegaMoE")
        group = get_pcp_group()
        self.num_tokens = hidden_states.shape[0]
        if self.replace_allreduce:
            # MoE SP already supplies a disjoint TP slice. Exclude its tail padding.
            self.pcp_tp_rows = self.num_tokens
            tp_start = 0
            live_tp_rows = min(self.pcp_tp_rows, max(0, _EXTRA_CTX.num_tokens - self.tp_rank * self.pcp_tp_rows))
        else:
            self.pcp_tp_rows = cdiv(self.num_tokens, self.tp_size)
            tp_start = self.tp_rank * self.pcp_tp_rows
            live_tp_rows = min(self.pcp_tp_rows, max(0, self.num_tokens - tp_start))
        self.pcp_source_rows = max(1, cdiv(self.pcp_tp_rows, group.world_size))
        start = group.rank_in_group * self.pcp_source_rows
        end = min(start + self.pcp_source_rows, live_tp_rows)
        local_hidden = hidden_states[tp_start + start : tp_start + end]
        local_logits = router_logits[tp_start + start : tp_start + end]
        live_rows = local_hidden.shape[0]
        # Retain the runner's EP-wide MC2 padding contract even when DP peers
        # have different logical lengths. Only source rows are gathered below.
        local_rows = max(self.pcp_source_rows, _EXTRA_CTX.padded_num_tokens // self.tp_size)
        hidden_states = nn.functional.pad(local_hidden, (0, 0, 0, local_rows - live_rows))
        router_logits = nn.functional.pad(local_logits, (0, 0, 0, local_rows - live_rows))
        mask = torch.arange(local_rows, device=hidden_states.device) < live_rows
        return MoEPrepareOutput(
            hidden_states=hidden_states,
            router_logits=router_logits,
            mc2_mask=mask,
            padded_hidden_states_shape=torch.Size((self.pcp_source_rows * group.world_size, *hidden_states.shape[1:])),
            pertoken_scale=None,
        )

    def _mask_runner_padding(self, mc2_mask: torch.Tensor) -> torch.Tensor:
        """Also mask the graph padding rows the runner marks in ``is_padding``.

        ``mc2_mask`` is built from the token count after graph padding, so it
        only masks SP and DP-alignment padding. The result is computed once per
        forward and shared by every MoE layer. It stays a 1D mask, and the AND
        keeps it no more permissive than ``mc2_mask``.
        """
        if not vllm_envs.VLLM_MOE_SKIP_PADDING or not is_forward_context_available():
            return mc2_mask
        forward_context = get_forward_context()
        is_padding = forward_context.is_padding
        if is_padding is None or _EXTRA_CTX.in_profile_run or self.moe_config.pcp_size > 1:
            return mc2_mask

        cache = forward_context.additional_kwargs.setdefault(_MC2_RUNNER_PADDING_MASK_KEY, {})
        key = (dbo_current_ubatch_id(), self.replace_allreduce, mc2_mask.shape[0])
        if key in cache:
            return cache[key]

        mask_len = mc2_mask.shape[0]
        if self.replace_allreduce:
            # Models such as Kimi-K3 slice is_padding to the local SP rows at
            # model entry; otherwise take this rank's chunk the same way.
            local = is_padding
            if is_padding.shape[0] != self.num_tokens:
                local = torch.ops.vllm.ascend_sp_padding_mask_impl(is_padding)
            if local.shape[0] != self.num_tokens:
                return mc2_mask
            valid = nn.functional.pad(~local, (0, mask_len - self.num_tokens), value=True)
        else:
            if is_padding.shape[0] != self.num_tokens:
                return mc2_mask
            pad_size = _EXTRA_CTX.padded_num_tokens - self.num_tokens
            valid = nn.functional.pad(~is_padding, (0, pad_size), value=True)
            if self.tp_size > 1:
                valid = torch.tensor_split(valid, self.tp_size, dim=0)[self.tp_rank]
            if valid.shape[0] != mask_len:
                return mc2_mask

        # Never write into mc2_mask: it views the reserved buffer.
        masked = mc2_mask & valid
        cache[key] = masked
        return masked

    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type=QuantType.NONE,
    ) -> MoEPrepareOutput:
        """
        Preparation steps:
          1. Fetch `mc2_mask` and target padding length from forward context.
          2. Pad `hidden_states` and `router_logits` to target length if needed.
          3. If TP > 1, split tensors along token dimension and select current TP rank's slice.
          4. Split and return corresponding `mc2_mask`.

        With `replace_allreduce`, inputs are already TP-sharded. Pad only the
        local shard to the DP-wide MC2 length, preserving its original mask.

        Returns:
            MoEPrepareOutput, possibly sliced/padded.
        """
        self.replace_allreduce = replace_allreduce
        if is_pcp_block_replicated():
            return self._prepare_pcp_replicas(hidden_states, router_logits)
        mc2_mask = _EXTRA_CTX.mc2_mask
        if self.replace_allreduce:
            # SP shards use the local token count, not the largest DP batch.
            # Select valid bits before adding padding for uniform MC2 batches.
            self.num_tokens = hidden_states.shape[0]
            start = self.tp_rank * self.num_tokens
            mc2_mask = mc2_mask[start : start + self.num_tokens]
            pad_size = _EXTRA_CTX.padded_num_tokens // self.tp_size - self.num_tokens
            if pad_size > 0:
                hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
                router_logits = nn.functional.pad(router_logits, (0, 0, 0, pad_size))
                mc2_mask = nn.functional.pad(mc2_mask, (0, pad_size), value=False)
        elif self.tp_size > 1:
            # Also slice mc2_mask
            split_mc2_mask = torch.tensor_split(mc2_mask, self.tp_size, dim=0)
            mc2_mask = split_mc2_mask[self.tp_rank]

        padded_hidden_states_shape = hidden_states.shape
        if not self.replace_allreduce:
            self.num_tokens, _ = hidden_states.shape
            target_pad_length = _EXTRA_CTX.padded_num_tokens
            pad_size = target_pad_length - self.num_tokens

            if pad_size > 0 and self.tp_size > 1:
                padded_hidden_states_shape = torch.Size((target_pad_length, *hidden_states.shape[1:]))
                hidden_states = _pad_and_split_tokens(hidden_states, target_pad_length, self.tp_size, self.tp_rank)
                router_logits = _pad_and_split_tokens(router_logits, target_pad_length, self.tp_size, self.tp_rank)
            else:
                if pad_size > 0:
                    hidden_states = _pad_tokens_with_cat(hidden_states, target_pad_length)
                    router_logits = _pad_tokens_with_cat(router_logits, target_pad_length)
                    padded_hidden_states_shape = hidden_states.shape

                if self.tp_size > 1:
                    split_hidden_states = torch.tensor_split(hidden_states, self.tp_size, dim=0)
                    split_router_logits = torch.tensor_split(router_logits, self.tp_size, dim=0)
                    hidden_states = split_hidden_states[self.tp_rank]
                    router_logits = split_router_logits[self.tp_rank]

        if mc2_mask is not None:
            mc2_mask = self._mask_runner_padding(mc2_mask)

        return MoEPrepareOutput(
            hidden_states=hidden_states,
            router_logits=router_logits,
            mc2_mask=mc2_mask,
            padded_hidden_states_shape=padded_hidden_states_shape,
            pertoken_scale=None,
        )

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        if is_pcp_block_replicated():
            # MegaMoE already combines expert contributions for each source.
            # Reassemble each TP slice across PCP, then undo only the TP split
            # introduced by prepare. SP consumers still expect their TP slice.
            source_output = hidden_states[: self.pcp_source_rows].contiguous()
            output = get_pcp_group().all_gather(source_output, dim=0)[: self.pcp_tp_rows]
            if not self.replace_allreduce and self.tp_size > 1:
                output = get_tp_group().all_gather(output, dim=0)[: self.num_tokens]
            return output
        if self.replace_allreduce:
            # Return the original SP shard to the residual/shared-expert path.
            return hidden_states[: self.num_tokens]
        return super().finalize(hidden_states, reduce_results, padded_hidden_states_shape)

    def pad_and_split_input_ids(
        self,
        input_ids,
    ):
        if is_pcp_block_replicated():
            raise ValueError("Replicated PCP MegaMoE does not support token-id based routing")
        if self.replace_allreduce:
            # MoE-only SP retains full token IDs, while model-level SP may
            # already shard them. Align to the local hidden states first.
            if input_ids.numel() != self.num_tokens:
                input_ids = sequence_parallel_chunk(input_ids.reshape(-1, 1)).reshape(-1)
            pad_size = _EXTRA_CTX.padded_num_tokens // self.tp_size - self.num_tokens
            if pad_size > 0:
                input_ids = nn.functional.pad(input_ids, (0, pad_size))
        else:
            target_pad_length = _EXTRA_CTX.padded_num_tokens
            pad_size = target_pad_length - self.num_tokens
            if pad_size > 0:
                input_ids = nn.functional.pad(input_ids, (0, pad_size))

            if self.tp_size > 1:
                input_ids = torch.tensor_split(input_ids, self.tp_size, dim=0)
                input_ids = input_ids[self.tp_rank]
        return input_ids


class PrepareAndFinalizeWithAllGather(PrepareAndFinalize):
    """
    MoE communication strategy using All-Gather + Reduce-Scatter on EP group.
    There are two sets of prepare and finalize:
    1. _prepare_with_dp_group/_finalize_with_dp_group: When sequence parallelism is not enabled,
    we gather inputs across DP ranks before MoE, scatter outputs after.
    The communication and calculation process is as follows (AG, AR and RS
    are abbreviations for All-Gather, All-Reduce and Reduce-Scatter, respectively):

    Attn → TP AR → DP AG → MoE → DP RS → TP AR

    2. _prepare_with_ep_group/_finalize_with_ep_group: When sequence parallelism is enabled,
    the above process becomes:

    TP AG → Attn → TP RS → TP AG → DP AG → MoE → DP RS → TP RS

    This strategy further combines TP AG + DP AG into EP All-Gather and TP RS + DP RS
    into EP Reduce-Scatter to improve communication performance. The optimized process is as follows:

    TP AG → Attn → TP RS → EP AG → MoE → EP RS
    """

    flat_ep: bool = False

    def can_use_flat_ep(self) -> bool:
        return (
            getattr(self.moe_config, "tp_size", 0) == 1
            and getattr(self.moe_config, "dp_size", 0) > 1
            and getattr(self.moe_config, "pcp_size", 0) > 1
            and getattr(self.moe_config, "ep_size", 0) == self.moe_config.dp_size * self.moe_config.pcp_size
            and self.lora_context is None
            and _EXTRA_CTX.max_tokens_across_pcp <= _EXTRA_CTX.max_tokens_across_dp * self.moe_config.dp_size
        )

    def prepare_owner_routes(
        self,
        hidden_states: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize and gather owner-computed routes and hidden states."""
        self.flat_ep = True
        self.num_tokens = hidden_states.shape[0]
        pad_size = _EXTRA_CTX.max_tokens_across_dp - self.num_tokens
        if pad_size > 0:
            hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
        count = hidden_states.shape[0]
        # Reuse init-routing's quantizer to preserve its BF16 rounding.
        hidden_states, _, _, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
            hidden_states,
            torch.zeros((count, 1), dtype=torch.int32, device=hidden_states.device),
            active_num=count,
            expert_num=1,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, 1],
            quant_mode=1,
        )
        top_k = weights.shape[-1]
        # The guarded logical IDs are below 2**24, so FP32 preserves them.
        packed = torch.cat((weights, ids.to(torch.float32), pertoken_scale[:, None]), dim=-1)
        gathered_hidden = get_ep_group().all_gather(hidden_states, dim=0)
        gathered_routes = get_ep_group().all_gather(packed, dim=0)
        return (
            gathered_hidden,
            gathered_routes[:, :top_k].contiguous(),
            gathered_routes[:, top_k:-1].to(torch.int32),
            gathered_routes[:, -1].contiguous(),
        )

    def _use_ep_sequence_parallel(self) -> bool:
        """Whether MoE itself must use the EP sequence-parallel path.

        The MoE configuration owns sequence-parallel tokens.  Selecting the
        EP path from any other flag would gather tokens a second time before
        routing.
        """
        return self.moe_config.is_sequence_parallel

    def prepare(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type=QuantType.NONE,
    ) -> MoEPrepareOutput:
        """
        Preparation steps:
          AllGather hidden_states and router_logits to form global tensors.

        Returns:
            MoEPrepareOutput with global tensors.
        """
        if is_pcp_block_replicated() and self._use_ep_sequence_parallel():
            # PCP replicas own the same TP shards. Gathering the complete EP
            # group would duplicate each token once per PCP rank. Only TP
            # reconstructs this block's logical token axis (DP=1 qualified).
            if self.moe_config.dp_size != 1:
                raise ValueError("Sequence-parallel PCP blocks require DP = 1")
            hidden_states = get_tp_group().all_gather(hidden_states.contiguous(), dim=0)[: _EXTRA_CTX.num_tokens]
            router_logits = get_tp_group().all_gather(router_logits.contiguous(), dim=0)[: _EXTRA_CTX.num_tokens]
            return MoEPrepareOutput(
                hidden_states=hidden_states,
                router_logits=router_logits,
                mc2_mask=None,
                padded_hidden_states_shape=None,
                pertoken_scale=None,
            )
        if self._use_ep_sequence_parallel():
            return self._prepare_with_ep_group(hidden_states, router_logits, quant_type)

        return self._prepare_with_dp_group(hidden_states, router_logits, replace_allreduce, quant_type)

    def _prepare_with_ep_group(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, quant_type=QuantType.NONE
    ) -> MoEPrepareOutput:
        pertoken_scale = None
        if quant_type == QuantType.W8A8:
            hidden_states, pertoken_scale = torch_npu.npu_dynamic_quant(hidden_states)
        elif quant_type in (QuantType.W8A8MXFP, QuantType.W4A8MXFP):
            hidden_states, pertoken_scale = torch_npu.npu_dynamic_mx_quant(
                hidden_states,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.dynamic_mx_quant_scale_alg,
            )
        elif quant_type == QuantType.W4A4MXFP:
            hidden_states, pertoken_scale = torch_npu.npu_dynamic_mx_quant(
                hidden_states,
                dst_type=torch_npu.float4_e2m1fn_x2,
                round_mode="round",
            )

        hidden_states = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(hidden_states)
        router_logits = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(router_logits)

        self.num_tokens = hidden_states.shape[0]

        if pertoken_scale is not None:
            pertoken_scale = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(pertoken_scale)

        return MoEPrepareOutput(
            hidden_states=hidden_states,
            router_logits=router_logits,
            mc2_mask=None,
            padded_hidden_states_shape=None,
            pertoken_scale=pertoken_scale,
        )

    def _prepare_with_dp_group(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        replace_allreduce: bool = False,
        quant_type=QuantType.NONE,
    ) -> MoEPrepareOutput:
        """
        Preparation steps:
          1. Fetch max token count across DP group from forward context.
          2. Pad local tensors to that size.
          3. All-gather across DP group to form global input tensor.

        Returns:
            MoEPrepareOutput with global tensors.
        """
        replicated_pcp = is_pcp_block_replicated()
        # With TP=1, DP and PCP together partition the EP group. Gather in
        # EP rank order and reduce-scatter in that same order, avoiding two
        # serial collectives. IDs and masks must use this layout as well.
        # Keep the hierarchical path when PCP requires additional padding or
        # LoRA owns metadata aligned with the hierarchical layout.
        # Preserve PCP pre-gather quantization for the existing 8-bit paths.
        self.flat_ep = (
            not replicated_pcp and self.can_use_flat_ep() and quant_type not in (QuantType.W8A8, QuantType.W8A8MXFP)
        )
        if self.moe_config.dp_size > 1:
            max_tokens_across_dp = _EXTRA_CTX.max_tokens_across_dp
            if replicated_pcp:
                # Runner budgets count local PCP rows. This block holds the
                # complete live token axis, so DP peers need the full budget.
                max_tokens_across_dp *= self.moe_config.pcp_size

            self.num_tokens = hidden_states.shape[0]
            pad_size = max_tokens_across_dp - self.num_tokens
            if pad_size > 0:
                hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
                router_logits = nn.functional.pad(router_logits, (0, 0, 0, pad_size))

            group = get_ep_group() if self.flat_ep else self.moe_config.dp_group
            hidden_states = group.all_gather(hidden_states, 0)
            router_logits = group.all_gather(router_logits, 0)

        pertoken_scale = None
        if self.moe_config.pcp_size > 1 and not (self.flat_ep or replicated_pcp):
            max_tokens_across_pcp = _EXTRA_CTX.max_tokens_across_pcp

            self.num_tokens_pcp = hidden_states.shape[0]
            pad_size = max_tokens_across_pcp - self.num_tokens_pcp
            if pad_size > 0:
                hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
                router_logits = nn.functional.pad(router_logits, (0, 0, 0, pad_size))

            # Quantize each token on its owner before replicating it across
            # PCP. Dispatch reuses the INT8 per-token or MXFP8 block scales.
            # LoRA needs the original floating-point activations.
            if self.lora_context is None and hidden_states.shape[0] > 0:
                if quant_type == QuantType.W8A8:
                    hidden_states, pertoken_scale = torch_npu.npu_dynamic_quant(hidden_states)
                elif quant_type == QuantType.W8A8MXFP:
                    # Match both A5 dispatch paths: fused init_routing (quant_mode=3)
                    # and the explicit CEIL quantizer used for MiniMax.
                    hidden_states, pertoken_scale = torch_npu.npu_dynamic_mx_quant(
                        hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.CEIL
                    )
            hidden_states = get_pcp_group().all_gather(
                hidden_states,
                dim=0,
            )
            router_logits = get_pcp_group().all_gather(
                router_logits,
                dim=0,
            )
            if pertoken_scale is not None:
                pertoken_scale = get_pcp_group().all_gather(pertoken_scale, dim=0)

        return MoEPrepareOutput(
            hidden_states=hidden_states,
            router_logits=router_logits,
            mc2_mask=None,
            padded_hidden_states_shape=None,
            pertoken_scale=pertoken_scale,
        )

    def all_gather_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Align token ids with the rows produced by :meth:`prepare`.

        Hash-based routing consumes ``input_ids`` alongside the gathered router
        logits. Sequence-parallel inputs use the same EP gather-and-unpad path
        as hidden states and router logits. Other inputs follow the DP-then-PCP
        communication layout.
        """
        if is_pcp_block_replicated():
            raise ValueError("Replicated PCP blocks do not support token-id based MoE routing")
        if self._use_ep_sequence_parallel():
            return torch.ops.vllm.maybe_all_gather_and_maybe_unpad(input_ids)

        if self.moe_config.dp_size > 1:
            max_tokens_across_dp = _EXTRA_CTX.max_tokens_across_dp
            pad_size = max_tokens_across_dp - self.num_tokens
            if pad_size > 0:
                input_ids = nn.functional.pad(input_ids, (0, pad_size))

            group = get_ep_group() if self.flat_ep else self.moe_config.dp_group
            input_ids = group.all_gather(input_ids, 0)

        if self.moe_config.pcp_size > 1 and not self.flat_ep:
            max_tokens_across_pcp = _EXTRA_CTX.max_tokens_across_pcp
            pad_size = max_tokens_across_pcp - self.num_tokens_pcp
            if pad_size > 0:
                input_ids = nn.functional.pad(input_ids, (0, pad_size))

            input_ids = get_pcp_group().all_gather(input_ids, 0)

        return input_ids

    def all_gather_eplb_mask(self, token_mask: torch.Tensor) -> torch.Tensor:
        # Match input-id row alignment with a supported collective dtype.
        return self.all_gather_input_ids(token_mask.to(torch.int32)).to(torch.bool)

    def finalize(
        self,
        hidden_states: torch.Tensor,
        reduce_results: bool,
        padded_hidden_states_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        """
        Finalization steps:
          Reduce Scatter hidden states.

        Returns:
            Tensor with shape [local_num_tokens, hidden_size]
        """
        if is_pcp_block_replicated() and self._use_ep_sequence_parallel():
            # Each EP rank owns disjoint experts. Sum PCP contributions, then
            # sum TP contributions while restoring the HC/FlashComm TP shard.
            hidden_states = get_pcp_group().all_reduce(hidden_states)
            tp_group = get_tp_group()
            padding = -hidden_states.shape[0] % tp_group.world_size
            if padding:
                hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, padding))
            return tp_group.reduce_scatter(hidden_states, dim=0)
        if self._use_ep_sequence_parallel():
            return self._finalize_with_ep_group(hidden_states)

        return self._finalize_with_dp_group(hidden_states, reduce_results)

    def _finalize_with_ep_group(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Argument `reduce_results` is not needed in this func. Given sequence parallelism is enabled:
        1. Reduce_results is False usually happens when models have shared experts and need to
        allreduce hidden states after results of shared experts and routed experts are added in FusedMoe.
        We do reduce scatter for hidden states here, then skip allreudce in FusedMoe and add it to the
        result of shared experts.
        2 Reduce_results is True usually happens when model has no shared experts. We still do reduce scatter
        here, then skip allreudce in FusedMoe.
        """
        hidden_states = torch.ops.vllm.maybe_pad_and_reduce(hidden_states)

        return hidden_states

    def _finalize_with_dp_group(self, hidden_states: torch.Tensor, reduce_results: bool) -> torch.Tensor:
        """
        Finalization steps:
          1. If DP > 1 and not shared expert, reduce-scatter output across DP group.
          2. Slice to original local token count.
          3. If `reduce_results=True` and TP/EP > 1, apply tensor_model_parallel_all_reduce.

        Returns:
            Tensor with shape [original_local_num_tokens, hidden_size]
        """
        if self.flat_ep:
            return get_ep_group().reduce_scatter(hidden_states, dim=0)[: self.num_tokens]

        if self.moe_config.pcp_size > 1:
            if is_pcp_block_replicated():
                # Sum expert contributions without changing token ownership.
                # The following DP reduction returns this DP rank's full axis.
                hidden_states = get_pcp_group().all_reduce(hidden_states)
            else:
                hidden_states = get_pcp_group().reduce_scatter(hidden_states, dim=0)
                hidden_states = hidden_states[: self.num_tokens_pcp]

        if self.moe_config.dp_size > 1:
            hidden_states = get_dp_group().reduce_scatter(hidden_states, 0)
            hidden_states = hidden_states[: self.num_tokens]
        return hidden_states
