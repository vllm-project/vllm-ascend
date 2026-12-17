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
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

# Registers torch.ops.vllm.ascend_sp_padding_mask_impl.
import vllm_ascend.models.common.ops.sequence_parallel  # noqa: F401
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora.fused_moe import prepare_lora_indices
from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
from vllm_ascend.ops.fused_moe.moe_utils import _pad_and_split_tokens, _pad_tokens_with_cat
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg, get_dynamic_mx_quant_scale_alg

# ForwardContext.additional_kwargs key for the per-forward MC2 mask cache.
_MC2_RUNNER_PADDING_MASK_KEY = "ascend_mc2_runner_padding_mask"

_LOGGED_UNEVEN_DP_PREFILL = False


def _uneven_dp_all_gather(x: torch.Tensor, splits: list[int], dp_group) -> torch.Tensor:
    """Variable-length DP AllGather along dim 0 without padding idle ranks.

    Uses broadcast for 1-2 heavy prefill ranks plus a tiny uniform AllGather for
    idle ranks (<=16 tokens), which is >2x faster than HCCL uneven AllGather at
    low concurrency; falls back to torch_npu.distributed.all_gather_into_tensor_uneven
    for general uneven distributions.
    """
    dp_rank = dp_group.rank_in_group
    total = sum(splits)
    max_tok = max(splits)
    out = torch.empty((total, *x.shape[1:]), dtype=x.dtype, device=x.device)
    if total == 0:
        return out

    heavy_thresh = max(16, max_tok // 8)
    heavy_ranks = [r for r, s in enumerate(splits) if s > heavy_thresh]
    small_max = max((s for r, s in enumerate(splits) if r not in heavy_ranks), default=0)

    if 1 <= len(heavy_ranks) <= 2 and small_max <= 16:
        offsets: list[int] = []
        cur = 0
        for s in splits:
            offsets.append(cur)
            cur += s
        for r in heavy_ranks:
            s_r = splits[r]
            dst = out[offsets[r] : offsets[r] + s_r]
            if dp_rank == r:
                dst.copy_(x)
            dist.broadcast(dst, src=dp_group.ranks[r], group=dp_group.device_group)
        if small_max > 0:
            small_in = torch.zeros((small_max, *x.shape[1:]), dtype=x.dtype, device=x.device)
            if dp_rank not in heavy_ranks and splits[dp_rank] > 0:
                small_in[: splits[dp_rank]].copy_(x)
            small_out = dp_group.all_gather(small_in, dim=0)
            for r, s_r in enumerate(splits):
                if r not in heavy_ranks and s_r > 0:
                    out[offsets[r] : offsets[r] + s_r].copy_(small_out[r * small_max : r * small_max + s_r])
        return out

    torch_npu.distributed.all_gather_into_tensor_uneven(
        out,
        x.contiguous(),
        output_split_sizes=splits,
        group=dp_group.device_group,
    )
    return out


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

        # Ascend 950 (A5) MegaMoe takes x_active_mask=None, so a fused-MC2
        # step would compute this mask only for the operator call to drop it.
        # A2/A3 MegaMoe and the plain dispatch_ffn_combine path still consume
        # the mask, so the skip is limited to the A5 fused-MC2 combination.
        if (
            _EXTRA_CTX.moe_comm_type is MoECommType.FUSED_MC2
            and _EXTRA_CTX.use_mega_moe
            and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP)
        ):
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
        if self.replace_allreduce:
            # Return the original SP shard to the residual/shared-expert path.
            return hidden_states[: self.num_tokens]
        return super().finalize(hidden_states, reduce_results, padded_hidden_states_shape)

    def pad_and_split_input_ids(
        self,
        input_ids,
    ):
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
    _uneven_dp_splits: list[int] | None = None
    _uneven_dp_offset: int = 0

    def _resolve_uneven_dp_splits(self, hidden_states: torch.Tensor) -> tuple[list[int], int] | None:
        """Return (splits, local_offset) for DSV4.1 Eager Prefill uneven DP gather."""
        if self.flat_ep:
            return None
        tp_group = getattr(self.moe_config, "tp_group", None)
        if (
            getattr(self.moe_config, "dp_size", 1) <= 1
            or getattr(self.moe_config, "ep_size", 0) != 1
            or getattr(self.moe_config, "pcp_size", 1) > 1
            or getattr(self.moe_config, "is_sequence_parallel", False)
            or getattr(tp_group, "world_size", 0) != 1
        ):
            return None
        if not is_forward_context_available():
            return None
        if _EXTRA_CTX.in_profile_run or _EXTRA_CTX.capturing or torch.compiler.is_compiling():
            return None
        from vllm_ascend.ops.triton.moe_init_routing_triton import is_dsv41_model

        if not is_dsv41_model():
            return None
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is None or dp_metadata.num_tokens_across_dp_cpu is None:
            return None
        splits = [int(v) for v in dp_metadata.num_tokens_across_dp_cpu.tolist()]
        dp_size = self.moe_config.dp_size
        if len(splits) != dp_size or min(splits) < 0:
            return None
        max_tok = max(splits)
        total_tok = sum(splits)
        # Keep Decode (<=64) on SHMEM/fixed paths and balanced full-DP batches on standard AG/RS.
        if max_tok <= 64 or total_tok <= 0 or total_tok > (max_tok * dp_size) * 3 // 4:
            return None
        dp_rank = self.moe_config.dp_group.rank_in_group
        if hidden_states.shape[0] != splits[dp_rank]:
            return None
        return splits, sum(splits[:dp_rank])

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
        self._uneven_dp_splits = None
        self._uneven_dp_offset = 0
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
        if self._use_ep_sequence_parallel():
            return self._prepare_with_ep_group(hidden_states, router_logits, quant_type)

        return self._prepare_with_dp_group(hidden_states, router_logits, replace_allreduce, quant_type)

    def _prepare_with_ep_group(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, quant_type=QuantType.NONE
    ) -> MoEPrepareOutput:
        self._uneven_dp_splits = None
        self._uneven_dp_offset = 0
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
        # With TP=1, DP and PCP together partition the EP group. Gather in
        # EP rank order and reduce-scatter in that same order, avoiding two
        # serial collectives. IDs and masks must use this layout as well.
        # Keep the hierarchical path when PCP requires additional padding or
        # LoRA owns metadata aligned with the hierarchical layout.
        # Preserve PCP pre-gather quantization for the existing 8-bit paths.
        global _LOGGED_UNEVEN_DP_PREFILL
        self._uneven_dp_splits = None
        self._uneven_dp_offset = 0
        self.flat_ep = self.can_use_flat_ep() and quant_type not in (QuantType.W8A8, QuantType.W8A8MXFP)
        if self.moe_config.dp_size > 1:
            self.num_tokens = hidden_states.shape[0]
            uneven = self._resolve_uneven_dp_splits(hidden_states)
            if uneven is not None:
                splits, offset = uneven
                self._uneven_dp_splits = splits
                self._uneven_dp_offset = offset
                dp_group = self.moe_config.dp_group
                hidden_states = _uneven_dp_all_gather(hidden_states, splits, dp_group)
                router_logits = _uneven_dp_all_gather(router_logits, splits, dp_group)
                if not _LOGGED_UNEVEN_DP_PREFILL:
                    _LOGGED_UNEVEN_DP_PREFILL = True
                    logger.info(
                        "[UNEVEN_DP_PREFILL] ENABLED rank=%d/%d splits=%s total=%d padded=%d",
                        dp_group.rank_in_group,
                        dp_group.world_size,
                        splits,
                        sum(splits),
                        max(splits) * dp_group.world_size,
                    )
            else:
                max_tokens_across_dp = _EXTRA_CTX.max_tokens_across_dp
                pad_size = max_tokens_across_dp - self.num_tokens
                if pad_size > 0:
                    hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_size))
                    router_logits = nn.functional.pad(router_logits, (0, 0, 0, pad_size))

                group = get_ep_group() if self.flat_ep else self.moe_config.dp_group
                hidden_states = group.all_gather(hidden_states, 0)
                router_logits = group.all_gather(router_logits, 0)

        pertoken_scale = None
        if self.moe_config.pcp_size > 1 and not self.flat_ep:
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
        if self._use_ep_sequence_parallel():
            return torch.ops.vllm.maybe_all_gather_and_maybe_unpad(input_ids)

        if self._uneven_dp_splits is not None:
            local_ids = input_ids[: self.num_tokens]
            return _uneven_dp_all_gather(local_ids, self._uneven_dp_splits, self.moe_config.dp_group)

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
            hidden_states = get_pcp_group().reduce_scatter(hidden_states, dim=0)
            hidden_states = hidden_states[: self.num_tokens_pcp]

        if self._uneven_dp_splits is not None:
            offset = self._uneven_dp_offset
            self._uneven_dp_splits = None
            self._uneven_dp_offset = 0
            dist.all_reduce(hidden_states, op=dist.ReduceOp.SUM, group=self.moe_config.dp_group.device_group)
            return hidden_states[offset : offset + self.num_tokens].contiguous()

        if self.moe_config.dp_size > 1:
            hidden_states = get_dp_group().reduce_scatter(hidden_states, 0)
            hidden_states = hidden_states[: self.num_tokens]
        return hidden_states
