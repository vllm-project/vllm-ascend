# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-stable PCP token permutations for recurrent layers."""

from copy import copy
from typing import TYPE_CHECKING

import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionMetadataBuilder as _RecurrentMetadataBuilder

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext
else:
    # The concrete metadata builder comes next in the mixin's runtime MRO.
    _RecurrentMetadataBuilder = object


def prepare_recurrent_pcp_config(vllm_config: "VllmConfig", *, packed_output: bool = True) -> "VllmConfig":
    if packed_output and not (
        vllm_config.parallel_config.pcp_shard_decode_requests
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        return vllm_config
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    if pcp_size > 1:
        # Runner capture sizes count local tokens. Recurrence uses the
        # global batch, including requests owned by other decode shards.
        vllm_config = copy(vllm_config)
        vllm_config.compilation_config = copy(vllm_config.compilation_config)
        capture_size = vllm_config.compilation_config.max_cudagraph_capture_size
        if capture_size is not None:
            vllm_config.compilation_config.max_cudagraph_capture_size = capture_size * pcp_size
    return vllm_config


def needs_pcp_token_gather(context: "AscendPCPAttentionContext", shard_decode_requests: bool) -> bool:
    """Replicated pure decode already has the full token sequence on each rank."""
    return shard_decode_requests or context.global_batch.has_prefill


def _stage_pcp_indices(buffer: torch.Tensor, count: int, source: torch.Tensor) -> torch.Tensor:
    live_count = source.numel()
    if count > buffer.numel() or live_count > count:
        raise ValueError("Recurrent PCP token permutation exceeds the input capacity")
    indices = buffer[:count]
    indices[:live_count].copy_(source)
    if live_count < count:
        indices[live_count:].zero_()
    return indices


class PCPRecurrentMetadataBuilderMixin(_RecurrentMetadataBuilder):
    """Build fixed-size masked PCP token layouts for recurrent layers."""

    decode_cudagraph_max_bs: int
    _packed_output = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_recurrent_pcp_config(vllm_config, packed_output=self._packed_output)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel_config = vllm_config.parallel_config
        self.pcp_size = parallel_config.prefill_context_parallel_size
        self._is_pcp_decode_sharded = parallel_config.pcp_shard_decode_requests
        if not self._packed_output:
            self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        if self._packed_output and self.pcp_size <= 1:
            return
        capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, self.decode_cudagraph_max_bs)
        self._init_pcp_buffers(capacity, device)

    def _init_pcp_buffers(self, capacity: int, device: torch.device) -> None:
        self._pcp_restore_idx = torch.zeros(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_restore_mask = torch.zeros(capacity * self.pcp_size, dtype=torch.bool, device=device)
        self._pcp_local_idx = torch.zeros(capacity, dtype=torch.long, device=device)
        self._pcp_local_mask = torch.zeros(capacity, dtype=torch.bool, device=device)

    def _attach_pcp(self, metadata, context: "AscendPCPAttentionContext | None"):
        if context is None:
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None:
            raise ValueError("Recurrent PCP metadata requires a positive padded local token count")
        global_actual_tokens = context.global_batch.num_tokens
        local_mask = self._pcp_local_mask[:local_tokens]
        indices = context.local_token_indices
        if indices is None:
            # Capture/idle batches bypass partition_batch. Decode-sharded
            # dummies own disjoint requests; replicated dummies share them.
            start = get_pcp_group().rank_in_group * local_tokens if global_actual_tokens > local_tokens else 0
            indices = torch.arange(start, start + local_tokens, device=self._pcp_local_idx.device)
        metadata.pcp_local_idx = _stage_pcp_indices(self._pcp_local_idx, local_tokens, indices)
        local_mask.zero_()
        local_mask[: indices.numel()].fill_(True)
        metadata.pcp_local_mask = local_mask
        gather_rows = local_tokens * self.pcp_size
        restore = context.hidden_restore_idx[:global_actual_tokens]
        metadata.pcp_restore_idx = _stage_pcp_indices(self._pcp_restore_idx, gather_rows, restore)
        metadata.pcp_restore_mask = self._pcp_restore_mask[:gather_rows]
        metadata.pcp_restore_mask.zero_()
        metadata.pcp_restore_mask[: restore.numel()].fill_(True)
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        context = getattr(metadata, "pcp_context", None) if self._packed_output else None
        if context is None:
            context = getattr(common_attn_metadata, "pcp_context", None)
        return self._attach_pcp(metadata, context)


class PCPProjectionMetadataBuilderMixin(PCPRecurrentMetadataBuilderMixin):
    """Use runner restore indices and stage the packed output layout for head-sharded layers."""

    _packed_output = True
    _uses_fixed_restore = True
    _skip_replicated_decode_gather = False
    _uses_scatter_op = True

    def _init_pcp_buffers(self, capacity: int, device: torch.device) -> None:
        self._pcp_gather_indices = torch.empty(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_local_padding = torch.empty(capacity, dtype=torch.bool, device=device)
        if self._uses_scatter_op and self._is_pcp_decode_sharded:
            self._pcp_scatter_mask = torch.empty(capacity * self.pcp_size, dtype=torch.bool, device=device)

    def _attach_pcp(self, metadata, context: "AscendPCPAttentionContext | None"):
        if context is None or self.pcp_size <= 1:
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None or local_tokens <= 0:
            raise ValueError("Recurrent PCP metadata requires a positive padded local token count")
        rank = get_pcp_group().rank_in_group
        start = rank * local_tokens
        if context.local_token_indices is not None:
            live_local_rows = context.local_token_indices.numel()
            if live_local_rows > local_tokens:
                raise ValueError("Recurrent PCP local token layout exceeds the padded local token count")
        else:
            global_tokens = context.global_batch.num_tokens
            offset = start if global_tokens > local_tokens else 0
            live_local_rows = min(local_tokens, max(0, global_tokens - offset))
        # Refresh the captured padding mask once per batch for all layers in the group.
        if local_tokens > self._pcp_local_padding.numel():
            raise ValueError("Recurrent PCP local token layout exceeds the metadata buffer capacity")
        padding = self._pcp_local_padding[:local_tokens]
        padding[:live_local_rows].fill_(False)
        padding[live_local_rows:].fill_(True)
        metadata.pcp_local_padding = padding
        metadata.pcp_context = context
        metadata.pcp_output_indices = None
        metadata.pcp_local_output_indices = None
        gather_tokens = not self._skip_replicated_decode_gather or needs_pcp_token_gather(
            context, self._is_pcp_decode_sharded
        )
        metadata.pcp_needs_token_gather = gather_tokens
        count = local_tokens * self.pcp_size
        if gather_tokens:
            if self._uses_fixed_restore:
                metadata.pcp_fixed_hidden_restore_idx = context.fixed_hidden_restore_idx(count)
            rank_rows = slice(start, start + local_tokens)
            # Only GLM chooses its collective per batch. Kimi and Qwen keep it fixed across graph replays.
            if self._is_pcp_decode_sharded or (
                not self._uses_scatter_op and context.global_batch.is_prefilling_np.all()
            ):
                indices = self._stage_packed_pcp_indices(context, count)
                metadata.pcp_output_indices = indices
                metadata.pcp_local_output_indices = indices[rank_rows]
                if self._uses_scatter_op:
                    # Packed padding aliases token zero. Only restored destinations are live.
                    mask = self._pcp_scatter_mask[:count]
                    mask.zero_()
                    mask.index_fill_(0, context.hidden_restore_idx[: context.global_batch.num_tokens], True)
                    metadata.pcp_scatter_mask = mask
            elif context.local_token_indices is not None:
                # The runner may extend replicated decode rows after upstream partitioning.
                metadata.pcp_local_output_indices = _stage_pcp_indices(
                    self._pcp_gather_indices[rank_rows], local_tokens, context.local_token_indices
                )
            else:
                metadata.pcp_local_output_indices = self._stage_packed_pcp_indices(context, count)[rank_rows]
        return metadata

    def _stage_packed_pcp_indices(self, context: "AscendPCPAttentionContext", count: int) -> torch.Tensor:
        indices = self._pcp_gather_indices[:count]
        source = context.padded_gather_idx
        if source is not None:
            if source.numel() != count:
                raise ValueError("Recurrent PCP packed permutation does not match the padded local token count")
            indices.copy_(source)
        elif context.global_batch.is_dummy:
            global_tokens = context.global_batch.num_tokens_after_padding
            if global_tokens <= 0:
                raise ValueError("Invalid recurrent PCP dummy packed permutation capacity")
            torch.arange(count, device=indices.device, out=indices)
            if global_tokens == context.local_num_tokens:
                # Nonuniform profiling and replicated decode share one global view.
                indices.remainder_(global_tokens)
            else:
                # Sharded capture has disjoint rank segments, with capped global padding.
                indices.masked_fill_(indices >= global_tokens, 0)
        else:
            raise ValueError("Recurrent PCP runtime metadata requires a packed token layout")
        return indices


def select_recurrent_pcp_tokens(
    tokens: torch.Tensor,
    indices: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if valid_mask is not None and out is None and tokens.device.type == "npu":
        from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask

        return pcp_index_mask(tokens, indices, valid_mask)
    selected = torch.index_select(tokens, 0, indices, out=out)
    if valid_mask is not None:
        invalid_rows = ~valid_mask[:, None]
        if out is None:
            return selected.masked_fill(invalid_rows, 0)
        selected.masked_fill_(invalid_rows, 0)
    return selected


def gather_recurrent_pcp_tokens(
    hidden_states: torch.Tensor,
    pcp_group,
    restore_indices: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    gathered = pcp_group.all_gather(hidden_states.contiguous(), dim=0)
    if restore_indices is None:
        # Profiling may omit the recurrent metadata. Keep the gathered extent.
        return gathered
    return select_recurrent_pcp_tokens(gathered, restore_indices, valid_mask)


def gather_fixed_recurrent_pcp_tokens(hidden_states: torch.Tensor, pcp_group, indices: torch.Tensor) -> torch.Tensor:
    return gather_recurrent_pcp_tokens(hidden_states, pcp_group, indices.clamp_min(0), indices >= 0)


def pcp_gather_tokens(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """All-gather token rows and restore request order at the padded extent."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    group = get_pcp_group()
    fixed_indices = getattr(metadata, "pcp_fixed_hidden_restore_idx", None)
    if fixed_indices is not None:
        return gather_fixed_recurrent_pcp_tokens(hidden_states, group, fixed_indices)
    return gather_recurrent_pcp_tokens(
        hidden_states,
        group,
        metadata.pcp_restore_idx if metadata is not None else None,
        metadata.pcp_restore_mask if metadata is not None else None,
    )


def pcp_gather_tokens_fake(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0] * pcp_size, hidden_states.shape[1]))


def reduce_recurrent_pcp_projection(
    partial: torch.Tensor, pcp_group, output_indices: torch.Tensor | slice | None, *, tp_group=None
) -> torch.Tensor:
    """Combine the head contributions, then reduce over TP if the decoder has not deferred it."""
    if pcp_group.world_size > 1:
        if output_indices is None:
            partial = pcp_group.all_reduce(partial)
        else:
            partial = pcp_group.reduce_scatter(partial[output_indices], dim=0)
    if tp_group is not None:
        return tp_group.all_reduce(partial)
    return partial


def finish_recurrent_pcp_projection(
    output: torch.Tensor,
    metadata,
    local_tokens: int,
    *,
    select_rows: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write the padded local extent without resizing the caller's graph buffer."""
    if out is not None:
        if out.shape[0] < local_tokens:
            raise ValueError("Recurrent PCP output buffer is smaller than the padded local token count")
        out = out[:local_tokens]
    indices = getattr(metadata, "pcp_local_output_indices", None)
    if select_rows and indices is not None:
        if indices.numel() != local_tokens:
            raise ValueError("Recurrent PCP local permutation does not match the output extent")
        output = torch.index_select(output, 0, indices, out=out)
    else:
        output = output[:local_tokens]
        if out is not None:
            out.copy_(output)
            output = out
    padding = getattr(metadata, "pcp_local_padding", None)
    if padding is not None:
        if out is None:
            return output.masked_fill(padding[:, None], 0)
        output.masked_fill_(padding[:, None], 0)
    return output


def pcp_scatter_tokens(output: torch.Tensor, pcp_size: int, layer_name: str, packed: bool = False) -> torch.Tensor:
    """Pack all ranks before ReduceScatter or select local rows after AllReduce."""
    context = get_forward_context()
    metadata = (context.attn_metadata or {}).get(layer_name)
    if metadata is None:
        # Profiling can omit metadata, but capturing this fallback would bypass all future permutations.
        if context.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            raise RuntimeError(f"Missing PCP scatter metadata during graph execution for {layer_name}")
        return output.clone() if packed else output[: output.shape[0] // pcp_size].clone()
    if packed:
        return select_recurrent_pcp_tokens(output, metadata.pcp_output_indices, metadata.pcp_scatter_mask)
    return select_recurrent_pcp_tokens(output, metadata.pcp_local_output_indices, ~metadata.pcp_local_padding)


def pcp_scatter_tokens_fake(output: torch.Tensor, pcp_size: int, layer_name: str, packed: bool = False) -> torch.Tensor:
    rows = output.shape[0] if packed else output.shape[0] // pcp_size
    return output.new_empty((rows, output.shape[1]))


# Fake shapes depend only on input shapes and configured parallel size. Python
# request metadata stays outside Dynamo; tensor permutations and collectives
# remain capturable in PIECEWISE/FULL graphs. Builders refresh stable buffers.
direct_register_custom_op(
    op_name="pcp_gather_tokens",
    op_func=pcp_gather_tokens,
    mutates_args=[],
    fake_impl=pcp_gather_tokens_fake,
)
direct_register_custom_op(
    op_name="pcp_scatter_tokens",
    op_func=pcp_scatter_tokens,
    mutates_args=[],
    fake_impl=pcp_scatter_tokens_fake,
)
