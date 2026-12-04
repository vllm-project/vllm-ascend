# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-stable PCP token permutations for recurrent layers."""

from copy import copy
from typing import TYPE_CHECKING

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import get_pcp_group, get_tp_group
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


def uses_pcp_reduce_scatter(context: "AscendPCPAttentionContext", shard_decode_requests: bool) -> bool:
    """Use packed ReduceScatter for sharded decodes and pure prefills."""
    return shard_decode_requests or bool(context.global_batch.is_prefilling_np.all())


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
    _skip_replicated_decode_gather = True

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_recurrent_pcp_config(
            vllm_config, packed_output=self._packed_output and self._skip_replicated_decode_gather
        )
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel_config = vllm_config.parallel_config
        self.pcp_size = parallel_config.prefill_context_parallel_size
        self._is_pcp_decode_sharded = parallel_config.pcp_shard_decode_requests
        if self._packed_output and self.pcp_size <= 1:
            return
        capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, self.decode_cudagraph_max_bs)
        self._pcp_restore_idx = torch.zeros(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_restore_mask = torch.zeros(capacity * self.pcp_size, dtype=torch.bool, device=device)
        self._pcp_local_idx = torch.zeros(capacity, dtype=torch.long, device=device)
        self._pcp_local_mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        if self._packed_output and self.pcp_size > 1:
            self._pcp_gather_indices = torch.empty(capacity * self.pcp_size, dtype=torch.long, device=device)

    def _attach_pcp(self, metadata, context: "AscendPCPAttentionContext | None"):
        if context is None or (self._packed_output and self.pcp_size <= 1):
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None or (self._packed_output and local_tokens <= 0):
            raise ValueError("Recurrent PCP metadata requires a positive padded local token count")
        global_actual_tokens = context.global_batch.num_tokens
        local_mask = self._pcp_local_mask[:local_tokens]
        indices = context.local_token_indices
        if indices is None:
            # Capture/idle batches bypass partition_batch. Decode-sharded
            # dummies own disjoint requests; replicated dummies share them.
            start = get_pcp_group().rank_in_group * local_tokens if global_actual_tokens > local_tokens else 0
            count = local_tokens
            if self._packed_output:
                count = min(count, max(0, global_actual_tokens - start))
            indices = torch.arange(start, start + count, device=self._pcp_local_idx.device)
        metadata.pcp_local_idx = _stage_pcp_indices(self._pcp_local_idx, local_tokens, indices)
        local_mask.zero_()
        local_mask[: indices.numel()].fill_(True)
        metadata.pcp_local_mask = local_mask
        metadata.pcp_needs_token_gather = needs_pcp_token_gather(context, self._is_pcp_decode_sharded)
        if self._packed_output:
            metadata.pcp_output_indices = None
        if self._skip_replicated_decode_gather and not metadata.pcp_needs_token_gather:
            return metadata

        gather_rows = local_tokens * self.pcp_size
        restore = context.hidden_restore_idx[:global_actual_tokens]
        metadata.pcp_num_restored_tokens = restore.numel()
        metadata.pcp_restore_idx = _stage_pcp_indices(self._pcp_restore_idx, gather_rows, restore)
        metadata.pcp_restore_mask = self._pcp_restore_mask[:gather_rows]
        metadata.pcp_restore_mask.zero_()
        metadata.pcp_restore_mask[: restore.numel()].fill_(True)
        if (
            self._packed_output
            and metadata.pcp_needs_token_gather
            and uses_pcp_reduce_scatter(context, self._is_pcp_decode_sharded)
        ):
            metadata.pcp_output_indices = self._stage_packed_pcp_indices(context, gather_rows)
        return metadata

    def _stage_packed_pcp_indices(self, context: "AscendPCPAttentionContext", count: int) -> torch.Tensor:
        buffer = self._pcp_gather_indices
        source = context.padded_gather_idx
        if source is not None:
            if source.numel() != count:
                raise ValueError("Recurrent PCP packed permutation does not match the padded local token count")
            indices = _stage_pcp_indices(buffer, count, source)
        elif context.global_batch.is_dummy:
            global_tokens = context.global_batch.num_tokens_after_padding
            if count > buffer.numel() or global_tokens <= 0:
                raise ValueError("Invalid recurrent PCP dummy packed permutation capacity")
            indices = buffer[:count]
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

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        context = getattr(metadata, "pcp_context", None) if self._packed_output else None
        if context is None:
            context = getattr(common_attn_metadata, "pcp_context", None)
        return self._attach_pcp(metadata, context)


class PCPProjectionMetadataBuilderMixin(PCPRecurrentMetadataBuilderMixin):
    """Prepare packed PCP output for layers with a head-sharded projection."""

    _packed_output = True
    _skip_replicated_decode_gather = False


class PCPGLMMetadataBuilderMixin(PCPProjectionMetadataBuilderMixin):
    """Keep GLM's replicated decode path and its capture capacity rules."""

    _skip_replicated_decode_gather = True


def select_recurrent_pcp_tokens(
    tokens: torch.Tensor,
    indices: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    selected = torch.index_select(tokens, 0, indices, out=out)
    if valid_mask is not None:
        invalid_rows = ~valid_mask[:, None]
        if out is None:
            return selected.masked_fill(invalid_rows, 0)
        selected.masked_fill_(invalid_rows, 0)
    return selected


def finish_recurrent_pcp_output(
    output: torch.Tensor,
    metadata,
    *,
    select_rows: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return rank-local rows and clear their padding after PCP output reduction."""
    mask = getattr(metadata, "pcp_local_mask", None)
    if select_rows:
        return select_recurrent_pcp_tokens(output, metadata.pcp_local_idx, mask, out=out)
    if out is None:
        return output if mask is None else output.masked_fill(~mask[:, None], 0)
    out.copy_(output)
    if mask is not None:
        out.masked_fill_(~mask[:, None], 0)
    return out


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


def pcp_gather_tokens(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """All-gather token rows and restore request order at the padded extent."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    return gather_recurrent_pcp_tokens(
        hidden_states,
        get_pcp_group(),
        metadata.pcp_restore_idx if metadata is not None else None,
        metadata.pcp_restore_mask if metadata is not None else None,
    )


def pcp_gather_tokens_fake(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0] * pcp_size, hidden_states.shape[1]))


def reduce_recurrent_pcp_projection(
    partial: torch.Tensor, pcp_group, output_indices: torch.Tensor | None
) -> torch.Tensor:
    if output_indices is not None:
        return pcp_group.reduce_scatter(partial[output_indices], dim=0)
    return pcp_group.all_reduce(partial)


@eager_break_during_capture
def recurrent_pcp_reduce_output(partial: torch.Tensor, output: torch.Tensor, reduce_tp: bool, layer_name: str) -> None:
    """Reduce head partials and write the current rank's padded token rows."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    indices = getattr(metadata, "pcp_output_indices", None)
    reduced = reduce_recurrent_pcp_projection(partial, get_pcp_group(), indices)
    if reduce_tp:
        reduced = get_tp_group().all_reduce(reduced)
    finish_recurrent_pcp_output(
        reduced if metadata is not None else reduced[: output.shape[0]],
        metadata,
        select_rows=metadata is not None and indices is None,
        out=output,
    )


def recurrent_pcp_reduce_output_fake(
    partial: torch.Tensor, output: torch.Tensor, reduce_tp: bool, layer_name: str
) -> None:
    return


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
    op_name="recurrent_pcp_reduce_output",
    op_func=recurrent_pcp_reduce_output,
    mutates_args=["output"],
    fake_impl=recurrent_pcp_reduce_output_fake,
)
