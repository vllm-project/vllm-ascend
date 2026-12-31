# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-stable PCP token permutations for recurrent layers."""

from copy import copy
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import has_requests_to_run_as_prefill
from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionMetadataBuilder as _RecurrentMetadataBuilder
else:
    # The concrete metadata builder comes next in the mixin's runtime MRO.
    _RecurrentMetadataBuilder = object


def prepare_recurrent_pcp_config(vllm_config: "VllmConfig") -> "VllmConfig":
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    if (
        pcp_size > 1
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
        and vllm_config.parallel_config.pcp_shard_decode_requests
    ):
        # Runner capture sizes count local tokens. Recurrence uses the
        # global batch, including requests owned by other decode shards.
        vllm_config = copy(vllm_config)
        vllm_config.compilation_config = copy(vllm_config.compilation_config)
        capture_size = vllm_config.compilation_config.max_cudagraph_capture_size
        if capture_size is not None:
            vllm_config.compilation_config.max_cudagraph_capture_size = capture_size * pcp_size
    return vllm_config


def stage_rows(indices: torch.Tensor, mask: torch.Tensor, source: torch.Tensor, count: int):
    """Refresh captured indices and validity in place, including the previous batch's tail."""
    if source.numel() > count or count > indices.numel():
        raise ValueError("Recurrent PCP token permutation exceeds the input capacity")
    indices = indices[:count]
    mask = mask[:count]
    live = source.numel()
    indices[:live].copy_(source)
    indices[live:].zero_()
    mask[:live].fill_(True)
    mask[live:].fill_(False)
    return indices, mask


def projection_metadata(layer_name: str):
    """PIECEWISE reuses the same graph for all ownership patterns at a given size."""
    if torch.compiler.is_compiling():
        return None
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        return None
    return (context.attn_metadata or {}).get(layer_name)


def can_scatter_pcp_rows(metadata, *, graph_mode: CUDAGraphMode = CUDAGraphMode.NONE) -> bool:
    """Use the same rank-major layout for GDN normalization and PCP reduction."""
    # In dynamic PIECEWISE graphs the core runs eagerly but the output
    # collective is captured. Keep both in logical order across batches.
    return graph_mode != CUDAGraphMode.PIECEWISE and metadata.pcp_has_unique_rows


class PCPRecurrentMetadataBuilderMixin(_RecurrentMetadataBuilder):
    decode_cudagraph_max_bs: int

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_recurrent_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel_config = vllm_config.parallel_config
        self.pcp_size = parallel_config.prefill_context_parallel_size
        self._is_pcp_decode_sharded = parallel_config.pcp_shard_decode_requests
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.head_parallel_size = self.pcp_size * parallel_config.tensor_parallel_size
        capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, self.decode_cudagraph_max_bs)
        if self.pcp_size > 1:
            self._init_pcp_buffers(capacity, device)

    def _init_pcp_buffers(self, capacity, device):
        self._pcp_restore_idx = torch.zeros(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_restore_mask = torch.zeros(capacity * self.pcp_size, dtype=torch.bool, device=device)
        self._pcp_local_idx = torch.zeros(capacity, dtype=torch.long, device=device)
        self._pcp_local_mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        self._pcp_local_padding = torch.empty_like(self._pcp_local_mask)
        global_capacity = capacity * self.pcp_size
        scatter_capacity = (
            (global_capacity + self.head_parallel_size - 1) // self.head_parallel_size * self.head_parallel_size
        )
        self._pcp_scatter_idx = torch.zeros(scatter_capacity, dtype=torch.long, device=device)
        self._pcp_scatter_mask = torch.zeros(scatter_capacity, dtype=torch.bool, device=device)
        self._pcp_logical_idx = torch.arange(capacity * self.pcp_size, dtype=torch.long, device=device)

    def _attach_pcp(self, metadata, context):
        if context is None or self.pcp_size == 1:
            return metadata
        local_tokens = context.local_num_tokens
        if not local_tokens:
            raise ValueError("Recurrent PCP metadata requires the padded local token count")
        global_tokens = local_tokens * self.pcp_size
        scatter_tokens = (
            (global_tokens + self.head_parallel_size - 1) // self.head_parallel_size * self.head_parallel_size
        )
        batch = context.global_batch
        restore = context.hidden_restore_idx[: batch.num_tokens]
        if (
            global_tokens > self._pcp_restore_idx.numel()
            or scatter_tokens > self._pcp_scatter_idx.numel()
            or restore.numel() > global_tokens
        ):
            raise ValueError("Recurrent PCP token permutation exceeds the input capacity")
        metadata.pcp_context = context
        metadata.pcp_has_unique_rows = getattr(context, "has_unique_rows", False)
        # Unsharded dummies bypass partitioning. Real batches can run prompt tails as decode.
        metadata.pcp_replicated = (
            not self._is_pcp_decode_sharded
            and not metadata.pcp_has_unique_rows
            and (batch.is_dummy or (batch.num_tokens > 0 and not has_requests_to_run_as_prefill(batch)))
        )
        metadata.pcp_restore_idx, metadata.pcp_restore_mask = stage_rows(
            self._pcp_restore_idx, self._pcp_restore_mask, restore, global_tokens
        )
        indices = context.local_token_indices
        if indices is None:
            # Capture dummies bypass partitioning. Reuse the preallocated logical range.
            start = self.pcp_rank * local_tokens if batch.num_tokens > local_tokens else 0
            indices = self._pcp_logical_idx[start : start + local_tokens]
        metadata.pcp_local_idx, metadata.pcp_local_mask = stage_rows(
            self._pcp_local_idx, self._pcp_local_mask, indices, local_tokens
        )
        metadata.pcp_local_padding = self._pcp_local_padding[:local_tokens]
        torch.logical_not(metadata.pcp_local_mask, out=metadata.pcp_local_padding)
        scatter_idx = self._pcp_scatter_idx[:scatter_tokens]
        scatter_mask = self._pcp_scatter_mask[:scatter_tokens]
        # Only disjoint rows have an inverse. For replicated rows the writer map
        # contains a single owner and cannot be used to select each rank's output.
        packed = getattr(context, "padded_gather_idx", None)
        if metadata.pcp_has_unique_rows and packed is not None:
            if packed.numel() != global_tokens:
                raise ValueError("Recurrent PCP packed permutation does not match the padded extent")
            scatter_idx[:global_tokens].copy_(packed)
            scatter_idx[global_tokens:].zero_()
        else:
            scatter_idx.zero_()
            scatter_idx.scatter_(0, restore, self._pcp_logical_idx[: restore.numel()])
        scatter_mask.zero_()
        scatter_mask.index_fill_(0, restore, True)
        metadata.pcp_scatter_idx = scatter_idx
        metadata.pcp_scatter_mask = scatter_mask
        metadata.pcp_output_indices = scatter_idx[:global_tokens] if metadata.pcp_has_unique_rows else None
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        context = getattr(metadata, "pcp_context", None)
        if context is None:
            context = getattr(common_attn_metadata, "pcp_context", None)
        return self._attach_pcp(metadata, context)


def select_pcp_rows(tokens, indices, mask=None):
    if mask is None:
        return torch.index_select(tokens, 0, indices)
    if tokens.device.type == "npu":
        return pcp_index_mask(tokens, indices, mask)
    return torch.index_select(tokens, 0, indices).masked_fill_(~mask[:, None], 0)


def gather_recurrent_input(hidden_states, pcp_group, layer_name, metadata):
    if metadata is None:
        # TODO: Remove the fixed-shape custom op once Dynamo PIECEWISE is retired.
        return torch.ops.vllm.pcp_gather_tokens(hidden_states, pcp_group.world_size, layer_name)
    if metadata.pcp_replicated:
        return hidden_states
    gathered = pcp_group.all_gather(hidden_states.contiguous(), dim=0)
    return select_pcp_rows(gathered, metadata.pcp_restore_idx, metadata.pcp_restore_mask)


def finish_pcp_projection(output, metadata, local_tokens, *, select_rows, out=None):
    """Select mixed rows or trim a reduced shard without resizing graph output storage."""
    if out is not None:
        if out.shape[0] < local_tokens:
            raise ValueError("Recurrent PCP output buffer is smaller than the padded local token count")
        out = out[:local_tokens]
    if select_rows:
        if out is None and output.device.type == "npu":
            return pcp_index_mask(output, metadata.pcp_local_idx, metadata.pcp_local_mask)
        output = torch.index_select(output, 0, metadata.pcp_local_idx, out=out)
    else:
        output = output[:local_tokens]
        if out is not None:
            out.copy_(output)
            output = out
    padding = getattr(metadata, "pcp_local_padding", None)
    if padding is not None:
        output.masked_fill_(padding[:, None], 0)
    return output


def pcp_gather_tokens(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """All-gather token rows and restore request order at the padded extent."""
    context = get_forward_context()
    gathered = get_pcp_group().all_gather(hidden_states.contiguous(), dim=0)
    metadata = (context.attn_metadata or {}).get(layer_name)
    if metadata is None:
        # Profiling may omit the recurrent metadata. Keep the gathered extent.
        return gathered
    return pcp_index_mask(gathered, metadata.pcp_restore_idx, metadata.pcp_restore_mask)


def pcp_gather_tokens_fake(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0] * pcp_size, hidden_states.shape[1]))


def pcp_scatter_tokens(output: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """Select and pad the current rank's rows from a restored tensor."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    if metadata is None:
        return output[: output.shape[0] // pcp_size].clone()
    return pcp_index_mask(output, metadata.pcp_local_idx, metadata.pcp_local_mask)


def pcp_scatter_tokens_fake(output: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return output.new_empty((output.shape[0] // pcp_size, output.shape[1]))


def pcp_reduce_scatter_or_select(output: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """Finish a TP=1 projection using the layout selected by the packed GDN core."""
    context = get_forward_context()
    metadata = (context.attn_metadata or {}).get(layer_name)
    if metadata is None:
        return output[: output.shape[0] // pcp_size].clone()
    pcp_group = get_pcp_group()
    if can_scatter_pcp_rows(metadata, graph_mode=context.cudagraph_runtime_mode):
        return pcp_group.reduce_scatter(output.contiguous(), dim=0)
    return pcp_index_mask(pcp_group.all_reduce(output), metadata.pcp_local_idx, metadata.pcp_local_mask)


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
direct_register_custom_op(
    op_name="pcp_reduce_scatter_or_select",
    op_func=pcp_reduce_scatter_or_select,
    mutates_args=[],
    fake_impl=pcp_scatter_tokens_fake,
)
