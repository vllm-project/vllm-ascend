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

from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionMetadataBuilder as _RecurrentMetadataBuilder
else:
    # The concrete metadata builder comes next in the mixin's runtime MRO.
    _RecurrentMetadataBuilder = object


def prepare_recurrent_pcp_config(vllm_config: "VllmConfig") -> "VllmConfig":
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


def _has_unique_pcp_rows(context, local_tokens: int) -> bool:
    segments = getattr(context, "segments_by_rank", None)
    if segments is not None:
        # Each scheduled token must have exactly one owner for the inverse map.
        return sum(seg.num_tokens for chunks in segments for seg in chunks) == context.global_batch.num_tokens
    if getattr(context.global_batch, "is_dummy", False):
        # Replicated dummies may share global rows or use rank-private slices.
        return (
            getattr(context, "local_to_global_req_indices", None) is None
            and context.global_batch.num_tokens > local_tokens
        )
    return True


def can_scatter_pcp_rows(metadata, num_rows: int, *, graph_mode: CUDAGraphMode = CUDAGraphMode.NONE) -> bool:
    """Use the same rank-major layout for GDN normalization and PCP reduction."""
    # In dynamic PIECEWISE graphs the core runs eagerly but the output
    # collective is captured. Keep both in logical order across batches.
    if graph_mode == CUDAGraphMode.PIECEWISE:
        return False
    indices = getattr(metadata, "pcp_scatter_idx", None)
    mask = getattr(metadata, "pcp_scatter_mask", None)
    return (
        getattr(metadata, "pcp_has_unique_rows", True)
        and indices is not None
        and mask is not None
        and indices.shape == mask.shape == (num_rows,)
    )


class PCPRecurrentMetadataBuilderMixin(_RecurrentMetadataBuilder):
    decode_cudagraph_max_bs: int

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_recurrent_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel_config = vllm_config.parallel_config
        self.pcp_size = parallel_config.prefill_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.head_parallel_size = self.pcp_size * parallel_config.tensor_parallel_size
        capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, self.decode_cudagraph_max_bs)
        self._pcp_restore_idx = torch.zeros(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_restore_mask = torch.zeros(capacity * self.pcp_size, dtype=torch.bool, device=device)
        self._pcp_local_idx = torch.zeros(capacity, dtype=torch.long, device=device)
        self._pcp_local_mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        global_capacity = capacity * self.pcp_size
        scatter_capacity = (
            (global_capacity + self.head_parallel_size - 1) // self.head_parallel_size * self.head_parallel_size
        )
        self._pcp_scatter_idx = torch.zeros(scatter_capacity, dtype=torch.long, device=device)
        self._pcp_scatter_mask = torch.zeros(scatter_capacity, dtype=torch.bool, device=device)
        self._pcp_logical_idx = torch.arange(capacity * self.pcp_size, dtype=torch.long, device=device)

    def _attach_pcp(self, metadata, context):
        if context is None:
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None:
            raise ValueError("Recurrent PCP metadata requires the padded local token count")
        global_tokens = local_tokens * self.pcp_size
        scatter_tokens = (
            (global_tokens + self.head_parallel_size - 1) // self.head_parallel_size * self.head_parallel_size
        )
        restore = context.hidden_restore_idx[: context.global_batch.num_tokens]
        if (
            global_tokens > self._pcp_restore_idx.numel()
            or scatter_tokens > self._pcp_scatter_idx.numel()
            or restore.numel() > global_tokens
        ):
            raise ValueError("Recurrent PCP token permutation exceeds the input capacity")
        restore_idx = self._pcp_restore_idx[:global_tokens]
        restore_mask = self._pcp_restore_mask[:global_tokens]
        restore_idx.zero_()
        restore_idx[: restore.numel()].copy_(restore)
        restore_mask.zero_()
        restore_mask[: restore.numel()].fill_(True)
        # Invert the restore map once per step. With TP=1 each PCP rank owns
        # local_tokens consecutive slots, including its masked padding.
        scatter_idx = self._pcp_scatter_idx[:scatter_tokens]
        scatter_mask = self._pcp_scatter_mask[:scatter_tokens]
        scatter_idx.zero_()
        scatter_mask.zero_()
        logical_idx = self._pcp_logical_idx[: restore.numel()]
        scatter_idx.scatter_(0, restore, logical_idx)
        scatter_mask.scatter_(0, restore, torch.ones_like(restore, dtype=torch.bool))
        local_idx = self._pcp_local_idx[:local_tokens]
        local_mask = self._pcp_local_mask[:local_tokens]
        local_idx.zero_()
        local_mask.zero_()
        indices = context.local_token_indices
        if indices is None:
            # Capture/idle batches bypass partition_batch. Decode-sharded
            # dummies own disjoint requests; replicated dummies share them.
            start = self.pcp_rank * local_tokens if context.global_batch.num_tokens > local_tokens else 0
            indices = torch.arange(start, start + local_tokens, device=local_idx.device)
        local_idx[: indices.numel()].copy_(indices)
        local_mask[: indices.numel()].fill_(True)
        metadata.pcp_restore_idx = restore_idx
        metadata.pcp_restore_mask = restore_mask
        metadata.pcp_local_idx = local_idx
        metadata.pcp_local_mask = local_mask
        metadata.pcp_scatter_idx = scatter_idx
        metadata.pcp_scatter_mask = scatter_mask
        if self.pcp_size > 1 and self.head_parallel_size == self.pcp_size:
            metadata.pcp_has_unique_rows = _has_unique_pcp_rows(context, local_tokens)
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        return self._attach_pcp(metadata, getattr(common_attn_metadata, "pcp_context", None))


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
    if can_scatter_pcp_rows(metadata, output.shape[0], graph_mode=context.cudagraph_runtime_mode):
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
