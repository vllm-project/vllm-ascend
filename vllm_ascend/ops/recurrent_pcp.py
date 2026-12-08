# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-stable PCP token permutations for recurrent layers."""

from copy import copy
from typing import TYPE_CHECKING

import torch
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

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


class PCPRecurrentMetadataBuilderMixin(_RecurrentMetadataBuilder):
    decode_cudagraph_max_bs: int

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_recurrent_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, self.decode_cudagraph_max_bs)
        self._pcp_restore_idx = torch.zeros(capacity * self.pcp_size, dtype=torch.long, device=device)
        self._pcp_restore_mask = torch.zeros(capacity * self.pcp_size, dtype=torch.bool, device=device)
        self._pcp_local_idx = torch.zeros(capacity, dtype=torch.long, device=device)
        self._pcp_local_mask = torch.zeros(capacity, dtype=torch.bool, device=device)

    def _attach_pcp(self, metadata, context):
        if context is None:
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None:
            raise ValueError("Recurrent PCP metadata requires the padded local token count")
        global_tokens = local_tokens * self.pcp_size
        restore = context.hidden_restore_idx[: context.global_batch.num_tokens]
        if global_tokens > self._pcp_restore_idx.numel() or restore.numel() > global_tokens:
            raise ValueError("Recurrent PCP token permutation exceeds the input capacity")
        restore_idx = self._pcp_restore_idx[:global_tokens]
        restore_mask = self._pcp_restore_mask[:global_tokens]
        restore_idx.zero_()
        restore_idx[: restore.numel()].copy_(restore)
        restore_mask.zero_()
        restore_mask[: restore.numel()].fill_(True)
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
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        return self._attach_pcp(metadata, getattr(common_attn_metadata, "pcp_context", None))


def pcp_gather_tokens(
    hidden_states: torch.Tensor, pcp_size: int, layer_name: str, restore_order: bool = True
) -> torch.Tensor:
    """All-gather token rows and restore request order at the padded extent."""
    context = get_forward_context()
    gathered = get_pcp_group().all_gather(hidden_states.contiguous(), dim=0)
    metadata = (context.attn_metadata or {}).get(layer_name)
    if metadata is None or not restore_order:
        # Profiling may omit the recurrent metadata. Logical shards are already ordered.
        return gathered
    output = gathered.index_select(0, metadata.pcp_restore_idx)
    return output.masked_fill(~metadata.pcp_restore_mask[:, None], 0)


def pcp_gather_tokens_fake(
    hidden_states: torch.Tensor, pcp_size: int, layer_name: str, restore_order: bool = True
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0] * pcp_size, hidden_states.shape[1]))


def pcp_scatter_tokens(
    output: torch.Tensor, pcp_size: int, layer_name: str, logical_shards: bool = False
) -> torch.Tensor:
    """Select and pad the current rank's rows from a restored tensor."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    if logical_shards:
        local_tokens = output.shape[0] // pcp_size
        start = get_pcp_group().rank_in_group * local_tokens
        local_output = output[start : start + local_tokens]
        if metadata is None:
            return local_output.clone()
        return local_output.masked_fill(~metadata.pcp_restore_mask[start : start + local_tokens, None], 0)
    if metadata is None:
        return output[: output.shape[0] // pcp_size].clone()
    local_output = output.index_select(0, metadata.pcp_local_idx)
    return local_output.masked_fill(~metadata.pcp_local_mask[:, None], 0)


def pcp_scatter_tokens_fake(
    output: torch.Tensor, pcp_size: int, layer_name: str, logical_shards: bool = False
) -> torch.Tensor:
    return output.new_empty((output.shape[0] // pcp_size, output.shape[1]))


def pcp_relayout_tokens(hidden_states: torch.Tensor, layer_name: str, to_logical: bool) -> torch.Tensor:
    """Redistribute a local HC residual at a recurrent-block boundary.

    Only TP1 is supported. Metadata buffers are refreshed by the builder and
    remain at stable addresses. Invalid destinations are explicitly zeroed.
    No cache state or request ownership is changed by this activation layout.
    """
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    if metadata is None:
        return hidden_states.clone()
    group = get_pcp_group()
    gathered = group.all_gather(hidden_states.contiguous(), dim=0)
    if to_logical:
        start = group.rank_in_group * hidden_states.shape[0]
        stop = start + hidden_states.shape[0]
        indices = metadata.pcp_restore_idx[start:stop]
        mask = metadata.pcp_restore_mask[start:stop]
    else:
        indices = metadata.pcp_local_idx
        mask = metadata.pcp_local_mask
    return gathered.index_select(0, indices).masked_fill(~mask[:, None], 0)


def pcp_relayout_tokens_fake(hidden_states: torch.Tensor, layer_name: str, to_logical: bool) -> torch.Tensor:
    return torch.empty_like(hidden_states)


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
    op_name="pcp_relayout_tokens",
    op_func=pcp_relayout_tokens,
    mutates_args=[],
    fake_impl=pcp_relayout_tokens_fake,
)
