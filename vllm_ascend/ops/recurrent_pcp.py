# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-stable PCP token permutations for recurrent layers."""

from copy import copy
from typing import TYPE_CHECKING

import torch
from vllm.distributed import get_pcp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import RecurrentConfig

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
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.enable_pcp_block_layout = RecurrentConfig.from_additional_config(
            vllm_config.additional_config or {}
        ).enable_pcp_block_layout
        if self.enable_pcp_block_layout:
            self.tp_rank = get_tp_group().rank_in_group
            scatter_capacity = (capacity + (-capacity % self.tp_size)) * self.pcp_size
            self._pcp_scatter_idx = torch.zeros(scatter_capacity, dtype=torch.long, device=device)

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
        if self.enable_pcp_block_layout:
            # The TP x PCP group returns PCP-major, TP-minor token shards.
            tp_padding = -local_tokens % self.tp_size
            rows_per_owner = local_tokens + tp_padding
            scatter_idx = self._pcp_scatter_idx[: rows_per_owner * self.pcp_size]
            scatter_idx.zero_()
            owner_rows = scatter_idx.view(self.pcp_size, rows_per_owner)
            if context.padded_gather_idx is not None:
                # The inverse gather map contains only the canonical owner of a
                # replicated short request. Preserve all owners on block exit.
                owner_rows[:, :local_tokens].copy_(context.padded_gather_idx.view(self.pcp_size, local_tokens))
            elif context.global_batch.num_tokens <= local_tokens:
                # Replicated dummy batches have no runner partition map.
                owner_rows[:, :local_tokens].copy_(local_idx.expand(self.pcp_size, -1))
            else:
                # Sharded dummy batches assign one owner to each logical row.
                logical_idx = torch.arange(restore.numel(), device=restore.device)
                dst = restore + (restore // local_tokens) * tp_padding if tp_padding else restore
                scatter_idx.scatter_(0, dst, logical_idx)
            metadata.pcp_scatter_idx = scatter_idx
            rows_per_tp_rank = rows_per_owner // self.tp_size
            start = self.tp_rank * rows_per_tp_rank
            rows = slice(start, start + rows_per_tp_rank)
            padded_local_mask = torch.nn.functional.pad(local_mask, (0, tp_padding)) if tp_padding else local_mask
            metadata.pcp_block_local_idx = owner_rows[self.pcp_rank, rows]
            metadata.pcp_block_local_mask = padded_local_mask[rows]
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        return self._attach_pcp(metadata, getattr(common_attn_metadata, "pcp_context", None))


def select_pcp_rows(output: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    if output.shape[0] == 0:
        return output.new_zeros((indices.numel(), output.shape[1]))
    selected = output.index_select(0, indices)
    return selected if valid is None else selected.masked_fill(~valid[:, None], 0)


def pcp_gather_tokens(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """All-gather token rows and restore request order at the padded extent."""
    context = get_forward_context()
    gathered = get_pcp_group().all_gather(hidden_states.contiguous(), dim=0)
    metadata = (context.attn_metadata or {}).get(layer_name)
    if metadata is None:
        # Profiling may omit the recurrent metadata. Keep the gathered extent.
        return gathered
    output = gathered.index_select(0, metadata.pcp_restore_idx)
    return output.masked_fill(~metadata.pcp_restore_mask[:, None], 0)


def pcp_gather_tokens_fake(hidden_states: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0] * pcp_size, hidden_states.shape[1]))


def pcp_scatter_tokens(output: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    """Select and pad the current rank's rows from a restored tensor."""
    metadata = (get_forward_context().attn_metadata or {}).get(layer_name)
    if metadata is None:
        return output[: output.shape[0] // pcp_size].clone()
    return select_pcp_rows(output, metadata.pcp_local_idx, metadata.pcp_local_mask)


def pcp_scatter_tokens_fake(output: torch.Tensor, pcp_size: int, layer_name: str) -> torch.Tensor:
    return output.new_empty((output.shape[0] // pcp_size, output.shape[1]))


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
