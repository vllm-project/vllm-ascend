# SPDX-License-Identifier: Apache-2.0
"""QSA's original-token and compressed-group coordinates under DCP."""

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.attention.context_parallel.kv_chunk_utils import (
    DCPKVPlan,
    gather_kv_rows,
    kv_cache_row_bytes,
    needs_kv_chunks,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import (
    build_sfa_dcp_compact_kv_metadata,
)


def configure_qsa_dcp(parallel, compress_ratio: int) -> None:
    if parallel.decode_context_parallel_size == 1:
        return
    if compress_ratio != 4:
        raise ValueError("QSA DCP GBSA requires compression ratio 4")
    if parallel.decode_context_parallel_size > parallel.prefill_context_parallel_size:
        raise ValueError("QSA DCP must not exceed PCP size; DCP groups may span only the PCP axis")
    interleave = parallel.cp_kv_cache_interleave_size
    if interleave == 1 and parallel._allow_auto_resolve_cp_interleave_size:
        from vllm_ascend.models.qwen4_exp.gbsa import GBSA_PAGE_SIZE

        # Resolve once in operator-page units; later manager-block growth must
        # preserve this layout, just as it preserves an explicit interleave.
        parallel.cp_kv_cache_interleave_size = GBSA_PAGE_SIZE
        logger.info("QSA DCP selects cp_kv_cache_interleave_size=%d for page-aligned KV gather.", GBSA_PAGE_SIZE)
    elif interleave < compress_ratio or interleave % compress_ratio:
        raise ValueError(
            f"QSA DCP requires cp_kv_cache_interleave_size to be a positive multiple of {compress_ratio}; "
            "a compression group must have one KV owner"
        )


def prepare_qsa_dcp_prefill(
    metadata, common, world: int, interleave: int, block_size: int, compress_ratio: int = 1
) -> None:
    """Prepare the full cache view for PCP-local queries, once per step.

    Reuse SFA's page mapping when aligned; otherwise repack the receiving
    requests. All senders supply the same compact allocated pages, including
    receivers with no queries.
    """
    context = common.pcp_context
    group = common.pcp_cache_group_idx
    global_table = context.global_block_tables[group][: context.global_batch.num_reqs]
    allocated = context.global_block_table_num_blocks[group]
    unit = interleave // compress_ratio
    local_requests = list(context.local_to_global_req_indices)
    metadata.qsa_dcp_chunk_plan = DCPKVPlan(
        global_table,
        (context.global_batch.seq_lens_np[: context.global_batch.num_reqs] // compress_ratio).tolist(),
        local_requests,
        common.seq_lens[: len(local_requests)].floor_divide(compress_ratio),
        world,
        unit,
        block_size,
        torch.arange(world, device=global_table.device),
        allocated,
        common.query_start_loc_cpu.tolist(),
    )
    if unit % block_size == 0:
        # QSA DCP stays within PCP: logical owners and HCCL ranks have the same
        # order even when TP is also enabled.
        columns = torch.arange(metadata.block_table.shape[1] * world, device=global_table.device)
        block_ids, metadata.block_table = build_sfa_dcp_compact_kv_metadata(
            metadata.block_table,
            columns,
            torch.arange(world, device=global_table.device),
            block_size,
            unit,
            global_dcp_block_table=global_table,
            global_dcp_num_blocks=allocated,
        )
        metadata.qsa_dcp_prefill = (block_ids, None)
        return
    columns = torch.arange(global_table.shape[1], device=global_table.device)
    block_ids = global_table[columns[None, :] < allocated[:, None]].unique()

    # PCP can split one request into two local query segments. Both segments
    # address the same restored KV pages rather than copying that history twice.
    global_requests, local_rows = np.unique(context.local_to_global_req_indices, return_inverse=True)
    global_requests = global_requests.astype(np.int64)
    lengths = context.global_batch.seq_lens_np[global_requests] // compress_ratio
    # A zero-visible compressed sequence still needs a valid padded LI page.
    pages = np.maximum(1, (lengths + block_size - 1) // block_size)
    starts = np.cumsum(pages) - pages
    device = global_table.device
    requests = torch.from_numpy(np.repeat(np.arange(len(pages)), pages)).to(device)
    page_positions = torch.from_numpy((np.arange(pages.sum()) - np.repeat(starts, pages)) * block_size).to(device)
    positions = page_positions[:, None] + torch.arange(block_size, device=device)
    local = positions // (world * unit) * unit + positions % unit
    visible = positions < torch.from_numpy(lengths).to(device)[requests, None]
    # Padded lanes can lie past the last allocated local page.
    local.masked_fill_(~visible, 0)
    physical = global_table[torch.from_numpy(global_requests).to(device)[requests, None], local // block_size]
    compact = torch.searchsorted(block_ids, physical.contiguous())
    token_indices = ((positions // unit % world) * block_ids.numel() + compact) * block_size + local % block_size
    token_indices.masked_fill_(~visible, 0)
    table = metadata.block_table.new_zeros((metadata.block_table.shape[0], int(pages.max(initial=1))))
    table[: len(local_rows)] = torch.from_numpy(starts[local_rows]).to(device)[:, None] + torch.arange(
        table.shape[1], device=device
    )
    table[: len(local_rows)].masked_fill_(
        torch.arange(table.shape[1], device=device)[None, :] >= torch.from_numpy(pages[local_rows]).to(device)[:, None],
        0,
    )
    metadata.block_table = table
    # This mapping also selects full-view prefill versus sharded decode.
    # It is shared by layers using this metadata, without mutable layer state.
    metadata.qsa_dcp_prefill = (block_ids, token_indices)


def gather_qsa_dcp_cache(caches, metadata, group) -> tuple[torch.Tensor, ...]:
    """Apply the prepared view to main K/V or compressed indexer pages."""
    plan = getattr(metadata, "qsa_dcp_prefill", None)
    if plan is None:
        return caches
    block_ids, token_indices = plan
    gathered, _ = gather_kv_rows(caches, block_ids, group)
    if token_indices is None:
        return gathered
    # Select after splitting so each operator page is dense in [B, H, D].
    # Splitting a restored K/V payload would leave interleaved feature strides.
    return tuple(
        cache.flatten(0, 1).index_select(0, token_indices.flatten()).view(*token_indices.shape, *cache.shape[2:])
        for cache in gathered
    )


def qsa_dcp_cache_chunks(caches, metadata, group):
    plan = getattr(metadata, "qsa_dcp_prefill", None)
    if plan is None:
        return None
    if not needs_kv_chunks(caches, plan[0], group.world_size):
        return None
    return metadata.qsa_dcp_chunk_plan.chunks(kv_cache_row_bytes(caches))


def qsa_dcp_indexer_inputs(metadata, compress_ratio: int, rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One query per row: interleaved local keys are not a causal query suffix."""
    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

    if rows is None:
        rows = metadata.num_actual_tokens
    requests = metadata.token_to_req[:rows].long()
    local_lengths = get_dcp_local_seq_lens(
        metadata.visible_blocks[:rows],
        metadata.dcp_size,
        metadata.dcp_rank,
        metadata.dcp_interleave // compress_ratio,
    )
    return local_lengths, metadata.block_table[requests].contiguous()
