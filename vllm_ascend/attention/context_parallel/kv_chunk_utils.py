# SPDX-License-Identifier: Apache-2.0
"""Bounded context planning and KV transport shared by CP attention backends."""

from dataclasses import dataclass, field
from itertools import accumulate
from math import lcm, prod

import torch
from vllm.model_executor.layers.attention.mla_attention import plan_mla_context_chunks
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import as_byte_view
from vllm_ascend.attention.utils import merge_prefill_chunks
from vllm_ascend.distributed.utils import all_gather_async

# Shared by layers in the current workspace owner (ubatch/lane). This bounds
# send + receive storage, independently of the KV pool or admitted sequences.
KV_CHUNK_WORKSPACE_BYTES = 1 << 30


def plan_context_chunks(context_lens, row_budget, alignment, *, pad=True, split_to_fill=True):
    """Use MLA's request packing, charging aligned tails to the same budget."""
    maximum = round_down(row_budget, alignment)
    if maximum <= 0:
        raise ValueError(f"KV chunk budget {row_budget} cannot fit alignment {alignment}")
    return plan_mla_context_chunks(
        context_lens,
        row_budget,
        maximum,
        alignment if split_to_fill else maximum,
        (lambda rows: cdiv(rows, alignment) * alignment) if pad else (lambda rows: rows),
    )


def kv_chunk_workspace():
    """Reserve during profiling; runtime users consume each gather before reuse."""
    return current_workspace_manager().get_persistent(
        "cp_kv_chunk",
        (KV_CHUNK_WORKSPACE_BYTES,),
        torch.uint8,
    )


def kv_cache_row_bytes(caches):
    return sum(prod(cache.shape[1:]) * cache.element_size() for cache in caches)


def needs_kv_chunks(caches, block_ids, world_size):
    return block_ids.numel() * kv_cache_row_bytes(caches) * (world_size + 1) > KV_CHUNK_WORKSPACE_BYTES


def gather_kv_rows(caches, indices, group, *, async_op=False):
    """Gather selected pages into one shared buffer, preserving FP8 bit patterns.

    Returned page views remain valid until the next call in this workspace
    owner. The consumer must finish on the calling stream before that call.
    """
    row_bytes = kv_cache_row_bytes(caches)
    rows = indices.numel()
    send_bytes = rows * row_bytes
    required = send_bytes * (group.world_size + 1)
    workspace = kv_chunk_workspace()
    if required > workspace.numel():
        raise ValueError(f"KV gather needs {required} bytes, workspace holds {workspace.numel()}")
    send = workspace[:send_bytes].view(rows, row_bytes)
    offset = 0
    sizes = []
    for cache in caches:
        size = prod(cache.shape[1:]) * cache.element_size()
        selected = torch.index_select(as_byte_view(cache), 0, indices)
        send[:, offset : offset + size].copy_(selected.contiguous().view(torch.uint8).reshape(rows, size))
        sizes.append(size)
        offset += size
        del selected
    receive = workspace[send_bytes:required].view(rows * group.world_size, row_bytes)
    receive, handle = all_gather_async(send, group, output=receive, async_op=async_op)
    result = tuple(
        part.view(cache.dtype).view(rows * group.world_size, *cache.shape[1:])
        for part, cache in zip(receive.split(sizes, dim=1), caches)
    )
    return result, handle


@dataclass
class KVContextChunk:
    block_ids: torch.Tensor
    block_table: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    query_start: int
    query_end: int
    token_indices: torch.Tensor | None = None


@dataclass
class DCPKVPlan:
    """Step-owned global inputs; all senders derive identical chunk boundaries."""

    global_block_table: torch.Tensor
    context_lens: list[int]
    local_requests: list[int]
    local_seq_lens: torch.Tensor
    world_size: int
    interleave: int
    block_size: int
    rank_order: torch.Tensor
    global_num_blocks: torch.Tensor
    query_start_loc: list[int]
    _chunks: dict[int, list[KVContextChunk]] = field(default_factory=dict)

    def chunks(self, row_bytes: int) -> list[KVContextChunk]:
        """Build addresses once per step/cache geometry, never read device lengths."""
        if row_bytes in self._chunks:
            return self._chunks[row_bytes]
        # row_bytes describes a physical page on one sender.
        page_budget = KV_CHUNK_WORKSPACE_BYTES // ((self.world_size + 1) * row_bytes)
        row_budget = page_budget * self.block_size * self.world_size
        alignment = lcm(self.block_size, self.interleave) * self.world_size
        # Avoid running a fitting request's sparse attention twice just to fill
        # the last bytes of a collective. Oversized histories still split.
        plans = plan_context_chunks(self.context_lens, row_budget, alignment, split_to_fill=False)
        device = self.global_block_table.device
        requests = torch.tensor(self.local_requests, dtype=torch.long, device=device)
        chunks = []
        for plan in plans:
            starts = [0] * len(self.context_lens)
            lengths = [0] * len(self.context_lens)
            starts[plan.request_start : plan.request_end] = plan.starts
            lengths[plan.request_start : plan.request_end] = plan.seq_lens
            local_pages = [cdiv(n, alignment) * alignment // self.world_size // self.block_size for n in lengths]
            # Padded tails need at most one physical page per local interleave.
            columns = torch.arange(max(local_pages), device=device)
            starts_t = torch.tensor(starts, dtype=torch.int32, device=device)
            lengths_t = torch.tensor(lengths, dtype=torch.int32, device=device)
            counts = torch.tensor(local_pages, device=device)
            local_columns = starts_t[:, None] // (self.world_size * self.block_size) + columns
            valid = (columns < counts[:, None]) & (local_columns < self.global_num_blocks[:, None])
            # Partial last DCP cycles may address unallocated columns. Their
            # padding is never visible to attention; use the first real page.
            local_columns = local_columns.clamp_max(self.global_block_table.shape[1] - 1)
            table = self.global_block_table.gather(1, local_columns.long())
            ids = table[valid].unique()
            compact = torch.searchsorted(ids, table.contiguous()).clamp_max(ids.numel() - 1)
            compact.masked_fill_(~valid, 0)
            global_columns = torch.arange(max(local_pages) * self.world_size, device=device)
            if self.interleave % self.block_size == 0:
                unit = self.interleave // self.block_size
                owners = global_columns // unit % self.world_size
                source = global_columns // (self.world_size * unit) * unit + global_columns % unit
                gathered_table = compact[:, source] + self.rank_order[owners] * ids.numel()
                gathered_table = gathered_table[requests].to(torch.int32)
                token_indices = None
            else:
                # Restore only this chunk when one operator page spans ranks.
                pages = [cdiv(n, self.block_size) for n in lengths]
                page_counts = torch.tensor(pages, device=device)
                page_requests = torch.repeat_interleave(
                    torch.arange(len(pages), device=device),
                    page_counts,
                    output_size=sum(pages),
                )
                page_starts = torch.tensor(list(accumulate([0, *pages[:-1]])), device=device)
                positions = (torch.arange(sum(pages), device=device) - page_starts[page_requests])[:, None]
                positions = positions * self.block_size + torch.arange(self.block_size, device=device)
                local = positions // (self.world_size * self.interleave) * self.interleave + positions % self.interleave
                visible = positions < lengths_t[page_requests, None]
                local = local.masked_fill(~visible, 0)
                block = compact[page_requests[:, None], local // self.block_size]
                owner = self.rank_order[positions // self.interleave % self.world_size]
                token_indices = (owner * ids.numel() + block) * self.block_size + local % self.block_size
                token_indices.masked_fill_(~visible, 0)
                restored_columns = global_columns[: max(pages)]
                gathered_table = page_starts[requests, None] + restored_columns
                gathered_table.masked_fill_(restored_columns >= page_counts[requests, None], 0)
                gathered_table = gathered_table.to(torch.int32)
            chunk_starts = starts_t[requests]
            chunk_lengths = torch.minimum((self.local_seq_lens - chunk_starts).clamp_min(0), lengths_t[requests])
            # CPU offsets avoid a device sync and repeated attention over
            # requests absent from this chunk. PCP fragments may be reordered.
            active = [i for i, request in enumerate(self.local_requests) if lengths[request]]
            begin = self.query_start_loc[min(active)] if active else 0
            end = self.query_start_loc[max(active) + 1] if active else 0
            chunks.append(KVContextChunk(ids, gathered_table, chunk_starts, chunk_lengths, begin, end, token_indices))
        self._chunks[row_bytes] = chunks
        return chunks


def gather_kv_chunk(caches, chunk, group):
    gathered, _ = gather_kv_rows(caches, chunk.block_ids, group)
    if chunk.token_indices is None:
        return gathered
    return tuple(
        cache.flatten(0, 1)
        .index_select(0, chunk.token_indices.flatten())
        .view(*chunk.token_indices.shape, *cache.shape[2:])
        for cache in gathered
    )


class AttentionChunkAccumulator:
    """Retain one FP32 output/LSE aggregate, including empty sparse chunks."""

    def __init__(self, query: torch.Tensor):
        self.output = torch.zeros_like(query, dtype=torch.float32)
        self.lse = torch.full(query.shape[:-1], -torch.inf, dtype=torch.float32, device=query.device)
        self.anchor = torch.full_like(self.lse, -torch.inf)

    def add(self, output: torch.Tensor, lse: torch.Tensor, start: int = 0) -> torch.Tensor:
        rows = slice(start, start + output.shape[0])
        shape = output.shape
        output = output.float().reshape(-1, shape[-1])
        lse = lse.float().reshape(-1)
        output, lse, anchor = merge_prefill_chunks(
            [self.output[rows].reshape_as(output), output],
            [self.lse[rows].reshape(-1), lse],
            self.anchor[rows].reshape(-1),
            return_lse=True,
            allow_empty=True,
        )
        self.output[rows].copy_(output.view(shape))
        self.lse[rows].copy_(lse.view(self.lse[rows].shape))
        self.anchor[rows].copy_(anchor.view(self.anchor[rows].shape))
        return self.output
