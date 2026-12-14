# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCP row exchange for local compression and replicated caches."""

from dataclasses import dataclass

import torch
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.attention.utils import apply_prefill_as_decode_mask


@dataclass(frozen=True)
class PCPCompressionMetadata:
    """Rows exchanged for cross-segment compression and per-request ring updates."""

    # Token rows in this rank's local projections.
    send_token_indices: torch.Tensor
    send_valid_mask: torch.Tensor
    # [local segments, compress_ratio - 1], oldest first and right-aligned.
    # -1 means no row from this step (unused or already in the ring).
    prev_token_row_indices: torch.Tensor
    # Gathered rows to write into each global request's persistent ring.
    ring_source_row_indices: torch.Tensor
    ring_request_indices: torch.Tensor
    # Request-relative offsets; the writer resolves slots from device positions.
    ring_token_offsets: torch.Tensor


def build_pcp_compression_metadata(
    batch,
    world,
    rank,
    device,
    *,
    decode_sharded,
    compress_ratio,
    ring_size,
    min_send_rows,
    num_local_reqs,
    num_ring_rows,
    buffers,
    buffer_capacity,
) -> PCPCompressionMetadata:
    """The segment containing a group's last token owns its compression."""
    query_lens = batch.num_scheduled_tokens[: batch.num_reqs]
    query_start_rows = batch.query_start_loc_np[: batch.num_reqs + 1]
    is_prefilling = apply_prefill_as_decode_mask(
        batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None)
    )[: batch.num_reqs]
    # Use upstream's CPU layout without allocating runner input or KV buffers.
    manager = PCPManager(world, rank, torch.device("cpu"), shard_decode_requests=decode_sharded)
    rank_segments = [manager._get_rank_segments(r, query_lens, is_prefilling, query_start_rows) for r in range(world)]

    def predecessor_start(req_idx, cut, end):
        # Only split prefills have internal cuts. Decode lengths can be
        # optimistic after draft rejection and must not decide ring reads.
        base = int(query_start_rows[req_idx])
        if cut <= base or cut >= end:
            return cut
        position = int(batch.num_computed_prefill_tokens_np[req_idx]) + cut - base
        start = cut - position % compress_ratio
        return max(base, start) if start + compress_ratio <= end else cut

    rank_send_rows: list[list[tuple[int, int]]] = []
    for peer_segments in rank_segments:
        send_rows = []
        for segment in peer_segments:
            req_idx = segment.global_batch_req_idx
            chunk_start_row = segment.global_batch_slice.start
            chunk_end_row = min(segment.global_batch_slice.stop, batch.num_tokens)
            if chunk_end_row <= chunk_start_row:
                continue
            request_end = min(int(query_start_rows[req_idx + 1]), batch.num_tokens)
            # Both the unfinished group and the ring tail need a suffix of
            # this segment. Send their union once, even for very short chunks.
            boundary = predecessor_start(req_idx, chunk_end_row, request_end)
            send_start = max(chunk_start_row, min(boundary, request_end - ring_size))
            for global_row in range(send_start, chunk_end_row):
                local_row = segment.rank_local_batch_slice.start + global_row - chunk_start_row
                send_rows.append((global_row, local_row))
        rank_send_rows.append(sorted(send_rows))
    num_send_rows = max(1, min_send_rows, *(len(rows) for rows in rank_send_rows))
    global_to_gathered_rows: dict[int, int] = {}
    for peer_rank, row_pairs in enumerate(rank_send_rows):
        for send_row_idx, (global_row, _) in enumerate(row_pairs):
            # Replicated tokens use the first copy in the rank-major gather.
            global_to_gathered_rows.setdefault(global_row, peer_rank * num_send_rows + send_row_idx)
    width = compress_ratio - 1
    prev_token_row_indices = [[-1] * width for _ in range(num_local_reqs)]
    for i, segment in enumerate(rank_segments[rank]):
        cut = segment.global_batch_slice.start
        end = min(segment.global_batch_slice.stop, batch.num_tokens)
        start = predecessor_start(segment.global_batch_req_idx, cut, end)
        for row in range(start, cut):
            prev_token_row_indices[i][row - cut] = global_to_gathered_rows[row]
    ring_source_row_indices, ring_request_indices, ring_token_offsets = [], [], []
    for req_idx in range(len(query_lens)):
        request_end_row = min(int(query_start_rows[req_idx + 1]), batch.num_tokens)
        for global_row in range(max(int(query_start_rows[req_idx]), request_end_row - ring_size), request_end_row):
            ring_source_row_indices.append(global_to_gathered_rows[global_row])
            ring_request_indices.append(req_idx)
            ring_token_offsets.append(global_row - int(query_start_rows[req_idx]))
    send_token_indices = [local_row for _, local_row in rank_send_rows[rank]]

    def to_device_tensor(name, value):
        if device.type != "cpu":
            value = value.pin_memory()
        if buffers is None:
            return value.to(device=device, non_blocking=True)
        if name not in buffers:
            buffers[name] = torch.empty((buffer_capacity, *value.shape[1:]), dtype=value.dtype, device=device)
        result = buffers[name][: value.shape[0]]
        result.copy_(value, non_blocking=True)
        return result

    def padded_vector(name, values, size, fill, dtype):
        return to_device_tensor(name, torch.tensor(values + [fill] * (size - len(values)), dtype=dtype))

    # Pad on the host and copy directly into the final graph-stable buffers.
    ring_rows = num_ring_rows or len(ring_source_row_indices)
    return PCPCompressionMetadata(
        send_token_indices=padded_vector("send_token_indices", send_token_indices, num_send_rows, 0, torch.int64),
        send_valid_mask=padded_vector(
            "send_valid_mask", [True] * len(send_token_indices), num_send_rows, False, torch.bool
        ),
        prev_token_row_indices=to_device_tensor(
            "prev_token_row_indices",
            torch.tensor(prev_token_row_indices, dtype=torch.int64).view(num_local_reqs, width),
        ),
        ring_source_row_indices=padded_vector(
            "ring_source_row_indices", ring_source_row_indices, ring_rows, 0, torch.int64
        ),
        ring_request_indices=padded_vector("ring_request_indices", ring_request_indices, ring_rows, -1, torch.int64),
        ring_token_offsets=padded_vector("ring_token_offsets", ring_token_offsets, ring_rows, 0, torch.int64),
    )


def pack_compression_rows(metadata: PCPCompressionMetadata, *projections: torch.Tensor) -> torch.Tensor:
    """Select boundary rows, padding empty ranks to the common exchange size."""
    indices = metadata.send_token_indices
    num_tokens = projections[0].shape[0]
    if num_tokens:
        safe_indices = indices.clamp_max(num_tokens - 1)
        selected = [x.index_select(0, safe_indices) for x in projections]
        send = torch.cat(selected, dim=-1) if len(selected) > 1 else selected[0]
        valid = metadata.send_valid_mask & (indices < num_tokens)
        send.masked_fill_(~valid[:, None], 0)
    else:
        send = projections[0].new_zeros((indices.numel(), sum(x.shape[-1] for x in projections)))
    return send


def gather_compression_rows(group, metadata: PCPCompressionMetadata, *projections: torch.Tensor) -> torch.Tensor:
    return group.all_gather(pack_compression_rows(metadata, *projections), dim=0)


@dataclass(frozen=True)
class CompactCompressionLayout:
    local_slots: torch.Tensor
    global_slots: torch.Tensor
    source_row_map: torch.Tensor
    rows_per_rank: int


def build_compact_compression_layout(
    group, context, global_slots: torch.Tensor, compress_ratio: int, num_local_tokens: int, *, positions=None
) -> CompactCompressionLayout:
    """Number completed groups in rank order, retaining the canonical owner of replicated rows."""
    padded = context.local_num_tokens
    restore = context.hidden_restore_idx[: global_slots.numel()]
    if positions is None:
        valid = global_slots.new_zeros(group.world_size * padded, dtype=torch.int32)
        valid.index_copy_(0, restore, (global_slots >= 0).int())
    else:
        # A sequential compressor emits even evicted pools and replicated
        # decodes. Count both before selecting the canonical writer via restore.
        completed = (positions + 1) % compress_ratio == 0
        valid = completed.int().index_select(0, context.padded_gather_idx)
    valid = valid.view(group.world_size, padded)
    offsets = valid.cumsum(dim=1, dtype=torch.int32) - 1
    local = group.rank_in_group
    local_slots = offsets[local, :num_local_tokens].masked_fill(valid[local, :num_local_tokens] == 0, -1)

    # DualChunkSwap gives each rank at most two segments per request. Each
    # segment can complete ceil(length / ratio) groups even if it starts mid-group.
    max_segments = 2 * context.global_batch.num_reqs
    capacity = min(padded, (padded + (compress_ratio - 1) * max_segments) // compress_ratio)
    source = offsets.flatten().index_select(0, restore) + (restore // padded) * capacity
    return CompactCompressionLayout(local_slots, global_slots, source, capacity)


def pack_cache_rows(rows: torch.Tensor, padded_size: int) -> torch.Tensor:
    if rows.shape[0] == padded_size:
        return rows.contiguous()
    padded = rows.new_zeros((padded_size, *rows.shape[1:]))
    padded[: rows.shape[0]].copy_(rows)
    return padded


def gather_cache_rows(group, rows: torch.Tensor, padded_size: int, restore_idx: torch.Tensor) -> torch.Tensor:
    """Restore token-aligned outputs in the original batch order."""
    gathered = group.all_gather(pack_cache_rows(rows, padded_size), dim=0)
    return gathered.index_select(0, restore_idx)
