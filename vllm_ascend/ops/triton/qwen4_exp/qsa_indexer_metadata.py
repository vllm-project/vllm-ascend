# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build Qwen4Exp QSA side-cache metadata on Ascend."""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import zip_longest

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import CommonAttentionMetadata


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_mapped_tokens",
        "num_reqs",
        "search_steps",
        "raw_rows",
        "compressed_rows",
        "compressed_columns",
    ]
)
def _build_qsa_indexer_metadata_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    num_tokens,
    num_mapped_tokens,
    num_reqs,
    search_steps,
    raw_table_ptr,
    raw_requests_ptr,
    raw_positions_ptr,
    raw_slots_ptr,
    raw_visible_ptr,
    raw_rows,
    compressed_table_ptr,
    compressed_requests_ptr,
    compressed_positions_ptr,
    compressed_slots_ptr,
    compressed_visible_ptr,
    common_slots_ptr,
    compressed_rows,
    compressed_columns,
    QUERY_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    RAW_TABLE_STRIDE: tl.constexpr,
    COMPRESSED_ROW_STRIDE: tl.constexpr,
    COMPRESSED_COL_STRIDE: tl.constexpr,
    COMMON_SLOT_STRIDE: tl.constexpr,
    RING_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    STORAGE_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = token < num_tokens
    mapped = in_bounds & (token < num_mapped_tokens) & (num_reqs > 0)
    request = tl.full((BLOCK,), 0, tl.int32)
    # Find the last start at or before this token, skipping empty requests.
    for step in range(search_steps):
        candidate = request + (1 << (search_steps - step - 1))
        valid = mapped & (candidate < num_reqs)
        safe_candidate = tl.where(valid, candidate, 0)
        start = tl.load(query_start_loc_ptr + safe_candidate * QUERY_STRIDE, mask=valid, other=0)
        request = tl.where(valid & (start <= token), candidate, request)

    query_end = tl.load(query_start_loc_ptr + (request + 1) * QUERY_STRIDE, mask=mapped, other=0)
    seq_len = tl.load(seq_lens_ptr + request * SEQ_STRIDE, mask=mapped, other=0)
    position = tl.where(mapped, seq_len + (token - query_end), -1)
    visible = tl.maximum(tl.minimum(position + 1, seq_len), 0)

    if raw_requests_ptr is not None:
        tl.store(raw_requests_ptr + token, request, mask=in_bounds)
        tl.store(raw_positions_ptr + token, position.to(tl.int64), mask=in_bounds)
        if raw_visible_ptr is not None:
            tl.store(raw_visible_ptr + token, visible, mask=in_bounds)
        keep = mapped & (position >= 0) & (query_end - token <= RING_SIZE) & (request < raw_rows)
        safe_row = tl.where(keep, request, 0).to(tl.int64)
        block = tl.load(raw_table_ptr + safe_row * RAW_TABLE_STRIDE, mask=keep, other=0)
        offset = position - (position // RING_SIZE) * RING_SIZE
        slot = block.to(tl.int64) * RING_SIZE + offset
        tl.store(raw_slots_ptr + token, tl.where(keep & (block > 0), slot, -1), mask=in_bounds)

    if compressed_requests_ptr is not None:
        tl.store(compressed_requests_ptr + token, request, mask=in_bounds)
        tl.store(compressed_positions_ptr + token, position.to(tl.int64), mask=in_bounds)
        if compressed_visible_ptr is not None:
            tl.store(compressed_visible_ptr + token, visible // COMPRESS_RATIO, mask=in_bounds)
        if COMPRESS_RATIO != 1:
            compressed_position = tl.maximum(position, 0) // COMPRESS_RATIO
            logical_block = compressed_position // STORAGE_BLOCK_SIZE
            at_boundary = position - compressed_position * COMPRESS_RATIO == COMPRESS_RATIO - 1
            keep = mapped & (position >= 0) & at_boundary & (request < compressed_rows)
            keep &= logical_block < compressed_columns
            common_slot = tl.load(common_slots_ptr + token * COMMON_SLOT_STRIDE, mask=keep, other=-1)
            keep &= common_slot >= 0
            safe_row = tl.where(keep, request, 0).to(tl.int64)
            safe_col = tl.where(keep, logical_block, 0).to(tl.int64)
            block = tl.load(
                compressed_table_ptr + safe_row * COMPRESSED_ROW_STRIDE + safe_col * COMPRESSED_COL_STRIDE,
                mask=keep,
                other=-1,
            )
            offset = compressed_position - logical_block * STORAGE_BLOCK_SIZE
            slot = block.to(tl.int64) * STORAGE_BLOCK_SIZE + offset
            tl.store(compressed_slots_ptr + token, tl.where(keep & (block >= 0), slot, -1), mask=in_bounds)


@dataclass(slots=True)
class QSAIndexerCacheOutput:
    """One cache owner's block table, geometry, and persistent output views."""

    block_table: torch.Tensor
    common_slots: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    slot_mapping: torch.Tensor
    ring_size: int
    compress_ratio: int
    storage_block_size: int
    visible_blocks: torch.Tensor | None = None


def build_qsa_indexer_metadata(
    common: CommonAttentionMetadata,
    num_mapped_tokens: int,
    raw: QSAIndexerCacheOutput | None,
    compressed: QSAIndexerCacheOutput | None,
) -> None:
    """Write metadata for one packed query layout and one or both side caches."""
    num_tokens = common.num_actual_tokens
    if num_tokens == 0:
        return

    query_start_loc = common.query_start_loc
    seq_lens = common.seq_lens
    num_reqs = query_start_loc.shape[0] - 1
    if num_reqs < 0 or seq_lens.numel() < num_reqs or num_mapped_tokens < 0:
        raise ValueError("Invalid QSA request boundaries or mapped token count")
    for output in (raw, compressed):
        if output is None:
            continue
        # Builder buffers are capacity-limited slices. Check their lengths
        # before launching since a slice silently truncates at capacity.
        if min(output.token_to_req.numel(), output.logical_positions.numel(), output.slot_mapping.numel()) < num_tokens:
            raise ValueError("QSA metadata output buffer is smaller than the scheduled token count")
    if compressed is not None and compressed.common_slots.numel() < num_tokens:
        raise ValueError("Compressed QSA slot mapping is smaller than the scheduled token count")
    search_steps = max(0, num_reqs - 1).bit_length()
    raw_rows = raw.block_table.shape[0] if raw is not None and raw.block_table.shape[1] else 0
    compressed_rows, compressed_columns = compressed.block_table.shape if compressed is not None else (0, 0)
    block = 8 if num_tokens <= 256 else 64
    _build_qsa_indexer_metadata_kernel[(triton.cdiv(num_tokens, block),)](
        query_start_loc,
        seq_lens,
        num_tokens,
        num_mapped_tokens,
        num_reqs,
        search_steps,
        raw.block_table if raw is not None else None,
        raw.token_to_req if raw is not None else None,
        raw.logical_positions if raw is not None else None,
        raw.slot_mapping if raw is not None else None,
        raw.visible_blocks if raw is not None else None,
        raw_rows,
        compressed.block_table if compressed is not None else None,
        compressed.token_to_req if compressed is not None else None,
        compressed.logical_positions if compressed is not None else None,
        compressed.slot_mapping if compressed is not None else None,
        compressed.visible_blocks if compressed is not None else None,
        compressed.common_slots if compressed is not None else None,
        compressed_rows,
        compressed_columns,
        QUERY_STRIDE=query_start_loc.stride(0),
        SEQ_STRIDE=seq_lens.stride(0),
        RAW_TABLE_STRIDE=raw.block_table.stride(0) if raw is not None else 0,
        COMPRESSED_ROW_STRIDE=compressed.block_table.stride(0) if compressed is not None else 0,
        COMPRESSED_COL_STRIDE=compressed.block_table.stride(1) if compressed is not None else 0,
        COMMON_SLOT_STRIDE=compressed.common_slots.stride(0) if compressed is not None else 0,
        RING_SIZE=raw.ring_size if raw is not None else 0,
        COMPRESS_RATIO=compressed.compress_ratio if compressed is not None else 1,
        STORAGE_BLOCK_SIZE=compressed.storage_block_size if compressed is not None else 1,
        BLOCK=block,
        num_warps=1,
    )


@dataclass(slots=True)
class _QueryLayout:
    common: CommonAttentionMetadata
    num_mapped_tokens: int
    raw: list[tuple[QSAIndexerCacheOutput, Callable[[], object]]] = field(default_factory=list)
    compressed: list[tuple[QSAIndexerCacheOutput, Callable[[], object]]] = field(default_factory=list)


class QSAIndexerMetadataBatch:
    """Pair side-cache builders within one attention metadata build."""

    def __init__(self) -> None:
        self._layouts: dict[tuple[int, ...], _QueryLayout] = {}

    def add(
        self,
        common: CommonAttentionMetadata,
        num_mapped_tokens: int,
        output: QSAIndexerCacheOutput,
        build_single: Callable[[], object],
    ) -> None:
        query = common.query_start_loc
        lengths = common.seq_lens
        # The physical tables differ by cache owner. Pair only identical query
        # and length views so PCP local and global layouts stay independent.
        key = (
            query.data_ptr(),
            query.numel(),
            query.stride(0),
            lengths.data_ptr(),
            lengths.numel(),
            lengths.stride(0),
            common.num_actual_tokens,
            num_mapped_tokens,
        )
        layout = self._layouts.get(key)
        if layout is None:
            layout = _QueryLayout(common, num_mapped_tokens)
            self._layouts[key] = layout
        outputs = layout.raw if output.ring_size else layout.compressed
        outputs.append((output, build_single))

    def finalize(self) -> None:
        for layout in self._layouts.values():
            for raw, compressed in zip_longest(layout.raw, layout.compressed):
                if raw is None:
                    assert compressed is not None
                    compressed[1]()
                elif compressed is None:
                    raw[1]()
                else:
                    build_qsa_indexer_metadata(layout.common, layout.num_mapped_tokens, raw[0], compressed[0])
        self._layouts.clear()
