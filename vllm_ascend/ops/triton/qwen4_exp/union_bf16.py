# SPDX-License-Identifier: Apache-2.0
"""BF16 KKVV-NZ cache primitives for Union sparse attention.

Each head stores all K stripes followed by all V stripes. A stripe has
128 tokens and 16 BF16 channels: its 32-byte rows match the archive's DMA
granularity without FP8 quantization. Page stride is independent of payload
size so mixed-attention allocator gaps are retained. These primitives do not
change the serving cache layout until the attention reader is integrated.
"""

import torch
from vllm.triton_utils import tl, triton

_PAGE_TOKENS = 128
_BF16_C0 = 16


def make_bf16_kkvv_views(
    storage: torch.Tensor,
    num_pages: int,
    num_heads: int,
    head_dim: int,
    page_stride: int,
    storage_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias a BF16 slab as K/V [page, head, D/16, token, 16].

    Strides and offsets are in BF16 elements. No allocation, conversion or
    cache copy occurs. The owner must choose this format before the first KV
    write and use compatible readers for both prefill and decode.
    """
    if storage.dtype != torch.bfloat16 or storage.ndim != 1 or storage.stride(0) != 1:
        raise ValueError("KKVV requires a one-dimensional contiguous BF16 storage view")
    if num_pages <= 0 or num_heads <= 0 or head_dim <= 0 or head_dim % _BF16_C0:
        raise ValueError("KKVV requires positive dimensions and a channel count divisible by 16")
    head_elements = 2 * _PAGE_TOKENS * head_dim
    payload = num_heads * head_elements
    if page_stride < payload or page_stride % _BF16_C0 or storage_offset < 0:
        raise ValueError("KKVV page stride must hold the payload and preserve 32-byte rows")
    if storage_offset + (num_pages - 1) * page_stride + payload > storage.numel():
        raise ValueError("KKVV views exceed the supplied storage")
    shape = (num_pages, num_heads, head_dim // _BF16_C0, _PAGE_TOKENS, _BF16_C0)
    strides = (page_stride, head_elements, _PAGE_TOKENS * _BF16_C0, _BF16_C0, 1)
    base = storage.storage_offset() + storage_offset
    if base % _BF16_C0:
        raise ValueError("KKVV storage offset must preserve 32-byte row alignment")
    key = storage.as_strided(shape, strides, base)
    value = storage.as_strided(shape, strides, base + _PAGE_TOKENS * head_dim)
    return key, value


@triton.jit(do_not_specialize=["num_rows"])
def _store_bf16_kkvv_kernel(
    key_ptr,
    value_ptr,
    slots_ptr,
    key_cache_ptr,
    value_cache_ptr,
    num_rows,
    num_pages,
    key_row_stride,
    key_head_stride,
    key_dim_stride,
    value_row_stride,
    value_head_stride,
    value_dim_stride,
    page_stride,
    head_stride,
    stripe_stride,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    for current in range(row, num_rows, tl.num_programs(0)):
        slot = tl.load(slots_ptr + current).to(tl.int64)
        valid = (slot >= 0) & (slot < num_pages * 128)
        page = slot // 128
        token = slot % 128
        for start in range(tl.cdiv(NUM_HEADS * HEAD_DIM, TILE)):
            lane = start * TILE + tl.arange(0, TILE)
            head = lane // HEAD_DIM
            dim = lane % HEAD_DIM
            mask = valid & (lane < NUM_HEADS * HEAD_DIM)
            key = tl.load(
                key_ptr + current * key_row_stride + head * key_head_stride + dim * key_dim_stride,
                mask=mask,
                other=0,
            )
            value = tl.load(
                value_ptr + current * value_row_stride + head * value_head_stride + dim * value_dim_stride,
                mask=mask,
                other=0,
            )
            offset = page * page_stride + head * head_stride + (dim // 16) * stripe_stride + token * 16 + dim % 16
            tl.store(key_cache_ptr + offset, key, mask=mask)
            tl.store(value_cache_ptr + offset, value, mask=mask)


def store_bf16_kkvv(
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    """Store [token, head, dim] rows; negative padding slots leave KV untouched.

    Live slots must be unique within one invocation, as with the serving KV
    writer. Slot numbers address physical 128-token pages, not 640-token
    manager blocks. No host synchronization or tensor arithmetic is used.
    """
    if key.ndim != 3 or value.shape != key.shape or key.dtype != torch.bfloat16 or value.dtype != key.dtype:
        raise ValueError("KKVV source K/V must have matching BF16 [token, head, dim] shapes")
    rows, heads, dim = key.shape
    if heads <= 0 or dim <= 0:
        raise ValueError("KKVV sources require positive head and channel dimensions")
    expected = (heads, dim // 16, 128, 16)
    if dim % 16 or key_cache.ndim != 5 or key_cache.shape[1:] != expected or value_cache.shape != key_cache.shape:
        raise ValueError("KKVV cache shape does not match the source")
    if (
        slots.ndim != 1
        or slots.numel() != rows
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.stride(0) != 1
    ):
        raise ValueError("KKVV slots must be contiguous int32/int64, one per source row")
    tensors = (key, value, slots, key_cache, value_cache)
    if key.device.type != "npu" or any(t.device != key.device for t in tensors):
        raise ValueError("KKVV store tensors must share an NPU device")
    strides = key_cache.stride()
    if key_cache.dtype != key.dtype or value_cache.dtype != key.dtype or value_cache.stride() != strides:
        raise ValueError("KKVV cache K/V require matching BF16 strides")
    if strides[1:] != (2 * 128 * dim, 128 * 16, 16, 1) or strides[0] < heads * 2 * 128 * dim:
        raise ValueError("Invalid KKVV stripe or page strides")
    if not rows:
        return
    _launch_union_kernel(
        "store",
        (rows if rows < 256 else 256,),
        key,
        value,
        slots,
        key_cache,
        value_cache,
        rows,
        key_cache.shape[0],
        *key.stride(),
        *value.stride(),
        strides[0],
        strides[1],
        strides[2],
        NUM_HEADS=heads,
        HEAD_DIM=dim,
        TILE=256,
    )


@triton.jit(do_not_specialize=["tasks", "num_rows"])
def _encode_union_bf16_groups_kernel(
    groups_ptr,
    positions_ptr,
    owners_ptr,
    lengths_ptr,
    table_ptr,
    encoded_ptr,
    num_rows,
    num_requests,
    num_pages,
    table_columns,
    group_row_stride,
    group_column_stride,
    table_row_stride,
    table_column_stride,
    tasks,
    TILE: tl.constexpr,
):
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        row = task // 4
        column = (task % 4) * TILE + tl.arange(0, TILE)
        active = row < num_rows
        owner = tl.load(owners_ptr + row, active, other=-1).to(tl.int32)
        active = active & (owner >= 0) & (owner < num_requests)
        position = tl.load(positions_ptr + row, active, other=-1).to(tl.int32)
        safe_owner = tl.where(active, owner, 0)
        length = tl.load(lengths_ptr + safe_owner, active, other=0).to(tl.int32)
        visible = tl.maximum(tl.minimum(position + 1, length), 0)
        complete = visible // 4
        residual = visible % 4
        selected = tl.load(
            groups_ptr + row * group_row_stride + column * group_column_stride,
            active & (column < 512),
            other=-1,
        )
        tail = column == 512
        logical = tl.where(tail, complete, selected)
        valid = active & tl.where(
            tail,
            residual > 0,
            (column < tl.minimum(complete, 512)) & (selected >= 0) & (selected < complete),
        )
        # Unused native LI columns are uninitialized INT32 storage. Keep even
        # masked gather addresses in range: CANN's gather lowering may form
        # a scalar GM base before applying the lane predicate.
        logical = tl.where(valid, logical, 0)
        logical_page = logical // 32
        valid = valid & (logical_page >= 0) & (logical_page < table_columns)
        safe_page = tl.where(valid, logical_page, 0)
        page = tl.load(
            table_ptr + safe_owner * table_row_stride + safe_page * table_column_stride,
            valid,
            other=-1,
        ).to(tl.int32)
        valid = valid & (page >= 0) & (page < num_pages)
        physical = page * 32 + logical % 32
        key_mask = tl.where(tail, (1 << residual) - 1, 15)
        encoded = ((physical << 6) | ((row % 4) << 4) | key_mask).to(tl.int32)
        bits = tl.where(valid, encoded + 0x00800000, 0x7F000000)
        tl.store(encoded_ptr + row * 1024 + column, bits.to(tl.float32, bitcast=True))


@triton.jit
def _sort_union_bf16_keys_kernel(encoded_ptr, WIDTH: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    keys = tl.load(encoded_ptr + batch * WIDTH + lane)
    ordered = tl.extra.cann.extension.sort(keys[None, :], dim=1, descending=False)
    tl.store(encoded_ptr + batch * WIDTH + lane, ordered.reshape((WIDTH,)))


@triton.jit
def _merge_union_bf16_masks_kernel(
    encoded_ptr,
    sparse_physical_ptr,
    sparse_masks_ptr,
    columns_ptr,
    counts_ptr,
    WIDTH: tl.constexpr,
):
    batch = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    ordered = tl.load(encoded_ptr + batch * WIDTH + lane).to(tl.int32, bitcast=True) - 0x00800000
    valid = ordered < 0x7E800000
    block = ordered >> 6
    previous = tl.gather(block, tl.maximum(lane - 1, 0), axis=0)
    first = valid & ((lane == 0) | (block != previous))
    mask_bits = (ordered & 15) << (((ordered >> 4) & 3) * 4)
    for offset in tl.static_range(1, 4):
        next_key = tl.gather(ordered, tl.minimum(lane + offset, WIDTH - 1), axis=0)
        same = (lane + offset < WIDTH) & (next_key < 0x7E800000) & ((next_key >> 6) == block)
        mask_bits = mask_bits | tl.where(same, (next_key & 15) << (((next_key >> 4) & 3) * 4), 0)
    tl.store(sparse_physical_ptr + batch * WIDTH + lane, block)
    tl.store(sparse_masks_ptr + batch * WIDTH + lane, mask_bits)
    column_bits = tl.where(first, lane + 0x00800000, 0x7F000000)
    tl.store(columns_ptr + batch * WIDTH + lane, column_bits.to(tl.float32, bitcast=True))
    tl.store(counts_ptr + batch, tl.sum(first.to(tl.int32), axis=0))


@triton.jit
def _compact_union_bf16_blocks_kernel(
    columns_ptr,
    sparse_physical_ptr,
    sparse_masks_ptr,
    physical_ptr,
    masks_ptr,
    counts_ptr,
    WIDTH: tl.constexpr,
):
    batch = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    columns = tl.load(columns_ptr + batch * WIDTH + lane)
    ordered = tl.extra.cann.extension.sort(columns[None, :], dim=1, descending=False)
    indices = ordered.reshape((WIDTH,)).to(tl.int32, bitcast=True) - 0x00800000
    count = tl.load(counts_ptr + batch)
    safe = tl.minimum(tl.maximum(indices, 0), WIDTH - 1)
    block = tl.load(sparse_physical_ptr + batch * WIDTH + safe, lane < count, other=-1)
    mask = tl.load(sparse_masks_ptr + batch * WIDTH + safe, lane < count, other=0)
    tl.store(physical_ptr + batch * WIDTH + lane, block)
    tl.store(masks_ptr + batch * WIDTH + lane, mask)


@triton.jit(do_not_specialize=["tasks"])
def _coalesce_union_bf16_kernel(
    physical_ptr,
    masks_ptr,
    counts_ptr,
    descriptors_ptr,
    columns_ptr,
    partial_counts_ptr,
    tasks,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    PARTS: tl.constexpr,
):
    # Page-bounded runs have at most 32 four-token blocks. Find the first
    # mismatch in parallel rather than lowering a masked GM-load recurrence.
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        batch = task // PARTS
        tile = task % PARTS
        lane = tile * TILE + tl.arange(0, TILE)
        count = tl.load(counts_ptr + batch)
        block = tl.load(physical_ptr + batch * WIDTH + lane)
        bits = tl.load(masks_ptr + batch * WIDTH + lane)
        previous_index = tl.maximum(lane - 1, 0)
        previous_block = tl.load(physical_ptr + batch * WIDTH + previous_index)
        previous_mask = tl.load(masks_ptr + batch * WIDTH + previous_index)
        first = (lane < count) & (
            (lane == 0)
            | (block != previous_block + 1)
            | (block // 32 != previous_block // 32)
            | (bits != previous_mask)
        )
        offset = tl.arange(0, 32)
        lookahead = lane[:, None] + offset[None, :]
        readable = first[:, None] & (lookahead < count)
        next_block = tl.load(physical_ptr + batch * WIDTH + lookahead, readable, other=-2)
        next_mask = tl.load(masks_ptr + batch * WIDTH + lookahead, readable, other=0)
        matches = readable & (next_block == block[:, None] + offset[None, :])
        matches = matches & (next_block // 32 == block[:, None] // 32) & (next_mask == bits[:, None])
        run_length = tl.min(tl.where(matches, 32, offset[None, :]), axis=1)
        descriptor = (block.to(tl.int64) << 32) | (run_length.to(tl.int64) << 16) | bits.to(tl.int64)
        tl.store(descriptors_ptr + batch * WIDTH + lane, tl.where(first, descriptor, 0))
        column_bits = tl.where(first, lane + 0x00800000, 0x7F000000)
        tl.store(columns_ptr + batch * WIDTH + lane, column_bits.to(tl.float32, bitcast=True))
        tl.store(
            partial_counts_ptr + batch * PARTS + tile,
            tl.sum(first.to(tl.int32), axis=0),
        )


@triton.jit
def _compact_union_bf16_pieces_kernel(
    columns_ptr,
    descriptors_ptr,
    partial_counts_ptr,
    pieces_ptr,
    counts_ptr,
    WIDTH: tl.constexpr,
    PARTS: tl.constexpr,
):
    batch = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    columns = tl.load(columns_ptr + batch * WIDTH + lane)
    ordered = tl.extra.cann.extension.sort(columns[None, :], dim=1, descending=False)
    indices = ordered.reshape((WIDTH,)).to(tl.int32, bitcast=True) - 0x00800000
    count = tl.sum(tl.load(partial_counts_ptr + batch * PARTS + tl.arange(0, PARTS)), axis=0)
    safe = tl.minimum(tl.maximum(indices, 0), WIDTH - 1)
    descriptor = tl.load(descriptors_ptr + batch * WIDTH + safe, lane < count, other=0)
    tl.store(pieces_ptr + batch * WIDTH + lane, descriptor)
    tl.store(counts_ptr + batch, count)


@triton.jit
def _tile_union_bf16_blocks_kernel(physical_ptr, counts_ptr, tiles_ptr, tile_counts_ptr, WIDTH: tl.constexpr):
    """Coalesce every occupied aligned 32-token tile independent of row masks."""
    batch = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    count = tl.load(counts_ptr + batch)
    physical = tl.load(physical_ptr + batch * WIDTH + lane, lane < count, other=0)
    previous = tl.load(physical_ptr + batch * WIDTH + lane - 1, (lane > 0) & (lane < count), other=-8)
    start = (lane < count) & ((lane == 0) | (physical // 8 != previous // 8))
    index = tl.cumsum(start.to(tl.float32), 0).to(tl.int32) - 1
    descriptor = ((physical // 8 * 8).to(tl.int64) << 32) | lane.to(tl.int64)
    tl.store(tiles_ptr + batch * WIDTH + index, descriptor, start)
    tl.store(tile_counts_ptr + batch, tl.sum(start.to(tl.int32), 0))


def prepare_union_bf16_pieces(
    groups: torch.Tensor,
    positions: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    block_table: torch.Tensor,
    num_pages: int,
    *,
    tile_metadata: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Build device-side Union/coalesced descriptors from raw LI [row,512].

    Block table entries address physical 128-token pages. Complete groups
    must be unique per LI row; residual tokens are added here. A descriptor
    packs physical group in bits 32+, run length in bits 16..21, and the exact
    four-query/four-key membership mask in bits 0..15. No CPU metadata build,
    prefix packing, cache copying or attention fallback is performed.
    """
    if groups.ndim != 2 or groups.shape[1] != 512 or groups.dtype != torch.int32:
        raise ValueError("BF16 Union requires raw int32 LI rows with 512 candidates")
    rows = groups.shape[0]
    if any(t.ndim != 1 or t.numel() != rows or t.stride(0) != 1 for t in (positions, owners)):
        raise ValueError("Union positions and owners must be contiguous, one per query row")
    if lengths.ndim != 1 or lengths.stride(0) != 1 or block_table.ndim != 2 or block_table.shape[0] != lengths.numel():
        raise ValueError("Union requires one length and one page-table row per request")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (positions, owners, lengths, block_table)):
        raise ValueError("Union metadata must use integer tensors")
    if num_pages <= 0 or num_pages > 2**18:
        raise ValueError("Union physical page count exceeds the ordered-key contract")
    if groups.device.type != "npu" or any(t.device != groups.device for t in (positions, owners, lengths, block_table)):
        raise ValueError("Union inputs must share an NPU device")
    batches = triton.cdiv(rows, 4)
    shape = (batches, 4096)
    physical = torch.empty(shape, dtype=torch.int32, device=groups.device)
    masks = torch.empty_like(physical)
    counts = torch.empty((batches,), dtype=torch.int32, device=groups.device)
    pieces = torch.empty(shape, dtype=torch.int64, device=groups.device)
    piece_counts = torch.empty_like(counts)
    if rows:
        # Bound live UB buffers independently: the original combined program
        # required 544 KiB on an A3 with 192 KiB. These are transient metadata,
        # never another persistent K/V cache or CPU-built Union descriptors.
        encoded = torch.empty(shape, dtype=torch.float32, device=groups.device)
        columns = torch.empty_like(encoded)
        sparse_physical = torch.empty_like(physical)
        sparse_masks = torch.empty_like(masks)
        encode_tasks = batches * 16
        _launch_union_kernel(
            "encode",
            (encode_tasks if encode_tasks < 256 else 256,),
            groups,
            positions,
            owners,
            lengths,
            block_table,
            encoded,
            rows,
            lengths.numel(),
            num_pages,
            block_table.shape[1],
            *groups.stride(),
            *block_table.stride(),
            tasks=encode_tasks,
            TILE=256,
        )
        _launch_union_kernel("sort", (batches,), encoded, WIDTH=4096)
        _launch_union_kernel(
            "merge",
            (batches,),
            encoded,
            sparse_physical,
            sparse_masks,
            columns,
            counts,
            WIDTH=4096,
        )
        _launch_union_kernel(
            "blocks",
            (batches,),
            columns,
            sparse_physical,
            sparse_masks,
            physical,
            masks,
            counts,
            WIDTH=4096,
        )
        if tile_metadata:
            _launch_union_kernel("tiles", (batches,), physical, counts, pieces, piece_counts, WIDTH=4096)
            return pieces, piece_counts, physical, masks, counts
        descriptors = torch.empty_like(pieces)
        partial_counts = torch.empty((batches, 64), dtype=torch.int32, device=groups.device)
        tasks = batches * 64
        _launch_union_kernel(
            "coalesce",
            (tasks if tasks < 256 else 256,),
            physical,
            masks,
            counts,
            descriptors,
            columns,
            partial_counts,
            tasks,
            WIDTH=4096,
            TILE=64,
            PARTS=64,
        )
        _launch_union_kernel(
            "pieces",
            (batches,),
            columns,
            descriptors,
            partial_counts,
            pieces,
            piece_counts,
            WIDTH=4096,
            PARTS=64,
        )
    if tile_metadata:
        return pieces, piece_counts, physical, masks, counts
    return pieces, piece_counts


@triton.jit(do_not_specialize=["num_rows", "tasks"])
def _union_bf16_attention_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    pieces_ptr,
    counts_ptr,
    output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    num_rows,
    tasks,
    scale,
    query_row_stride,
    query_head_stride,
    query_dim_stride,
    page_stride,
    cache_head_stride,
    cache_stripe_stride,
    output_row_stride,
    output_head_stride,
    output_dim_stride,
    KV_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_TILES: tl.constexpr,
    HEADS_PER_TILE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
):
    """BF16 Cube QK/PV with FP32 online softmax; no dense score workspace."""
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        split = task % SPLITS
        attention_task = task // SPLITS
        head_tile = attention_task % HEAD_TILES
        kv_head = (attention_task // HEAD_TILES) % KV_HEADS
        batch = attention_task // (HEAD_TILES * KV_HEADS)
        m = tl.arange(0, TILE_M)
        local_query = m // HEADS_PER_TILE
        local_head = head_tile * HEADS_PER_TILE + m % HEADS_PER_TILE
        row = batch * 4 + local_query
        head = kv_head * GQA + local_head
        live_query = (local_query < 4) & (row < num_rows) & (local_head < GQA)
        d = tl.arange(0, HEAD_DIM)
        q = tl.load(
            query_ptr
            + row[:, None] * query_row_stride
            + head[:, None] * query_head_stride
            + d[None, :] * query_dim_stride,
            live_query[:, None],
            other=0,
        )
        accumulator = tl.zeros((TILE_M, HEAD_DIM), tl.float32)
        running_max = tl.full((TILE_M,), -float("inf"), tl.float32)
        denominator = tl.zeros((TILE_M,), tl.float32)
        count = tl.load(counts_ptr + batch)
        pieces_per_split = tl.cdiv(count, SPLITS)
        begin = split * pieces_per_split
        end = tl.minimum(begin + pieces_per_split, count)
        for piece in range(begin, end):
            descriptor = tl.load(pieces_ptr + batch * WIDTH + piece).to(tl.int64)
            first_block = descriptor >> 32
            num_tokens = ((descriptor >> 16) & 63).to(tl.int32) * 4
            exact_mask = (descriptor & 65535).to(tl.int32)
            page = first_block // 32
            first_token = (first_block % 32) * 4
            cache_base = page * page_stride + kv_head * cache_head_stride
            for offset in range(0, num_tokens, TILE_N):
                n = offset + tl.arange(0, TILE_N)
                token = first_token + n
                live_key = n < num_tokens
                # Expose affine [stripe, token, C0] transfers. Flattening D
                # through //16 and %16 in a 2-D pointer tensor makes the
                # Ascend compiler lower V to per-element GM loads and K to
                # channel-wise strided copies. Each C0 row is 32 contiguous
                # BF16 bytes; no gathered KV tensor is written to GM.
                stripe = tl.arange(0, HEAD_DIM // 16)
                channel = tl.arange(0, 16)
                cache_address = cache_base + stripe[:, None, None] * cache_stripe_stride
                cache_address += token[None, :, None] * 16 + channel[None, None, :]
                k_stripes = tl.load(key_ptr + cache_address, live_key[None, :, None], other=0)
                k = tl.reshape(tl.trans(k_stripes, (1, 0, 2)), (TILE_N, HEAD_DIM))
                scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
                member = ((exact_mask >> (local_query[:, None] * 4 + token[None, :] % 4)) & 1) != 0
                attention_mask = live_query[:, None] & live_key[None, :] & member
                scores = tl.where(attention_mask, scores, -float("inf"))
                next_max = tl.maximum(running_max, tl.max(scores, axis=1))
                alpha = tl.where(next_max == -float("inf"), 0.0, tl.exp(running_max - next_max))
                probability = tl.where(attention_mask, tl.exp(scores - next_max[:, None]), 0.0)
                denominator = denominator * alpha + tl.sum(probability, axis=1)
                accumulator = accumulator * alpha[:, None]
                v_stripes = tl.load(value_ptr + cache_address, live_key[None, :, None], other=0)
                v = tl.reshape(tl.trans(v_stripes, (1, 0, 2)), (TILE_N, HEAD_DIM))
                accumulator += tl.dot(probability.to(tl.bfloat16), v)
                running_max = next_max
        result = accumulator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        output_address = row[:, None] * output_row_stride + head[:, None] * output_head_stride
        output_address += d[None, :] * output_dim_stride
        if SPLITS > 1:
            output_address += split * num_rows * output_row_stride
            stats_address = (split * num_rows + row) * QUERY_HEADS + head
            tl.store(output_ptr + output_address, accumulator, live_query[:, None])
            tl.store(partial_max_ptr + stats_address, running_max, live_query)
            tl.store(partial_sum_ptr + stats_address, denominator, live_query)
        else:
            tl.store(output_ptr + output_address, result, live_query[:, None])


@triton.jit(do_not_specialize=["num_rows", "tasks"])
def _union_bf16_tile_attention_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    pieces_ptr,
    counts_ptr,
    physical_ptr,
    masks_ptr,
    block_counts_ptr,
    output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    num_rows,
    tasks,
    scale,
    query_row_stride,
    query_head_stride,
    query_dim_stride,
    page_stride,
    cache_head_stride,
    cache_stripe_stride,
    output_row_stride,
    output_head_stride,
    output_dim_stride,
    KV_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_TILES: tl.constexpr,
    HEADS_PER_TILE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
):
    """Fixed32-token physical DMA tiles and independent exact membership."""
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        split = task % SPLITS
        attention_task = task // SPLITS
        head_tile = attention_task % HEAD_TILES
        kv_head = (attention_task // HEAD_TILES) % KV_HEADS
        batch = attention_task // (HEAD_TILES * KV_HEADS)
        m = tl.arange(0, TILE_M)
        local_query = m // HEADS_PER_TILE
        local_head = head_tile * HEADS_PER_TILE + m % HEADS_PER_TILE
        row = batch * 4 + local_query
        head = kv_head * GQA + local_head
        live_query = (local_query < 4) & (row < num_rows) & (local_head < GQA)
        d = tl.arange(0, HEAD_DIM)
        q = tl.load(
            query_ptr
            + row[:, None] * query_row_stride
            + head[:, None] * query_head_stride
            + d[None, :] * query_dim_stride,
            live_query[:, None],
            other=0,
        )
        accumulator = tl.zeros((TILE_M, HEAD_DIM), tl.float32)
        running_max = tl.full((TILE_M,), -float("inf"), tl.float32)
        denominator = tl.zeros((TILE_M,), tl.float32)
        count = tl.load(counts_ptr + batch)
        pieces_per_split = tl.cdiv(count, SPLITS)
        begin = split * pieces_per_split
        end = tl.minimum(begin + pieces_per_split, count)
        for piece in range(begin, end):
            descriptor = tl.load(pieces_ptr + batch * WIDTH + piece).to(tl.int64)
            first_block = (descriptor >> 32).to(tl.int32)
            group_start = (descriptor & 4294967295).to(tl.int32)
            group_lane = tl.arange(0, 8)
            block_count = tl.load(block_counts_ptr + batch)
            group_index = group_start + group_lane
            physical = tl.load(
                physical_ptr + batch * WIDTH + group_index,
                group_index < block_count,
                other=-1,
            )
            masks = tl.load(
                masks_ptr + batch * WIDTH + group_index,
                group_index < block_count,
                other=0,
            )
            # A tile contains at most8 distinct four-token groups. Reconstruct
            # per-group masks without GM scatter, zero-fill or a dense KV copy.
            aligned = first_block + group_lane
            block_masks = tl.max(
                tl.where(physical[:, None] == aligned[None, :], masks[:, None], 0),
                axis=0,
            )
            key_lane = tl.arange(0, TILE_N)
            key_masks = tl.gather(block_masks, key_lane // 4, axis=0)
            page = first_block // 32
            first_token = (first_block % 32) * 4
            cache_base = page * page_stride + kv_head * cache_head_stride
            token = first_token + key_lane
            live_key = tl.full((TILE_N,), True, tl.int1)
            # Expose affine [stripe, token, C0] transfers. Flattening D
            # through //16 and %16 in a 2-D pointer tensor makes the
            # Ascend compiler lower V to per-element GM loads and K to
            # channel-wise strided copies. Each C0 row is 32 contiguous
            # BF16 bytes; no gathered KV tensor is written to GM.
            stripe = tl.arange(0, HEAD_DIM // 16)
            channel = tl.arange(0, 16)
            cache_address = cache_base + stripe[:, None, None] * cache_stripe_stride
            cache_address += token[None, :, None] * 16 + channel[None, None, :]
            k_stripes = tl.load(key_ptr + cache_address, live_key[None, :, None], other=0)
            k = tl.reshape(tl.trans(k_stripes, (1, 0, 2)), (TILE_N, HEAD_DIM))
            scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            member = (
                (key_masks[None, :] >> (tl.minimum(local_query, 3)[:, None] * 4 + key_lane[None, :] % 4)) & 1
            ) != 0
            attention_mask = live_query[:, None] & live_key[None, :] & member
            scores = tl.where(attention_mask, scores, -float("inf"))
            next_max = tl.maximum(running_max, tl.max(scores, axis=1))
            alpha = tl.where(next_max == -float("inf"), 0.0, tl.exp(running_max - next_max))
            probability = tl.where(attention_mask, tl.exp(scores - next_max[:, None]), 0.0)
            denominator = denominator * alpha + tl.sum(probability, axis=1)
            accumulator = accumulator * alpha[:, None]
            v_stripes = tl.load(value_ptr + cache_address, live_key[None, :, None], other=0)
            v = tl.reshape(tl.trans(v_stripes, (1, 0, 2)), (TILE_N, HEAD_DIM))
            accumulator += tl.dot(probability.to(tl.bfloat16), v)
            running_max = next_max
        result = accumulator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        output_address = row[:, None] * output_row_stride + head[:, None] * output_head_stride
        output_address += d[None, :] * output_dim_stride
        if SPLITS > 1:
            output_address += split * num_rows * output_row_stride
            stats_address = (split * num_rows + row) * QUERY_HEADS + head
            tl.store(output_ptr + output_address, accumulator, live_query[:, None])
            tl.store(partial_max_ptr + stats_address, running_max, live_query)
            tl.store(partial_sum_ptr + stats_address, denominator, live_query)
        else:
            tl.store(output_ptr + output_address, result, live_query[:, None])


@triton.jit(do_not_specialize=["num_rows", "tasks"])
def _reduce_union_bf16_splits_kernel(
    partial_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    output_ptr,
    num_rows,
    tasks,
    output_row_stride,
    output_head_stride,
    output_dim_stride,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Merge unnormalized FP32 online-softmax states without atomics."""
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        row = task // QUERY_HEADS
        head = task % QUERY_HEADS
        split = tl.arange(0, SPLITS)
        stats_address = (split * num_rows + row) * QUERY_HEADS + head
        maximum = tl.load(partial_max_ptr + stats_address)
        denominator = tl.load(partial_sum_ptr + stats_address)
        global_max = tl.max(maximum, 0)
        safe_max = tl.where(global_max == -float("inf"), 0.0, global_max)
        weight = tl.exp(maximum - safe_max)
        total = tl.sum(denominator * weight, 0)
        channel = tl.arange(0, HEAD_DIM)
        partial = tl.load(partial_ptr + stats_address[:, None] * HEAD_DIM + channel[None, :])
        numerator = tl.sum(partial * weight[:, None], 0)
        value = numerator / tl.where(total > 0, total, 1.0)
        address = row * output_row_stride + head * output_head_stride + channel * output_dim_stride
        tl.store(output_ptr + address, value)


def union_bf16_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    pieces: torch.Tensor,
    piece_counts: torch.Tensor,
    scale: float | None = None,
    *,
    groups_metadata: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Consume coalesced physical Union descriptors for Prefill or Decode.

    Query is BF16 [token, query_head, 256]; K/V use the persistent KKVV views.
    Groups of four query rows may span requests because each descriptor carries
    exact per-query membership. Decode uses the same reader with padded lanes.
    Query-key and probability-value products use BF16 Cube inputs and FP32
    accumulation; softmax max/sum and the running output remain FP32.
    """
    if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[2] != 256:
        raise ValueError("BF16 Union attention requires [token, head, 256] BF16 queries")
    if key_cache.ndim != 5 or value_cache.shape != key_cache.shape or key_cache.shape[2:] != (16, 128, 16):
        raise ValueError("BF16 Union attention requires matching 256-channel KKVV views")
    kv_heads = key_cache.shape[1]
    if not kv_heads or not query.shape[1] or query.shape[1] % kv_heads:
        raise ValueError("Query heads must be a positive multiple of KV heads")
    strides = key_cache.stride()
    if strides[1:] != (2 * 128 * 256, 128 * 16, 16, 1) or strides[0] < kv_heads * 2 * 128 * 256:
        raise ValueError("Invalid BF16 KKVV attention strides")
    if value_cache.stride() != strides or key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("BF16 Union K/V require matching BF16 strides")
    batches = triton.cdiv(query.shape[0], 4)
    if pieces.shape != (batches, 4096) or pieces.dtype != torch.int64 or not pieces.is_contiguous():
        raise ValueError("Invalid coalesced Union descriptor storage")
    if piece_counts.shape != (batches,) or piece_counts.dtype != torch.int32 or not piece_counts.is_contiguous():
        raise ValueError("Invalid coalesced Union piece counts")
    if query.device.type != "npu" or any(
        t.device != query.device for t in (key_cache, value_cache, pieces, piece_counts)
    ):
        raise ValueError("BF16 Union attention tensors must share an NPU device")
    reader_kind = "attention"
    extra_args = ()
    if groups_metadata is not None:
        physical, masks, block_counts = groups_metadata
        if any(t.shape != pieces.shape or t.dtype != torch.int32 or not t.is_contiguous() for t in (physical, masks)):
            raise ValueError("Invalid Union physical-group metadata")
        if (
            block_counts.shape != piece_counts.shape
            or block_counts.dtype != torch.int32
            or not block_counts.is_contiguous()
        ):
            raise ValueError("Invalid Union physical-group counts")
        if any(t.device != query.device for t in groups_metadata):
            raise ValueError("Union group metadata must share the query device")
        reader_kind = "tile_attention"
        extra_args = groups_metadata
    gqa = query.shape[1] // kv_heads
    # Four query rows * eight heads gives 32 Cube rows. The principal live
    # buffers are 16 KiB Q, 32 KiB output accumulator, and 16 KiB each K/V;
    # actual compiler UB placement must be checked on each supported SoC.
    padded_heads = triton.next_power_of_2(gqa)
    heads_per_tile = padded_heads if padded_heads < 8 else 8
    head_tiles = triton.cdiv(gqa, heads_per_tile)
    tile_m = 16 if heads_per_tile <= 4 else 32
    tasks = batches * kv_heads * head_tiles
    output = torch.empty_like(query)
    if tasks:
        from vllm_ascend.ops.triton.triton_utils import get_aicore_num

        # Each persistent mixed Cube/Vector program owns a physical AI Core
        # pair. Oversubscribing the mixed grid can reuse paired synchronization
        # state while programs execute different sparse piece counts.
        cores = get_aicore_num()
        if cores <= 0:
            raise RuntimeError("Initialize Ascend device properties before BF16 Union attention")
        splits = 1
        if query.shape[0] <= 4 and tasks < cores:
            # Bound mixed programs by physical Cube cores; do not rely on
            # oversubscription or infer useful work from padded query rows.
            available_splits = 1 << ((cores // tasks).bit_length() - 1)
            splits = available_splits if available_splits < 16 else 16
        if splits > 1:
            partial_output = torch.empty((splits, *query.shape), dtype=torch.float32, device=query.device)
            partial_max = torch.empty(
                (splits, query.shape[0], query.shape[1]),
                dtype=torch.float32,
                device=query.device,
            )
            partial_sum = torch.empty_like(partial_max)
            reader_output = partial_output
            reader_strides = partial_output.stride()[1:]
        else:
            partial_max = partial_sum = output
            reader_output = output
            reader_strides = output.stride()
        reader_tasks = tasks * splits
        _launch_union_kernel(
            reader_kind,
            (reader_tasks if reader_tasks < cores else cores,),
            query,
            key_cache,
            value_cache,
            pieces,
            piece_counts,
            *extra_args,
            reader_output,
            partial_max,
            partial_sum,
            query.shape[0],
            reader_tasks,
            query.shape[2] ** (-0.5) if scale is None else scale,
            *query.stride(),
            strides[0],
            strides[1],
            strides[2],
            *reader_strides,
            KV_HEADS=kv_heads,
            GQA=gqa,
            HEAD_DIM=256,
            HEAD_TILES=head_tiles,
            HEADS_PER_TILE=heads_per_tile,
            TILE_M=tile_m,
            TILE_N=32,
            WIDTH=4096,
            SPLITS=splits,
            QUERY_HEADS=query.shape[1],
        )
        if splits > 1:
            reduction_tasks = query.shape[0] * query.shape[1]
            _launch_union_kernel(
                "reduce",
                (reduction_tasks if reduction_tasks < cores else cores,),
                partial_output,
                partial_max,
                partial_sum,
                output,
                query.shape[0],
                reduction_tasks,
                *output.stride(),
                QUERY_HEADS=query.shape[1],
                HEAD_DIM=256,
                SPLITS=splits,
            )
    return output


_UNION_WARMUP_OWNERS = {}
_UNION_KERNELS = {
    "store": _store_bf16_kkvv_kernel,
    "encode": _encode_union_bf16_groups_kernel,
    "sort": _sort_union_bf16_keys_kernel,
    "merge": _merge_union_bf16_masks_kernel,
    "blocks": _compact_union_bf16_blocks_kernel,
    "coalesce": _coalesce_union_bf16_kernel,
    "pieces": _compact_union_bf16_pieces_kernel,
    "attention": _union_bf16_attention_kernel,
    "tiles": _tile_union_bf16_blocks_kernel,
    "tile_attention": _union_bf16_tile_attention_kernel,
    "reduce": _reduce_union_bf16_splits_kernel,
}


def _launch_union_kernel(kind, grid, *args, **kwargs):
    kernel = _UNION_KERNELS[kind]
    if len(args) > len(kernel.arg_names):
        raise ValueError("Too many BF16 Union kernel arguments")
    arguments = dict(zip(kernel.arg_names, args))
    if arguments.keys() & kwargs.keys():
        raise ValueError("Duplicate BF16 Union kernel arguments")
    arguments.update(kwargs)
    owner = _UNION_WARMUP_OWNERS.get(kind)
    if owner is not None:
        owner(grid, arguments)
        return
    # Standalone operator calls have no active model registry. Both routes
    # launch the same JIT objects; neither is an arithmetic fallback.
    if kind == "store":
        _store_bf16_kkvv_kernel[grid](**arguments)
    elif kind == "encode":
        _encode_union_bf16_groups_kernel[grid](**arguments)
    elif kind == "sort":
        _sort_union_bf16_keys_kernel[grid](**arguments)
    elif kind == "merge":
        _merge_union_bf16_masks_kernel[grid](**arguments)
    elif kind == "blocks":
        _compact_union_bf16_blocks_kernel[grid](**arguments)
    elif kind == "coalesce":
        _coalesce_union_bf16_kernel[grid](**arguments)
    elif kind == "pieces":
        _compact_union_bf16_pieces_kernel[grid](**arguments)
    elif kind == "attention":
        _union_bf16_attention_kernel[grid](**arguments)
    elif kind == "tiles":
        _tile_union_bf16_blocks_kernel[grid](**arguments)
    elif kind == "tile_attention":
        _union_bf16_tile_attention_kernel[grid](**arguments)
    elif kind == "reduce":
        _reduce_union_bf16_splits_kernel[grid](**arguments)
    else:
        raise ValueError("Unknown BF16 Union kernel")


def register_union_bf16_warmup(vllm_config, query_heads, key_cache, value_cache):
    """Called by the selected layer while its cache-init registry is active."""
    from vllm_ascend.ops.triton.qwen4_exp.union_bf16_warmup import (
        register_union_bf16_launchers,
    )

    register_union_bf16_launchers(
        _UNION_WARMUP_OWNERS,
        _UNION_KERNELS,
        vllm_config,
        query_heads,
        key_cache,
        value_cache,
    )
