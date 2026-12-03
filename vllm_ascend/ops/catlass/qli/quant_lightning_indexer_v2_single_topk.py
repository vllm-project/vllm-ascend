from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_local_topk import MAX_TOPK, UB_LIMIT_BYTES
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_local_topk_seg import _hw_radix_select

CHUNK = 128


N_BINS = 256


SIMT_THREADS = 256


ROWS_PER_GROUP = 6


SEL_CHUNK = 128


PAR_SCALARS = 8


STAGE = 2048  # output / partial stage, in elements


ROW_STRIDE_ALIGN = 16  # uint16 32 B, int32 64 B


def _align(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _topk_pad(topk: int) -> int:
    return _align(topk, 256)


def row_stride(topk: int) -> int:
    """Padded element stride for every output row (32-byte DMA alignment)."""
    return _align(topk, ROW_STRIDE_ALIGN)


def _coprime_row_stride(rows: int) -> int:
    """A stride coprime to ``rows`` for the LD work permutation."""
    rows = int(rows)
    for candidate in (37, 41, 43, 47, 53, 59, 61, 67, 71, 73):
        if rows % candidate != 0:
            return candidate
    return 1


def topk_arena_offsets(topk: int, trunk: int) -> dict[str, int]:
    """Byte offsets of every TopK UB view, packed from zero."""
    topk_pad = _topk_pad(topk)
    trunk_pad = _align(trunk, CHUNK)
    merge_cap = topk_pad + trunk_pad
    merge_alloc = _align(merge_cap, 256)
    chunks = _align(merge_cap, SEL_CHUNK) // SEL_CHUNK
    stride = row_stride(topk)
    specs = (
        ("merge", merge_alloc, 2),  # UInt16 keys
        ("history_key", 2 * topk_pad, 2),  # UInt16
        ("history_idx", 2 * topk_pad, 4),  # Int32 global token index
        ("selected", merge_cap, 2),  # Int16 merge positions (gt + eq)
        ("cdf16", 2 * N_BINS, 2),  # Int16 high CDF[0..255] + low CDF[0..255]
        ("cnt_gt", chunks, 4),  # Int32
        ("cnt_eq", chunks, 4),  # Int32
        ("par_scal", PAR_SCALARS, 4),  # Int32
        ("stage_idx", STAGE, 4),  # Int32 output index stage
        ("stage_bits", STAGE, 2),  # UInt16 output BF16-bit stage
    )
    offsets = {}
    total = 0
    for name, count, esize in specs:
        total = _align(total, 256)
        offsets[name] = total
        total += count * esize
    offsets["stride"] = stride
    offsets["total"] = _align(total, 256)
    return offsets


def topk_arena_bytes(topk: int, trunk: int) -> int:
    total = topk_arena_offsets(topk, trunk)["total"]
    assert total <= UB_LIMIT_BYTES, f"topk arena {total} exceeds UB limit {UB_LIMIT_BYTES} (topk={topk}, trunk={trunk})"
    return total


def ld_arena_offsets(topk: int, parts_per_round: int) -> dict[str, int]:
    """Byte offsets of every LD UB view, packed from zero."""
    topk_pad = _topk_pad(topk)
    stride = row_stride(topk)
    merge_cap = topk_pad + parts_per_round * topk
    # The hardware CDF reads one full 256-key pair past merge_len.
    merge_alloc = _align(merge_cap, 256)
    specs = (
        ("merge", merge_alloc, 2),  # UInt16 keys
        ("carry_idx", 2 * topk_pad, 4),  # Int32 token indices
        ("carry_key", topk_pad, 2),  # UInt16
        ("selected", merge_cap, 2),  # Int16 merge positions
        ("cdf16", 2 * N_BINS, 2),  # Int16 high CDF[0..255] + low CDF[0..255]
        ("stage_idx", stride, 4),  # Int32 partial / output stage
        ("stage_bits", stride, 2),  # UInt16 partial / output stage
    )
    offsets = {}
    total = 0
    for name, count, esize in specs:
        total = _align(total, 256)
        offsets[name] = total
        total += count * esize
    offsets["stride"] = stride
    offsets["total"] = _align(total, 256)
    return offsets


def ld_arena_bytes(topk: int, parts_per_round: int) -> int:
    total = ld_arena_offsets(topk, parts_per_round)["total"]
    assert total <= UB_LIMIT_BYTES, (
        f"ld arena {total} exceeds UB limit {UB_LIMIT_BYTES} (topk={topk}, parts_per_round={parts_per_round})"
    )
    return total


TOPK_ARENA_BYTES = topk_arena_bytes(MAX_TOPK, MAX_TOPK)


LD_ARENA_BYTES = ld_arena_bytes(MAX_TOPK, 1)


@tla.jit
def qli_v2_topk_body(
    keys,
    seg_valid,
    seg_qrow,
    seg_visible,
    seg_row_visible,
    seg_kbegin,
    seg_klocal,
    seg_active,
    seg_slot,
    seg_count,
    out_offset,
    out_idx32,
    out_val,
    part_idx,
    part_bits,
    arena,
    max_k,
    max_segments,
    max_slots,
    topk,
    trunk,
    use_row_visible,
    has_offset,
    seg_offset,
    local_mode,
    single_aiv,
):
    """Segmented local TopK over uint16 sortable keys.

    ``keys`` is uint16 ``[T1, max_k]``; ``seg_*`` arrays are int32.
    ``out_idx32`` / ``part_idx`` are int32 with row stride
    ``row_stride(topk)``; ``out_val`` is bf16 and ``part_bits`` uint16 with the
    same row stride.  Direct rows add ``out_offset[seg_qrow+row]`` (int32) only
    when ``has_offset``; partial indices never carry the offset.  Rows with
    ``row >= seg_active`` are skipped entirely.  Key segments are DMA'd into
    UB before any CDF/selection work.
    """
    topk_pad = _topk_pad(topk)
    trunk_pad = _align(trunk, CHUNK)
    merge_cap = topk_pad + trunk_pad
    merge_alloc = _align(merge_cap, 256)
    stride = row_stride(topk)
    stage_count = _align(stride, STAGE) // STAGE

    off = topk_arena_offsets(topk, trunk)
    merge_ptr = tla.recast_ptr(arena + off["merge"], dtype=tla.UInt16)
    history_key_ptr = tla.recast_ptr(arena + off["history_key"], dtype=tla.UInt16)
    history_idx_ptr = tla.recast_ptr(arena + off["history_idx"], dtype=tla.Int32)
    selected_ptr = tla.recast_ptr(arena + off["selected"], dtype=tla.Int16)
    cdf16_ptr = tla.recast_ptr(arena + off["cdf16"], dtype=tla.Int16)
    stage_idx_ptr = tla.recast_ptr(arena + off["stage_idx"], dtype=tla.Int32)
    stage_bits_ptr = tla.recast_ptr(arena + off["stage_bits"], dtype=tla.UInt16)

    merge_t = tla.make_tensor(
        merge_ptr,
        tla.make_layout(tla.make_shape(merge_alloc), tla.make_stride(1)),
    )
    history_key_t = tla.make_tensor(
        history_key_ptr,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    history_idx_t = tla.make_tensor(
        history_idx_ptr,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    selected_t = tla.make_tensor(
        selected_ptr,
        tla.make_layout(tla.make_shape(merge_cap), tla.make_stride(1)),
    )
    cdf16_t = tla.make_tensor(
        cdf16_ptr,
        tla.make_layout(tla.make_shape(2 * N_BINS), tla.make_stride(1)),
    )
    stage_idx_t = tla.make_tensor(
        stage_idx_ptr,
        tla.make_layout(tla.make_shape(STAGE), tla.make_stride(1)),
    )
    stage_bits_t = tla.make_tensor(
        stage_bits_ptr,
        tla.make_layout(tla.make_shape(STAGE), tla.make_stride(1)),
    )

    neg_inf_bits = tla.UInt16(0xFF80)
    six = tla.Int64(ROWS_PER_GROUP)
    key_row_stride = tla.Int64(max_k)

    sub_blocks = tla.arch.sub_block_num().to(tla.Int32)
    aiv = tla.arch.block_idx() * sub_blocks + tla.arch.sub_block_idx()
    aiv_total = tla.arch.block_num() * sub_blocks
    seg_base = tla.Int32(0)
    total_pairs = tla.Int32(0)
    if tla.const_expr(local_mode):
        aiv_total = tla.Int32(1)
        if tla.const_expr(single_aiv):
            aiv = tla.Int32(0)
            total_pairs = tla.Int32(ROWS_PER_GROUP)
        else:
            # Consume only the three rows this AIV produced. Striding by
            # sub_block_num would read the other AIV's keys without a handoff
            # and miss odd rows entirely on tails with no AIV1 epilogue.
            aiv = tla.arch.sub_block_idx() * (ROWS_PER_GROUP // 2)
            total_pairs = aiv + tla.Int32(ROWS_PER_GROUP // 2)
        seg_base = seg_offset
    else:
        live_segments = seg_count[0]
        if live_segments > tla.Int32(max_segments):
            live_segments = tla.Int32(max_segments)
        if live_segments < tla.Int32(0):
            live_segments = tla.Int32(0)
        total_pairs = live_segments * tla.Int32(ROWS_PER_GROUP)

    for pair in tla.range(aiv, total_pairs, aiv_total):
        seg = pair // tla.Int32(ROWS_PER_GROUP) + seg_base
        row = pair - (pair // tla.Int32(ROWS_PER_GROUP)) * tla.Int32(ROWS_PER_GROUP)
        seg64 = seg.to(tla.Int64)
        row64 = row.to(tla.Int64)
        if seg_valid[seg64] > tla.Int32(0):
            active = seg_active[seg64]
            if row < active:
                grow = seg_qrow[seg64].to(tla.Int64) + row64
                visible_row = seg_visible[seg64]
                if tla.const_expr(use_row_visible):
                    visible_row = seg_row_visible[seg64, row64]
                kbegin = seg_kbegin[seg64]
                klocal = seg_klocal[seg64]
                slot = seg_slot[seg64]
                kbegin64 = kbegin.to(tla.Int64)
                key_base = grow * key_row_stride + kbegin64
                row_offset = tla.Int64(0)
                if tla.const_expr(has_offset):
                    row_offset = out_offset[grow].to(tla.Int64)
                prow = slot.to(tla.Int64) * six + row64

                local_len = visible_row - kbegin
                if local_len < tla.Int32(0):
                    local_len = tla.Int32(0)
                if local_len > klocal:
                    local_len = klocal

                if local_len <= tla.Int32(topk):
                    # Short local range: DMA the keys, then stage all output.
                    if local_len > tla.Int32(0):
                        short_dma = ((local_len + tla.Int32(15)) // tla.Int32(16)) * tla.Int32(16)
                        tla.copy(
                            tla.make_tensor(
                                merge_ptr,
                                tla.make_layout(
                                    tla.make_shape(short_dma),
                                    tla.make_stride(1),
                                ),
                            ),
                            tla.make_tensor(
                                keys.ptr + key_base,
                                tla.make_layout(
                                    tla.make_shape(short_dma),
                                    tla.make_stride(1),
                                ),
                            ),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                    for stage in range(stage_count):
                        base = stage * STAGE
                        n_dma = min(STAGE, stride - base)
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            stage_tid, _, _ = tla.arch.thread_idx()
                            for stage_j in tla.range(stage_tid, n_dma, SIMT_THREADS):
                                stage_pos = base + stage_j
                                if stage_pos < local_len:
                                    stage_key = tla.Int32(merge_t[stage_pos])
                                    stage_idx = kbegin64 + tla.Int64(stage_pos)
                                    if slot < tla.Int32(0):
                                        stage_idx = stage_idx + row_offset
                                    stage_idx_t[stage_j] = stage_idx.to(tla.Int32)
                                    stage_bits = tla.Int32(0)
                                    if stage_key >= 32768:
                                        stage_bits = stage_key - 32768
                                    else:
                                        stage_bits = 65535 - stage_key
                                    stage_bits_t[stage_j] = tla.Int16(stage_bits).bitcast(tla.UInt16)
                                else:
                                    stage_idx_t[stage_j] = tla.Int32(-1)
                                    stage_bits_t[stage_j] = neg_inf_bits
                        tla.pipe_barrier(tla.pipes.ALL)
                        if slot < tla.Int32(0):
                            tla.copy(
                                tla.make_tensor(
                                    out_idx32.ptr + grow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_idx_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(out_val.ptr, dtype=tla.UInt16)
                                    + grow * tla.Int64(stride)
                                    + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_bits_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                        else:
                            tla.copy(
                                tla.make_tensor(
                                    part_idx.ptr + prow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_idx_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    part_bits.ptr + prow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_bits_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                        tla.pipe_barrier(tla.pipes.ALL)
                else:
                    trunk_count = (local_len + trunk - 1) // trunk
                    first_len = local_len
                    if first_len > trunk:
                        first_len = trunk

                    # First trunk keys come straight from GM into merge_t.
                    first_dma = ((first_len + tla.Int32(15)) // tla.Int32(16)) * tla.Int32(16)
                    tla.copy(
                        tla.make_tensor(
                            merge_ptr,
                            tla.make_layout(
                                tla.make_shape(first_dma),
                                tla.make_stride(1),
                            ),
                        ),
                        tla.make_tensor(
                            keys.ptr + key_base,
                            tla.make_layout(
                                tla.make_shape(first_dma),
                                tla.make_stride(1),
                            ),
                        ),
                    )
                    tla.pipe_barrier(tla.pipes.ALL)

                    _hw_radix_select(
                        merge_t,
                        cdf16_t,
                        selected_t,
                        first_len,
                        topk,
                    )

                    with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                        first_map_tid, _, _ = tla.arch.thread_idx()
                        for first_map in tla.range(first_map_tid, topk, SIMT_THREADS):
                            first_mpos = selected_t[first_map].to(tla.Int32)
                            history_key_t[first_map] = merge_t[first_mpos]
                            history_idx_t[first_map] = (kbegin64 + first_mpos.to(tla.Int64)).to(tla.Int32)
                    tla.pipe_barrier(tla.pipes.ALL)

                    for trunk_idx in tla.range(1, trunk_count, 1):
                        parity = trunk_idx % 2
                        read_slot = 1 - parity
                        trunk_base = trunk_idx.to(tla.Int64) * tla.Int64(trunk)
                        trunk_len = local_len - trunk_idx * trunk
                        if trunk_len > trunk:
                            trunk_len = trunk
                        merge_len = topk_pad + trunk_len

                        # Next trunk keys: history padding + carry keys in UB,
                        # the new key block DMA'd to topk_pad.
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            next_build_tid, _, _ = tla.arch.thread_idx()
                            for next_pad in tla.range(next_build_tid, topk_pad - topk, SIMT_THREADS):
                                merge_t[topk + next_pad] = tla.Int16(0).bitcast(tla.UInt16)
                            for next_hist in tla.range(next_build_tid, topk, SIMT_THREADS):
                                merge_t[next_hist] = history_key_t[read_slot * topk_pad + next_hist]
                        tla.pipe_barrier(tla.pipes.ALL)
                        next_dma = ((trunk_len + tla.Int32(15)) // tla.Int32(16)) * tla.Int32(16)
                        tla.copy(
                            tla.make_tensor(
                                merge_ptr + tla.Int64(topk_pad),
                                tla.make_layout(
                                    tla.make_shape(next_dma),
                                    tla.make_stride(1),
                                ),
                            ),
                            tla.make_tensor(
                                keys.ptr + key_base + trunk_base,
                                tla.make_layout(
                                    tla.make_shape(next_dma),
                                    tla.make_stride(1),
                                ),
                            ),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)

                        _hw_radix_select(
                            merge_t,
                            cdf16_t,
                            selected_t,
                            merge_len,
                            topk,
                        )

                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            next_map_tid, _, _ = tla.arch.thread_idx()
                            for next_map in tla.range(next_map_tid, topk, SIMT_THREADS):
                                next_pos2 = selected_t[next_map].to(tla.Int32)
                                history_key_t[parity * topk_pad + next_map] = merge_t[next_pos2]
                                if next_pos2 < topk_pad:
                                    history_idx_t[parity * topk_pad + next_map] = history_idx_t[
                                        read_slot * topk_pad + next_pos2
                                    ]
                                else:
                                    history_idx_t[parity * topk_pad + next_map] = (
                                        kbegin64 + trunk_base + (next_pos2 - topk_pad).to(tla.Int64)
                                    ).to(tla.Int32)
                        tla.pipe_barrier(tla.pipes.ALL)

                    final_slot = (trunk_count - 1) % 2
                    for stage in range(stage_count):
                        base = stage * STAGE
                        n_dma = min(STAGE, stride - base)
                        with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                            stage_tid, _, _ = tla.arch.thread_idx()
                            for stage_j in tla.range(stage_tid, n_dma, SIMT_THREADS):
                                stage_pos = base + stage_j
                                if stage_pos < topk:
                                    stage_key = tla.Int32(history_key_t[final_slot * topk_pad + stage_pos])
                                    stage_idx = history_idx_t[final_slot * topk_pad + stage_pos].to(tla.Int64)
                                    if slot < tla.Int32(0):
                                        stage_idx = stage_idx + row_offset
                                    stage_idx_t[stage_j] = stage_idx.to(tla.Int32)
                                    stage_bits = tla.Int32(0)
                                    if stage_key >= 32768:
                                        stage_bits = stage_key - 32768
                                    else:
                                        stage_bits = 65535 - stage_key
                                    stage_bits_t[stage_j] = tla.Int16(stage_bits).bitcast(tla.UInt16)
                                else:
                                    stage_idx_t[stage_j] = tla.Int32(-1)
                                    stage_bits_t[stage_j] = neg_inf_bits
                        tla.pipe_barrier(tla.pipes.ALL)
                        if slot < tla.Int32(0):
                            tla.copy(
                                tla.make_tensor(
                                    out_idx32.ptr + grow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_idx_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(out_val.ptr, dtype=tla.UInt16)
                                    + grow * tla.Int64(stride)
                                    + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_bits_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                        else:
                            tla.copy(
                                tla.make_tensor(
                                    part_idx.ptr + prow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_idx_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                            tla.copy(
                                tla.make_tensor(
                                    part_bits.ptr + prow * tla.Int64(stride) + tla.Int64(base),
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                                tla.make_tensor(
                                    stage_bits_ptr,
                                    tla.make_layout(
                                        tla.make_shape(n_dma),
                                        tla.make_stride(1),
                                    ),
                                ),
                            )
                        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def qli_v2_ld_body(
    part_idx,
    part_bits,
    ld_base,
    ld_parts,
    ld_m,
    offsets,
    out_idx32,
    out_val,
    arena,
    rows,
    row_perm,
    topk,
    max_parts,
    parts_per_round,
    slot_rows,
    has_offset,
):
    """LD slot-layout carry merge over DMA-staged partial rows.

    ``part_idx`` int32 and ``part_bits`` uint16 are ``[slot_rows, stride]``
    (``stride = row_stride(topk)``).  Every part row is DMA'd into UB before
    the key rebuild; no partial GM scalar reads.  The final int32 output is
    staged and DMA'd into ``out_idx32`` / ``out_val`` rows of the same padded
    stride.  ``offsets`` is int32 and applied to valid indices only when
    ``has_offset``.  Rows with no parts are left untouched.
    """
    topk_pad = _topk_pad(topk)
    stride = row_stride(topk)
    merge_cap = topk_pad + parts_per_round * topk
    merge_alloc = _align(merge_cap, 256)
    stage_count = _align(stride, STAGE) // STAGE
    off = ld_arena_offsets(topk, parts_per_round)
    merge_ptr = tla.recast_ptr(arena + off["merge"], dtype=tla.UInt16)
    carry_idx_ptr = tla.recast_ptr(arena + off["carry_idx"], dtype=tla.Int32)
    carry_key_ptr = tla.recast_ptr(arena + off["carry_key"], dtype=tla.UInt16)
    selected_ptr = tla.recast_ptr(arena + off["selected"], dtype=tla.Int16)
    cdf16_ptr = tla.recast_ptr(arena + off["cdf16"], dtype=tla.Int16)
    stage_idx_ptr = tla.recast_ptr(arena + off["stage_idx"], dtype=tla.Int32)
    stage_bits_ptr = tla.recast_ptr(arena + off["stage_bits"], dtype=tla.UInt16)

    merge_t = tla.make_tensor(
        merge_ptr,
        tla.make_layout(tla.make_shape(merge_alloc), tla.make_stride(1)),
    )
    carry_idx_t = tla.make_tensor(
        carry_idx_ptr,
        tla.make_layout(tla.make_shape(2 * topk_pad), tla.make_stride(1)),
    )
    carry_key_t = tla.make_tensor(
        carry_key_ptr,
        tla.make_layout(tla.make_shape(topk_pad), tla.make_stride(1)),
    )
    selected_t = tla.make_tensor(
        selected_ptr,
        tla.make_layout(tla.make_shape(merge_cap), tla.make_stride(1)),
    )
    cdf16_t = tla.make_tensor(
        cdf16_ptr,
        tla.make_layout(tla.make_shape(2 * N_BINS), tla.make_stride(1)),
    )
    stage_idx_t = tla.make_tensor(
        stage_idx_ptr,
        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
    )
    stage_bits_t = tla.make_tensor(
        stage_bits_ptr,
        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
    )

    neg_inf_bits = tla.UInt16(0xFF80)
    topk_i32 = tla.Int32(topk)
    sub_blocks = tla.arch.sub_block_num().to(tla.Int32)
    aiv = tla.arch.block_idx() * sub_blocks + tla.arch.sub_block_idx()
    aiv_total = tla.arch.block_num() * sub_blocks

    # Rows with partial slots cluster in consecutive six-row groups at the
    # plan split points; spreading them by ``row % aiv_total`` alone leaves a
    # few AIVs with dozens of rows and the rest idle.  Walk the rows with a
    # host-chosen stride coprime to ``rows`` instead: every row is still
    # visited exactly once, but each six-row group is spread across the AIVs.
    for row_iter in tla.range(aiv, rows, aiv_total):
        row = (row_iter * tla.Int32(row_perm)) % tla.Int32(rows)
        actual_parts = ld_parts[row]
        if actual_parts > max_parts:
            actual_parts = max_parts
        part_base = ld_base[row].to(tla.Int64)
        group_row = ld_m[row].to(tla.Int64)
        row_offset = tla.Int64(0)
        if tla.const_expr(has_offset):
            row_offset = offsets[row].to(tla.Int64)
        n_actual_rounds = (actual_parts + parts_per_round - 1) // parts_per_round
        for round_i in tla.range(0, n_actual_rounds, 1):
            use_carry = round_i > 0
            write_slot = round_i % 2
            read_slot = 1 - write_slot
            prefix = tla.Int32(0)
            if use_carry:
                prefix = tla.Int32(topk_pad)
            parts_this = actual_parts - round_i * parts_per_round
            if parts_this > parts_per_round:
                parts_this = parts_per_round
            part_begin = round_i * parts_per_round
            merge_len = prefix + parts_this * topk

            if use_carry:
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_pad_tid, _, _ = tla.arch.thread_idx()
                    for ld_pad in tla.range(ld_pad_tid, topk_pad - topk, SIMT_THREADS):
                        merge_t[topk + ld_pad] = tla.Int16(0).bitcast(tla.UInt16)
                    for ld_hist in tla.range(ld_pad_tid, topk, SIMT_THREADS):
                        merge_t[ld_hist] = carry_key_t[ld_hist]
                tla.pipe_barrier(tla.pipes.ALL)

            # DMA each part row into UB, then rebuild its keys into merge_t.
            for ld_part in tla.range(0, parts_this, 1):
                ld_src = (part_base + tla.Int64(part_begin + ld_part)) * tla.Int64(6) + group_row
                tla.copy(
                    tla.make_tensor(
                        stage_bits_ptr,
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                    tla.make_tensor(
                        part_bits.ptr + ld_src * tla.Int64(stride),
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                )
                tla.copy(
                    tla.make_tensor(
                        stage_idx_ptr,
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                    tla.make_tensor(
                        part_idx.ptr + ld_src * tla.Int64(stride),
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_build_tid, _, _ = tla.arch.thread_idx()
                    for ld_elem in tla.range(ld_build_tid, topk, SIMT_THREADS):
                        ld_index = stage_idx_t[ld_elem]
                        ld_key = tla.Int32(0)
                        if ld_index >= tla.Int32(0):
                            ld_raw = tla.Int32(stage_bits_t[ld_elem])
                            if ld_raw >= 32768:
                                ld_key = ld_raw ^ tla.Int32(65535)
                            else:
                                ld_key = ld_raw ^ tla.Int32(32768)
                        merge_t[prefix + ld_part * topk + ld_elem] = tla.Int16(ld_key).bitcast(tla.UInt16)
                tla.pipe_barrier(tla.pipes.ALL)

            _hw_radix_select(
                merge_t,
                cdf16_t,
                selected_t,
                merge_len,
                topk,
            )
            tla.pipe_barrier(tla.pipes.ALL)

            # Selected keys are already in merge_t.  Indices are taken from
            # UB only: carry positions from carry_idx_t, part positions from
            # each DMA-staged part row.  No partial-GM scalar reads.
            with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                ld_init_tid, _, _ = tla.arch.thread_idx()
                for ld_m0 in tla.range(ld_init_tid, topk, SIMT_THREADS):
                    ld_pos0 = selected_t[ld_m0].to(tla.Int32)
                    carry_key_t[ld_m0] = merge_t[ld_pos0]
                    carry_idx_t[write_slot * topk_pad + ld_m0] = tla.Int32(-1)
            tla.pipe_barrier(tla.pipes.ALL)

            with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                ld_carry_tid, _, _ = tla.arch.thread_idx()
                for ld_m1 in tla.range(ld_carry_tid, topk, SIMT_THREADS):
                    ld_pos1 = selected_t[ld_m1].to(tla.Int32)
                    if use_carry and ld_pos1 < topk_pad:
                        if ld_pos1 < topk:
                            carry_idx_t[write_slot * topk_pad + ld_m1] = carry_idx_t[read_slot * topk_pad + ld_pos1]
            tla.pipe_barrier(tla.pipes.ALL)

            for ld_part2 in tla.range(0, parts_this, 1):
                ld_src3 = (part_base + tla.Int64(part_begin + ld_part2)) * tla.Int64(6) + group_row
                tla.copy(
                    tla.make_tensor(
                        stage_idx_ptr,
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                    tla.make_tensor(
                        part_idx.ptr + ld_src3 * tla.Int64(stride),
                        tla.make_layout(tla.make_shape(stride), tla.make_stride(1)),
                    ),
                )
                tla.pipe_barrier(tla.pipes.ALL)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_idx_tid, _, _ = tla.arch.thread_idx()
                    for ld_m2 in tla.range(ld_idx_tid, topk, SIMT_THREADS):
                        ld_pos2 = selected_t[ld_m2].to(tla.Int32)
                        ld_rel2 = ld_pos2 - prefix - ld_part2 * topk_i32
                        if ld_rel2 >= tla.Int32(0):
                            if ld_rel2 < topk_i32:
                                carry_idx_t[write_slot * topk_pad + ld_m2] = stage_idx_t[ld_rel2]
                tla.pipe_barrier(tla.pipes.ALL)

        if actual_parts > 0:
            final_slot = (n_actual_rounds - 1) % 2
            for stage in range(stage_count):
                base = stage * STAGE
                n_dma = min(STAGE, stride - base)
                with tla.vec.func(mode="simt", thread_block_dim=SIMT_THREADS):
                    ld_out_tid, _, _ = tla.arch.thread_idx()
                    for ld_out in tla.range(ld_out_tid, n_dma, SIMT_THREADS):
                        stage_pos = base + ld_out
                        if stage_pos < topk:
                            ld_final_idx = carry_idx_t[final_slot * topk_pad + stage_pos]
                            ld_out_key = tla.Int32(carry_key_t[stage_pos])
                            if ld_final_idx >= tla.Int32(0):
                                stage_idx_t[ld_out] = (ld_final_idx.to(tla.Int64) + row_offset).to(tla.Int32)
                                ld_out_bits = tla.Int32(0)
                                if ld_out_key >= 32768:
                                    ld_out_bits = ld_out_key - 32768
                                else:
                                    ld_out_bits = 65535 - ld_out_key
                                stage_bits_t[ld_out] = tla.Int16(ld_out_bits).bitcast(tla.UInt16)
                            else:
                                stage_idx_t[ld_out] = tla.Int32(-1)
                                stage_bits_t[ld_out] = neg_inf_bits
                        else:
                            stage_idx_t[ld_out] = tla.Int32(-1)
                            stage_bits_t[ld_out] = neg_inf_bits
                tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(
                    tla.make_tensor(
                        out_idx32.ptr + row.to(tla.Int64) * tla.Int64(stride) + tla.Int64(base),
                        tla.make_layout(tla.make_shape(n_dma), tla.make_stride(1)),
                    ),
                    tla.make_tensor(
                        stage_idx_ptr,
                        tla.make_layout(tla.make_shape(n_dma), tla.make_stride(1)),
                    ),
                )
                tla.copy(
                    tla.make_tensor(
                        tla.recast_ptr(out_val.ptr, dtype=tla.UInt16)
                        + row.to(tla.Int64) * tla.Int64(stride)
                        + tla.Int64(base),
                        tla.make_layout(tla.make_shape(n_dma), tla.make_stride(1)),
                    ),
                    tla.make_tensor(
                        stage_bits_ptr,
                        tla.make_layout(tla.make_shape(n_dma), tla.make_stride(1)),
                    ),
                )
                tla.pipe_barrier(tla.pipes.ALL)
