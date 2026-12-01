from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_scores_6q import (
    STRICT_S2_TILE_TOKENS,
    _tensor,
    qli_v2_6q_views,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_topk import qli_v2_topk_body

S1_MICRO_M = 96


S1_TILE_K = 256


S1_TILE_ROWS = 6


S1_QUERY_HEADS = 32


S1_MX_SCALE_GROUP_NUM = 32


S1_ARENA_ALIGN = 256


S1_HAS_BF16_FMA = hasattr(tla.arch, "mul_inplace_add")


S1_EPI_MODE = "dyn6"


S1_MXFP8 = False


S1_RAW_ELEM_BYTES = 4 if S1_MXFP8 else 2


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


S1_KEY_ROWS = S1_MICRO_M // S1_QUERY_HEADS  # 3 query rows per AIV


S1_ARENA_RAW_BYTES = _align_up(
    S1_MICRO_M * S1_TILE_K * S1_RAW_ELEM_BYTES, S1_ARENA_ALIGN
)  # FP32 (or BF16 probe) hand-off


S1_ARENA_KEY_BYTES = _align_up(
    S1_KEY_ROWS * S1_TILE_K * 2, S1_ARENA_ALIGN
)  # UInt16 key staging (aiv_m <= 3 rows), 1536 B


S1_ARENA_W_F32_BYTES = _align_up(S1_TILE_ROWS * S1_QUERY_HEADS * 4, S1_ARENA_ALIGN)  # 768 B


S1_ARENA_W_BF_BYTES = _align_up(S1_TILE_ROWS * S1_QUERY_HEADS * 2, S1_ARENA_ALIGN)  # 512 B


S1_ARENA_RAW_OFFSET = 0


S1_ARENA_KEY_OFFSET = S1_ARENA_RAW_OFFSET + S1_ARENA_RAW_BYTES


S1_ARENA_W_F32_OFFSET = S1_ARENA_KEY_OFFSET + S1_ARENA_KEY_BYTES


S1_ARENA_W_BF_OFFSET = S1_ARENA_W_F32_OFFSET + S1_ARENA_W_F32_BYTES


S1_ARENA_BYTES = S1_ARENA_W_BF_OFFSET + S1_ARENA_W_BF_BYTES


S1_W_ELEM_BYTES = 4 if S1_MXFP8 else 2


S1_W_BASE = S1_ARENA_W_F32_OFFSET if S1_MXFP8 else S1_ARENA_W_BF_OFFSET


@tla.jit
def qli_v2_s1_6q256_arena_body(
    q: tla.Tensor,  # fp4 packed [T1*32, 128]
    k: tla.Tensor,  # raw TND [T2,1,64] or PA [P,page,1,64]
    sq: tla.Tensor,  # e8m0 [T1*32,4]
    sk: tla.Tensor,  # e8m0, same token prefix as K
    w: tla.Tensor,  # f32 [T1,32]
    task_metadata: tla.Tensor,  # i32 [N,8] strict LI task rows
    keys: tla.Tensor,  # uint16 [T1,max_k] sortable keys
    block_table: tla.Tensor,  # i32 [B,max_pages], unused for TND
    control: tla.Tensor,  # i32 [1+2*worker_count]
    arena,  # UInt8 UB base from the enclosing kernel
    seg_valid: tla.Tensor,
    seg_qrow: tla.Tensor,
    seg_visible: tla.Tensor,
    seg_row_visible: tla.Tensor,
    seg_kbegin: tla.Tensor,
    seg_klocal: tla.Tensor,
    seg_active: tla.Tensor,
    seg_slot: tla.Tensor,
    out_offset: tla.Tensor,
    out_idx32: tla.Tensor,
    out_val: tla.Tensor,
    part_idx: tla.Tensor,
    part_bits: tla.Tensor,
    layout_k: tla.Constexpr[str],
    page_size: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    query_heads: tla.Constexpr[int],
    head_dim: tla.Constexpr[int],
    tile_rows: tla.Constexpr[int],
    worker_count: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    local_trunk: tla.Constexpr[int],
    out_stride: tla.Constexpr[int],
    part_stride: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
    has_offset: tla.Constexpr[bool],
    local_topk: tla.Constexpr[bool],
    data_stride: tla.Constexpr[int],
    key_page_stride: tla.Constexpr[int] = 0,
    scale_page_stride: tla.Constexpr[int] = 0,
) -> None:
    key_page_stride = key_page_stride or page_size * data_stride
    scale_page_stride = scale_page_stride or page_size * 4
    dtype_a = q.ptr.dtype
    dtype_b = k.ptr.dtype

    micro_m = S1_MICRO_M  # 96 = three query rows
    tile_k = S1_TILE_K  # 256
    strict_scale = STRICT_S2_TILE_TOKENS // tile_k
    max_tiles = (max_k + tile_k - 1) // tile_k
    sk_cols = (head_dim // S1_MX_SCALE_GROUP_NUM + 1) // 2 * 2
    metadata_tasks = task_metadata.origin_shape[0]

    # --- L1/L0 scratch (static, created by the body) -----------------------
    # K depth 4 / Q depth 2 / L0B depth 2 / two 96x256 L0C micro accumulators.
    l1_q_slots = (
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l1, 512),
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l1, 512),
    )
    l1_sq_slots = (
        tla.allocate(micro_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.allocate(micro_m * sk_cols, tla.Float8E8M0, tla.AddressSpace.l1, 512),
    )
    l1_k_all = tla.allocate(4 * head_dim * tile_k, dtype_b, tla.AddressSpace.l1, 512)
    l1_sk_all = tla.allocate(4 * sk_cols * tile_k, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0_q_slots = (
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024),
        tla.allocate(micro_m * head_dim, dtype_a, tla.AddressSpace.l0a, 1024),
    )
    l0_b_all = tla.allocate(2 * head_dim * tile_k, dtype_b, tla.AddressSpace.l0b, 1024)
    l0_c_slots = (
        tla.allocate(micro_m * tile_k, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.allocate(micro_m * tile_k, tla.Float32, tla.AddressSpace.l0c, 1024),
    )

    # --- UB views into the caller arena ------------------------------------
    # One address per AIV: the fixpipe nosplit mode selects which AIV's private
    # UB receives the 96x256 tile.  The BF16 hand-off and the UInt16 key
    # staging tile share the same width, so keys are stored in place.
    raw_f32 = tla.recast_ptr(
        arena + S1_ARENA_RAW_OFFSET,
        dtype=tla.Float32 if S1_MXFP8 else tla.BFloat16,
    )
    key_ub_ptr = tla.recast_ptr(arena + S1_ARENA_KEY_OFFSET, dtype=tla.UInt16)
    w_f32_ub = tla.recast_ptr(arena + S1_ARENA_W_F32_OFFSET, dtype=tla.Float32)
    w_bf_ub = tla.recast_ptr(arena + S1_ARENA_W_BF_OFFSET, dtype=tla.BFloat16)

    mutex_l1q = (
        tla.mutex(resource="qli6_l1q0", id=0),
        tla.mutex(resource="qli6_l1q1", id=1),
    )
    mutex_l1sq = (
        tla.mutex(resource="qli6_l1sq0", id=2),
        tla.mutex(resource="qli6_l1sq1", id=3),
    )
    mutex_l1k = tla.mutex(resource="qli6_l1k", id=4)
    mutex_l1sk = tla.mutex(resource="qli6_l1sk", id=5)
    mutex_l0q = (
        tla.mutex(resource="qli6_l0q0", id=6),
        tla.mutex(resource="qli6_l0q1", id=7),
    )
    mutex_l0b = tla.mutex(resource="qli6_l0b", id=8)
    mutex_l0c = (
        tla.mutex(resource="qli6_l0c0", id=9),
        tla.mutex(resource="qli6_l0c1", id=10),
    )
    mutex_w = tla.mutex(resource="qli6_w", id=11)
    mutex_score = tla.mutex(resource="qli6_score", id=12)

    ready0 = tla.cross_flag("qli6_ready0", mode=4)
    ready1 = tla.cross_flag("qli6_ready1", mode=4)
    free0 = tla.cross_flag("qli6_free0", mode=4)
    free1 = tla.cross_flag("qli6_free1", mode=4)

    # Strict LI worker mode: control owns the task interval and each task owns
    # its absolute 256-token S2 tile range, so there is no launch-grid group
    # split.  Rows beyond the device task count are never touched.
    active_tasks = control[0]
    if active_tasks < 0:
        active_tasks = 0
    if active_tasks > metadata_tasks:
        active_tasks = metadata_tasks
    task_count = active_tasks

    # Worst case: a 256-token tile starts up to page_size-1 tokens into a page.
    max_segments = 1
    if tla.const_expr(layout_k == "PA_BBND"):
        max_segments = (tile_k + page_size - 1) // page_size + 1

    with tla.cube():
        # One block is one LI worker.  Blocks at or past worker_count stay
        # idle and never index control.
        cube_begin = tla.Int32(0)
        cube_end = tla.Int32(0)
        if tla.arch.block_idx() < worker_count:
            cube_begin = control[1 + 2 * tla.arch.block_idx()]
            cube_end = control[2 + 2 * tla.arch.block_idx()]
        if cube_begin < 0:
            cube_begin = 0
        if cube_end > task_count:
            cube_end = task_count
        if cube_end < cube_begin:
            cube_end = cube_begin
        cube_loops = cube_end - cube_begin
        for cube_loop in tla.range(0, cube_loops, 1):
            cube_qt = cube_begin + cube_loop
            q_start = task_metadata[cube_qt, 0]
            q_rows = task_metadata[cube_qt, 1]
            k_base = task_metadata[cube_qt, 2]
            k_len = task_metadata[cube_qt, 3]
            batch_index = task_metadata[cube_qt, 4]
            if cube_qt < active_tasks and q_rows > 0 and k_len > 0:
                # Absolute 256-token S2 tile indices from the LI scheduler.
                # Clamp to the visible tile count as well as the scores stride.
                k_tiles = (k_len + tile_k - 1) // tile_k
                tile_begin = task_metadata[cube_qt, 6] * strict_scale
                tile_end = task_metadata[cube_qt, 7] * strict_scale
                if tile_begin < 0:
                    tile_begin = 0
                if tile_end < tile_begin:
                    tile_end = tile_begin
                if tile_end > k_tiles:
                    tile_end = k_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end
                if tile_end > max_tiles:
                    tile_end = max_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end

                # Persistent descriptors preserve the MX-scale provenance of
                # the one-time Q loads across the later per-tile MMADs.
                l1_q_t_descs = (
                    tla.make_tensor(
                        l1_q_slots[0],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                    tla.make_tensor(
                        l1_q_slots[1],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                )
                l1_sq_t_descs = (
                    tla.make_tensor(
                        l1_sq_slots[0],
                        tla.make_layout_with_tag(
                            (micro_m, sk_cols),
                            tla.Float8E8M0,
                            tla.arch.zZMxScale,
                        ),
                    ),
                    tla.make_tensor(
                        l1_sq_slots[1],
                        tla.make_layout_with_tag(
                            (micro_m, sk_cols),
                            tla.Float8E8M0,
                            tla.arch.zZMxScale,
                        ),
                    ),
                )
                l0_q_t_descs = (
                    tla.make_tensor(
                        l0_q_slots[0],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                    tla.make_tensor(
                        l0_q_slots[1],
                        tla.make_layout_with_tag((micro_m, head_dim), dtype_a, tla.arch.zN),
                    ),
                )

                # Q and Q scales: two fixed three-row halves, loaded once.
                for micro in tla.range_constexpr(0, 2, 1):
                    if q_rows > micro * 3:
                        micro_rows = q_rows - micro * 3
                        if micro_rows > 3:
                            micro_rows = 3
                        q_row_start = q_start + micro * 3
                        gm_q = tla.get_tile(
                            q,
                            tla.make_coord(q_row_start * query_heads, 0),
                            tla.make_shape(micro_rows * query_heads, head_dim),
                        )
                        gm_sq = tla.get_tile(
                            sq,
                            tla.make_coord(q_row_start * query_heads, 0),
                            tla.make_shape(micro_rows * query_heads, sk_cols),
                        )
                        l1_q_t = l1_q_t_descs[micro]
                        l1_sq_t = l1_sq_t_descs[micro]
                        mutex_l1q[micro].lock(pipe=tla.pipes.MTE2)
                        tla.copy(
                            tla.get_tile(
                                l1_q_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(micro_rows * query_heads, head_dim),
                            ),
                            gm_q,
                        )
                        mutex_l1q[micro].unlock(pipe=tla.pipes.MTE2)
                        mutex_l1sq[micro].lock(pipe=tla.pipes.MTE2)
                        tla.copy(
                            tla.get_tile(
                                l1_sq_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(micro_rows * query_heads, sk_cols),
                            ),
                            gm_sq,
                        )
                        mutex_l1sq[micro].unlock(pipe=tla.pipes.MTE2)
                        l0_q_t = l0_q_t_descs[micro]
                        mutex_l1q[micro].lock(pipe=tla.pipes.MTE1)
                        mutex_l1sq[micro].lock(pipe=tla.pipes.MTE1)
                        mutex_l0q[micro].lock(pipe=tla.pipes.MTE1)
                        tla.copy(l0_q_t, l1_q_t, scale=l1_sq_t)
                        mutex_l0q[micro].unlock(pipe=tla.pipes.MTE1)
                        mutex_l1sq[micro].unlock(pipe=tla.pipes.MTE1)
                        mutex_l1q[micro].unlock(pipe=tla.pipes.MTE1)

                for tile in tla.range(tile_begin, tile_end, 1):
                    logical_token = tile * tile_k
                    tile_valid = k_len - logical_token
                    if tile_valid > tile_k:
                        tile_valid = tile_k
                    if tile_valid < 0:
                        tile_valid = 0

                    k_slot = tile % 4
                    l1_k_ptr = tla.recast_ptr(
                        tla.recast_ptr(l1_k_all, dtype=tla.UInt8)
                        + k_slot.to(tla.Int64) * tla.Int64(head_dim * tile_k // 2),
                        dtype=dtype_b,
                    )
                    l1_k_t = tla.make_tensor(
                        l1_k_ptr,
                        tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                    )
                    l1_sk_ptr = tla.recast_ptr(
                        tla.recast_ptr(l1_sk_all, dtype=tla.UInt8) + k_slot.to(tla.Int64) * tla.Int64(sk_cols * tile_k),
                        dtype=tla.Float8E8M0,
                    )
                    l1_sk_t = tla.make_tensor(
                        l1_sk_ptr,
                        tla.make_layout_with_tag(
                            (sk_cols, tile_k),
                            tla.Float8E8M0,
                            tla.arch.nNMxScale,
                        ),
                    )

                    mutex_l1k.lock(pipe=tla.pipes.MTE2)
                    mutex_l1sk.lock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(layout_k == "TND"):
                        global_token = k_base.to(tla.Int64) + logical_token.to(tla.Int64)
                        gm_k = tla.make_tensor(
                            tla.recast_ptr(
                                tla.recast_ptr(k.ptr, dtype=tla.UInt8) + global_token * tla.Int64(data_stride),
                                dtype=dtype_b,
                            ),
                            tla.make_layout(
                                tla.make_shape(head_dim, tile_valid),
                                tla.make_stride(1, head_dim),
                                origin_shape=tla.make_shape(head_dim, tile_valid),
                                layoutTag=tla.arch.ColumnMajor,
                            ),
                        )
                        gm_sk = tla.make_tensor(
                            tla.recast_ptr(
                                tla.recast_ptr(sk.ptr, dtype=tla.UInt8) + global_token * tla.Int64(sk_cols),
                                dtype=tla.Float8E8M0,
                            ),
                            tla.make_layout(
                                tla.make_shape((2, sk_cols // 2), (1, tile_valid)),
                                tla.make_stride((1, 2), (k_len - k_len, sk_cols)),
                                origin_shape=tla.make_shape(sk_cols, tile_valid),
                                layoutTag=tla.arch.ColMajorMxScaleB,
                            ),
                        )
                        tla.copy(
                            tla.get_tile(
                                l1_k_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(head_dim, tile_valid),
                            ),
                            gm_k,
                        )
                        tla.copy(
                            tla.get_tile(
                                l1_sk_t,
                                tla.make_coord(0, 0),
                                tla.make_shape(sk_cols, tile_valid),
                            ),
                            gm_sk,
                        )
                    else:
                        # A 256-token logical tile can cover several physical
                        # pages.  Copy page-bounded segments into the
                        # contiguous L1 tile; addresses stay Int64.
                        seg_start = tla.Int32(0)
                        for seg in tla.range_constexpr(0, max_segments, 1):
                            if seg_start < tile_valid:
                                logical = logical_token + seg_start
                                logical_page = logical // page_size
                                page_offset = logical % page_size
                                physical_page = block_table[batch_index, logical_page]
                                chunk = tile_valid - seg_start
                                page_left = page_size - page_offset
                                if chunk > page_left:
                                    chunk = page_left
                                gm_k = tla.make_tensor(
                                    tla.recast_ptr(
                                        tla.recast_ptr(k.ptr, dtype=tla.UInt8)
                                        + physical_page.to(tla.Int64) * tla.Int64(key_page_stride)
                                        + page_offset.to(tla.Int64) * tla.Int64(data_stride),
                                        dtype=dtype_b,
                                    ),
                                    tla.make_layout(
                                        tla.make_shape(head_dim, chunk),
                                        tla.make_stride(1, head_dim),
                                        origin_shape=tla.make_shape(head_dim, chunk),
                                        layoutTag=tla.arch.ColumnMajor,
                                    ),
                                )
                                gm_sk = tla.make_tensor(
                                    tla.recast_ptr(
                                        tla.recast_ptr(sk.ptr, dtype=tla.UInt8)
                                        + physical_page.to(tla.Int64) * tla.Int64(scale_page_stride)
                                        + page_offset.to(tla.Int64) * tla.Int64(sk_cols),
                                        dtype=tla.Float8E8M0,
                                    ),
                                    tla.make_layout(
                                        tla.make_shape((2, sk_cols // 2), (1, chunk)),
                                        tla.make_stride((1, 2), (k_len - k_len, sk_cols)),
                                        origin_shape=tla.make_shape(sk_cols, chunk),
                                        layoutTag=tla.arch.ColMajorMxScaleB,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        l1_k_t,
                                        tla.make_coord(0, seg_start),
                                        tla.make_shape(head_dim, chunk),
                                    ),
                                    gm_k,
                                )
                                tla.copy(
                                    tla.get_tile(
                                        l1_sk_t,
                                        tla.make_coord(0, seg_start),
                                        tla.make_shape(sk_cols, chunk),
                                    ),
                                    gm_sk,
                                )
                                seg_start = seg_start + chunk
                    mutex_l1sk.unlock(pipe=tla.pipes.MTE2)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE2)

                    b_slot = tile % 2
                    l0_b_ptr = tla.recast_ptr(
                        tla.recast_ptr(l0_b_all, dtype=tla.UInt8)
                        + b_slot.to(tla.Int64) * tla.Int64(head_dim * tile_k // 2),
                        dtype=dtype_b,
                    )
                    l0_b_t = tla.make_tensor(
                        l0_b_ptr,
                        tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                    )
                    mutex_l1k.lock(pipe=tla.pipes.MTE1)
                    mutex_l0b.lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_b_t, l1_k_t, scale=l1_sk_t)
                    mutex_l0b.unlock(pipe=tla.pipes.MTE1)
                    mutex_l1k.unlock(pipe=tla.pipes.MTE1)

                    for micro in tla.range_constexpr(0, 2, 1):
                        if q_rows > micro * 3:
                            c_ref = tla.make_tensor(
                                keys.ptr,
                                tla.make_layout(
                                    tla.make_shape(micro_m, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    origin_shape=tla.make_shape(micro_m, tile_k),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            l0_c_t = tla.make_tensor_like(l0_c_slots[micro], c_ref, tla.arch.L0Clayout)
                            l0_q_t = l0_q_t_descs[micro]
                            mutex_l0q[micro].lock(pipe=tla.pipes.CUBE)
                            mutex_l0b.lock(pipe=tla.pipes.CUBE)
                            mutex_l0c[micro].lock(pipe=tla.pipes.CUBE)
                            tla.mmad_mx(l0_c_t, l0_q_t, l0_b_t, init_c=True)
                            mutex_l0c[micro].unlock(pipe=tla.pipes.CUBE)
                            mutex_l0b.unlock(pipe=tla.pipes.CUBE)
                            mutex_l0q[micro].unlock(pipe=tla.pipes.CUBE)

                            raw_t = tla.make_tensor(
                                raw_f32,
                                tla.make_layout(
                                    tla.make_shape(micro_m, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            mutex_l0c[micro].lock(pipe=tla.pipes.FIX)
                            if micro == 0:
                                tla.cross_core_wait_flag(free0, tla.pipes.FIX, aiv_id=0)
                                tla.copy(
                                    raw_t,
                                    l0_c_t,
                                    tla.params.CopyL0C2DstParams(
                                        l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0,
                                        relu_enable=True,
                                    ),
                                )
                            else:
                                tla.cross_core_wait_flag(free1, tla.pipes.FIX, aiv_id=1)
                                tla.copy(
                                    raw_t,
                                    l0_c_t,
                                    tla.params.CopyL0C2DstParams(
                                        l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1,
                                        relu_enable=True,
                                    ),
                                )
                            mutex_l0c[micro].unlock(pipe=tla.pipes.FIX)
                            if micro == 0:
                                tla.cross_core_set_flag(ready0, tla.pipes.FIX, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(ready1, tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
        tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=1)
        # Exact per-query-row views let a dynamic head coordinate
        # keep a static 128-lane load extent.
        raw_row0 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_ARENA_RAW_OFFSET + 0 * S1_QUERY_HEADS * S1_TILE_K * S1_RAW_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS, tile_k),
                tla.make_stride(tile_k, 1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
            ),
        )
        raw_row1 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_ARENA_RAW_OFFSET + 1 * S1_QUERY_HEADS * S1_TILE_K * S1_RAW_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS, tile_k),
                tla.make_stride(tile_k, 1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
            ),
        )
        raw_row2 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_ARENA_RAW_OFFSET + 2 * S1_QUERY_HEADS * S1_TILE_K * S1_RAW_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS, tile_k),
                tla.make_stride(tile_k, 1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
            ),
        )
        w_row0 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_W_BASE + 0 * S1_QUERY_HEADS * S1_W_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS),
                tla.make_stride(1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS),
            ),
        )
        w_row1 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_W_BASE + 1 * S1_QUERY_HEADS * S1_W_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS),
                tla.make_stride(1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS),
            ),
        )
        w_row2 = tla.make_tensor(
            tla.recast_ptr(
                arena + S1_W_BASE + 2 * S1_QUERY_HEADS * S1_W_ELEM_BYTES,
                dtype=(tla.Float32 if S1_MXFP8 else tla.BFloat16),
            ),
            tla.make_layout(
                tla.make_shape(S1_QUERY_HEADS),
                tla.make_stride(1),
                origin_shape=tla.make_shape(S1_QUERY_HEADS),
            ),
        )
        vector_begin = tla.Int32(0)
        vector_end = tla.Int32(0)
        if tla.arch.block_idx() < worker_count:
            vector_begin = control[1 + 2 * tla.arch.block_idx()]
            vector_end = control[2 + 2 * tla.arch.block_idx()]
        if vector_begin < 0:
            vector_begin = 0
        if vector_end > task_count:
            vector_end = task_count
        if vector_end < vector_begin:
            vector_end = vector_begin
        vector_loops = vector_end - vector_begin
        for vector_loop in tla.range(0, vector_loops, 1):
            vector_qt = vector_begin + vector_loop
            q_start = task_metadata[vector_qt, 0]
            q_rows = task_metadata[vector_qt, 1]
            k_len = task_metadata[vector_qt, 3]
            aiv_row_start = q_start + sub * 3
            aiv_m = q_rows - sub * 3
            if aiv_m > 3:
                aiv_m = 3
            if aiv_m < 0:
                aiv_m = 0
            if vector_qt >= active_tasks:
                q_start = 0
                aiv_row_start = 0
                q_rows = 0
                aiv_m = 0
                k_len = 0
            if aiv_m > 0 and k_len > 0:
                # Same absolute S2 tile range as the AIC micro loop, with the
                # same visible/scores clamps, so the per-micro flags pair.
                k_tiles = (k_len + tile_k - 1) // tile_k
                tile_begin = task_metadata[vector_qt, 6] * strict_scale
                tile_end = task_metadata[vector_qt, 7] * strict_scale
                if tile_begin < 0:
                    tile_begin = 0
                if tile_end < tile_begin:
                    tile_end = tile_begin
                if tile_end > k_tiles:
                    tile_end = k_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end
                if tile_end > max_tiles:
                    tile_end = max_tiles
                if tile_begin > tile_end:
                    tile_begin = tile_end

                gm_w = tla.make_tensor(
                    w.ptr + aiv_row_start.to(tla.Int64) * tla.Int64(query_heads),
                    tla.make_layout(
                        tla.make_shape(tile_rows, query_heads),
                        tla.make_stride(query_heads, 1),
                        origin_shape=tla.make_shape(aiv_m, query_heads),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                w_f32_t = tla.make_tensor(
                    w_f32_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows, query_heads),
                        tla.make_stride(query_heads, 1),
                        origin_shape=tla.make_shape(aiv_m, query_heads),
                    ),
                )
                mutex_w.lock(pipe=tla.pipes.MTE2)
                tla.copy(w_f32_t, gm_w)
                mutex_w.unlock(pipe=tla.pipes.MTE2)
                w_f32_flat = tla.make_tensor(
                    w_f32_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )
                w_bf_flat_store = tla.make_tensor(
                    w_bf_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )
                # Hold the BF16 weights on VECTOR for the entire task.
                mutex_w.lock(pipe=tla.pipes.VECTOR)
                with tla.vec.func(mode="simd"):
                    w_cast_rint = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.SAT,
                        round_mode=tla.params.RoundMode.CAST_RINT,
                    )
                    w_cast_wide = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        round_mode=tla.params.RoundMode.CAST_NONE,
                    )
                    pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                    for w_chunk in tla.range_constexpr(0, 2, 1):
                        active = tile_rows * query_heads - w_chunk * 64
                        if active > 64:
                            active = 64
                        w_mask_f, _ = tla.update_mask(active, tla.Float32)
                        w_mask_b, _ = tla.update_mask(active * 2, tla.BFloat16)
                        wv_t = tla.tile_view(
                            w_f32_flat,
                            tla.make_shape(64),
                            tla.make_coord(w_chunk),
                        )
                        wv = wv_t.load()
                        wv_bf = wv.to(tla.BFloat16, w_cast_rint, w_mask_f)
                        tla.tile_view(
                            w_bf_flat_store,
                            tla.make_shape(64),
                            tla.make_coord(w_chunk),
                        ).store(wv_bf, pack_store, mask=w_mask_b)
                        # One FP32->BF16 rounding; the rounded value is kept in
                        # F32 so the compatibility path uses the same weight
                        # precision while the FMA branch reads BF16 directly.
                        wv_round = wv_bf.to(tla.Float32, w_cast_wide, w_mask_b)
                        if tla.const_expr(not S1_MXFP8):
                            wv_t.store(wv_round, mask=w_mask_f)
                # BF16 broadcast view used by the per-head FMA chain.
                w_bf_flat = tla.make_tensor(
                    w_bf_ub,
                    tla.make_layout(
                        tla.make_shape(tile_rows * query_heads),
                        tla.make_stride(1),
                    ),
                )

                for tile in tla.range(tile_begin, tile_end, 1):
                    if sub == 0:
                        tla.cross_core_wait_flag(ready0, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(ready1, tla.pipes.VECTOR, aiv_id=1)
                    raw_aiv = tla.make_tensor(
                        raw_f32,
                        tla.make_layout(
                            tla.make_shape(micro_m, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m * query_heads, tile_k),
                        ),
                    )
                    # The strict FMA path needs static 128-lane vector extents.
                    # A dynamic origin row makes every tile_view load dynamic,
                    # which cannot be mixed with a static BRC_B16 broadcast.
                    raw_fma = tla.make_tensor(
                        raw_f32,
                        tla.make_layout(
                            tla.make_shape(micro_m, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(micro_m, tile_k),
                        ),
                    )
                    score_key_ub = tla.make_tensor(
                        key_ub_ptr,
                        tla.make_layout(
                            tla.make_shape(S1_KEY_ROWS, tile_k),
                            tla.make_stride(tile_k, 1),
                            origin_shape=tla.make_shape(aiv_m, tile_k),
                        ),
                    )
                    mutex_score.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        zero_bf = tla.full(0.0, tla.BFloat16)
                        full_bf_mask, _ = tla.update_mask(128, tla.BFloat16)
                        full_u16, _ = tla.update_mask(128, tla.UInt16)
                        # Sortable key transform (same as the TopK stage):
                        # negative BF16 (top bit set) flips all bits, others
                        # flip the sign bit only, so unsigned key order equals
                        # numeric order.
                        key_sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
                        key_all_one = tla.full(-1, tla.Int16).bitcast(tla.UInt16)
                        pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                        cast_rint = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        cast_wide = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            round_mode=tla.params.RoundMode.CAST_NONE,
                        )
                        zero_f = tla.full(0.0, tla.Float32)
                        unpack16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                        w_brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                        w_brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
                        if tla.const_expr(S1_MXFP8):
                            # aclnn MXFP8 contract: QK and weights stay FP32 and
                            # the 32-head sum is accumulated in FP32; only the
                            # final result is rounded to BF16.  DIST_DINTLV_B32
                            # splits 128 tokens into even/odd 64-lane chains; the
                            # two f32 halves are cast into complementary BF16
                            # lanes and merged back into token order.
                            dintlv32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                            cast_odd = tla.params.CastParams(
                                reg_slot=tla.params.RegSlot.ONE,
                                sat_mode=tla.params.SatMode.SAT,
                                round_mode=tla.params.RoundMode.CAST_RINT,
                            )
                            idx16 = tla.arange(0, dtype=tla.Int16)
                            even_mask = tla.cmp(
                                tla.bitwise_and(idx16, tla.full(1, tla.Int16)),
                                0,
                                "eq",
                            )
                            full_f32_mask, _ = tla.update_mask(64, tla.Float32)
                            for half in tla.range_constexpr(0, 2, 1):
                                w0 = tla.tile_view(
                                    w_row0,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc32)
                                w1 = tla.tile_view(
                                    w_row1,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc32)
                                w2 = tla.tile_view(
                                    w_row2,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc32)
                                e0, o0 = tla.tile_view(
                                    raw_row0,
                                    tla.make_shape(1, 128),
                                    tla.make_coord(0, half),
                                ).load(params=dintlv32)
                                e1, o1 = tla.tile_view(
                                    raw_row1,
                                    tla.make_shape(1, 128),
                                    tla.make_coord(0, half),
                                ).load(params=dintlv32)
                                e2, o2 = tla.tile_view(
                                    raw_row2,
                                    tla.make_shape(1, 128),
                                    tla.make_coord(0, half),
                                ).load(params=dintlv32)
                                acc_e0 = tla.mul(e0, w0)
                                acc_o0 = tla.mul(o0, w0)
                                acc_e1 = tla.mul(e1, w1)
                                acc_o1 = tla.mul(o1, w1)
                                acc_e2 = tla.mul(e2, w2)
                                acc_o2 = tla.mul(o2, w2)
                                for head in tla.range(1, query_heads, 1):
                                    head64 = head.to(tla.Int64)
                                    w0 = tla.make_tensor(
                                        w_row0.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc32)
                                    w1 = tla.make_tensor(
                                        w_row1.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc32)
                                    w2 = tla.make_tensor(
                                        w_row2.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc32)
                                    e0, o0 = tla.make_tensor(
                                        raw_row0.ptr + head64 * tla.Int64(tile_k) + tla.Int64(half * 128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load(params=dintlv32)
                                    e1, o1 = tla.make_tensor(
                                        raw_row1.ptr + head64 * tla.Int64(tile_k) + tla.Int64(half * 128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load(params=dintlv32)
                                    e2, o2 = tla.make_tensor(
                                        raw_row2.ptr + head64 * tla.Int64(tile_k) + tla.Int64(half * 128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load(params=dintlv32)
                                    acc_e0 = tla.arch.mul_inplace_add(acc_e0, e0, w0)
                                    acc_o0 = tla.arch.mul_inplace_add(acc_o0, o0, w0)
                                    acc_e1 = tla.arch.mul_inplace_add(acc_e1, e1, w1)
                                    acc_o1 = tla.arch.mul_inplace_add(acc_o1, o1, w1)
                                    acc_e2 = tla.arch.mul_inplace_add(acc_e2, e2, w2)
                                    acc_o2 = tla.arch.mul_inplace_add(acc_o2, o2, w2)
                                for score_row in tla.range_constexpr(0, 3, 1):
                                    if tla.const_expr(score_row == 0):
                                        acc_e = acc_e0
                                        acc_o = acc_o0
                                    elif tla.const_expr(score_row == 1):
                                        acc_e = acc_e1
                                        acc_o = acc_o1
                                    else:
                                        acc_e = acc_e2
                                        acc_o = acc_o2
                                    v_even = acc_e.to(
                                        tla.BFloat16,
                                        cast_rint,
                                        full_f32_mask,
                                    )
                                    v_odd = acc_o.to(
                                        tla.BFloat16,
                                        cast_odd,
                                        full_f32_mask,
                                    )
                                    merged = tla.where(even_mask, v_even, v_odd)
                                    merged = tla.add(merged, zero_bf, mask=full_bf_mask)
                                    bits = merged.bitcast(tla.UInt16)
                                    key = tla.bitwise_xor(
                                        bits,
                                        tla.where(
                                            tla.cmp(bits, key_sign, "ge"),
                                            key_all_one,
                                            key_sign,
                                        ),
                                    )
                                    logical_base = tile * tile_k + half * 128
                                    valid_width = k_len - logical_base
                                    if valid_width > 128:
                                        valid_width = 128
                                    if valid_width < 0:
                                        valid_width = 0
                                    active_u16, _ = tla.update_mask(valid_width, tla.UInt16)
                                    tla.tile_view(
                                        score_key_ub,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(score_row, half),
                                    ).store(key, mask=active_u16)
                        elif tla.const_expr(S1_HAS_BF16_FMA):
                            # Native path: fixpipe already produced BF16 QK
                            # with ReLU, so 128 tokens are consumed per step and
                            # every head is one BF16 fused multiply-add.
                            if tla.const_expr(S1_EPI_MODE == "dyn6"):
                                # Both 128-token chunks and all three rows stay
                                # live in one dynamic head loop: six independent
                                # BF16 FMA chains hide the dependency latency.
                                w0 = tla.tile_view(
                                    w_row0,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc16)
                                w1 = tla.tile_view(
                                    w_row1,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc16)
                                w2 = tla.tile_view(
                                    w_row2,
                                    tla.make_shape(1),
                                    tla.make_coord(0),
                                ).load(params=w_brc16)
                                acc00 = tla.mul(
                                    tla.tile_view(
                                        raw_row0,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 0),
                                    ).load(),
                                    w0,
                                )
                                acc01 = tla.mul(
                                    tla.tile_view(
                                        raw_row0,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 1),
                                    ).load(),
                                    w0,
                                )
                                acc10 = tla.mul(
                                    tla.tile_view(
                                        raw_row1,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 0),
                                    ).load(),
                                    w1,
                                )
                                acc11 = tla.mul(
                                    tla.tile_view(
                                        raw_row1,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 1),
                                    ).load(),
                                    w1,
                                )
                                acc20 = tla.mul(
                                    tla.tile_view(
                                        raw_row2,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 0),
                                    ).load(),
                                    w2,
                                )
                                acc21 = tla.mul(
                                    tla.tile_view(
                                        raw_row2,
                                        tla.make_shape(1, 128),
                                        tla.make_coord(0, 1),
                                    ).load(),
                                    w2,
                                )
                                for head in tla.range(1, query_heads, 1):
                                    head64 = head.to(tla.Int64)
                                    w0 = tla.make_tensor(
                                        w_row0.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc16)
                                    w1 = tla.make_tensor(
                                        w_row1.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc16)
                                    w2 = tla.make_tensor(
                                        w_row2.ptr + head64,
                                        tla.make_layout(
                                            tla.make_shape(1),
                                            tla.make_stride(1),
                                            origin_shape=tla.make_shape(1),
                                        ),
                                    ).load(params=w_brc16)
                                    raw00 = tla.make_tensor(
                                        raw_row0.ptr + head64 * tla.Int64(tile_k),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    raw01 = tla.make_tensor(
                                        raw_row0.ptr + head64 * tla.Int64(tile_k) + tla.Int64(128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    raw10 = tla.make_tensor(
                                        raw_row1.ptr + head64 * tla.Int64(tile_k),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    raw11 = tla.make_tensor(
                                        raw_row1.ptr + head64 * tla.Int64(tile_k) + tla.Int64(128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    raw20 = tla.make_tensor(
                                        raw_row2.ptr + head64 * tla.Int64(tile_k),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    raw21 = tla.make_tensor(
                                        raw_row2.ptr + head64 * tla.Int64(tile_k) + tla.Int64(128),
                                        tla.make_layout(
                                            tla.make_shape(1, 128),
                                            tla.make_stride(tile_k, 1),
                                            origin_shape=tla.make_shape(1, 128),
                                        ),
                                    ).load()
                                    acc00 = tla.arch.mul_inplace_add(acc00, raw00, w0)
                                    acc01 = tla.arch.mul_inplace_add(acc01, raw01, w0)
                                    acc10 = tla.arch.mul_inplace_add(acc10, raw10, w1)
                                    acc11 = tla.arch.mul_inplace_add(acc11, raw11, w1)
                                    acc20 = tla.arch.mul_inplace_add(acc20, raw20, w2)
                                    acc21 = tla.arch.mul_inplace_add(acc21, raw21, w2)
                                for score_row in tla.range_constexpr(0, 3, 1):
                                    for score_chunk in tla.range_constexpr(0, 2, 1):
                                        combo = score_row * 2 + score_chunk
                                        if tla.const_expr(combo == 0):
                                            acc_bf = acc00
                                        elif tla.const_expr(combo == 1):
                                            acc_bf = acc01
                                        elif tla.const_expr(combo == 2):
                                            acc_bf = acc10
                                        elif tla.const_expr(combo == 3):
                                            acc_bf = acc11
                                        elif tla.const_expr(combo == 4):
                                            acc_bf = acc20
                                        else:
                                            acc_bf = acc21
                                        logical_base = tile * tile_k + score_chunk * 128
                                        valid_width = k_len - logical_base
                                        if valid_width > 128:
                                            valid_width = 128
                                        if valid_width < 0:
                                            valid_width = 0
                                        active_u16, _ = tla.update_mask(valid_width, tla.UInt16)
                                        # Canonical BF16 +0.0 before key encoding.
                                        acc_bf = tla.add(acc_bf, zero_bf, mask=full_bf_mask)
                                        bits = acc_bf.bitcast(tla.UInt16)
                                        key = tla.bitwise_xor(
                                            bits,
                                            tla.where(
                                                tla.cmp(bits, key_sign, "ge"),
                                                key_all_one,
                                                key_sign,
                                            ),
                                        )
                                        tla.tile_view(
                                            score_key_ub,
                                            tla.make_shape(1, 128),
                                            tla.make_coord(score_row, score_chunk),
                                        ).store(key, mask=active_u16)
                            else:
                                for score_row in tla.range_constexpr(0, 3, 1):
                                    for score_chunk in tla.range_constexpr(0, 2, 1):
                                        logical_base = tile * tile_k + score_chunk * 128
                                        valid_width = k_len - logical_base
                                        if valid_width > 128:
                                            valid_width = 128
                                        if valid_width < 0:
                                            valid_width = 0
                                        active_bf, _ = tla.update_mask(valid_width, tla.BFloat16)
                                        acc_bf = tla.mul(
                                            tla.tile_view(
                                                raw_fma,
                                                tla.make_shape(1, 128),
                                                tla.make_coord(
                                                    score_row * query_heads,
                                                    score_chunk,
                                                ),
                                            ).load(),
                                            tla.tile_view(
                                                w_bf_flat,
                                                tla.make_shape(1),
                                                tla.make_coord(score_row * query_heads),
                                            ).load(params=w_brc16),
                                        )
                                        for head in tla.range_constexpr(1, query_heads, 1):
                                            acc_bf = tla.arch.mul_inplace_add(
                                                acc_bf,
                                                tla.tile_view(
                                                    raw_fma,
                                                    tla.make_shape(1, 128),
                                                    tla.make_coord(
                                                        score_row * query_heads + head,
                                                        score_chunk,
                                                    ),
                                                ).load(),
                                                tla.tile_view(
                                                    w_bf_flat,
                                                    tla.make_shape(1),
                                                    tla.make_coord(score_row * query_heads + head),
                                                ).load(params=w_brc16),
                                            )
                                        # Canonical BF16 +0.0 before key encoding.
                                        acc_bf = tla.add(acc_bf, zero_bf, mask=full_bf_mask)
                                        active_u16, _ = tla.update_mask(valid_width, tla.UInt16)
                                        bits = acc_bf.bitcast(tla.UInt16)
                                        key = tla.bitwise_xor(
                                            bits,
                                            tla.where(
                                                tla.cmp(bits, key_sign, "ge"),
                                                key_all_one,
                                                key_sign,
                                            ),
                                        )
                                        tla.tile_view(
                                            score_key_ub,
                                            tla.make_shape(1, 128),
                                            tla.make_coord(score_row, score_chunk),
                                        ).store(key, mask=active_u16)
                        else:
                            for score_row in tla.range(0, aiv_m, 1):
                                for score_chunk in tla.range_constexpr(0, 4, 1):
                                    logical_base = tile * tile_k + score_chunk * 64
                                    valid_width = k_len - logical_base
                                    if valid_width > 64:
                                        valid_width = 64
                                    if valid_width < 0:
                                        valid_width = 0
                                    active_bf, _ = tla.update_mask(valid_width * 2, tla.BFloat16)
                                    active_f, _ = tla.update_mask(valid_width, tla.Float32)
                                    acc_bf = tla.full(0.0, tla.BFloat16)
                                    acc_f = tla.full(0.0, tla.Float32)
                                    for head in tla.range_constexpr(0, query_heads, 1):
                                        raw_head = tla.tile_view(
                                            raw_aiv,
                                            tla.make_shape(1, 64),
                                            tla.make_coord(
                                                score_row * query_heads + head,
                                                score_chunk,
                                            ),
                                        )
                                        # UNPACK_B16 preserves logical token
                                        # order and widens to F32.
                                        qk_f = raw_head.load(params=unpack16).to(tla.Float32, cast_wide)
                                        qk_f = tla.max(qk_f, zero_f, mask=active_f)
                                        # BF16*BF16 is exact in F32, so a
                                        # single F32 add followed by one BF16
                                        # round equals the rounded FMA.
                                        w_f = tla.tile_view(
                                            w_f32_flat,
                                            tla.make_shape(1),
                                            tla.make_coord(score_row * query_heads + head),
                                        ).load(params=w_brc32)
                                        acc_f = tla.add(
                                            acc_f,
                                            tla.mul(qk_f, w_f, mask=active_f),
                                            mask=active_f,
                                        )
                                        acc_bf = acc_f.to(
                                            tla.BFloat16,
                                            cast_rint,
                                            active_f,
                                        )
                                        # Match the per-head BF16 reduction:
                                        # the next head starts from the rounded
                                        # accumulator.
                                        acc_f = acc_bf.to(
                                            tla.Float32,
                                            cast_wide,
                                            active_bf,
                                        )
                                    # Canonical BF16 +0.0 before key encoding.
                                    acc_bf = tla.add(acc_bf, zero_bf, mask=full_bf_mask)
                                    bits = acc_bf.bitcast(tla.UInt16)
                                    key = tla.bitwise_xor(
                                        bits,
                                        tla.where(
                                            tla.cmp(bits, key_sign, "ge"),
                                            key_all_one,
                                            key_sign,
                                        ),
                                    )
                                    tla.tile_view(
                                        score_key_ub,
                                        tla.make_shape(1, 64),
                                        tla.make_coord(score_row, score_chunk),
                                    ).store(key, pack_store, mask=full_u16)
                    mutex_score.unlock(pipe=tla.pipes.VECTOR)
                    if sub == 0:
                        tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=1)

                    # Keys are consumed by the later exact TopK as-is, so only
                    # the visible columns of this tile are DMA'd; padding lanes
                    # are never written to GM.
                    out_cols = k_len - tile * tile_k
                    if out_cols > tile_k:
                        out_cols = tile_k
                    max_cols = max_k - tile * tile_k
                    if out_cols > max_cols:
                        out_cols = max_cols
                    if out_cols < 0:
                        out_cols = 0
                    key_offset = aiv_row_start.to(tla.Int64) * tla.Int64(max_k) + tla.Int64(tile * tile_k)
                    key_gm = tla.make_tensor(
                        keys.ptr + key_offset,
                        tla.make_layout(
                            tla.make_shape(aiv_m, out_cols),
                            tla.make_stride(max_k, 1),
                            origin_shape=tla.make_shape(aiv_m, out_cols),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    key_ub_out = tla.get_tile(
                        score_key_ub,
                        tla.make_coord(0, 0),
                        tla.make_shape(aiv_m, out_cols),
                    )
                    mutex_score.lock(pipe=tla.pipes.MTE3)
                    tla.copy(key_gm, key_ub_out)
                    mutex_score.unlock(pipe=tla.pipes.MTE3)
                mutex_w.unlock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(local_topk):
                    # The task's keys are in GM now; consume them immediately so
                    # the AIC can start the next task while this AIV runs TopK.
                    tla.pipe_barrier(tla.pipes.ALL)
                    qli_v2_topk_body(
                        keys,
                        seg_valid,
                        seg_qrow,
                        seg_visible,
                        seg_row_visible,
                        seg_kbegin,
                        seg_klocal,
                        seg_active,
                        seg_slot,
                        control,
                        out_offset,
                        out_idx32,
                        out_val,
                        part_idx,
                        part_bits,
                        arena + S1_ARENA_BYTES,
                        max_k,
                        max_segments,
                        max_slots,
                        topk,
                        local_trunk,
                        True,
                        has_offset,
                        vector_qt,
                        True,
                        False,
                    )
        tla.pipe_barrier(tla.pipes.ALL)


def _s1_6q256_keys_views(
    q,
    k,
    sq,
    sk,
    w,
    task_metadata,
    keys,
    *,
    block_table=None,
    control=None,
    layout_k=None,
    page_size=None,
    quant_mode=None,
):
    """Validate the raw tensors and build the nine dynamic descriptors.

    The existing 6Q view builder already validates Q/K/scale/task shapes and
    the block-table/control aliasing; keys have the same width as the BF16
    scores it expects, so a BF16 alias reuses that validation and the final
    descriptor is replaced with the real UInt16 one.
    """
    import torch

    if not isinstance(keys, torch.Tensor) or keys.dtype != torch.uint16:
        raise ValueError("keys must be a uint16 [T1,max_k] tensor")
    if keys.ndim != 2 or not keys.is_contiguous():
        raise ValueError("keys must be a contiguous uint16 [T1,max_k] tensor")
    views = list(
        qli_v2_6q_views(
            q,
            k,
            sq,
            sk,
            w,
            task_metadata,
            keys.view(torch.bfloat16),
            block_table=block_table,
            control=control,
            layout_k=layout_k,
            page_size=page_size,
            quant_mode=quant_mode,
        )
    )
    views[6] = _tensor(keys, tla.arch.RowMajor)
    return tuple(views)
