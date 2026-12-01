from __future__ import annotations

import catlass.tla as tla

from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_scores_6q import STRICT_S2_TILE_TOKENS
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_s1 import (
    S1_ARENA_BYTES,
    S1_ARENA_KEY_OFFSET,
    S1_ARENA_RAW_BYTES,
    S1_ARENA_W_BF_OFFSET,
    S1_ARENA_W_F32_OFFSET,
    S1_KEY_ROWS,
    S1_MICRO_M,
    S1_MX_SCALE_GROUP_NUM,
    S1_QUERY_HEADS,
    S1_TILE_K,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_topk import qli_v2_topk_body

ROLE_S1_ARENA_BYTES = S1_ARENA_BYTES + S1_ARENA_RAW_BYTES


_KEY_OFFSET = S1_ARENA_KEY_OFFSET + S1_ARENA_RAW_BYTES


_W_F32_OFFSET = S1_ARENA_W_F32_OFFSET + S1_ARENA_RAW_BYTES


_W_BF_OFFSET = S1_ARENA_W_BF_OFFSET + S1_ARENA_RAW_BYTES


@tla.jit
def qli_v2_s1_role_body(
    q: tla.Tensor,  # MXFP8 [T1*32,128]
    k: tla.Tensor,  # MXFP8 PA [P,page,1,128]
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
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
    has_offset: tla.Constexpr[bool],
    data_stride: tla.Constexpr[int],
    k_prefetch: tla.Constexpr[bool],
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

    raw_f32 = tla.recast_ptr(arena, dtype=tla.BFloat16)
    key_ub_ptr = tla.recast_ptr(arena + _KEY_OFFSET, dtype=tla.UInt16)
    w_f32_ub = tla.recast_ptr(arena + _W_F32_OFFSET, dtype=tla.Float32)
    w_bf_ub = tla.recast_ptr(arena + _W_BF_OFFSET, dtype=tla.BFloat16)

    mutex_l1q = (
        tla.mutex(resource="qli6_l1q0", id=0),
        tla.mutex(resource="qli6_l1q1", id=1),
    )
    mutex_l1sq = (
        tla.mutex(resource="qli6_l1sq0", id=2),
        tla.mutex(resource="qli6_l1sq1", id=3),
    )
    mutex_l1k = tla.mutex(resource="qli6_l1k", id=4)
    mutex_l0q = (
        tla.mutex(resource="qli6_l0q0", id=6),
        tla.mutex(resource="qli6_l0q1", id=7),
    )
    mutex_l0b = tla.mutex(resource="qli6_l0b", id=8)
    mutex_l1sk = tla.mutex(resource="qli6_l1sk", id=5)
    mutex_l1k1 = mutex_l1k
    mutex_l1k2 = mutex_l1k
    mutex_l1k3 = mutex_l1k
    mutex_l0b1 = mutex_l0b
    if tla.const_expr(k_prefetch):
        mutex_l1k1 = tla.mutex(resource="qli6_l1k1", id=13)
        mutex_l1k2 = tla.mutex(resource="qli6_l1k2", id=14)
        mutex_l1k3 = tla.mutex(resource="qli6_l1k3", id=15)
        mutex_l0b1 = tla.mutex(resource="qli6_l0b1", id=16)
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
    s1_done = tla.cross_flag("qli6_s1done", mode=4)
    topk_go = tla.cross_flag("qli6_topkgo", mode=4)
    topk_done = tla.cross_flag("qli6_topkdone", mode=4)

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
                    b_slot = tile % 2
                    l1_k_mutex = mutex_l1k
                    l0_b_mutex = mutex_l0b
                    k_slot_bytes = head_dim * tile_k // 2
                    if tla.const_expr(k_prefetch):
                        # Each L1 K/scale pair is one resource, held by MTE2
                        # until both copies complete and by MTE1 until the
                        # pair is consumed. L0B slots likewise let MTE1
                        # load the next tile while CUBE uses the other slot.
                        l1_k_mutex = (
                            (mutex_l1k if k_slot == 0 else mutex_l1k1)
                            if k_slot < 2
                            else (mutex_l1k2 if k_slot == 2 else mutex_l1k3)
                        )
                        l0_b_mutex = mutex_l0b if b_slot == 0 else mutex_l0b1
                        # The role path only accepts MXFP8, one byte/element.
                        # Serialized overlapping addresses are not ring slots.
                        k_slot_bytes = head_dim * tile_k
                    l1_k_ptr = tla.recast_ptr(
                        tla.recast_ptr(l1_k_all, dtype=tla.UInt8) + k_slot.to(tla.Int64) * tla.Int64(k_slot_bytes),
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

                    l1_k_mutex.lock(pipe=tla.pipes.MTE2)
                    if tla.const_expr(not k_prefetch):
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
                    if tla.const_expr(not k_prefetch):
                        mutex_l1sk.unlock(pipe=tla.pipes.MTE2)
                    l1_k_mutex.unlock(pipe=tla.pipes.MTE2)

                    l0_b_ptr = tla.recast_ptr(
                        tla.recast_ptr(l0_b_all, dtype=tla.UInt8) + b_slot.to(tla.Int64) * tla.Int64(k_slot_bytes),
                        dtype=dtype_b,
                    )
                    l0_b_t = tla.make_tensor(
                        l0_b_ptr,
                        tla.make_layout_with_tag((head_dim, tile_k), dtype_b, tla.arch.nZ),
                    )
                    l1_k_mutex.lock(pipe=tla.pipes.MTE1)
                    l0_b_mutex.lock(pipe=tla.pipes.MTE1)
                    tla.copy(l0_b_t, l1_k_t, scale=l1_sk_t)
                    l0_b_mutex.unlock(pipe=tla.pipes.MTE1)
                    l1_k_mutex.unlock(pipe=tla.pipes.MTE1)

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
                            l0_b_mutex.lock(pipe=tla.pipes.CUBE)
                            mutex_l0c[micro].lock(pipe=tla.pipes.CUBE)
                            tla.mmad_mx(l0_c_t, l0_q_t, l0_b_t, init_c=True)
                            mutex_l0c[micro].unlock(pipe=tla.pipes.CUBE)
                            l0_b_mutex.unlock(pipe=tla.pipes.CUBE)
                            mutex_l0q[micro].unlock(pipe=tla.pipes.CUBE)

                            raw_t = tla.make_tensor(
                                raw_f32 + micro * micro_m * tile_k,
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
                                tla.cross_core_wait_flag(free1, tla.pipes.FIX, aiv_id=0)
                                tla.copy(
                                    raw_t,
                                    l0_c_t,
                                    tla.params.CopyL0C2DstParams(
                                        l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0,
                                        relu_enable=True,
                                    ),
                                )
                            mutex_l0c[micro].unlock(pipe=tla.pipes.FIX)
                            if micro == 0:
                                tla.cross_core_set_flag(ready0, tla.pipes.FIX, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(ready1, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(s1_done, tla.pipes.FIX, aiv_id=0)
            if cube_loop > tla.Int32(0):
                tla.cross_core_wait_flag(topk_done, tla.pipes.FIX, aiv_id=1)
            tla.cross_core_set_flag(topk_go, tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        sub = tla.arch.sub_block_idx()
        if sub == 0:
            tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=0)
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
        q_start = tla.Int32(0)
        q_rows = tla.Int32(0)
        k_len = tla.Int32(0)
        if sub == 1:
            for topk_loop in tla.range(0, vector_loops, 1):
                vector_qt1 = vector_begin + topk_loop
                tla.cross_core_wait_flag(topk_go, tla.pipes.VECTOR, aiv_id=1)
                tla.arch.dcci_cachelines(tla.params.DcciTarget.GM_L2)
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
                    arena,
                    max_k,
                    max_segments,
                    max_slots,
                    topk,
                    local_trunk,
                    True,
                    has_offset,
                    vector_qt1,
                    True,
                    True,
                )
                tla.cross_core_set_flag(topk_done, tla.pipes.VECTOR, aiv_id=1)
        if sub == 0:
            for vector_loop in tla.range(0, vector_loops, 1):
                vector_qt = vector_begin + vector_loop
                q_start = task_metadata[vector_qt, 0]
                q_rows = task_metadata[vector_qt, 1]
                k_len = task_metadata[vector_qt, 3]
                if vector_qt >= active_tasks:
                    q_start = 0
                    q_rows = 0
                    k_len = 0
                if q_rows > 0 and k_len > 0:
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

                    w_rows = q_rows
                    if w_rows > 6:
                        w_rows = 6
                    gm_w = tla.make_tensor(
                        w.ptr + q_start.to(tla.Int64) * tla.Int64(query_heads),
                        tla.make_layout(
                            tla.make_shape(tile_rows, query_heads),
                            tla.make_stride(query_heads, 1),
                            origin_shape=tla.make_shape(w_rows, query_heads),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    w_f32_t = tla.make_tensor(
                        w_f32_ub,
                        tla.make_layout(
                            tla.make_shape(tile_rows, query_heads),
                            tla.make_stride(query_heads, 1),
                            origin_shape=tla.make_shape(w_rows, query_heads),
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
                        pack_store = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
                        for w_chunk in tla.range_constexpr(0, 3, 1):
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

                    for tile in tla.range(tile_begin, tile_end, 1):
                        for micro in tla.range_constexpr(0, 2, 1):
                            aiv_row_start = q_start + micro * 3
                            aiv_m = q_rows - micro * 3
                            if aiv_m > 3:
                                aiv_m = 3
                            if aiv_m < 0:
                                aiv_m = 0
                            w_row0m = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + _W_BF_OFFSET + micro * 3 * S1_QUERY_HEADS * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS),
                                    tla.make_stride(1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS),
                                ),
                            )
                            w_row1m = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + _W_BF_OFFSET + (micro * 3 + 1) * S1_QUERY_HEADS * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS),
                                    tla.make_stride(1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS),
                                ),
                            )
                            w_row2m = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + _W_BF_OFFSET + (micro * 3 + 2) * S1_QUERY_HEADS * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS),
                                    tla.make_stride(1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS),
                                ),
                            )
                            raw_row0 = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + micro * S1_ARENA_RAW_BYTES + 0 * S1_QUERY_HEADS * S1_TILE_K * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
                                ),
                            )
                            raw_row1 = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + micro * S1_ARENA_RAW_BYTES + 1 * S1_QUERY_HEADS * S1_TILE_K * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
                                ),
                            )
                            raw_row2 = tla.make_tensor(
                                tla.recast_ptr(
                                    arena + micro * S1_ARENA_RAW_BYTES + 2 * S1_QUERY_HEADS * S1_TILE_K * 2,
                                    dtype=tla.BFloat16,
                                ),
                                tla.make_layout(
                                    tla.make_shape(S1_QUERY_HEADS, tile_k),
                                    tla.make_stride(tile_k, 1),
                                    origin_shape=tla.make_shape(S1_QUERY_HEADS, tile_k),
                                ),
                            )
                            if aiv_m > 0:
                                if tla.const_expr(micro == 0):
                                    tla.cross_core_wait_flag(ready0, tla.pipes.VECTOR, aiv_id=0)
                                else:
                                    tla.cross_core_wait_flag(ready1, tla.pipes.VECTOR, aiv_id=0)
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
                                    # Sortable key transform (same as the TopK stage):
                                    # negative BF16 (top bit set) flips all bits, others
                                    # flip the sign bit only, so unsigned key order equals
                                    # numeric order.
                                    key_sign = tla.full(-32768, tla.Int16).bitcast(tla.UInt16)
                                    key_all_one = tla.full(-1, tla.Int16).bitcast(tla.UInt16)
                                    w_brc16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B16)
                                    # Both 128-token chunks and all three rows stay
                                    # live in one dynamic head loop: six independent
                                    # BF16 FMA chains hide the dependency latency.
                                    w0 = tla.tile_view(
                                        w_row0m,
                                        tla.make_shape(1),
                                        tla.make_coord(0),
                                    ).load(params=w_brc16)
                                    w1 = tla.tile_view(
                                        w_row1m,
                                        tla.make_shape(1),
                                        tla.make_coord(0),
                                    ).load(params=w_brc16)
                                    w2 = tla.tile_view(
                                        w_row2m,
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
                                            w_row0m.ptr + head64,
                                            tla.make_layout(
                                                tla.make_shape(1),
                                                tla.make_stride(1),
                                                origin_shape=tla.make_shape(1),
                                            ),
                                        ).load(params=w_brc16)
                                        w1 = tla.make_tensor(
                                            w_row1m.ptr + head64,
                                            tla.make_layout(
                                                tla.make_shape(1),
                                                tla.make_stride(1),
                                                origin_shape=tla.make_shape(1),
                                            ),
                                        ).load(params=w_brc16)
                                        w2 = tla.make_tensor(
                                            w_row2m.ptr + head64,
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
                                mutex_score.unlock(pipe=tla.pipes.VECTOR)
                                if tla.const_expr(micro == 0):
                                    tla.cross_core_set_flag(free0, tla.pipes.VECTOR, aiv_id=0)
                                else:
                                    tla.cross_core_set_flag(free1, tla.pipes.VECTOR, aiv_id=0)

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
                # Publish one completion per task, after its key DMAs drain.
                tla.pipe_barrier(tla.pipes.ALL)
                tla.arch.dcci_cachelines(tla.params.DcciTarget.GM_L2)
                tla.cross_core_set_flag(s1_done, tla.pipes.VECTOR, aiv_id=0)
        tla.pipe_barrier(tla.pipes.ALL)
