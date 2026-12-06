# SPDX-License-Identifier: Apache-2.0
"""Two Cube cores per request for the packed B10 QLI schedule."""

from functools import lru_cache

from qli_tilelang_shared import (
    _EXTRACT,
    _INIT_TOPK,
    _KEY_EVENT_BASE,
    _MASK_TILE,
    _PACK_WEIGHT,
    _PRUNED_TOPK,
    _STORE_WEIGHT,
    CONTEXT,
    CORES,
    PAGE_SIZE,
    ROWS_PER_REQUEST,
    _score_ring,
)

B10_BATCH = 10


@lru_cache(maxsize=16)
def _compile_batch10(pages, score_load_2d):
    import tilelang
    from tilelang import language as T

    tile_n = 2048
    pair_count = 2 * tile_n

    @T.macro
    def initialize_topk(topk, score_mask_values, lane):
        T._src_code(_INIT_TOPK, topk.access_ptr("w"))
        score_mask_values[3 + lane] = 0

    @T.macro
    def update_topk(tile_pairs, tmp_pairs, row_topk, merged, score_mask_values, lane):
        T._src_code(
            _PRUNED_TOPK,
            tile_pairs.access_ptr("rw"),
            tmp_pairs.access_ptr("rw"),
            row_topk.access_ptr("rw"),
            merged.access_ptr("rw"),
            score_mask_values.access_ptr("rw"),
        )

    q_heads = 32
    packed_heads = ROWS_PER_REQUEST * q_heads
    dim = 128
    cube_n = PAGE_SIZE
    ring_init, ring_tile, ring_drain = _score_ring(score_load_2d=score_load_2d)
    qk_l1_shape = (2, packed_heads, cube_n)
    score_slots = 2
    aiv_rows = ROWS_PER_REQUEST // 2
    tiles_per_owner = CONTEXT // (2 * tile_n)
    page_slots = CONTEXT // PAGE_SIZE
    pass_configs = {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    }

    @tilelang.jit(
        out_idx=[6],
        workspace_idx=[7, 8, 9],
        target="ascendc",
        platform="A3",
        pass_configs=pass_configs,
    )
    def stage_one():
        @T.macro
        def cube_tiles(query, key, table, weights_out, score_ws, cid):
            request = T.alloc_var("int32", cid // 2)
            query_base = T.alloc_var("int32", request * ROWS_PER_REQUEST * q_heads)
            query_l1 = T.alloc_L1((packed_heads, dim), "int8")
            query_a = T.alloc_L0A((packed_heads, dim), "int8")
            key_l1 = T.alloc_L1((2, cube_n, dim), "int8")
            # L0B is exactly 64 KiB with disjoint K and score operands.
            key_b = T.alloc_L0B((dim, cube_n), "int8")
            score_b = T.alloc_L0B((packed_heads, cube_n), "float16")
            qk_l0c = T.alloc_L0C((packed_heads, cube_n), "int32")
            qk_l1 = T.alloc_L1(qk_l1_shape, "float16")
            weight_l1 = T.alloc_L1((ROWS_PER_REQUEST, 16, q_heads), "float16")
            weight_a = T.alloc_L0A((ROWS_PER_REQUEST, 16, q_heads), "float16")
            score_l0c = T.alloc_L0C((16, cube_n), "float32")

            T.copy(query[query_base : query_base + packed_heads, :], query_l1)
            T.copy(query_l1, query_a)
            T.wait_cross_flag(0)
            for row in T.serial(ROWS_PER_REQUEST):
                T.copy(weights_out[cid, row, :, :], weight_l1[row, :, :])
            # M is one 16-row L0A fractal, so the six K blocks are contiguous.
            for row in T.serial(ROWS_PER_REQUEST):
                T.copy(weight_l1[row, :, :], weight_a[row, :, :])
            T.barrier_all()

            # A free token belongs to MTE2 until that slot is populated.
            T.set_flag("MTE1", "MTE2", _KEY_EVENT_BASE)
            T.set_flag("MTE1", "MTE2", _KEY_EVENT_BASE + 1)
            T._src_code(ring_init)
            for local_tile in T.serial(tiles_per_owner):
                if local_tile >= score_slots:
                    T.wait_cross_flag(2)
                score_slot = T.alloc_var("int32", local_tile % score_slots)
                T._src_code(
                    ring_tile,
                    query_a.access_ptr("r"),
                    key.access_ptr("r"),
                    table.access_ptr("r"),
                    key_l1.access_ptr("rw"),
                    key_b.access_ptr("rw"),
                    qk_l0c.access_ptr("rw"),
                    qk_l1.access_ptr("rw"),
                    score_b.access_ptr("rw"),
                    score_l0c.access_ptr("rw"),
                    weight_a.access_ptr("r"),
                    score_ws.access_ptr("w"),
                    local_tile,
                    score_slot,
                )
                T.set_cross_flag("FIX", 1)
            # A short tile returns each consumed slot to free. Any unused slot
            # still holds its original free token.
            T.wait_flag("MTE1", "MTE2", _KEY_EVENT_BASE)
            T.wait_flag("MTE1", "MTE2", _KEY_EVENT_BASE + 1)
            T._src_code(ring_drain)
            for slot in T.serial(score_slots):
                T.wait_cross_flag(2)
            T.sync_all()

        @T.macro
        def vector_tiles(weights, qscale, kscale, table, out, weights_out, score_ws, partial, cid, vid):
            request = T.alloc_var("int32", cid // 2)
            first = T.alloc_var("int32", cid % 2 * tiles_per_owner)
            # Live UB allocations total 184,480 B before compiler temporaries.
            weight_ub = T.alloc_ub((q_heads,), "float16")
            qscale_ub = T.alloc_ub((q_heads,), "float16")
            half_scale = T.alloc_ub((tile_n,), "float16")
            float_scale = T.alloc_ub((tile_n,), "float32")
            score_ub = T.alloc_ub((aiv_rows, tile_n), "float32")
            tile_pairs = T.alloc_ub((pair_count,), "float32")
            tmp_pairs = T.alloc_ub((pair_count,), "float32")
            row_topk = T.alloc_ub((aiv_rows, pair_count), "float32")
            topk = T.alloc_ub((pair_count,), "float32")
            merged = T.alloc_ub((2 * pair_count,), "float32")
            seq = T.alloc_ub((tile_n,), "int32")
            index_ub = T.alloc_ub((tile_n,), "int32")
            score_mask_values = T.alloc_ub((8,), "int32")
            T.tile.arith_progression(seq, 0, 1)
            for lane in T.serial(aiv_rows):
                row = T.alloc_var("int32", vid * aiv_rows + lane)
                qrow = T.alloc_var("int32", request * ROWS_PER_REQUEST + row)
                T.copy(weights[qrow, :], weight_ub)
                T.copy(qscale[qrow, :], qscale_ub)
                T.tile.mul(weight_ub, weight_ub, qscale_ub)
                # Use the first KiB of the idle score buffer for the K block.
                # Its only nonzero weights are in its matching M row.
                T._src_code(_PACK_WEIGHT, score_ub.access_ptr("w"), weight_ub.access_ptr("r"), row)
                T.barrier_all()
                T._src_code(_STORE_WEIGHT, score_ub.access_ptr("r"), weights_out.access_ptr("w"), row)
                T.barrier_all()
                initialize_topk(topk, score_mask_values, lane)
                T.barrier_all()
                T.copy(topk, row_topk[lane, :])
            T.pipe_barrier("MTE3")
            T.set_cross_flag("MTE3", 0)

            for local_tile in T.serial(tiles_per_owner):
                score_slot = T.alloc_var("int32", local_tile % score_slots)
                tile_offset = T.alloc_var("int32", (first + local_tile) * tile_n)
                for page in T.serial(tile_n // PAGE_SIZE):
                    logical_page = T.alloc_var("int32", tile_offset // PAGE_SIZE + page)
                    scale_start = T.alloc_var("int32", table[request, logical_page] * PAGE_SIZE)
                    scale_panel_start = T.alloc_var("int32", page * PAGE_SIZE)
                    T.copy(
                        kscale[scale_start : scale_start + PAGE_SIZE],
                        half_scale[scale_panel_start : scale_panel_start + PAGE_SIZE],
                    )
                T.wait_cross_flag(1)
                for lane in T.serial(aiv_rows):
                    row = T.alloc_var("int32", vid * aiv_rows + lane)
                    T.copy(score_ws[cid, score_slot, row, :], score_ub[lane, :])
                T.set_cross_flag("MTE2", 2)
                T.tile.cast(float_scale, half_scale, "CAST_NONE", tile_n)
                for lane in T.serial(aiv_rows):
                    row = T.alloc_var("int32", vid * aiv_rows + lane)
                    visible = T.alloc_var("int32", CONTEXT - ROWS_PER_REQUEST + row + 1)
                    valid_lanes = T.alloc_var("int32", T.min(tile_n, visible - tile_offset))
                    score_mask_values[0] = valid_lanes
                    score_mask_values[1] = tile_offset
                    score_mask_values[2] = lane * tile_n
                    T.barrier_all()
                    T._src_code(
                        _MASK_TILE,
                        tile_pairs.access_ptr("w"),
                        score_ub.access_ptr("rw"),
                        float_scale.access_ptr("r"),
                        seq.access_ptr("r"),
                        score_mask_values.access_ptr("r"),
                    )
                    update_topk(tile_pairs, tmp_pairs, row_topk, merged, score_mask_values, lane)
                T.barrier_all()

            # The earlier owner keeps its own lists in UB. The later owner
            # publishes its lists for the cross-core merge.
            if cid % 2 == 1:
                for lane in T.serial(aiv_rows):
                    row = T.alloc_var("int32", vid * aiv_rows + lane)
                    T.copy(row_topk[lane, :], partial[request, row, :])
            T.barrier_all()
            T.sync_all()
            if cid % 2 == 0:
                for lane in T.serial(aiv_rows):
                    row = T.alloc_var("int32", vid * aiv_rows + lane)
                    qrow = T.alloc_var("int32", request * ROWS_PER_REQUEST + row)
                    T.copy(partial[request, row, :], tmp_pairs)
                    T.tile.merge_sort(merged, tmp_pairs, row_topk[lane, :])
                    T.copy(merged[:pair_count], topk)
                    T.barrier_all()
                    T._src_code(_EXTRACT, topk.access_ptr("r"), index_ub.access_ptr("w"))
                    T.barrier_all()
                    T.copy(index_ub, out[qrow, 0, :])

        @T.prim_func
        def kernel(
            query: T.Tensor((B10_BATCH * ROWS_PER_REQUEST * q_heads, dim), "int8"),
            key: T.Tensor((pages * PAGE_SIZE, dim), "int8"),
            weights: T.Tensor((B10_BATCH * ROWS_PER_REQUEST, q_heads), "float16"),
            qscale: T.Tensor((B10_BATCH * ROWS_PER_REQUEST, q_heads), "float16"),
            kscale: T.Tensor((pages * PAGE_SIZE,), "float16"),
            table: T.Tensor((B10_BATCH, page_slots), "int32"),
            out: T.Tensor((B10_BATCH * ROWS_PER_REQUEST, 1, tile_n), "int32"),
            weights_out: T.Tensor((CORES, ROWS_PER_REQUEST, 16, q_heads), "float16"),
            score_ws: T.Tensor((CORES, score_slots, ROWS_PER_REQUEST, tile_n), "float32"),
            partial: T.Tensor((B10_BATCH, ROWS_PER_REQUEST, pair_count), "float32"),
        ):
            with T.Kernel(CORES, is_npu=True) as (cid, vid):
                with T.Scope("C"):
                    cube_tiles(query, key, table, weights_out, score_ws, cid)
                with T.Scope("V"):
                    vector_tiles(weights, qscale, kscale, table, out, weights_out, score_ws, partial, cid, vid)

        return kernel

    return stage_one()
