# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout.ascend import (
    make_ascend_compact_nz_layout,
    make_ascend_major_k_layout,
)

from vllm_ascend.ops.tilelang.qsfa_nope_common import (
    _INTRA_BLOCK,
    _KV_FREE,
    _KV_READY,
    _OUTPUT_FREE,
    _OUTPUT_READY,
    _PROB_FREE,
    _PROB_READY,
    _SCORE_FREE,
    _SCORE_READY,
    _VECTOR_FLAG_STRIDE,
    _cached_slots,
    _copy_rows,
    _load_value,
    _notify_vectors,
    _pipe_fence,
    _pv_mma,
    _qk,
    _unpack_rows,
    _wait_vectors,
)

TILES = 17
CANDIDATE_SLOTS = TILES * 128
TILE_KINDS_OFFSET = CANDIDATE_SLOTS
PAGE_SIZE = 128
PAGE_CACHE = 2048
KEYPOOL_SIZE = 4
KEYPOOL_HISTORY = 2048


@T.macro
def _query_limit(Ends, Lens, token, b, owner, limit):
    lo = T.alloc_var("int32", init=0)
    hi = T.alloc_var("int32", init=b)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if Ends[mid] <= token:
            lo = mid + 1
        else:
            hi = mid
    owner[0] = T.min(lo, b - 1)
    limit[0] = 0
    if lo < b:
        limit[0] = T.max(0, Lens[lo] - Ends[lo] + token + 1)


@T.macro
def _packed_columns(limit, width):
    complete = limit // KEYPOOL_SIZE * KEYPOOL_SIZE
    return T.min(width, T.min(complete, KEYPOOL_HISTORY) + limit % KEYPOOL_SIZE)


@T.macro
def _narrow_tile(columns):
    last = T.max(0, columns - 1)
    return T.if_then_else(last % PAGE_SIZE < 16, last // PAGE_SIZE, -1)


@T.macro
def _resolve(
    Idx, Table, slots, tile_max, cache, cache_state, token, w, tw, pages, owner, limit, cache_limit, scan_tiles
):
    if w > 0:
        T.copy(Idx[token, :w], slots[:w])
    # Masked SIMD lanes gather from cache entry zero.
    size = T.min(tw, T.max(0, limit - 1) // PAGE_SIZE + 1)
    if size <= PAGE_CACHE:
        if cache_state[0] != owner or cache_state[1] < size:
            cached_pages = T.min(tw, T.min(PAGE_CACHE, T.max(0, cache_limit - 1) // PAGE_SIZE + 1))
            T.copy(Table[owner, :cached_pages], cache[:cached_pages])
            cache_state[0] = owner
            cache_state[1] = cached_pages
        _pipe_fence("MTE2_V", 0)
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            lanes = S.vshls(S.vci(0, "int32"), 1)
            z = S.vdup(0, "int32")
            invalid = S.vdup(-1, "int32")
            bound = T.reinterpret(S.vdup(T.min(limit, size * PAGE_SIZE), "int32"), "uint32x64")
            for tile in T.serial(scan_tiles):
                base = tile * 128
                cols = S.vadds(lanes, base)
                a, b1 = S.vld2(slots[base], "DINTLV_B32")
                first = _cached_slots(a, cols, bound, pages, w, cache, z, invalid, full)
                second = _cached_slots(b1, S.vadds(cols, 1), bound, pages, w, cache, z, invalid, full)
                low_slots, high_slots = S.vintlv(first, second)
                S.vsts(slots[base], low_slots)
                S.vsts(slots[base + 64], high_slots)
                S.vsts(tile_max[tile], S.vcmax(S.vmax(first, second, full), full), one, "ONEPT_B32")
                v0, v2 = S.vdintlv(first, first)
                v1, v3 = S.vdintlv(second, second)
                ok = S.vcmps(v0, 0, full, op="ge")
                ok = S.pand(ok, S.vcmp(v1, S.vadds(v0, 1), full, op="eq"), full)
                ok = S.pand(ok, S.vcmp(v2, S.vadds(v0, 2), full, op="eq"), full)
                ok = S.pand(ok, S.vcmp(v3, S.vadds(v0, 3), full, op="eq"), full)
                S.vsts(
                    slots[TILE_KINDS_OFFSET + tile],
                    S.vcmax(S.vsel(z, S.vdup(1, "int32"), ok), full),
                    one,
                    "ONEPT_B32",
                )
    else:
        _pipe_fence("MTE2_V", 0)
        with T.SimtVF(threads=256):
            for j in T.Parallel(CANDIDATE_SLOTS):
                slot = T.alloc_var("int32", init=-1)
                if j < w:
                    idx = slots[j]
                    if idx >= 0 and idx < limit and idx // PAGE_SIZE < tw:
                        page = Table[owner, idx // PAGE_SIZE]
                        if page >= 0 and page < pages:
                            slot = page * PAGE_SIZE + idx % PAGE_SIZE
                slots[j] = slot
            for j in T.Parallel(TILES):
                slots[TILE_KINDS_OFFSET + j] = 1
        _pipe_fence("V_S", 0)
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            for tile in T.serial(scan_tiles):
                even, odd = S.vld2(slots[tile * 128], "DINTLV_B32")
                S.vsts(tile_max[tile], S.vcmax(S.vmax(even, odd, full), full), one, "ONEPT_B32")
    _pipe_fence("V_S", 0)


@T.macro
def _gather(src, raw, slots, step, stripe, sid, bank):
    T.ascend_wait_flag("V_MTE2", bank)
    base = step * 128 + stripe * 32 + sid * 16
    if slots[TILE_KINDS_OFFSET + step] == 0:
        for group in T.unroll(4):
            first = T.cast(slots[base + group * 4], "int64")
            _copy_rows(raw, group * 4, src, first)
    else:
        for group in T.serial(4):
            first = T.cast(slots[base + group * 4], "int64")
            if (
                first >= 0
                and slots[base + group * 4 + 1] == first + 1
                and slots[base + group * 4 + 2] == first + 2
                and slots[base + group * 4 + 3] == first + 3
            ):
                _copy_rows(raw, group * 4, src, first)
            else:
                for j in T.unroll(4):
                    s = T.cast(slots[base + group * 4 + j], "int64")
                    if s >= 0:
                        T.copy(src[s, :], raw[group * 4 + j, :132])
    T.ascend_set_flag("MTE2_V", bank)


@T.macro
def _unpack(raw, dense, key, slots, step, stripe, sid, bank):
    T.ascend_wait_flag("MTE2_V", bank)
    T.ascend_wait_flag("MTE3_V", bank)
    bits = T.view(raw, (17, 272), "uint16")
    _unpack_rows(bits, raw, slots, dense, sid, step * 128 + stripe * 32)
    T.ascend_set_flag("V_MTE2", bank)
    _pipe_fence("V_MTE3", bank)
    T.dual_copy(dense[:16, :], key[step % 3, stripe * 32 : (stripe + 1) * 32, :])
    T.ascend_set_flag("MTE3_V", bank)


@T.macro
def _softmax(scores, slots, peak_buf, mass, alpha, prob, p, step, sid, scale, vector_heads, active_tiles):
    T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_V", _SCORE_READY + step % 2 + sid * _VECTOR_FLAG_STRIDE)
    T.ascend_wait_flag("MTE3_V", 2)
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        one = S.pset(32, "PAT_VL1")
        half = S.pset(16, "PAT_ALL")
        zero = S.vdup(0.0, "float32")
        floor = S.vdup(-3.4028234663852886e38, "float32")
        e, o = S.vld2(slots[step * 128], "DINTLV_B32")
        ve = S.vcmps(e, 0, full, op="ge")
        vo = S.vcmps(o, 0, full, op="ge")
        dst = S.make_ubuf_ptr(prob[0, 0], "bfloat16")
        for h in T.serial(vector_heads):
            a, b = S.vld2(scores[step % 2, h, 0], "DINTLV_B32")
            a = S.vsel(S.vmuls(a, scale), floor, ve)
            b = S.vsel(S.vmuls(b, scale), floor, vo)
            prev = S.vld(peak_buf[h], "BRC_B32")
            peak = S.vmax(prev, S.vdupv(S.vcmax(S.vmax(a, b, full), full), full), full)
            adj = S.vexpdif(prev, peak, full)
            pe = S.vsel(S.vexpdif(a, peak, full), zero, ve)
            po = S.vsel(S.vexpdif(b, peak, full), zero, vo)
            total = S.vadd(
                S.vmul(S.vld(mass[h], "BRC_B32"), adj, full),
                S.vcadd(S.vadd(pe, po, full), full),
                full,
            )
            S.vsts(peak_buf[h], peak, one, "ONEPT_B32")
            S.vsts(mass[h], total, one, "ONEPT_B32")
            S.vsts(alpha[step % 2, h], adj, one, "ONEPT_B32")
            x = T.reinterpret(S.vcvt(pe, "bfloat16", full, round="ROUND_A", part=0), "uint16x128")
            y = T.reinterpret(S.vcvt(po, "bfloat16", full, round="ROUND_A", part=1), "uint16x128")
            dst = S.vsstb(
                T.reinterpret(S.vor(x, y, half), "bfloat16x128"),  # codespell:ignore vor
                dst,
                ((vector_heads + 1) << 16) | 1,
                half,
                update=True,
            )
    if step + 2 < active_tiles:
        T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_V", _SCORE_FREE + step % 2 + sid * _VECTOR_FLAG_STRIDE)
    _pipe_fence("V_MTE3", 2)
    if step >= 2:
        T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_MTE3", _PROB_FREE + step % 2 + sid * _VECTOR_FLAG_STRIDE)
    T.dual_copy(prob[:vector_heads, :], p[step % 2, :, :])
    T.ascend_set_flag("MTE3_V", 2)
    T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_MTE3", _PROB_READY + step % 2 + sid * _VECTOR_FLAG_STRIDE)


@T.macro
def _tile_pv(p, pa, key, k0, k1, o0, o1, o2, o3, step, depth, active_tiles):
    T.copy(p[step % 2, :, :depth], pa[:, :depth])
    if step + 2 < active_tiles:
        _notify_vectors("PIPE_MTE1", _PROB_FREE + step % 2)
    _load_value(key, k0, step, 0, 0)
    _load_value(key, k1, step, 1, 1)
    _pv_mma(pa, k0, o0, 0, depth, True)
    _load_value(key, k0, step, 2, 0)
    _pv_mma(pa, k1, o1, 1, depth, True)
    _load_value(key, k1, step, 3, 1)
    _pv_mma(pa, k0, o2, 0, depth, True)
    _pv_mma(pa, k1, o3, 1, depth, True)


@T.macro
def _push_pair(left, right, first_part, second_part):
    T.dual_copy(left, first_part)
    T.dual_copy(right, second_part)
    _notify_vectors("PIPE_FIX", _OUTPUT_READY)
    _wait_vectors("PIPE_FIX", _OUTPUT_FREE)


@T.macro
def _update_panel(num, alpha, part, step, panel, vector_heads):
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        for h in T.serial(vector_heads):
            adj = S.vld(alpha[step % 2, h], "BRC_B32")
            for j in T.unroll(2):
                col = panel * 128 + j * 64
                updated = S.vadd(S.vmul(S.vld(num[h, col]), adj, full), S.vld(part[h, j * 64]), full)
                S.vsts(num[h, col], updated, full)


@T.macro
def _merge_panels(num, alpha, first_part, second_part, step, sid, vector_heads):
    for pair in T.serial(2):
        T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_READY + sid * _VECTOR_FLAG_STRIDE)
        _update_panel(num, alpha, first_part, step, pair * 2, vector_heads)
        _update_panel(num, alpha, second_part, step, pair * 2 + 1, vector_heads)
        T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_FREE + sid * _VECTOR_FLAG_STRIDE)


@tilelang.jit(
    out_idx=None,
    target="ascend",
    execution_backend="tvm_ffi",
    pass_configs={"tl.enable_auto_schedule": False},
)
def qsfa_ordered_prefill_kernel(scale):
    """Stream ordered tiles through the last resolved candidate tile."""
    head_tile = 64
    vector_heads = head_tile // 2
    n = T.dynamic("tokens")
    b = T.dynamic("batch")
    pg = T.dynamic("pages")
    tw = T.dynamic("width_table")
    w = T.dynamic("candidates")
    stride = T.dynamic("index_stride")

    @T.prim_func
    def main(
        Q: T.Tensor((n, 64, 512), "bfloat16"),
        KV: T.Tensor((pg, 128, 132), "float32"),
        Idx: T.StridedTensor((n, w), (stride, 1), "int32"),
        Table: T.Tensor((b, tw), "int32"),
        Ends: T.Tensor((b,), "int32"),
        Lens: T.Tensor((b,), "int32"),
        Out: T.Tensor((n, 64, 512), "bfloat16"),
        launch_blocks: T.int32,
    ):
        with T.Kernel(launch_blocks) as block:
            q = T.alloc_l1((head_tile, 512), "bfloat16")
            key = T.alloc_l1((3, 128, 512), "bfloat16")
            pr = T.alloc_l1((2, head_tile, 128), "bfloat16")
            keep = T.alloc_l0a((head_tile, 128), "bfloat16")
            qa = T.alloc_l0a((head_tile, 128), "bfloat16")
            qb = T.alloc_l0a((head_tile, 128), "bfloat16")
            pa = T.alloc_l0a((head_tile, 128), "bfloat16")
            k0 = T.alloc_l0b((128, 128), "bfloat16")
            k1 = T.alloc_l0b((128, 128), "bfloat16")
            dot = T.alloc_l0c((head_tile, 128), "float32")
            o0 = T.alloc_l0c((head_tile, 128), "float32")
            o1 = T.alloc_l0c((head_tile, 128), "float32")
            o2 = T.alloc_l0c((head_tile, 128), "float32")
            o3 = T.alloc_l0c((head_tile, 128), "float32")
            scores = T.alloc_shared((2, vector_heads, 128), "float32")
            prob = T.alloc_shared((vector_heads + 1, 128), "bfloat16")
            # Keep tile kinds live with their resolved slots across the gather pipeline.
            slots = T.alloc_shared((CANDIDATE_SLOTS + 32,), "int32")
            tile_max = T.alloc_shared((32,), "int32")
            cache = T.alloc_shared((PAGE_CACHE,), "int32")
            r0 = T.alloc_shared((17, 136), "float32")
            r1 = T.alloc_shared((17, 136), "float32")
            d0 = T.alloc_shared((17, 512), "bfloat16")
            d1 = T.alloc_shared((17, 512), "bfloat16")
            first_part = T.alloc_shared((vector_heads, 128), "float32")
            second_part = T.alloc_shared((vector_heads, 128), "float32")
            num = T.alloc_shared((vector_heads, 512), "float32")
            peak = T.alloc_shared((64,), "float32")
            mass = T.alloc_shared((64,), "float32")
            alpha = T.alloc_shared((2, 64), "float32")
            final = T.view(scores, (vector_heads, 512), "bfloat16")
            src = T.view(KV, (pg * 128, 132), "float32")
            # One word of each block-owned output slice carries the tile count and narrow-tail bit.
            tile_state = T.view(Out, (n, 64, 256), "int32")
            T.annotate_layout(
                {
                    d0: make_ascend_compact_nz_layout(d0),
                    d1: make_ascend_compact_nz_layout(d1),
                    prob: make_ascend_compact_nz_layout(prob),
                    q: make_ascend_major_k_layout(q),
                    key: make_ascend_major_k_layout(key),
                    pr: make_ascend_major_k_layout(pr),
                }
            )
            with T.Cube():
                for wave in T.serial(T.ceildiv(n - block, launch_blocks)):
                    token = block + wave * launch_blocks
                    if token < Ends[b - 1]:
                        T.copy(Q[token, :, :], q)
                        _pipe_fence("MTE2_MTE1", 0)
                        # AIV0 publishes before the first use of the panel handshakes.
                        T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_FREE)
                        state = T.alloc_var("int32", init=tile_state[token, 0, 0])
                        live_tiles = state // 2
                        if live_tiles > 0:
                            narrow_tile = T.if_then_else(state % 2 != 0, live_tiles - 1, -1)
                            T.copy(q[:, :128], keep)
                            T.copy(q[:, 256:384], qa)
                            for event in T.unroll(3):
                                T.ascend_set_flag("M_MTE1", event)
                            # QK for tile t overlaps the previous tile's probability and value product.
                            for t in T.serial(live_tiles + 1):
                                if t < live_tiles:
                                    if t > 0:
                                        T.ascend_wait_flag("FIX_M", 0)
                                    _wait_vectors("PIPE_MTE1", _KV_READY + t % 3)
                                    if t == narrow_tile:
                                        _qk(q, key, keep, qa, qb, k0, k1, dot, t, 16)
                                    else:
                                        _qk(q, key, keep, qa, qb, k0, k1, dot, t, 128)
                                    _pipe_fence("M_FIX", 0)
                                    if t >= 2:
                                        _wait_vectors("PIPE_FIX", _SCORE_FREE + t % 2)
                                    T.dual_copy(dot, scores[t % 2, :, :])
                                    if t + 1 < live_tiles:
                                        T.ascend_set_flag("FIX_M", 0)
                                    _notify_vectors("PIPE_FIX", _SCORE_READY + t % 2)
                                if t > 0:
                                    k = t - 1
                                    _wait_vectors("PIPE_MTE1", _PROB_READY + k % 2)
                                    T.ascend_wait_flag("M_MTE1", 2)
                                    if k == narrow_tile:
                                        _tile_pv(pr, pa, key, k0, k1, o0, o1, o2, o3, k, 16, live_tiles)
                                    else:
                                        _tile_pv(pr, pa, key, k0, k1, o0, o1, o2, o3, k, 128, live_tiles)
                                    T.ascend_set_flag("M_MTE1", 2)
                                    if k + 3 < live_tiles:
                                        _notify_vectors("PIPE_MTE1", _KV_FREE + k % 3)
                                    _pipe_fence("M_FIX", 1)
                                    _push_pair(o0, o1, first_part, second_part)
                                    _push_pair(o2, o3, first_part, second_part)
                                    _pipe_fence("FIX_M", 1)
                            for event in T.unroll(3):
                                T.ascend_wait_flag("M_MTE1", event)
                        else:
                            # Without PV, AIV0 needs an acknowledgement before overwriting the word.
                            T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_READY)
                    # Drain the pipelines before the next row reuses the same flags.
                    if token + launch_blocks < n:
                        T.ascend_pipe_barrier("PIPE_ALL")
            with T.Vector(2) as sid:
                cache_state = T.alloc_local((2,), "int32")
                cache_state[0] = -1
                cache_state[1] = 0
                for wave in T.serial(T.ceildiv(n - block, launch_blocks)):
                    token = block + wave * launch_blocks
                    live_tiles = T.alloc_var("int32", init=0)
                    narrow_tile = T.alloc_var("int32", init=-1)
                    if token < Ends[b - 1]:
                        owner = T.alloc_local((1,), "int32")
                        limit = T.alloc_local((1,), "int32")
                        _query_limit(Ends, Lens, token, b, owner, limit)
                        columns = _packed_columns(limit[0], w)
                        scan_tiles = T.ceildiv(columns, 128)
                        cache_limit = T.if_then_else(launch_blocks < n, Lens[owner[0]], limit[0])
                        _resolve(
                            Idx,
                            Table,
                            slots,
                            tile_max,
                            cache,
                            cache_state,
                            token,
                            columns,
                            tw,
                            pg,
                            owner[0],
                            limit[0],
                            cache_limit,
                            scan_tiles,
                        )
                        live_tiles = scan_tiles
                        if live_tiles > 0:
                            last_max = T.alloc_var("int32", init=tile_max[live_tiles - 1])
                            while live_tiles > 0 and last_max < 0:
                                live_tiles -= 1
                                if live_tiles > 0:
                                    last_max = tile_max[live_tiles - 1]
                        # Only the original width-limited tail can use the 16-key path.
                        if live_tiles == scan_tiles and live_tiles > 0:
                            narrow_tile = _narrow_tile(columns)
                        if sid == 0:
                            narrow = T.cast(narrow_tile >= 0, "int32")
                            tile_state[token, 0, 0] = 2 * live_tiles + narrow
                            T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_FREE)
                            if live_tiles == 0:
                                T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_READY)
                    if live_tiles > 0:
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            z = S.vdup(0.0, "float32")
                            S.vsts(peak[0], S.vdup(-3.4028234663852886e38, "float32"), full)
                            S.vsts(mass[0], z, full)
                            for h in T.serial(vector_heads):
                                for j in T.unroll(8):
                                    S.vsts(num[h, j * 64], z, full)
                        for e in T.unroll(2):
                            T.ascend_set_flag("V_MTE2", e)
                        for e in T.unroll(3):
                            T.ascend_set_flag("MTE3_V", e)
                        for t in T.serial(live_tiles + 1):
                            if t < live_tiles:
                                if t >= 3:
                                    T.ascend_cross_core_wait_flag(
                                        _INTRA_BLOCK,
                                        "PIPE_MTE3",
                                        _KV_FREE + t % 3 + sid * _VECTOR_FLAG_STRIDE,
                                    )
                                chunks = T.if_then_else(t == narrow_tile, 1, 4)
                                _gather(src, r0, slots, t, 0, sid, 0)
                                for c in T.serial(chunks):
                                    if c + 1 < chunks:
                                        if c % 2 == 0:
                                            _gather(src, r1, slots, t, c + 1, sid, 1)
                                        else:
                                            _gather(src, r0, slots, t, c + 1, sid, 0)
                                    if c % 2 == 0:
                                        _unpack(r0, d0, key, slots, t, c, sid, 0)
                                    else:
                                        _unpack(r1, d1, key, slots, t, c, sid, 1)
                                T.ascend_cross_core_set_flag(
                                    _INTRA_BLOCK,
                                    "PIPE_MTE3",
                                    _KV_READY + t % 3 + sid * _VECTOR_FLAG_STRIDE,
                                )
                            if t > 0:
                                _softmax(
                                    scores,
                                    slots,
                                    peak,
                                    mass,
                                    alpha,
                                    prob,
                                    pr,
                                    t - 1,
                                    sid,
                                    scale,
                                    vector_heads,
                                    live_tiles,
                                )
                            if t >= 2:
                                _merge_panels(
                                    num,
                                    alpha,
                                    first_part,
                                    second_part,
                                    t - 2,
                                    sid,
                                    vector_heads,
                                )
                        _merge_panels(
                            num,
                            alpha,
                            first_part,
                            second_part,
                            live_tiles - 1,
                            sid,
                            vector_heads,
                        )
                        for e in T.unroll(2):
                            T.ascend_wait_flag("V_MTE2", e)
                        for e in T.unroll(3):
                            T.ascend_wait_flag("MTE3_V", e)
                        with T.SimdVF():
                            full = S.pset(32, "PAT_ALL")
                            one = S.vdup(1.0, "float32")
                            for h in T.serial(vector_heads):
                                m = S.vld(mass[h], "BRC_B32")
                                den = S.vsel(m, one, S.vcmps(m, 0.0, full, op="gt"))
                                for j in T.unroll(8):
                                    y = S.vdiv(
                                        S.vld(num[h, j * 64]),
                                        den,
                                        full,
                                        precision="ftz_true",
                                    )
                                    S.vsts(
                                        final[h, j * 64],
                                        S.vcvt(y, "bfloat16", full, round="ROUND_A"),
                                        full,
                                        "PK_B32",
                                    )
                    else:
                        with T.SimdVF():
                            full = S.pset(16, "PAT_ALL")
                            zero = S.vdup(0.0, "bfloat16")
                            for h in T.serial(vector_heads):
                                for j in T.unroll(4):
                                    S.vsts(final[h, j * 128], zero, full)
                    _pipe_fence("V_MTE3", 0)
                    T.copy(
                        final,
                        Out[token, sid * vector_heads : (sid + 1) * vector_heads, :],
                    )
                    _pipe_fence("MTE3_V", 0)
                    if token + launch_blocks < n:
                        T.ascend_pipe_barrier("PIPE_ALL")

    return main
