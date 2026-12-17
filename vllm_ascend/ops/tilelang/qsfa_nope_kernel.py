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

from vllm_ascend.ops.tilelang.qsfa_nope import (
    KEYPOOL_CANDIDATES,
    KEYPOOL_HISTORY,
    KEYPOOL_SIZE,
    PADDED_KEYPOOL_CANDIDATES,
    PAGE_SIZE,
    QUERY_HEADS,
    VECTOR_CORES_PER_BLOCK,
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

CANDIDATE_SLOTS = PADDED_KEYPOOL_CANDIDATES
TILES = CANDIDATE_SLOTS // PAGE_SIZE
TILE_KINDS_OFFSET = CANDIDATE_SLOTS
PACKED_TILE = 0
MASKED_TILE = 1
PAGE_CACHE = 2048
RAW_ROWS = PAGE_SIZE // VECTOR_CORES_PER_BLOCK
RAW_WORDS = 136  # 528 bytes padded to a 32-byte boundary.
ROWS_PER_STRIPE = 16
KEYS_PER_STRIPE = ROWS_PER_STRIPE * VECTOR_CORES_PER_BLOCK
STRIPES = RAW_ROWS // ROWS_PER_STRIPE
OUTPUT_ROWS = RAW_ROWS * RAW_WORDS * 2 // 512


@T.macro
def _query_row(task, wave, blocks, rows, groups):
    # Odd strides already cycle through all four tail lengths. A stride of 4k+2
    # cycles through two, so exchange adjacent lanes every other pair of waves.
    lane_mask = T.if_then_else(blocks % KEYPOOL_SIZE == 0, wave % KEYPOOL_SIZE, (wave // 2) % 2)
    partner = task ^ lane_mask
    # Head groups only split a single wave. Multi-wave grids always own whole rows.
    return task // groups if groups > 1 else T.if_then_else((blocks % 2 == 0) & (partner < rows), partner, task)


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
    # MTP reuses a padded row selected at an earlier position. Its tail can outlive a pool boundary.
    capacity = T.if_then_else(
        width == PADDED_KEYPOOL_CANDIDATES, KEYPOOL_CANDIDATES, KEYPOOL_HISTORY + limit % KEYPOOL_SIZE
    )
    return T.min(width, T.min(limit, capacity))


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
                # A packed tile has 32 valid four-slot runs. Unpack and softmax can then skip masking.
                v0, v2 = S.vdintlv(first, first)
                v1, v3 = S.vdintlv(second, second)
                ok = S.vcmps(v0, 0, full, op="ge")
                ok = S.pand(ok, S.vcmp(v1, S.vadds(v0, 1), full, op="eq"), full)
                ok = S.pand(ok, S.vcmp(v2, S.vadds(v0, 2), full, op="eq"), full)
                ok = S.pand(ok, S.vcmp(v3, S.vadds(v0, 3), full, op="eq"), full)
                S.vsts(
                    slots[TILE_KINDS_OFFSET + tile],
                    S.vcmax(S.vsel(z, S.vdup(MASKED_TILE, "int32"), ok), full),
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
                slots[TILE_KINDS_OFFSET + j] = MASKED_TILE
        _pipe_fence("V_S", 0)
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            for tile in T.serial(scan_tiles):
                even, odd = S.vld2(slots[tile * 128], "DINTLV_B32")
                S.vsts(tile_max[tile], S.vcmax(S.vmax(even, odd, full), full), one, "ONEPT_B32")
    _pipe_fence("V_S", 0)


@T.macro
def _gather(src, raw, slots, step, stripe, sid, bank, packed):
    T.ascend_wait_flag("V_MTE2", bank)
    base = step * PAGE_SIZE + stripe * KEYS_PER_STRIPE + sid * ROWS_PER_STRIPE
    row = bank * ROWS_PER_STRIPE
    if packed:
        for group in T.unroll(4):
            first = T.cast(slots[base + group * 4], "int64")
            _copy_rows(raw, row + group * 4, src, first)
    else:
        for group in T.serial(4):
            first = T.cast(slots[base + group * 4], "int64")
            if (
                first >= 0
                and slots[base + group * 4 + 1] == first + 1
                and slots[base + group * 4 + 2] == first + 2
                and slots[base + group * 4 + 3] == first + 3
            ):
                _copy_rows(raw, row + group * 4, src, first)
            else:
                for j in T.unroll(4):
                    s = T.cast(slots[base + group * 4 + j], "int64")
                    if s >= 0:
                        T.copy(src[s, :], raw[row + group * 4 + j, :132])
    T.ascend_set_flag("MTE2_V", bank)


@T.macro
def _unpack(raw, dense, key, slots, step, stripe, sid, bank, packed):
    T.ascend_wait_flag("MTE2_V", bank)
    T.ascend_wait_flag("MTE3_V", bank % 2)
    bits = T.view(raw, (RAW_ROWS, RAW_WORDS * 2), "uint16")
    offset = stripe * KEYS_PER_STRIPE
    start = step * PAGE_SIZE + offset
    _unpack_rows(bits, raw, slots, dense, sid, start, not packed, bank * ROWS_PER_STRIPE)
    T.ascend_set_flag("V_MTE2", bank)
    _pipe_fence("V_MTE3", bank % 2)
    T.dual_copy(dense[:ROWS_PER_STRIPE, :], key[step % 3, offset : offset + KEYS_PER_STRIPE, :])
    T.ascend_set_flag("MTE3_V", bank % 2)


@T.macro
def _prefetch_packed_kv(src, raw, slots, step, sid):
    if slots[TILE_KINDS_OFFSET + step] == PACKED_TILE:
        for stripe in T.unroll(STRIPES):
            _gather(src, raw, slots, step, stripe, sid, stripe, True)


@T.macro
def _load_masked_kv(src, raw, d0, d1, key, slots, step, sid, chunks):
    _gather(src, raw, slots, step, 0, sid, 0, False)
    for c in T.serial(chunks):
        if c + 1 < chunks:
            if c % 2 == 0:
                _gather(src, raw, slots, step, c + 1, sid, 1, False)
            else:
                _gather(src, raw, slots, step, c + 1, sid, 0, False)
        if c % 2 == 0:
            _unpack(raw, d0, key, slots, step, c, sid, 0, False)
        else:
            _unpack(raw, d1, key, slots, step, c, sid, 1, False)


@T.macro
def _softmax_rows(scores, slots, peak_buf, mass, alpha, prob, step, scale, vector_heads, masked):
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        one = S.pset(32, "PAT_VL1")
        half = S.pset(16, "PAT_ALL")
        if masked:
            zero = S.vdup(0.0, "float32")
            floor = S.vdup(-3.4028234663852886e38, "float32")
            e, o = S.vld2(slots[step * 128], "DINTLV_B32")
            ve = S.vcmps(e, 0, full, op="ge")
            vo = S.vcmps(o, 0, full, op="ge")
        dst = S.make_ubuf_ptr(prob[0, 0], "bfloat16")
        for h in T.serial(vector_heads):
            a, b = S.vld2(scores[h, 0], "DINTLV_B32")
            a = S.vmuls(a, scale)
            b = S.vmuls(b, scale)
            if masked:
                a = S.vsel(a, floor, ve)
                b = S.vsel(b, floor, vo)
            prev = S.vld(peak_buf[h], "BRC_B32")
            peak = S.vmax(prev, S.vdupv(S.vcmax(S.vmax(a, b, full), full), full), full)
            adj = S.vexpdif(prev, peak, full)
            pe = S.vexpdif(a, peak, full)
            po = S.vexpdif(b, peak, full)
            if masked:
                pe = S.vsel(pe, zero, ve)
                po = S.vsel(po, zero, vo)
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


@T.macro
def _softmax(scores, slots, peak_buf, mass, alpha, prob, p, step, sid, scale, vector_heads, active_tiles):
    T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_V", _SCORE_READY + step % 2 + sid * _VECTOR_FLAG_STRIDE)
    T.ascend_wait_flag("MTE3_V", 2)
    if slots[TILE_KINDS_OFFSET + step] == PACKED_TILE:
        _softmax_rows(scores, slots, peak_buf, mass, alpha, prob, step, scale, vector_heads, False)
    else:
        _softmax_rows(scores, slots, peak_buf, mass, alpha, prob, step, scale, vector_heads, True)
    if step + 1 < active_tiles:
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
    _load_value(key, k0, step, 0, 0, depth)
    _load_value(key, k1, step, 1, 1, depth)
    _pv_mma(pa, k0, o0, 0, depth, True)
    _load_value(key, k0, step, 2, 0, depth)
    _pv_mma(pa, k1, o1, 1, depth, True)
    # FIX can transfer the first pair while Cube computes the second pair.
    T.ascend_set_flag("M_FIX", 1)
    _load_value(key, k1, step, 3, 1, depth)
    _pv_mma(pa, k0, o2, 0, depth, True)
    _pv_mma(pa, k1, o3, 1, depth, True)
    T.ascend_set_flag("M_FIX", 2)


@T.macro
def _push_panels(o0, o1, o2, o3, parts):
    panels = parts.shape[0]
    _wait_vectors("PIPE_FIX", _OUTPUT_FREE)
    T.dual_copy(o0, parts[0, :, :])
    T.dual_copy(o1, parts[1, :, :])
    if panels == 2:
        _notify_vectors("PIPE_FIX", _OUTPUT_READY)
        _wait_vectors("PIPE_FIX", _OUTPUT_FREE)
    T.ascend_wait_flag("M_FIX", 2)
    T.dual_copy(o2, parts[panels - 2, :, :])
    T.dual_copy(o3, parts[panels - 1, :, :])
    _notify_vectors("PIPE_FIX", _OUTPUT_READY)


@T.macro
def _denominator(mass, h, one, full):
    m = S.vld(mass[h], "BRC_B32")
    return S.vsel(m, one, S.vcmps(m, 0.0, full, op="gt"))


@T.macro
def _store_normalized(final, h, col, value, den, full):
    y = S.vdiv(value, den, full, precision="ftz_true")
    S.vsts(final[h, col], S.vcvt(y, "bfloat16", full, round="ROUND_A"), full, "PK_B32")


@T.macro
def _merge_panels(num, alpha, parts, step, sid, mass, final, last, first_group=0):
    if step == 0:
        T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_READY + sid * _VECTOR_FLAG_STRIDE)
        T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_FREE + sid * _VECTOR_FLAG_STRIDE)
        if last:
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                one = S.vdup(1.0, "float32")
                for h in T.serial(num.shape[0]):
                    den = _denominator(mass, h, one, full)
                    for j in T.unroll(8):
                        _store_normalized(final, h, j * 64, S.vld(num[h, j * 64]), den, full)
    else:
        panels = parts.shape[0]
        end_group = 4 // panels if last else first_group + 1
        for group in T.serial(first_group, end_group):
            T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_READY + sid * _VECTOR_FLAG_STRIDE)
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                if last:
                    one = S.vdup(1.0, "float32")
                for h in T.serial(num.shape[0]):
                    adj = S.vld(alpha[step % 2, h], "BRC_B32")
                    if last:
                        den = _denominator(mass, h, one, full)
                    for j in T.unroll(panels * 2):
                        col = group * panels * 128 + j * 64
                        part = S.vld(parts[j // 2, h, j % 2 * 64])
                        updated = S.vadd(S.vmul(S.vld(num[h, col]), adj, full), part, full)
                        if last:
                            _store_normalized(final, h, col, updated, den, full)
                        else:
                            S.vsts(num[h, col], updated, full)
            T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_V", _OUTPUT_FREE + sid * _VECTOR_FLAG_STRIDE)


def make_qsfa_kernel():
    """Keep the native TileLang call cache local to this worker device."""

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={"tl.enable_auto_schedule": False},
    )
    def _ordered_qsfa(scale: float, head_tile: int):
        """Stream ordered tiles through the last resolved candidate tile."""
        groups = QUERY_HEADS // head_tile
        split_heads = groups > 1
        # With a full head tile, staging all four PV panels exceeds the dynamic UB limit.
        panels_per_transfer = 4 if split_heads else 2
        vector_heads = head_tile // VECTOR_CORES_PER_BLOCK
        n = T.dynamic("tokens")
        b = T.dynamic("batch")
        pg = T.dynamic("pages")
        tw = T.dynamic("width_table")
        w = T.dynamic("candidates")
        stride = T.dynamic("index_stride")

        @T.prim_func
        def main(
            Q: T.Tensor((n, QUERY_HEADS, 512), "bfloat16"),
            KV: T.Tensor((pg, 128, 132), "float32"),
            Idx: T.StridedTensor((n, w), (stride, 1), "int32"),
            Table: T.Tensor((b, tw), "int32"),
            Ends: T.Tensor((b,), "int32"),
            Lens: T.Tensor((b,), "int32"),
            Out: T.Tensor((n, QUERY_HEADS, 512), "bfloat16"),
            launch_blocks: T.int32,
        ):
            with T.Kernel(launch_blocks) as block:
                q = T.alloc_l1((head_tile, 512), "bfloat16")
                key = T.alloc_l1((3, 128, 512), "bfloat16")
                pr = T.alloc_l1((2, head_tile, 128), "bfloat16")
                q0 = T.alloc_l0a((head_tile, 128), "bfloat16")
                q2 = T.alloc_l0a((head_tile, 128), "bfloat16")
                q3 = T.alloc_l0a((head_tile, 128), "bfloat16")
                pa = T.alloc_l0a((head_tile, 128), "bfloat16")
                # Only a full head tile needs to share the second Q panel with PV.
                q1 = T.alloc_l0a((head_tile, 128), "bfloat16") if split_heads else pa
                k0 = T.alloc_l0b((128, 128), "bfloat16")
                k1 = T.alloc_l0b((128, 128), "bfloat16")
                dot = T.alloc_l0c((head_tile, 128), "float32")
                o0 = T.alloc_l0c((head_tile, 128), "float32")
                o1 = T.alloc_l0c((head_tile, 128), "float32")
                o2 = T.alloc_l0c((head_tile, 128), "float32")
                o3 = T.alloc_l0c((head_tile, 128), "float32")
                scores = T.alloc_shared((vector_heads, 128), "float32")
                prob = T.alloc_shared((vector_heads + 1, 128), "bfloat16")
                # Keep tile kinds live with their resolved slots across the gather pipeline.
                slots = T.alloc_shared((CANDIDATE_SLOTS + 32,), "int32")
                tile_max = T.alloc_shared((32,), "int32")
                cache = T.alloc_shared((PAGE_CACHE,), "int32")
                raw = T.alloc_shared((RAW_ROWS, RAW_WORDS), "float32")
                d0 = T.alloc_shared((17, 512), "bfloat16")
                d1 = T.alloc_shared((17, 512), "bfloat16")
                parts = T.alloc_shared((panels_per_transfer, vector_heads, 128), "float32")
                num = T.alloc_shared((vector_heads, 512), "float32")
                peak = T.alloc_shared((64,), "float32")
                mass = T.alloc_shared((64,), "float32")
                alpha = T.alloc_shared((2, 64), "float32")
                # The last PV update can reuse the FP8 staging space after all stripes have been unpacked.
                final = T.view(raw, (OUTPUT_ROWS, 512), "bfloat16")
                src = T.view(KV, (pg * 128, 132), "float32")
                # One word of each block-owned output slice carries the tile count and narrow-tail bit.
                tile_state = T.view(Out, (n, QUERY_HEADS, 256), "int32")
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
                    for wave in T.serial(T.ceildiv(n * groups - block, launch_blocks)):
                        task = block + wave * launch_blocks
                        token = T.alloc_var("int32", init=_query_row(task, wave, launch_blocks, n, groups))
                        head = (task % groups) * head_tile
                        if token < Ends[b - 1]:
                            T.copy(Q[token, head : head + head_tile, :], q)
                            _pipe_fence("MTE2_MTE1", 0)
                            # AIV0 publishes before the first use of the panel handshakes.
                            T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_FREE)
                            state = T.alloc_var("int32", init=tile_state[token, head, 0])
                            live_tiles = state // 2
                            if live_tiles > 0:
                                narrow_tile = T.if_then_else(state % 2 != 0, live_tiles - 1, -1)
                                T.copy(q[:, :128], q0)
                                if split_heads:
                                    T.copy(q[:, 128:256], q1)
                                T.copy(q[:, 256:384], q2)
                                T.copy(q[:, 384:], q3)
                                for event in T.unroll(3):
                                    T.ascend_set_flag("M_MTE1", event)
                                # QK for tile t overlaps the previous tile's probability and value product.
                                for t in T.serial(live_tiles + 1):
                                    if t < live_tiles:
                                        if t > 0:
                                            T.ascend_wait_flag("FIX_M", 0)
                                        _wait_vectors("PIPE_MTE1", _KV_READY + t % 3)
                                        if t == narrow_tile:
                                            _qk(q, key, q0, q1, q2, q3, k0, k1, dot, split_heads, t, 16)
                                        else:
                                            _qk(q, key, q0, q1, q2, q3, k0, k1, dot, split_heads, t, 128)
                                        _pipe_fence("M_FIX", 0)
                                        # Softmax releases the single score buffer after reading the previous tile.
                                        if t > 0:
                                            _wait_vectors("PIPE_FIX", _SCORE_FREE + (t - 1) % 2)
                                        T.dual_copy(dot, scores)
                                        if t + 1 < live_tiles:
                                            T.ascend_set_flag("FIX_M", 0)
                                        _notify_vectors("PIPE_FIX", _SCORE_READY + t % 2)
                                    if t > 0:
                                        k = t - 1
                                        if k > 0:
                                            T.ascend_wait_flag("FIX_M", 1)
                                        _wait_vectors("PIPE_MTE1", _PROB_READY + k % 2)
                                        T.ascend_wait_flag("M_MTE1", 2)
                                        if k == narrow_tile:
                                            _tile_pv(pr, pa, key, k0, k1, o0, o1, o2, o3, k, 16, live_tiles)
                                        else:
                                            _tile_pv(pr, pa, key, k0, k1, o0, o1, o2, o3, k, 128, live_tiles)
                                        T.ascend_set_flag("M_MTE1", 2)
                                        if k + 3 < live_tiles:
                                            _notify_vectors("PIPE_MTE1", _KV_FREE + k % 3)
                                        T.ascend_wait_flag("M_FIX", 1)
                                        # The first PV initializes the numerator directly in each Vector core's UB.
                                        if k == 0:
                                            T.dual_copy(o0, num[:, :128])
                                            T.dual_copy(o1, num[:, 128:256])
                                            T.ascend_wait_flag("M_FIX", 2)
                                            T.dual_copy(o2, num[:, 256:384])
                                            T.dual_copy(o3, num[:, 384:])
                                            _notify_vectors("PIPE_FIX", _OUTPUT_READY)
                                        else:
                                            _push_panels(o0, o1, o2, o3, parts)
                                        # QK has its own L0C buffer. Only the next PV or row exit needs to wait.
                                        T.ascend_set_flag("FIX_M", 1)
                                T.ascend_wait_flag("FIX_M", 1)
                                _wait_vectors("PIPE_FIX", _OUTPUT_FREE)
                                for event in T.unroll(3):
                                    T.ascend_wait_flag("M_MTE1", event)
                            else:
                                # Without PV, AIV0 needs an acknowledgement before overwriting the word.
                                T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_READY)
                        # Drain the pipelines before the next row reuses the same flags.
                        if task + launch_blocks < n * groups:
                            T.ascend_pipe_barrier("PIPE_ALL")
                with T.Vector(VECTOR_CORES_PER_BLOCK) as sid:
                    cache_state = T.alloc_local((2,), "int32")
                    cache_state[0] = -1
                    cache_state[1] = 0
                    for wave in T.serial(T.ceildiv(n * groups - block, launch_blocks)):
                        task = block + wave * launch_blocks
                        token = T.alloc_var("int32", init=_query_row(task, wave, launch_blocks, n, groups))
                        head = (task % groups) * head_tile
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
                                tile_state[token, head, 0] = 2 * live_tiles + narrow
                                T.ascend_cross_core_set_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_FREE)
                                if live_tiles == 0:
                                    T.ascend_cross_core_wait_flag(_INTRA_BLOCK, "PIPE_S", _OUTPUT_READY)
                        if live_tiles > 0:
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                z = S.vdup(0.0, "float32")
                                S.vsts(peak[0], S.vdup(-3.4028234663852886e38, "float32"), full)
                                S.vsts(mass[0], z, full)
                            for e in T.unroll(STRIPES):
                                T.ascend_set_flag("V_MTE2", e)
                            for e in T.unroll(3):
                                T.ascend_set_flag("MTE3_V", e)
                            _prefetch_packed_kv(src, raw, slots, 0, sid)
                            for t in T.serial(live_tiles + 1):
                                kind = T.alloc_var("int32", init=MASKED_TILE)
                                if t < live_tiles:
                                    if t >= 3:
                                        T.ascend_cross_core_wait_flag(
                                            _INTRA_BLOCK,
                                            "PIPE_MTE3",
                                            _KV_FREE + t % 3 + sid * _VECTOR_FLAG_STRIDE,
                                        )
                                    kind = slots[TILE_KINDS_OFFSET + t]
                                    if kind == PACKED_TILE:
                                        _unpack(raw, d0, key, slots, t, 0, sid, 0, True)
                                        _unpack(raw, d1, key, slots, t, 1, sid, 1, True)
                                    else:
                                        chunks = T.if_then_else(t == narrow_tile, 1, STRIPES)
                                        _load_masked_kv(src, raw, d0, d1, key, slots, t, sid, chunks)
                                # Softmax for t-1 reuses the scale slot for t-3, including on the drain iteration.
                                if not split_heads:
                                    if t >= 4:
                                        _merge_panels(num, alpha, parts, t - 3, sid, mass, final, False, 1)
                                if t < live_tiles:
                                    if kind == PACKED_TILE:
                                        _unpack(raw, d0, key, slots, t, 2, sid, 2, True)
                                        _unpack(raw, d1, key, slots, t, 3, sid, 3, True)
                                    T.ascend_cross_core_set_flag(
                                        _INTRA_BLOCK,
                                        "PIPE_MTE3",
                                        _KV_READY + t % 3 + sid * _VECTOR_FLAG_STRIDE,
                                    )
                                    if t + 1 < live_tiles:
                                        _prefetch_packed_kv(src, raw, slots, t + 1, sid)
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
                                    _merge_panels(num, alpha, parts, t - 2, sid, mass, final, False)
                            # The first PV writes directly to num and never has a pending group.
                            if not split_heads:
                                if live_tiles >= 3:
                                    _merge_panels(num, alpha, parts, live_tiles - 2, sid, mass, final, False, 1)
                            _merge_panels(num, alpha, parts, live_tiles - 1, sid, mass, final, True)
                            for e in T.unroll(STRIPES):
                                T.ascend_wait_flag("V_MTE2", e)
                            for e in T.unroll(3):
                                T.ascend_wait_flag("MTE3_V", e)
                        else:
                            with T.SimdVF():
                                full = S.pset(16, "PAT_ALL")
                                zero = S.vdup(0.0, "bfloat16")
                                for h in T.serial(vector_heads):
                                    for j in T.unroll(4):
                                        S.vsts(final[h, j * 128], zero, full)
                        _pipe_fence("V_MTE3", 0)
                        T.copy(
                            final[:vector_heads, :],
                            Out[token, head + sid * vector_heads : head + (sid + 1) * vector_heads, :],
                        )
                        _pipe_fence("MTE3_V", 0)
                        if task + launch_blocks < n * groups:
                            T.ascend_pipe_barrier("PIPE_ALL")

        return main

    return _ordered_qsfa
