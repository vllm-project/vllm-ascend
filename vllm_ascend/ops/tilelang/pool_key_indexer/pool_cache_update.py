# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code=valid-type

from functools import cache

from .pool_cache_layout import HEAD_DIM, NUM_HEADS, TAIL_WIDTH, UPDATE_POOL_SIZE

_UPDATE_CORES = 64
_FACTOR_THREADS = 128
_FACTOR_ROWS = _FACTOR_THREADS // NUM_HEADS


@cache
def _update_macros():
    import tilelang.ascend.language as T

    @T.macro
    def _write_tail_row(
        Key,
        Projected,
        Starts,
        Positions,
        Writes,
        Retained,
        Tail,
        req,
        i,
        tokens,
        tail_pages,
        page_rows,
        capacity,
        speculative,
    ):
        dest = Writes[req, i]
        physical = dest // page_rows
        row = dest % page_rows
        if dest >= 0 and physical < tail_pages and row < capacity:
            begin = Starts[req]
            end = T.min(Starts[req + 1], tokens)
            source = T.alloc_var("int64", init=0)
            if speculative:
                source = Retained[req, i]
            else:
                source = end - (Positions[req] % UPDATE_POOL_SIZE + end - begin) % UPDATE_POOL_SIZE + i
            if source >= 0 and source >= begin and source < end:
                with T.SimtVF(threads=HEAD_DIM):
                    for d in T.Parallel(HEAD_DIM):
                        Tail[physical, row, d] = Key[source, d]
                        Tail[physical, row, HEAD_DIM + d] = T.cast(Projected[source, HEAD_DIM + d], "float32")

    @T.macro
    def _write_factors(W, QScale, Factors, core, query):
        for task in T.serial(core, T.ceildiv(query, _FACTOR_ROWS), _UPDATE_CORES):
            with T.SimtVF(threads=_FACTOR_THREADS):
                for lane in T.Parallel(_FACTOR_THREADS):
                    r = task * _FACTOR_ROWS + lane // NUM_HEADS
                    h = lane % NUM_HEADS
                    if r < query:
                        s = QScale[r, h]
                        Factors[r, h] = T.cast(W[r, h], "float32") * T.if_then_else(s == 0, 1.0, s)

    return _write_tail_row, _write_factors


def make_pool_store(
    page,
    key_stride,
    scale_stride,
    tail_stride,
    tail_capacity,
    tail_width=0,
    speculative=False,
    pairwise_prob_sum=False,
):
    import tilelang.ascend.language as T

    _write_tail_row, _ = _update_macros()
    pool, dim = UPDATE_POOL_SIZE, HEAD_DIM
    tokens, reqs, pages, tail_pages = [T.dynamic(s) for s in ("tokens", "reqs", "pages", "tail_pages")]
    page_rows = tail_stride // TAIL_WIDTH
    width = tail_width or pool

    @T.prim_func
    def pool_store(
        Key: T.Tensor((tokens, dim), "float32"),
        Projected: T.Tensor((tokens, TAIL_WIDTH), "bfloat16"),
        Ape: T.Tensor((pool, dim), "float32"),
        Starts: T.Tensor((reqs + 1,), "int32"),
        Positions: T.Tensor((reqs,), "int32"),
        Slots: T.Tensor((tokens,), "int64"),
        History: T.Tensor((reqs, pool), "int64"),
        Tail: T.StridedTensor((tail_pages, tail_capacity, TAIL_WIDTH), (tail_stride, TAIL_WIDTH, 1), "float32"),
        Cache: T.StridedTensor((pages, page, dim), (key_stride, dim, 1), "uint8"),
        Scale: T.StridedTensor((pages, page), (scale_stride, 1), "float32"),
        Writes: T.Tensor((reqs, width), "int64"),
        Retained: T.Tensor((reqs, width), "int64"),
    ):
        with T.Kernel(_UPDATE_CORES) as core:
            pooled = T.alloc_shared((dim,), "float32")
            keys = T.alloc_shared((pool, dim), "float32")
            gates = T.alloc_shared((pool, dim), "float32")
            position_bias = T.alloc_shared((pool, dim), "float32")
            gate_bf16 = T.alloc_shared((pool, dim), "bfloat16")
            peak = T.alloc_shared((64,), "float32")
            if core < T.ceildiv(tokens, pool) + reqs:
                T.copy(Ape[:, :], position_bias[:, :])
            for task in T.serial(core, T.ceildiv(tokens, pool) + reqs, _UPDATE_CORES):
                req = T.alloc_var("int32", init=0)
                hi = T.alloc_var("int32", init=reqs - 1)
                while req < hi:
                    mid = (req + hi) // 2
                    if Starts[mid + 1] // pool + mid + 1 <= task:
                        req = mid + 1
                    else:
                        hi = mid
                begin = Starts[req]
                end = T.min(tokens, Starts[req + 1])
                part = task - (begin // pool + req)
                first = begin + part * pool - Positions[req] % pool
                last = first + pool - 1
                if begin >= 0 and begin <= last and last < end:
                    dest = Slots[last]
                    if dest >= 0 and dest // page < pages:
                        live = T.max(first, begin)
                        past = live - first
                        T.copy(Key[live : last + 1, :], keys[past:, :])
                        T.copy(Projected[live : last + 1, dim:], gate_bf16[past:, :])
                        with T.SimdVF():
                            for i in T.serial(past, pool):
                                v = T.simd.vld(gate_bf16[i, 0])
                                even = T.simd.vcvt(v, "float32", part=0)
                                odd = T.simd.vcvt(v, "float32", part=1)
                                left, right = T.simd.vintlv(even, odd)
                                T.simd.vsts(gates[i, 0], left)
                                T.simd.vsts(gates[i, 64], right)
                        for i in T.serial(past):
                            old = History[req, i]
                            physical = old // page_rows
                            column = old % page_rows
                            if old >= 0 and physical < tail_pages and column < tail_capacity:
                                T.copy(Tail[physical, column, :dim], keys[i, :])
                                T.copy(Tail[physical, column, dim:], gates[i, :])
                            else:
                                with T.SimdVF():
                                    for j in T.unroll(2):
                                        T.simd.vsts(keys[i, j * 64], T.simd.vdup(0.0, "float32"))
                                        T.simd.vsts(gates[i, j * 64], T.simd.vdup(0.0, "float32"))
                        with T.SimdVF():
                            for j in T.serial(2):
                                base = j * 64
                                weights = T.simd.alloc_local(pool, "float32")
                                maximum = T.simd.alloc_local(1, "float32")
                                denominator = T.simd.alloc_local(1, "float32")
                                weighted_key = T.simd.alloc_local(1, "float32")
                                maximum[0] = T.simd.vdup(-T.infinity("float32"), "float32")
                                if not pairwise_prob_sum:
                                    denominator[0] = T.simd.vdup(0.0, "float32")
                                weighted_key[0] = T.simd.vdup(0.0, "float32")
                                for i in T.unroll(pool, explicit=True):
                                    weights[i] = T.simd.vadd(
                                        T.simd.vld(gates[i, base]), T.simd.vld(position_bias[i, base])
                                    )
                                    maximum[0] = T.simd.vmax(maximum[0], weights[i])
                                for i in T.unroll(pool, explicit=True):
                                    weights[i] = T.simd.vexp(T.simd.vsub(weights[i], maximum[0]))
                                    if not pairwise_prob_sum:
                                        denominator[0] = T.simd.vadd(denominator[0], weights[i])
                                if pairwise_prob_sum:
                                    # CANN accumulates even and odd pool rows separately before BF16 rounding.
                                    even_sum = T.simd.vadd(weights[0], weights[2])
                                    odd_sum = T.simd.vadd(weights[1], weights[3])
                                    denominator[0] = T.simd.vadd(even_sum, odd_sum)
                                for i in T.unroll(pool, explicit=True):
                                    weight_f32 = T.simd.vdiv(weights[i], denominator[0])
                                    weight_bf16 = T.simd.vcvt(weight_f32, "bfloat16", part=0)
                                    prob = T.simd.vcvt(weight_bf16, "float32", part=0)
                                    # Match the FP32 fused accumulation before rounding the pooled key to BF16.
                                    T.simd.vmula(weighted_key[0], prob, T.simd.vld(keys[i, base]))
                                pooled_bf16 = T.simd.vcvt(weighted_key[0], "bfloat16", part=0)
                                T.simd.vsts(pooled[base], T.simd.vcvt(pooled_bf16, "float32", part=0))
                        with T.SimdVF():
                            a = T.simd.vabs(T.simd.vld(pooled[0]))
                            b = T.simd.vabs(T.simd.vld(pooled[64]))
                            T.simd.vsts(peak[0], T.simd.vcmax(T.simd.vmax(a, b)))
                        with T.SimtVF(threads=dim):
                            for d in T.Parallel(dim):
                                s = T.if_then_else(peak[0] > 0.0, peak[0] / 448.0, 1.0)
                                adjust = T.if_then_else(peak[0] > 2.0**100, 2.0**-32, 1.0)
                                numerator = T.abs(pooled[d]) * adjust * 448.0
                                denominator = peak[0] * adjust
                                v = numerator / T.if_then_else(denominator > 0.0, denominator, 1.0)
                                bits = T.reinterpret(T.min(T.abs(v), 448.0), "uint32")
                                lower = T.alloc_var("uint32", init=0)
                                midpoint = T.alloc_var("float32", init=0.0)
                                if bits < 0x3C800000:
                                    lower = T.cast(T.abs(v) * 512.0, "uint32")
                                    midpoint = (T.cast(lower, "float32") + 0.5) / 512.0
                                else:
                                    lower = (bits >> 20) - 960
                                    midpoint = T.reinterpret((bits & 0xFFF00000) | 0x80000, "float32")
                                # Both operands have BF16 precision. Compare before dividing so the
                                # SIMT reciprocal approximation cannot perturb an exact E4M3 midpoint.
                                cutoff = midpoint * denominator
                                up = numerator > cutoff or (numerator == cutoff and lower % 2 == 1)
                                magnitude = lower + T.cast(up, "uint32")
                                sign = (T.reinterpret(pooled[d], "uint32") >> 24) & 128
                                Cache[dest // page, dest % page, d] = T.cast(magnitude | sign, "uint8")
                                if d == 0:
                                    Scale[dest // page, dest % page] = s
                if tail_width > 0 and part == 0:
                    # Only the first pool can read the old tail for the single request.
                    for i in T.serial(width):
                        _write_tail_row(
                            Key,
                            Projected,
                            Starts,
                            Positions,
                            Writes,
                            Retained,
                            Tail,
                            req,
                            i,
                            tokens,
                            tail_pages,
                            page_rows,
                            tail_capacity,
                            speculative,
                        )

    return pool_store


def make_pool_factors():
    import tilelang.ascend.language as T

    _, _write_factors = _update_macros()
    heads = NUM_HEADS
    query = T.dynamic("query")

    @T.prim_func
    def pool_factors(
        W: T.Tensor((query, heads), "bfloat16"),
        QScale: T.Tensor((query, heads), "float32"),
        Factors: T.Tensor((query, heads), "float32"),
    ):
        with T.Kernel(_UPDATE_CORES) as core:
            _write_factors(W, QScale, Factors, core, query)

    return pool_factors


def make_tail_and_factors(tail_stride, capacity, speculative):
    import tilelang.ascend.language as T

    _write_tail_row, _write_factors = _update_macros()
    dim, heads = HEAD_DIM, NUM_HEADS
    page_rows = tail_stride // TAIL_WIDTH
    tokens, query, reqs, width, pages = [T.dynamic(s) for s in ("tokens", "query", "reqs", "width", "pages")]

    @T.prim_func
    def tail_and_factors(
        Key: T.Tensor((tokens, dim), "float32"),
        Projected: T.Tensor((tokens, TAIL_WIDTH), "bfloat16"),
        Starts: T.Tensor((reqs + 1,), "int32"),
        Positions: T.Tensor((reqs,), "int32"),
        Writes: T.Tensor((reqs, width), "int64"),
        Retained: T.Tensor((reqs, width), "int64"),
        Tail: T.StridedTensor((pages, capacity, TAIL_WIDTH), (tail_stride, TAIL_WIDTH, 1), "float32"),
        W: T.Tensor((query, heads), "bfloat16"),
        QScale: T.Tensor((query, heads), "float32"),
        Factors: T.Tensor((query, heads), "float32"),
    ):
        with T.Kernel(_UPDATE_CORES) as core:
            for task in T.serial(core, reqs * width, _UPDATE_CORES):
                req = task // width
                i = task % width
                _write_tail_row(
                    Key,
                    Projected,
                    Starts,
                    Positions,
                    Writes,
                    Retained,
                    Tail,
                    req,
                    i,
                    tokens,
                    pages,
                    page_rows,
                    capacity,
                    speculative,
                )
            _write_factors(W, QScale, Factors, core, query)

    return tail_and_factors
