# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""TileLang Ascend FP32 projections, loaded lazily on the worker."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def build_stage(heads, groups, dtype, subtract, correction):
    """Store FP32 rows by head for Cube. Zero only the incomplete final tile."""
    channels = heads * groups
    dim, tile = 256, 16

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(X, MEAN, STAGE, BIAS):
        rows, padded = T.dynamic("rows padded")
        X: T.Tensor((rows, channels, dim), dtype)  # type: ignore[no-redef]
        MEAN: T.Tensor((heads, dim), "float32")  # type: ignore[no-redef]
        STAGE: T.Tensor((channels, padded, dim), "float32")  # type: ignore[no-redef]
        BIAS: T.Tensor((rows, channels), "float32")  # type: ignore[no-redef]
        with T.Kernel(channels * (padded // tile)) as bx:
            h = bx % channels
            start = bx // channels * tile
            products = T.alloc_shared((tile, dim), "float32")
            with T.SimtVF(threads=256):
                for r, d in T.Parallel(tile, dim):
                    i = start + r
                    if i < rows:
                        x = T.Cast("float32", X[i, h, d])
                        if subtract:
                            STAGE[h, i, d] = x - MEAN[h // groups, d]
                        else:
                            STAGE[h, i, d] = x
                        if correction:
                            products[r, d] = x * MEAN[h // groups, d]
                    else:
                        STAGE[h, i, d] = T.float32(0.0)
            if correction:
                bias = T.alloc_shared((tile,), "float32")
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    for j in range(tile):
                        p0 = S.vadd(S.vld(products[j, 0]), S.vld(products[j, 64]), full)
                        p1 = S.vadd(S.vld(products[j, 128]), S.vld(products[j, 192]), full)
                        S.vsts(bias[j], S.vcadd(S.vadd(p0, p1, full), full), one, "ONEPT_B32")
                with T.SimtVF(threads=64):
                    for r in T.Parallel(tile):
                        if start + r < rows:
                            BIAS[start + r, h] = bias[r]

    return main


def build_batch(heads, groups):
    """Execute 64x64 output tiles with two ordered 128-wide FP32 Cube updates."""
    channels = heads * groups
    dim, bm, bn, bk = 256, 64, 64, 128
    col_tiles = dim // bn
    strides = (dim, channels * dim, 1)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(X, W, OUT):
        padded = T.dynamic("padded")
        X: T.Tensor((channels, padded, dim), "float32")  # type: ignore[no-redef]
        W: T.Tensor((heads, dim, dim), "float32")  # type: ignore[no-redef]
        OUT: T.StridedTensor((channels, padded, dim), strides, "float32")  # type: ignore[no-redef]
        with T.Kernel((padded // bm) * channels * col_tiles) as bx:
            h = bx // col_tiles % channels
            row = bx // (channels * col_tiles) * bm
            col = bx % col_tiles * bn
            a = T.alloc_l1((bm, bk), "float32")
            bt = T.alloc_l1((bn, bk), "float32")
            c = T.alloc_l0c((bm, bn), "float32")
            for k in T.serial(2):
                T.copy(X[h, row : row + bm, k * bk : k * bk + bk], a)
                T.copy(W[h // groups, col : col + bn, k * bk : k * bk + bk], bt)
                T.gemm(a, bt, c, transpose_B=True, clear_accum=k == 0)
            T.copy(c, OUT[h, row : row + bm, col : col + bn])

    return main


def build_kv(heads, dim, dtype, paired, centered):
    """One AIV owns a stripe of 64 output columns. K and V share a single grid.

    Reduction is along the input dimension only, never across heads or requests.
    Keep multiplications and additions separate to preserve FP32 centering.
    """
    stripe = 64
    lanes = heads * (2 if paired else 1)
    tiles = dim // stripe

    @T.macro
    def product(x, w, i, mask):
        return S.vmul(S.vld(x[i], "BRC_B32"), S.vld(w[i, 0]), mask)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(K, V, WK, WV, MEAN, OUT):
        rows = T.dynamic("rows")
        K: T.Tensor((rows, heads, dim), dtype)  # type: ignore[no-redef]
        V: T.Tensor((rows, heads, dim), dtype)  # type: ignore[no-redef]
        WK: T.Tensor((heads, dim, dim), "float32")  # type: ignore[no-redef]
        WV: T.Tensor((heads, dim, dim), "float32")  # type: ignore[no-redef]
        MEAN: T.Tensor((heads, dim), "float32")  # type: ignore[no-redef]
        OUT: T.Tensor((rows, lanes, dim), "float32")  # type: ignore[no-redef]
        with T.Kernel(rows * lanes * tiles) as bx:
            token = bx // (lanes * tiles)
            lane = bx // tiles % lanes
            head = lane % heads
            col = bx % tiles * stripe
            src = T.alloc_shared((dim,), dtype)
            mu = T.alloc_shared((dim,), "float32")
            x = T.alloc_shared((dim,), "float32")
            w = T.alloc_shared((dim, stripe), "float32")
            result = T.alloc_shared((stripe,), "float32")
            if paired and lane >= heads:
                T.copy(V[token, head, 0:dim], src)
                T.copy(WV[head, 0:dim, col : col + stripe], w)
            else:
                T.copy(K[token, head, 0:dim], src)
                T.copy(WK[head, 0:dim, col : col + stripe], w)
            if centered:
                T.copy(MEAN[head, 0:dim], mu)
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                half = S.pset(16, "PAT_ALL")
                for i in T.unroll(tiles, explicit=True):
                    if dtype == "float32":
                        u = S.vld(src[i * stripe])
                    else:
                        u = S.vcvt(S.vld(src[i * stripe], "UNPK_B16"), "float32", half, part=0)
                    if centered and lane < heads:
                        S.vsts(x[i * stripe], S.vsub(u, S.vld(mu[i * stripe]), full), full, "NORM_B32")
                    else:
                        S.vsts(x[i * stripe], u, full, "NORM_B32")
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                # Keep the ordered FP32 accumulation along D. Reassociation
                # changes nearest-centroid decisions near Voronoi boundaries.
                acc = S.alloc_local(1, "float32")
                acc[0] = S.vdup(T.float32(0.0), "float32")
                for j in range(dim // 8):
                    for k in T.unroll(8, explicit=True):
                        acc[0] = S.vadd(acc[0], product(x, w, j * 8 + k, mask), mask)
                S.vsts(result[0], acc[0], mask, "NORM_B32")
            T.copy(result, OUT[token, lane, col : col + stripe])

    return main


def build_grouped(heads, groups, dim, shared, subtract, correction):
    """Share each FP32 weight tile across a divisor of the local query group."""
    stripe = 32
    tiles = dim // stripe

    @T.macro
    def mean_part(x, r, mu, k, mask):
        product = S.vmul(S.vld(x[r, k]), S.vld(mu[0, k]), mask)
        return S.vcadd(product, mask)

    @T.macro
    def dot(x, r, w, j, mask):
        a = S.vmul(S.vld(x[r, 0]), S.vld(w[j, 0]), mask)
        b = S.vmul(S.vld(x[r, 64]), S.vld(w[j, 64]), mask)
        c = S.vmul(S.vld(x[r, 128]), S.vld(w[j, 128]), mask)
        d = S.vmul(S.vld(x[r, 192]), S.vld(w[j, 192]), mask)
        if dim == 512:
            a = S.vadd(a, S.vmul(S.vld(x[r, 256]), S.vld(w[j, 256]), mask), mask)
            b = S.vadd(b, S.vmul(S.vld(x[r, 320]), S.vld(w[j, 320]), mask), mask)
            c = S.vadd(c, S.vmul(S.vld(x[r, 384]), S.vld(w[j, 384]), mask), mask)
            d = S.vadd(d, S.vmul(S.vld(x[r, 448]), S.vld(w[j, 448]), mask), mask)
        return S.vcadd(S.vadd(S.vadd(a, b, mask), S.vadd(c, d, mask), mask), mask)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(X, W, MEAN, OUT, BIAS):
        count = T.dynamic("count")
        X: T.Tensor((count, dim), "float32")  # type: ignore[no-redef]
        W: T.Tensor((heads, dim, dim), "float32")  # type: ignore[no-redef]
        MEAN: T.Tensor((heads, dim), "float32")  # type: ignore[no-redef]
        OUT: T.Tensor((count, dim), "float32")  # type: ignore[no-redef]
        BIAS: T.Tensor((count,), "float32")  # type: ignore[no-redef]
        with T.Kernel((count // shared) * tiles) as bx:
            row = bx // tiles * shared
            head = row // groups % heads
            col = bx % tiles * stripe
            x = T.alloc_shared((shared, dim), "float32")
            w = T.alloc_shared((stripe, dim), "float32")
            mu = T.alloc_shared((1, dim), "float32")
            y = T.alloc_shared((shared, stripe), "float32")
            qmu = T.alloc_shared((8,), "float32")
            T.copy(X[row : row + shared, 0:dim], x)
            T.copy(W[head, col : col + stripe, 0:dim], w)
            if subtract or correction:
                T.copy(MEAN[head, 0:dim], mu[0, 0:dim])
            if subtract:
                with T.SimdVF():
                    all_lanes = S.pset(32, "PAT_ALL")
                    for i in range(shared):
                        for k in T.unroll(dim // 64, explicit=True):
                            centered = S.vsub(S.vld(x[i, k * 64]), S.vld(mu[0, k * 64]), all_lanes)
                            S.vsts(x[i, k * 64], centered, all_lanes, "NORM_B32")
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                for i in range(shared):
                    if correction and col == 0:
                        # The scalar Q·μ accumulates one reduced register at a time.
                        bias = S.alloc_local(1, "float32")
                        bias[0] = mean_part(x, i, mu, 0, mask)
                        for k in T.unroll(dim // 64 - 1, explicit=True):
                            bias[0] = S.vadd(bias[0], mean_part(x, i, mu, (k + 1) * 64, mask), mask)
                        S.vsts(qmu[i], bias[0], one, "ONEPT_B32")
                    for j in range(stripe):
                        S.vsts(y[i, j], dot(x, i, w, j, mask), one, "ONEPT_B32")
            T.copy(y, OUT[row : row + shared, col : col + stripe])
            if correction and col == 0:
                T.copy(qmu[0:shared], BIAS[row : row + shared])

    return main
