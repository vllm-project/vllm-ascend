# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Ascend TileLang factories for per-head normalization and exact 4D VQ."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def build_normalize(dim, floor):
    """Normalize one complete head on each AIV, with a single FP32 RMS."""
    vectors = dim // 64

    @T.macro
    def sum_squares(x, offset, mask):
        v = S.vld(x[offset])
        return S.vcadd(S.vmul(v, v, mask), mask)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(VALUES, RMS):
        count = T.dynamic("count")
        VALUES: T.Tensor((count, dim), "float32")  # type: ignore[no-redef]
        RMS: T.Tensor((count,), "float32")  # type: ignore[no-redef]
        with T.Kernel(count) as bx:
            x = T.alloc_shared((dim,), "float32")
            y = T.alloc_shared((dim,), "float32")
            rms = T.alloc_shared((8,), "float32")
            T.copy(VALUES[bx, 0:dim], x)
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                total = S.alloc_local(1, "float32")
                total[0] = sum_squares(x, 0, mask)
                for k in T.unroll(vectors - 1, explicit=True):
                    total[0] = S.vadd(total[0], sum_squares(x, (k + 1) * 64, mask), mask)
                # Match the original Ascend encoder's native FP32 sqrt and
                # divide. Different rounding can change the nearest index.
                avg = S.vmuls(S.vdupv(total[0]), T.float32(1.0 / dim), mask)
                scale = S.vmaxs(S.vsqrt(avg, mask, precision="ftz_true"), T.float32(floor), mask)
                S.vsts(rms[0], scale, one, "ONEPT_B32")
                for i in T.unroll(vectors, explicit=True):
                    result = S.vdiv(S.vld(x[i * 64]), scale, mask, precision="ftz_true")
                    S.vsts(y[i * 64], result, mask, "NORM_B32")
            T.copy(rms[0:1], RMS[bx : bx + 1])
            T.copy(y, VALUES[bx, 0:dim])

    return main


def build_nearest(groups, tile, packed):
    """Stage 256 centers per 4D group. Reduce minimum (distance, id) lexicographically.

    Four contiguous FP32 stripes cover the complete search. Vector work does
    not change the distance formula between single-row and batched requests.
    """

    @T.macro
    def dot(a, b, c, d, e, f, g, h, mask):
        ab = S.vadd(S.vmul(a, e, mask), S.vmul(b, f, mask), mask)
        cd = S.vadd(S.vmul(c, g, mask), S.vmul(d, h, mask), mask)
        return S.vadd(ab, cd, mask)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(VALUES, BOOKS, CODES):
        rows = T.dynamic("rows")
        VALUES: T.Tensor((rows, groups, 4), "float32")  # type: ignore[no-redef]
        BOOKS: T.Tensor((groups, 1024), "float16")  # type: ignore[no-redef]
        CODES: T.Tensor((rows, groups), "uint8")  # type: ignore[no-redef]
        with T.Kernel(T.ceildiv(rows, tile) * groups) as bx:
            group = bx % groups
            start = bx // groups * tile
            count = T.min(tile, rows - start)
            lut = T.alloc_shared((4, 256), "float32")
            x = T.alloc_shared((tile, 4), "float32")
            idx = T.alloc_shared((tile,), "int32")
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(4, 256):
                    if packed:
                        lut[i, j] = T.Cast("float32", BOOKS[group, i * 256 + j])
                    else:
                        lut[i, j] = T.Cast("float32", BOOKS[group, j * 4 + i])
                for r, d in T.Parallel(tile, 4):
                    if r < count:
                        x[r, d] = VALUES[start + r, group, d]
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                norms = S.alloc_local(4, "float32")
                for k in T.unroll(4, explicit=True):
                    a = S.vld(lut[0, k * 64])
                    b = S.vld(lut[1, k * 64])
                    c = S.vld(lut[2, k * 64])
                    d = S.vld(lut[3, k * 64])
                    norms[k] = dot(a, b, c, d, a, b, c, d, mask)
                for r in range(count):
                    p = S.vld(x[r, 0], "BRC_B32")
                    q = S.vld(x[r, 1], "BRC_B32")
                    u = S.vld(x[r, 2], "BRC_B32")
                    v = S.vld(x[r, 3], "BRC_B32")
                    norm = dot(p, q, u, v, p, q, u, v, mask)
                    best = S.alloc_local(1, "float32")
                    ids = S.alloc_local(1, "int32")
                    best[0] = S.vdup(T.infinity("float32"), "float32")
                    ids[0] = S.vdup(T.int32(256), "int32")
                    for j in T.unroll(4, explicit=True):
                        w0 = S.vld(lut[0, j * 64])
                        w1 = S.vld(lut[1, j * 64])
                        w2 = S.vld(lut[2, j * 64])
                        w3 = S.vld(lut[3, j * 64])
                        prod = dot(p, q, u, v, w0, w1, w2, w3, mask)
                        diff = S.vsub(S.vadd(norm, norms[j], mask), S.vmuls(prod, T.float32(2.0), mask), mask)
                        # Strict comparison retains the earlier stripe on ties.
                        take = S.vcmp(diff, best[0], mask, op="lt")
                        ids[0] = S.vsel(S.vci(T.int32(j * 64), "int32"), ids[0], take)
                        best[0] = S.vmin(best[0], diff, mask)
                    equal = S.vcmp(best[0], S.vdupv(S.vcmin(best[0], mask)), mask, op="eq")
                    selected = S.vsel(ids[0], S.vdup(T.int32(256), "int32"), equal)
                    S.vsts(idx[r], S.vcmin(selected, mask), one, "ONEPT_B32")
            with T.SimtVF(threads=64):
                for r in T.Parallel(tile):
                    if r < count:
                        CODES[start + r, group] = T.Cast("uint8", idx[r])

    return main
