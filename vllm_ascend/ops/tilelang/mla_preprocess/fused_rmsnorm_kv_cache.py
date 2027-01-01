# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from .nope_decode_eligibility import KV_SCALE_GROUP, KV_WIDTH, PACKED_KV_BYTES, Q_WIDTH


@T.macro
def _rms_norm(QKV, gamma, row, out, width, offset, epsilon):
    partial = T.alloc_shared((64,), T.float32)
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        scalar = S.pset(32, "PAT_VL1")
        empty = S.vdup(T.float32(0.0), "float32", mask)
        S.vsts(partial[0], empty, mask)
        # Match the native reduction tree before rounding the normalized values to BF16.
        pairs = 8 if width == Q_WIDTH else 4
        for j in range(pairs):
            first = offset + j * 64
            second = first + width - pairs * 64
            x = S.vcvt(S.vld(QKV[row, first], "UNPK_B16"), "float32", mask, part=0)
            y = S.vcvt(S.vld(QKV[row, second], "UNPK_B16"), "float32", mask, part=0)
            pair = S.vadd(S.vmul(x, x, mask), S.vmul(y, y, mask), mask)
            S.vsts(partial[j], S.vcadd(pair, mask), scalar, "ONEPT_B32")
        if width == Q_WIDTH:
            for j in range(8):
                x = S.vcvt(S.vld(QKV[row, offset + (8 + j) * 64], "UNPK_B16"), "float32", mask, part=0)
                S.vsts(partial[8 + j], S.vcadd(S.vmul(x, x, mask), mask), scalar, "ONEPT_B32")
        S.mem_bar("VST_VLD")
        total = S.vdupv(S.vcadd(S.vld(partial[0], "NORM"), mask), mask)
        mean = S.vadds(S.vmuls(total, T.float32(1.0 / width), mask), T.float32(epsilon), mask)
        one = S.vdup(T.float32(1.0), "float32", mask)
        recip = S.alloc_var("float32")
        recip = S.vdiv(one, mean, mask)
        estimate = S.vsqrt(recip, mask)
        t = S.vmul(S.vmuls(mean, T.float32(-0.5), mask), estimate, mask)
        correction = S.alloc_var("float32")
        correction = S.vdup(T.float32(1.5), "float32", mask)
        S.vmula(correction, t, estimate, mask)
        refined = S.alloc_var("float32")
        refined = S.vmul(estimate, correction, mask)
        residual = S.alloc_var("float32")
        residual = S.vdup(T.float32(1.0), "float32", mask)
        S.vmula(residual, S.vmuls(mean, T.float32(-1.0), mask), recip, mask)
        S.vmula(recip, S.vmuls(refined, T.float32(-1.0), mask), refined, mask)
        S.vmula(residual, mean, recip, mask)
        step = S.vmul(residual, refined, mask)
        S.vmula(refined, step, S.vdup(T.float32(0.5), "float32", mask), mask)
        inf = T.reinterpret(T.uint32(0x7F800000), T.float32)
        inv = S.vsel(S.vdup(T.float32(0.0), "float32", mask), refined, S.vcmps(mean, inf, mask, op="eq"))
        inv = S.vsel(S.vdup(inf, "float32", mask), inv, S.vcmps(mean, T.float32(0.0), mask, op="eq"))
        for i in range(width // 64):
            x = S.vcvt(S.vld(QKV[row, offset + i * 64], "UNPK_B16"), "float32", mask, part=0)
            w = S.vcvt(S.vld(gamma[i * 64], "UNPK_B16"), "float32", mask, part=0)
            val = S.vmul(S.vmul(x, inv, mask), w, mask)
            S.vsts(out[row, i * 64], S.vcvt(val, "bfloat16", mask, part=0), mask, "PK_B32")


@T.macro
def _quantize_query(inp, codes, scales):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        half = S.pset(32, "PAT_VL32")
        scalar = S.pset(16, "PAT_VL1")
        hi = S.vcmps(S.vci(T.int32(0), "int32"), T.int32(32), mask, op="ge")
        zero = S.vdup(T.int32(0), "int32", mask)
        bias = S.vdup(T.int32(8), "int32", mask)
        peak_exp = S.vdup(T.int32(254), "int32", mask)
        invalid_exp = S.vdup(T.int32(255), "int32", mask)
        for g in range(Q_WIDTH // 64):
            x = S.vcvt(S.vld(inp[0, g * 64], "UNPK_B16"), "float32", mask, part=0)
            exponent = S.vand(S.vshrs(T.reinterpret(x, "int32x64"), 23, mask), invalid_exp, mask)
            # Native MX quantization encodes a block containing NaN or Inf as zero codes with scale 0xff.
            scales_by_lane = S.vsel(
                invalid_exp,
                S.vmax(S.vsub(exponent, bias, mask), zero, mask),
                S.vcmp(exponent, invalid_exp, mask, op="eq"),
            )
            e0 = S.vdupv(S.vcmax(scales_by_lane, half), mask)
            e1 = S.vdupv(S.vcmax(scales_by_lane, hi), mask)
            scale = S.vor(e0, S.vshls(e1, 8, mask), mask)  # codespell:ignore vor
            S.vsts(scales[0, g], T.reinterpret(scale, "int16x128"), scalar, "ONEPT_B16", extent=1)
            exp = S.vsel(e0, e1, half)
            mul = T.reinterpret(S.vshls(S.vsub(peak_exp, exp, mask), 23, mask), "float32x64")
            factor = T.reinterpret(
                S.vsel(zero, T.reinterpret(mul, "int32x64"), S.vcmp(exp, zero, mask, op="eq")), "float32x64"
            )
            z = S.vmins(S.vmaxs(S.vmul(x, factor, mask), T.float32(-448.0), mask), T.float32(448.0), mask)
            z = S.vsel(S.vdup(T.float32(0.0), "float32", mask), z, S.vcmp(exp, invalid_exp, mask, op="eq"))
            S.vsts(codes[0, g * 64], S.vcvt(z, "float8_e4m3fn", mask, sat=True), mask, "PK4_B32")


@T.macro
def _store_kv_codes(dst, start, values, scale, mask):
    x = S.vdiv(values, scale, mask, precision="ftz_true")
    clipped = S.vmins(S.vmaxs(x, T.float32(-448.0), mask), T.float32(448.0), mask)
    # Native block quant saturates infinities and converts 0/0 to a positive zero code.
    z = S.vsel(clipped, S.vdup(T.float32(0.0), "float32", mask), S.vcmp(x, x, mask, op="eq"))
    S.vsts(dst[start], S.vcvt(z, "float8_e4m3fn", mask), mask, "PK4_B32")


def _decode_norm(slot_dtype: str, q_eps: float, kv_eps: float, quantize_q: bool = False, *, rows_per_task: int = 1):
    dtype = T.bfloat16
    q_width, kv_width = Q_WIDTH, KV_WIDTH
    input_width = q_width + kv_width
    packed_bytes = PACKED_KV_BYTES
    word_bytes = torch.int32.itemsize
    block = KV_SCALE_GROUP
    words = kv_width // word_bytes
    scales = kv_width // block
    stride = packed_bytes // word_bytes

    @T.macro
    def process_row(
        src, dst, q_gamma, kv_gamma, packed, norm_kv, Slot, Norm, CacheRows, MX, SF, row, capacity, slot_count
    ):
        packed_codes = T.view(packed, (packed_bytes,), dtype=T.float8_e4m3fn)
        packed_scales = T.view(packed, (stride,), dtype=T.float32)
        # Scope the reductions to one row so their temporary buffers can share UB.
        for r in T.serial(src.shape[0]):
            _rms_norm(src, kv_gamma, r, norm_kv, kv_width, q_width, kv_eps)
            _rms_norm(src, q_gamma, r, dst, q_width, 0, q_eps)
            with T.SimdVF():
                mask = S.pset(32)
                scalar = S.pset(32, "PAT_VL1")
                fp8_max = S.vdup(T.float32(448.0), "float32", mask)
                for g in range(scales):
                    start = g * block
                    left = S.vcvt(S.vld(norm_kv[0, start], "UNPK_B16"), "float32", mask, part=0)
                    right = S.vcvt(S.vld(norm_kv[0, start + 64], "UNPK_B16"), "float32", mask, part=0)
                    peak = S.vdupv(S.vcmax(S.vmax(S.vabs(left, mask), S.vabs(right, mask), mask), mask), mask)
                    # Native writes the rounded FP32 quotient to the cache. A rounded reciprocal changes its bits.
                    scale = S.vdiv(peak, fp8_max, mask, precision="ftz_true")
                    S.vsts(packed_scales[words + g], scale, scalar, "ONEPT_B32", extent=1)
                    _store_kv_codes(packed_codes, start, left, scale, mask)
                    _store_kv_codes(packed_codes, start + 64, right, scale, mask)

            if row < slot_count:
                slot = Slot[row]
                if slot >= 0 and slot < capacity:
                    T.copy(packed, CacheRows[slot : slot + 1, :])
        if quantize_q:
            codes = T.alloc_shared((1, q_width), T.float8_e4m3fn)
            scales_out = T.alloc_shared((1, q_width // 64), T.uint16)
            _quantize_query(dst, codes, scales_out)
            T.copy(codes, MX[row : row + 1, :])
            T.copy(scales_out, SF[row : row + 1, :])
        T.copy(dst, Norm[row : row + 1, :])

    @T.macro
    def run(QKV, GQ, GK, Slot, Norm, CacheRows, MX, SF, rows, capacity, slot_count):
        with T.Kernel(T.ceildiv(rows, rows_per_task)) as group:
            src = T.alloc_shared((1, input_width), dtype)
            dst = T.alloc_shared((1, q_width), dtype)
            if rows_per_task == 1:
                T.copy(QKV[group : group + 1, :], src)
            q_gamma = T.alloc_shared((q_width,), dtype)
            kv_gamma = T.alloc_shared((kv_width,), dtype)
            packed = T.alloc_shared((1, stride), T.int32)
            norm_kv = T.alloc_shared((1, kv_width), dtype)
            T.copy(GQ, q_gamma)
            T.copy(GK, kv_gamma)
            if rows_per_task == 1:
                process_row(
                    src,
                    dst,
                    q_gamma,
                    kv_gamma,
                    packed,
                    norm_kv,
                    Slot,
                    Norm,
                    CacheRows,
                    MX,
                    SF,
                    group,
                    capacity,
                    slot_count,
                )
            else:
                first = group * rows_per_task
                for offset in T.serial(T.min(rows_per_task, rows - first)):
                    row = first + offset
                    T.copy(QKV[row : row + 1, :], src)
                    process_row(
                        src,
                        dst,
                        q_gamma,
                        kv_gamma,
                        packed,
                        norm_kv,
                        Slot,
                        Norm,
                        CacheRows,
                        MX,
                        SF,
                        row,
                        capacity,
                        slot_count,
                    )

    if quantize_q:

        @T.prim_func
        def main_mx(
            qkv: T.handle,
            GQ: T.Tensor((q_width,), dtype),
            GK: T.Tensor((kv_width,), dtype),
            slot: T.handle,
            norm: T.handle,
            cache_rows: T.handle,
            mx: T.handle,
            sf: T.handle,
            rows: T.int32,
            capacity: T.int32,
            slot_count: T.int32,
        ):
            QKV = T.match_buffer(qkv, (rows, input_width), dtype)
            Slot = T.match_buffer(slot, (slot_count,), slot_dtype)
            Norm = T.match_buffer(norm, (rows, q_width), dtype)
            CacheRows = T.match_buffer(cache_rows, (capacity, stride), T.int32)
            MX = T.match_buffer(mx, (rows, q_width), T.float8_e4m3fn)
            SF = T.match_buffer(sf, (rows, q_width // 64, 2), T.uint8)
            SF_words = T.view(SF, (rows, q_width // 64), dtype=T.uint16)
            run(QKV, GQ, GK, Slot, Norm, CacheRows, MX, SF_words, rows, capacity, slot_count)

        return main_mx

    else:

        @T.prim_func
        def main(
            qkv: T.handle,
            GQ: T.Tensor((q_width,), dtype),
            GK: T.Tensor((kv_width,), dtype),
            slot: T.handle,
            norm: T.handle,
            cache_rows: T.handle,
            rows: T.int32,
            capacity: T.int32,
            slot_count: T.int32,
        ):
            QKV = T.match_buffer(qkv, (rows, input_width), dtype)
            Slot = T.match_buffer(slot, (slot_count,), slot_dtype)
            Norm = T.match_buffer(norm, (rows, q_width), dtype)
            CacheRows = T.match_buffer(cache_rows, (capacity, stride), T.int32)
            run(QKV, GQ, GK, Slot, Norm, CacheRows, Norm, CacheRows, rows, capacity, slot_count)

    return main


def make_decode_norm(q_eps, kv_eps, quantize_q):
    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def decode_norm(slot_dtype, rows_per_task):
        return _decode_norm(slot_dtype, q_eps, kv_eps, quantize_q, rows_per_task=rows_per_task)

    return decode_norm
