# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"


import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

_INTRA_BLOCK = 4
_VECTOR_FLAG_STRIDE = 16
_KV_READY = 0
_PROB_READY = 3
_PROB_FREE = 5
_SCORE_READY = 7
_SCORE_FREE = 9
_KV_FREE = 11
_OUTPUT_READY = 14
_OUTPUT_FREE = 15


@T.macro
def _pipe_fence(event, index):
    T.ascend_set_flag(event, index)
    T.ascend_wait_flag(event, index)


@T.macro
def _notify_vectors(pipe, flag):
    # Intra-block notifications use separate flag IDs for the two Vector cores.
    T.ascend_cross_core_set_flag(_INTRA_BLOCK, pipe, flag)
    T.ascend_cross_core_set_flag(_INTRA_BLOCK, pipe, flag + _VECTOR_FLAG_STRIDE)


@T.macro
def _wait_vectors(pipe, flag):
    T.ascend_cross_core_wait_flag(_INTRA_BLOCK, pipe, flag)
    T.ascend_cross_core_wait_flag(_INTRA_BLOCK, pipe, flag + _VECTOR_FLAG_STRIDE)


@T.macro
def _copy_rows(dst, row, src, first):
    words = src.shape[1]
    records = T.StridedTensor((src.shape[0] - 3, 4, words), (words, words, 1), "float32", data=src.data)
    T.copy(records[first, :, :], dst[row : row + 4, :words])


@T.macro
def _unpack_rows(bits, packed, slots, dst, sid, start, masked, row_offset):
    with T.SimdVF():
        pf = S.pset(32, "PAT_ALL")
        pb = S.pset(8, "PAT_ALL")
        ph = S.pset(16, "PAT_ALL")
        zero = S.vdup(0.0, "float32")
        dst0 = S.make_ubuf_ptr(dst[0, 0], "bfloat16")
        dst1 = S.make_ubuf_ptr(dst[0, 128], "bfloat16")
        dst2 = S.make_ubuf_ptr(dst[0, 256], "bfloat16")
        dst3 = S.make_ubuf_ptr(dst[0, 384], "bfloat16")
        for r in T.serial(16):
            valid = pf
            if masked:
                valid = S.vcmps(S.vld(slots[start + sid * 16 + r], "BRC_B32"), 0, pf, op="ge")
            dst0 = S.vsstb(
                _dequant_group(bits, packed, row_offset + r, 0, valid, pf, pb, ph, zero, masked),
                dst0,
                (17 << 16) | 1,
                ph,
                update=True,
            )
            dst1 = S.vsstb(
                _dequant_group(bits, packed, row_offset + r, 1, valid, pf, pb, ph, zero, masked),
                dst1,
                (17 << 16) | 1,
                ph,
                update=True,
            )
            dst2 = S.vsstb(
                _dequant_group(bits, packed, row_offset + r, 2, valid, pf, pb, ph, zero, masked),
                dst2,
                (17 << 16) | 1,
                ph,
                update=True,
            )
            dst3 = S.vsstb(
                _dequant_group(bits, packed, row_offset + r, 3, valid, pf, pb, ph, zero, masked),
                dst3,
                (17 << 16) | 1,
                ph,
                update=True,
            )


@T.macro
def _dequant_group(bits, packed, row, g, valid, pf, pb, ph, zero, masked):
    factor = S.vld(packed[row, 128 + g], "BRC_B32")
    raw = T.reinterpret(S.vld(bits[row, g * 64], dist="UNPK_B16"), "float8_e4m3fnx256")
    a = S.vmul(S.vcvt(raw, "float32", pb, part=0), factor, pf)
    b = S.vmul(S.vcvt(raw, "float32", pb, part=1), factor, pf)
    if masked:
        a = S.vsel(a, zero, valid)
        b = S.vsel(b, zero, valid)
    low = T.reinterpret(S.vcvt(a, "bfloat16", ph, part=0), "uint16x128")
    high = T.reinterpret(S.vcvt(b, "bfloat16", ph, part=1), "uint16x128")
    return T.reinterpret(S.vor(low, high), "bfloat16x128")  # codespell:ignore vor


def _cached_slots(logical, columns, limit, page_count, width, page_table, zero, invalid, full):
    valid = S.vcmp(T.reinterpret(logical, "uint32x64"), limit, full, op="lt")
    valid = S.pand(valid, S.vcmps(columns, width, full, op="lt"), full)
    offsets = S.vsel(S.vshrs(logical, 7), zero, valid)
    pages = S.vgather2(page_table[0], T.reinterpret(offsets, "uint32x64"), full)
    valid = S.pand(valid, S.vcmps(T.reinterpret(pages, "uint32x64"), T.cast(page_count, "uint32"), full, op="lt"), full)
    slots = S.vadd(S.vshls(pages, 7), S.vand(logical, S.vdup(127, "int32")))
    return S.vsel(slots, invalid, valid)


@T.macro
def _load_qk(query, key, query_bank, key_bank, tile, panel, bank, columns, reload_query=False):
    T.ascend_wait_flag("M_MTE1", bank)
    if reload_query:
        T.copy(query[:, panel * 128 : (panel + 1) * 128], query_bank)
    T.copy(key[tile % 3, :columns, panel * 128 : (panel + 1) * 128], key_bank[:columns, :])
    T.ascend_set_flag("MTE1_M", bank)


@T.macro
def _qk_mma(query_bank, key_bank, scores, bank, columns, first):
    T.ascend_wait_flag("MTE1_M", bank)
    T.gemm(query_bank, key_bank[:columns, :], scores[:, :columns], transpose_B=True, clear_accum=first)
    T.ascend_set_flag("M_MTE1", bank)


@T.macro
def _qk(query, key, q0, q1, q2, q3, key0, key1, scores, keep_query, tile, columns):
    _load_qk(query, key, q0, key0, tile, 0, 0, columns)
    _load_qk(query, key, q1, key1, tile, 1, 1, columns, not keep_query)
    _qk_mma(q0, key0, scores, 0, columns, True)
    _load_qk(query, key, q2, key0, tile, 2, 0, columns)
    _qk_mma(q1, key1, scores, 1, columns, False)
    _load_qk(query, key, q3, key1, tile, 3, 1, columns)
    _qk_mma(q2, key0, scores, 0, columns, False)
    _qk_mma(q3, key1, scores, 1, columns, False)


@T.macro
def _load_value(key, bank_buf, tile, panel, bank, depth):
    T.ascend_wait_flag("M_MTE1", bank)
    T.copy(key[tile % 3, :depth, panel * 128 : (panel + 1) * 128], bank_buf[:, :depth], transpose=True)
    T.ascend_set_flag("MTE1_M", bank)


@T.macro
def _pv_mma(prob, value, product, bank, depth, first):
    T.ascend_wait_flag("MTE1_M", bank)
    T.gemm(prob[:, :depth], value[:, :depth], product, transpose_B=True, clear_accum=first)
    T.ascend_set_flag("M_MTE1", bank)
