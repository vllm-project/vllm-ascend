# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A5 delayed mHC. Only the materialized residual and final activations leave UB."""

import cannbot_dsl as dsl
from cannbot_dsl import Tensor, TensorSpec, dtypes, host, mem_copy
from cannbot_dsl.lang.jit import jit
from cannbot_dsl.lang.kernel import kernel
from cannbot_dsl.lang.vf import vf
from cannbot_dsl.ops import reg
from cannbot_dsl.tensor import tile_slice

from .simd import load32, narrow, quantize, ub


@jit
def _coefficient(values, index, full):
    # Select one lane from an aligned load. The short mix rows are padded
    # in UB only, so no broadcast ever reads the following GM row.
    lane = reg.veqs(reg.varange(0, dtypes.uint32), index, mask=full)
    # Select before reduction: even NaNs in the UB padding become literal zero.
    isolated = reg.vselect(values, reg.vdups(0.0, dtypes.float32, mask=full), cond_mask=lane)
    return reg.vdup(reg.vreduce_sum(isolated, mask=full), mask=full)


# The offline gate compares every residual bit before publishing, including
# on providers that only expose separate vector multiply and add operations.
if hasattr(reg, "vmla"):

    @jit
    def _madd(acc, x, w, full):
        return reg.vmla(acc, x, w, mask=full)
else:

    @jit
    def _madd(acc, x, w, full):
        return reg.vadd(acc, reg.vmul(x, w, mask=full), mask=full)


@jit
def _combine(x, r0, r1, r2, r3, post, comb, j, full):
    # arch35 hc_post_bfloat16.h DoMulAndAdd uses 0,3,1,2,x in this order.
    acc = reg.vmul(r0, _coefficient(comb, j, full), mask=full)
    acc = _madd(acc, r3, _coefficient(comb, 12 + j, full), full)
    acc = _madd(acc, r1, _coefficient(comb, 4 + j, full), full)
    acc = _madd(acc, r2, _coefficient(comb, 8 + j, full), full)
    return _madd(acc, x, _coefficient(post, 4 + j, full), full)


@jit
def _post_tile(x, old, new, controls, matrix, source, block):
    with vf(mode="simd"):
        full = reg.create_mask("all", elem_bits=32)
        m16 = reg.create_mask("all", elem_bits=16)
        # Load only the low byte. A select (not NaN * 0) drops unwritten MC2 rows.
        mixes = reg.vreinterpret(reg.vload(controls, 0), dtypes.float32)
        comb = reg.vload(matrix, 0)
        word = reg.vreinterpret(reg.vload(controls, 32), dtypes.uint32)
        bit = reg.vbitwise_and(reg.vdup(word, mask=full), reg.vdups(1, dtypes.uint32, mask=full), mask=full)
        skip = reg.veqs(bit, 0, mask=full)
        zero = reg.vdups(0.0, dtypes.float32, mask=full)
        for i in dsl.range(0, 8, 1):
            off = i * 64
            value = reg.vselect(zero, load32(x, off, m16), cond_mask=skip)
            r0 = load32(old, off, m16)
            r1 = load32(old, off + 512, m16)
            r2 = load32(old, off + 1024, m16)
            r3 = load32(old, off + 1536, m16)
            collapsed = reg.vdups(0.0, dtypes.float32, mask=full)
            for j in range(4):
                updated = narrow(_combine(value, r0, r1, r2, r3, mixes, comb, j, full), full)
                reg.vstore_pack(new, j * 512 + off, updated, full, pack_mode=reg.PackMode.B32_TO_B16)
                # hc_pre_m_split_core_premix_arch35.h uses separate Mul and Add.
                rounded = reg.vcast(updated, dtypes.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)
                term = reg.vmul(rounded, _coefficient(mixes, j, full), mask=full)
                collapsed = reg.vadd(collapsed, term, mask=full)
            reg.vstore_pack(source, block * 512 + off, narrow(collapsed, full), full, pack_mode=reg.PackMode.B32_TO_B16)


@jit
def _normalize(source, gamma, eps, result):
    with vf(mode="simd"):
        full = reg.create_mask("all", elem_bits=32)
        m16 = reg.create_mask("all", elem_bits=16)
        acc = reg.vdups(0.0, dtypes.float32, mask=full)
        for i in range(80):
            value = load32(source, i * 64, m16)
            acc = reg.vadd(acc, reg.vmul(value, value, mask=full), mask=full)
        total = reg.vdup(reg.vreduce_sum(acc, mask=full), mask=full)
        mean = reg.vdiv(total, reg.vdups(5120.0, dtypes.float32, mask=full), mask=full, precision_mode=True)
        rms = reg.vsqrt(reg.vadds(mean, eps, mask=full), mask=full)
        inv = reg.vdiv(reg.vdups(1.0, dtypes.float32, mask=full), rms, mask=full, precision_mode=True)
        for j in dsl.range(0, 80, 1):
            value = reg.vmul(load32(source, j * 64, m16), inv, mask=full)
            out = narrow(reg.vmul(value, load32(gamma, j * 64, m16), mask=full), full)
            reg.vstore_pack(result, j * 64, out, full, pack_mode=reg.PackMode.B32_TO_B16)


@kernel
def hc_post_collapse_rmsnorm_mxquant(
    x: Tensor,
    residual: Tensor,
    controls: Tensor,
    comb: Tensor,
    weight: Tensor,
    eps: dtypes.float32,
    updated: Tensor,
    y: Tensor,
    q: Tensor,
    scales: Tensor,
):
    n = x.shape[0]
    gamma = ub(dtypes.bfloat16, 5120)
    source = ub(dtypes.bfloat16, 5120)
    result = ub(dtypes.bfloat16, 5120)
    tile = ub(dtypes.bfloat16, 512)
    old = ub(dtypes.bfloat16, 2048)
    new = ub(dtypes.bfloat16, 2048)
    # Guard both 256-byte register loads at byte offsets 0 and 32.
    packed = ub(dtypes.uint8, 288)
    matrix = ub(dtypes.float32, 64)
    mem_copy(gamma, weight)
    for row in dsl.range(dsl.get_block_idx(), n, dsl.get_block_num()):
        mem_copy(packed[0:64,].view(1, 64), tile_slice(controls, (1, 64), (row, 0)))
        mem_copy(matrix[0:16,].view(1, 16), tile_slice(comb.view(n, 16), (1, 16), (row, 0)))
        for block in dsl.range(0, 10, 1):
            mem_copy(tile.view(1, 1, 512), tile_slice(x.view(n, 10, 512), (1, 1, 512), (row, block, 0)))
            for j in range(4):
                mem_copy(
                    old[j * 512 : (j + 1) * 512,].view(1, 1, 1, 512),
                    tile_slice(residual.view(n, 4, 10, 512), (1, 1, 1, 512), (row, j, block, 0)),
                )
            _post_tile(tile, old, new, packed, matrix, source, block)
            for j in range(4):
                mem_copy(
                    tile_slice(updated.view(n, 4, 10, 512), (1, 1, 1, 512), (row, j, block, 0)),
                    new[j * 512 : (j + 1) * 512,].view(1, 1, 1, 512),
                )
        _normalize(source, gamma, eps, result)
        mem_copy(tile_slice(y, (1, 5120), (row, 0)), result.view(1, 5120))
        quantize(result, q, scales.view(n, 160), row, 5120)


@host
def _run(
    x: Tensor,
    residual: Tensor,
    controls: Tensor,
    comb: Tensor,
    weight: Tensor,
    eps: dtypes.float32,
    updated: Tensor,
    y: Tensor,
    q: Tensor,
    scales: Tensor,
):
    hc_post_collapse_rmsnorm_mxquant[min(x.shape[0], 16)](
        x, residual, controls, comb, weight, eps, updated, y, q, scales
    )


def compile_op(op, width):
    tokens = dsl.Dim("tokens", min=1)
    bf = TensorSpec((tokens, width), dtypes.bfloat16)
    residual = TensorSpec((tokens, 4, width), dtypes.bfloat16)
    return dsl.compile(
        _run,
        bf,
        residual,
        TensorSpec((tokens, 64), dtypes.uint8),
        TensorSpec((tokens, 4, 4), dtypes.float32),
        TensorSpec((width,), dtypes.bfloat16),
        dtypes.float32,
        residual,
        bf,
        TensorSpec((tokens, width), dtypes.float8_e4m3fn),
        TensorSpec((tokens, width // 64, 2), dtypes.uint8),
    )
