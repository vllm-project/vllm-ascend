# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A5 BF16 KV RMSNorm followed by interleaved forward RoPE on lanes 448:512."""

import cannbot_dsl as dsl
from cannbot_dsl import Tensor, TensorSpec, dtypes, host, mem_copy
from cannbot_dsl.lang.jit import jit
from cannbot_dsl.lang.kernel import kernel
from cannbot_dsl.lang.vf import vf
from cannbot_dsl.ops import reg
from cannbot_dsl.tensor import tile_slice

from .simd import load32, narrow, rounded, ub


@jit
def _rotate(pe, scratch, cosine, sine, full):
    # Deinterleave reads two FP32 registers. Duplicate the row to keep both
    # halves initialized, then use only the low half of the interleave.
    reg.vstore(scratch, 0, pe, full)
    reg.vstore(scratch, 64, pe, full)
    reg.vmem_bar(mode="vst_vld")
    even, odd = reg.vload_deinterleave(scratch, 0)
    neg_odd = reg.vmul(odd, reg.vdups(-1.0, dtypes.float32, mask=full), mask=full)
    rot, _ = reg.vinterleave(neg_odd, even)
    direct = reg.vmul(pe, reg.vload(cosine, 0), mask=full)
    cross = reg.vmul(rot, reg.vload(sine, 0), mask=full)
    return reg.vadd(direct, cross, mask=full)


@jit
def _row(source, gamma, cosine, sine, eps, scratch, result):
    with vf(mode="simd"):
        full = reg.create_mask("all", elem_bits=32)
        m16 = reg.create_mask("all", elem_bits=16)
        acc = reg.vdups(0.0, dtypes.float32, mask=full)
        for i in range(8):
            x = load32(source, i * 64, m16)
            acc = reg.vadd(acc, reg.vmul(x, x, mask=full), mask=full)
        total = reg.vdup(reg.vreduce_sum(acc, mask=full), mask=full)
        mean = reg.vdiv(total, reg.vdups(512.0, dtypes.float32, mask=full), mask=full, precision_mode=True)
        rms = reg.vsqrt(reg.vadds(mean, eps, mask=full), mask=full)
        inv = reg.vdiv(reg.vdups(1.0, dtypes.float32, mask=full), rms, mask=full, precision_mode=True)
        for j in dsl.range(0, 7, 1):
            value = reg.vmul(load32(source, j * 64, m16), inv, mask=full)
            out = narrow(reg.vmul(value, load32(gamma, j * 64, m16), mask=full), full)
            reg.vstore_pack(result, j * 64, out, full, pack_mode=reg.PackMode.B32_TO_B16)
        tail = reg.vmul(load32(source, 448, m16), inv, mask=full)
        pe = rounded(reg.vmul(tail, load32(gamma, 448, m16), mask=full), full, m16)
        rotated = _rotate(pe, scratch, cosine, sine, full)
        reg.vstore_pack(result, 448, narrow(rotated, full), full, pack_mode=reg.PackMode.B32_TO_B16)


@kernel
def kv_norm_partial_rope(x: Tensor, weight: Tensor, cos: Tensor, sin: Tensor, eps: dtypes.float32, y: Tensor):
    source = ub(dtypes.bfloat16, 512)
    gamma = ub(dtypes.bfloat16, 512)
    result = ub(dtypes.bfloat16, 512)
    cosine = ub(dtypes.float32, 64)
    sine = ub(dtypes.float32, 64)
    scratch = ub(dtypes.float32, 128)
    mem_copy(gamma, weight)
    for row in dsl.range(dsl.get_block_idx(), x.shape[0], dsl.get_block_num()):
        mem_copy(source.view(1, 512), tile_slice(x, (1, 512), (row, 0)))
        mem_copy(cosine.view(1, 64), tile_slice(cos, (1, 64), (row, 0)))
        mem_copy(sine.view(1, 64), tile_slice(sin, (1, 64), (row, 0)))
        _row(source, gamma, cosine, sine, eps, scratch, result)
        mem_copy(tile_slice(y, (1, 512), (row, 0)), result.view(1, 512))


@host
def _run(x: Tensor, weight: Tensor, cos: Tensor, sin: Tensor, eps: dtypes.float32, y: Tensor):
    kv_norm_partial_rope[min(x.shape[0], 16)](x, weight, cos, sin, eps, y)


def compile_op(op, width):
    if width != 512:
        raise ValueError(width)
    tokens = dsl.Dim("tokens", min=1)
    bf = TensorSpec((tokens, width), dtypes.bfloat16)
    rope = TensorSpec((tokens, 64), dtypes.float32)
    return dsl.compile(_run, bf, TensorSpec((width,), dtypes.bfloat16), rope, rope, dtypes.float32, bf)
