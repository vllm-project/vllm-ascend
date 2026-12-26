# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One gate/up row per AIV, with optional UB-local MXFP8 epilogue."""

import cannbot_dsl as dsl
from cannbot_dsl import Tensor, TensorSpec, dtypes, host, mem_copy
from cannbot_dsl.lang.jit import jit
from cannbot_dsl.lang.kernel import kernel
from cannbot_dsl.lang.vf import vf
from cannbot_dsl.ops import reg
from cannbot_dsl.tensor import tile_slice

from .simd import load32, narrow, quantize, rounded, ub


@jit
def _activate(x, row, width, limit, alpha, beta):
    inputs = ub(dtypes.bfloat16, 2 * width)
    result = ub(dtypes.bfloat16, width)
    mem_copy(inputs.view(1, 2 * width), tile_slice(x, (1, 2 * width), (row, 0)))
    with vf(mode="simd"):
        full = reg.create_mask("all", elem_bits=32)
        m16 = reg.create_mask("all", elem_bits=16)
        one = reg.vdups(1.0, dtypes.float32, mask=full)
        for i in dsl.range(0, width // 64, 1):
            gate = reg.vmins(load32(inputs, i * 64, m16), limit, mask=full)
            up = reg.vmaxs(load32(inputs, width + i * 64, m16), -limit, mask=full)
            up = reg.vmins(up, limit, mask=full)
            gate = rounded(gate, full, m16)
            up = rounded(up, full, m16)
            z = rounded(reg.vmuls(gate, -alpha, mask=full), full, m16)
            denom = reg.vadds(reg.vexp(z, mask=full), 1.0, mask=full)
            sigmoid = rounded(reg.vdiv(one, denom, mask=full, precision_mode=False), full, m16)
            left = rounded(reg.vmul(gate, sigmoid, mask=full), full, m16)
            right = rounded(reg.vadds(up, beta, mask=full), full, m16)
            y = narrow(reg.vmul(left, right, mask=full), full)
            reg.vstore_pack(result, i * 64, y, full, pack_mode=reg.PackMode.B32_TO_B16)
    return result


@kernel
def clipped_swiglu_bf16(x: Tensor, limit: dtypes.float32, alpha: dtypes.float32, beta: dtypes.float32, y: Tensor):
    width = x.shape[1] // 2
    for row in dsl.range(dsl.get_block_idx(), x.shape[0], dsl.get_block_num()):
        result = _activate(x, row, width, limit, alpha, beta)
        mem_copy(tile_slice(y, (1, width), (row, 0)), result.view(1, width))


@kernel
def clipped_swiglu_mxquant(
    x: Tensor, limit: dtypes.float32, alpha: dtypes.float32, beta: dtypes.float32, q: Tensor, scales: Tensor
):
    width = x.shape[1] // 2
    for row in dsl.range(dsl.get_block_idx(), x.shape[0], dsl.get_block_num()):
        result = _activate(x, row, width, limit, alpha, beta)
        quantize(result, q, scales.view(x.shape[0], width // 32), row, width)


@host
def _bf16(x: Tensor, limit: dtypes.float32, alpha: dtypes.float32, beta: dtypes.float32, y: Tensor):
    clipped_swiglu_bf16[min(x.shape[0], 8)](x, limit, alpha, beta, y)


@host
def _mx(x: Tensor, limit: dtypes.float32, alpha: dtypes.float32, beta: dtypes.float32, q: Tensor, scales: Tensor):
    clipped_swiglu_mxquant[min(x.shape[0], 8)](x, limit, alpha, beta, q, scales)


def compile_op(op, width):
    tokens = dsl.Dim("tokens", min=1)
    inputs = (TensorSpec((tokens, 2 * width), dtypes.bfloat16), dtypes.float32, dtypes.float32, dtypes.float32)
    if op == "clipped_swiglu_bf16":
        return dsl.compile(_bf16, *inputs, TensorSpec((tokens, width), dtypes.bfloat16))
    return dsl.compile(
        _mx,
        *inputs,
        TensorSpec((tokens, width), dtypes.float8_e4m3fn),
        TensorSpec((tokens, width // 64, 2), dtypes.uint8),
    )
