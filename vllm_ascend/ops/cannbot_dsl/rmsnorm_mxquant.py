# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One GM read per input row. The BF16 result feeds both GM and the MX encoder."""

import cannbot_dsl as dsl
from cannbot_dsl import Tensor, TensorSpec, dtypes, host, mem_copy
from cannbot_dsl.lang.kernel import kernel
from cannbot_dsl.lang.vf import vf
from cannbot_dsl.ops import reg
from cannbot_dsl.tensor import tile_slice

from .simd import load32, narrow, quantize, ub


@kernel
def rmsnorm_mxquant(x: Tensor, weight: Tensor, eps: dtypes.float32, y: Tensor, q: Tensor, scales: Tensor):
    width = x.shape[1]
    source = ub(dtypes.bfloat16, width)
    gamma = ub(dtypes.bfloat16, width)
    result = ub(dtypes.bfloat16, width)
    mem_copy(gamma, weight)
    for row in dsl.range(dsl.get_block_idx(), x.shape[0], dsl.get_block_num()):
        mem_copy(source.view(1, width), tile_slice(x, (1, width), (row, 0)))
        with vf(mode="simd"):
            full = reg.create_mask("all", elem_bits=32)
            m16 = reg.create_mask("all", elem_bits=16)
            acc = reg.vdups(0.0, dtypes.float32, mask=full)
            # Static width, no scalar reduction or GM scratch.
            for i in range(width // 64):
                value = load32(source, i * 64, m16)
                acc = reg.vadd(acc, reg.vmul(value, value, mask=full), mask=full)
            total = reg.vdup(reg.vreduce_sum(acc, mask=full), mask=full)
            count = reg.vdups(width * 1.0, dtypes.float32, mask=full)
            mean = reg.vdiv(total, count, mask=full, precision_mode=True)
            rms = reg.vsqrt(reg.vadds(mean, eps, mask=full), mask=full)
            inv = reg.vdiv(reg.vdups(1.0, dtypes.float32, mask=full), rms, mask=full, precision_mode=True)
            for j in dsl.range(0, width // 64, 1):
                value = reg.vmul(load32(source, j * 64, m16), inv, mask=full)
                out = narrow(reg.vmul(value, load32(gamma, j * 64, m16), mask=full), full)
                reg.vstore_pack(result, j * 64, out, full, pack_mode=reg.PackMode.B32_TO_B16)
        mem_copy(tile_slice(y, (1, width), (row, 0)), result.view(1, width))
        quantize(result, q, scales.view(x.shape[0], width // 32), row, width)


@host
def _run(x: Tensor, weight: Tensor, eps: dtypes.float32, y: Tensor, q: Tensor, scales: Tensor):
    rmsnorm_mxquant[min(x.shape[0], 16)](x, weight, eps, y, q, scales)


def compile_op(op, width):
    tokens = dsl.Dim("tokens", min=1)
    bf = TensorSpec((tokens, width), dtypes.bfloat16)
    return dsl.compile(
        _run,
        bf,
        TensorSpec((width,), dtypes.bfloat16),
        dtypes.float32,
        bf,
        TensorSpec((tokens, width), dtypes.float8_e4m3fn),
        TensorSpec((tokens, width // 64, 2), dtypes.uint8),
    )
