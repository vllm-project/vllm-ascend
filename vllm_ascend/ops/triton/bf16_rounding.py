# SPDX-License-Identifier: Apache-2.0
"""Explicit BF16 RNE materialization represented as an FP32 value.

The integer round prevents backend cast/add contraction from removing a required
BF16 intermediate. Infinity sign and NaN classification are preserved.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def round_bf16_rne_fp32(value):
    bits = value.to(tl.uint32, bitcast=True)
    bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + bias) & 0xFFFF0000
    special = (bits & 0x7F800000) == 0x7F800000
    nan = (bits & 0x007FFFFF) != 0
    special_bits = (bits & 0xFFFF0000) | tl.where(nan, 0x00400000, 0)
    result = tl.where(special, special_bits, rounded).to(tl.uint32)
    return result.to(tl.float32, bitcast=True)
