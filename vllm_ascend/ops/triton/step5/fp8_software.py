# SPDX-License-Identifier: Apache-2.0
"""Step5 E4M3FN stores on stacks without native Triton FP8 conversion.

These JIT helpers operate on NPU values and return the byte representation;
the public indexer and summary wrappers retain their existing output dtypes.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def encode_e4m3fn(value):
    """Encode with round-to-nearest-even, preserving signed zero.

    E4M3FN has three fraction bits, exponent bias 7, and a subnormal step
    of 2**-9. Values above the rounding boundary 464 and nonfinite inputs
    become NaNs; this preserves Step5's nonsaturating encoding contract.
    """
    value = value.to(tl.float32)
    bits = value.to(tl.int32, bitcast=True)
    absolute_bits = bits & 0x7FFFFFFF
    absolute = absolute_bits.to(tl.float32, bitcast=True)
    sign = (bits >> 24) & 0x80

    # Retain three of FP32's 23 fraction bits. Half an ULP minus one plus
    # the retained LSB implements ties-to-even, including exponent carry.
    DISCARDED_BITS: tl.constexpr = 23 - 3
    ROUNDING_BIAS: tl.constexpr = (1 << (DISCARDED_BITS - 1)) - 1
    EXPONENT_BIAS_DELTA: tl.constexpr = (127 - 7) << 3
    rounded = absolute_bits + ROUNDING_BIAS + ((absolute_bits >> DISCARDED_BITS) & 1)
    normal_code = (rounded >> DISCARDED_BITS) - EXPONENT_BIAS_DELTA

    scaled = absolute * 512.0
    floor_value = tl.floor(scaled)
    base = floor_value.to(tl.int32)
    fraction = scaled - floor_value
    increment = (fraction > 0.5) | ((fraction == 0.5) & ((base & 1) != 0))
    subnormal_code = base + increment.to(tl.int32)
    code = tl.where(absolute < 0.015625, subnormal_code, normal_code)
    # Exponent 15 / mantissa 7 is NaN; mantissa 6 is the finite maximum 448.
    code = tl.minimum(code, 0x7F)
    code = tl.where(absolute_bits >= 0x7F800000, 0x7F, code)
    return (sign | code).to(tl.uint8)


@triton.jit
def indexer_store_cast(value, INPUT_DTYPE: tl.constexpr, OUTPUT_DTYPE: tl.constexpr):
    """Preserve the eager indexer's input-dtype rounding before FP8 encoding."""
    rounded_input = value.to(INPUT_DTYPE)
    if tl.uint8 == OUTPUT_DTYPE:
        return encode_e4m3fn(rounded_input)
    return rounded_input.to(OUTPUT_DTYPE)
