# SPDX-License-Identifier: Apache-2.0
"""Shared BF16 to symmetric INT8 rounding for Qwen4 QSA keys and queries."""

from vllm.triton_utils import tl, triton


@triton.jit
def round_c8_symmetric(x, scale):
    # For BF16 inputs and |x/scale| <= 127, an approximate quotient
    # suffices to locate the nearest half-integer boundary.
    a = tl.abs(x)
    n = tl.div_rn(a, scale).to(tl.int32)
    half = n.to(tl.float32) + 0.5
    # Split the FP32 scale into 16+8 bits. Both products with half
    # (at most 8 significant bits) are exact. Near ties the two
    # subtractions are exact by Sterbenz's lemma.
    hi = (scale.to(tl.int32, bitcast=True) & -256).to(tl.float32, bitcast=True)
    residual = (a - half * hi) - half * (scale - hi)
    # FP32 division rounds to half within half an ulp. At 0.5 the
    # lower interval is shorter but both choices round to zero.
    exponent = half.to(tl.int32, bitcast=True) & 0x7F800000
    eps = (exponent - (24 << 23)).to(tl.float32, bitcast=True)
    tol = scale * eps
    up = tl.where((n & 1) == 0, residual > tol, residual >= -tol)
    mag = (n + up.to(tl.int32)).to(tl.float32)
    return tl.where(x < 0.0, -mag, mag)
