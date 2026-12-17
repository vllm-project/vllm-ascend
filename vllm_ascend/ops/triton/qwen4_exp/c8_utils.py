# SPDX-License-Identifier: Apache-2.0
"""Shared BF16 to symmetric INT8 rounding for Qwen4 QSA keys and queries."""

from vllm.triton_utils import tl, triton


@triton.jit
def round_c8_symmetric(x, scale):
    inv = tl.div_rn(1.0, scale)
    # Bias only the locator toward zero by at most 0.25 codes. This keeps
    # ties in the same interval and avoids 127.5 * scale overflowing at
    # BF16 max. Use the unmodified reciprocal for the actual correction.
    locator = inv * (126.75 / 127.0)
    half = tl.floor(x * locator) + 0.5
    # Products of a half step with the 16- and 8-bit parts are exact.
    # Near a tie, rescale the small residual before rounding to even.
    hi = (scale.to(tl.int32, bitcast=True) & -256).to(tl.float32, bitcast=True)
    residual = (x - half * hi) - half * (scale - hi)
    return tl.extra.cann.libdevice.nearbyint(half + residual * inv)
