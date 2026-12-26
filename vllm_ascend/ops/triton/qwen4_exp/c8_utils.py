# SPDX-License-Identifier: Apache-2.0
"""Shared BF16 to symmetric INT8 rounding for Qwen4 QSA keys and queries."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


def get_qsa_vectorcore_num() -> int:
    """Return the active NPU vector-core count, initializing Triton device properties on demand."""
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit
def round_c8_symmetric(x, scale):
    """Round finite BF16 values promoted to FP32 using a positive FP32 C8 scale.

    Return integral FP32 values. Callers clamp and cast to symmetric INT8.
    """
    QUANT_MAX: tl.constexpr = 127.0
    LOCATOR_MARGIN: tl.constexpr = 0.25
    # Keep the leading 16 of 24 significand bits so multiplying by a
    # half-step (at most 8 significant bits) is exact in FP32.
    SCALE_HI_MASK: tl.constexpr = -(1 << 8)
    inv = tl.div_rn(1.0, scale)
    # Bias only the locator toward zero by at most 0.25 codes. This keeps
    # ties in the same interval and avoids 127.5 * scale overflowing at
    # BF16 max. Use the unmodified reciprocal for the actual correction.
    locator = inv * ((QUANT_MAX - LOCATOR_MARGIN) / QUANT_MAX)
    half = tl.floor(x * locator) + 0.5
    # Near a tie, rescale the small residual before rounding to even.
    hi = (scale.to(tl.int32, bitcast=True) & SCALE_HI_MASK).to(tl.float32, bitcast=True)
    residual = (x - half * hi) - half * (scale - hi)
    return tl.extra.cann.libdevice.nearbyint(half + residual * inv)
