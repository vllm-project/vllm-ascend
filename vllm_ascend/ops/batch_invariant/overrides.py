# SPDX-License-Identifier: Apache-2.0
"""Select operator overrides before importing their batch-invariant kernels."""

from functools import wraps
from importlib import import_module

from vllm_ascend.batch_invariant import batch_invariant_enabled


def override_gbsa(native):
    """Choose the unquantized packed implementation once when importing QSA."""
    if not batch_invariant_enabled():
        return native

    packed = import_module("vllm_ascend.ops.batch_invariant.gbsa").batch_invariant_gbsa

    @wraps(native)
    def dispatch(*args, **kwargs):
        # Quantization scales refer to physical KV pages. Keep all validation
        # and dispatch for quantized layouts with the original operator.
        if any(kwargs.get(name) is not None for name in ("q_scale", "k_scale", "v_scale", "p_scale")):
            return native(*args, **kwargs)
        return packed(*args, **kwargs)

    return dispatch
