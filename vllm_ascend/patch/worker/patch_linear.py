# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from functools import wraps

from vllm.model_executor.layers import linear

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

_upstream_apply_flattened = getattr(linear, "apply_flattened", None)

if _upstream_apply_flattened is not None:

    @wraps(_upstream_apply_flattened)
    def _apply_flattened(fn, x):
        if isinstance(x, (PreparedLinearInput, tuple)):
            # The quantization scheme owns the layout of both data and scales.
            return fn(x)
        return _upstream_apply_flattened(fn, x)

    linear.apply_flattened = _apply_flattened
