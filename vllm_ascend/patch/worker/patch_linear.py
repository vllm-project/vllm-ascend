# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from functools import wraps

import torch
from vllm.model_executor.layers import linear

from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def _wrap_apply_flattened(original):
    @wraps(original)
    def apply_flattened(fn, x):
        if isinstance(x, PreparedLinearInput) or (
            isinstance(x, tuple) and len(x) == 2 and all(isinstance(value, torch.Tensor) for value in x)
        ):
            # These payloads are already prepared for the quantization kernel.
            # Flattening their packed data/scales would change that contract.
            return fn(x)
        return original(fn, x)

    return apply_flattened


# Older supported cores pass the input straight to the quantization method.
if hasattr(linear, "apply_flattened"):
    linear.apply_flattened = _wrap_apply_flattened(linear.apply_flattened)
