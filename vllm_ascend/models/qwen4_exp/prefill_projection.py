# SPDX-License-Identifier: Apache-2.0
"""Stabilize unquantized GDN and PLE projections on short A3 producer chunks."""

from types import MethodType

import torch
import torch.nn.functional as F

# The BF16 GDN and PLE GEMMs change reduction order on short M. Pad only the
# input to this row-local projection. Other layers, KV slots and scheduler
# boundaries must continue to see exactly the original token count.
_MIN_ROWS = 2048


def _project(self, x, *args, **kwargs):
    original = self._prefill_original_forward
    if args or kwargs or x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self._prefill_input_width:
        return original(x, *args, **kwargs)
    rows = x.shape[0]
    if not 0 < rows < _MIN_ROWS:
        return original(x)
    result = original(F.pad(x, (0, 0, 0, _MIN_ROWS - rows)))
    if isinstance(result, tuple):
        output, bias = result
        return output[:rows], bias
    return result[:rows]


def install_prefill_projection(projection, *, ple=False):
    weight = getattr(projection, "weight", None)
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or weight.shape != ((10240, 2048) if ple else (2048, 4096))
        or getattr(projection, "bias", None) is not None
        or hasattr(projection, "_prefill_original_forward")
    ):
        return
    projection._prefill_input_width = weight.shape[1]
    projection._prefill_original_forward = projection.forward
    projection.forward = MethodType(_project, projection)
