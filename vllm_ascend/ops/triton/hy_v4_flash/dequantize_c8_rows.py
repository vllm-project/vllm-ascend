# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly dequantize c8 rows."""

import torch

_LATENT, _ROPE_BYTES, _SCALE_BYTES = 512, 128, 16


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((_LATENT, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(torch.float8_e4m3fn).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)
