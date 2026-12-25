# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stabilize small BF16 projections using a common GEMM row count."""

from types import MethodType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .model import DeepseekV4DecoderLayer

SMALL_ROWS = 16


def projection_input(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad small projections and retain the logical row count."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("Vision projection requires a 2D BF16 input")
    rows = x.shape[0]
    if 0 < rows < SMALL_ROWS:
        x = F.pad(x, (0, 0, 0, SMALL_ROWS - rows))
    return x, rows


def pad_projection(module):
    native = module.forward

    def forward(self, x):
        value, rows = projection_input(x)
        output = native(value)
        if isinstance(output, tuple):  # Shared gate-up also returns a bias.
            projected, bias = output
            return projected[:rows], bias
        return output[:rows]

    module.forward = MethodType(forward, module)


def cv_matmul(native):
    def matmul(x, pertoken_scale=None, bias=None):
        if pertoken_scale is not None or bias is not None:
            raise ValueError("Vision CV projection does not support per-token scales or bias")
        value, rows = projection_input(x)
        return native(value, pertoken_scale, bias)[:rows]

    return matmul


def install(layer: "DeepseekV4DecoderLayer") -> None:
    """Wrap the layer's shared, CV and optional C4 indexer projections in place."""
    shared = layer.mlp.shared_experts.gate_up_proj
    impl = layer.self_attn.dsa_attn.dsa_attn.impl
    cv = impl.cv_wkv
    if shared.bias is not None or shared.gather_output:
        raise ValueError("Vision shared projection requires local outputs without bias")
    if cv._has_communication or cv._is_w8a8_dynamic or cv._is_mxfp8_dynamic:
        raise ValueError("Vision CV projection requires local, unquantized matmul")
    if shared.weight.dtype != torch.bfloat16 or cv.weight.dtype != torch.bfloat16:
        raise ValueError("Vision shared and CV projections require BF16 weights")
    pad_projection(shared)
    cv.matmul = cv_matmul(cv.matmul)

    if impl.compress_ratio == 4:
        indexer = impl.indexer.weights_proj
        if indexer.bias is not None or indexer.weight.dtype != torch.bfloat16:
            raise ValueError("Vision indexer requires BF16 weights without bias")
        pad_projection(indexer)
