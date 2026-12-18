# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stabilize small BF16 projections using a common GEMM row count."""

from types import MethodType

import torch
import torch.nn.functional as F

SMALL_ROWS = 16


def projection_input(x):
    assert x.ndim == 2 and x.dtype == torch.bfloat16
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
        assert pertoken_scale is None and bias is None
        value, rows = projection_input(x)
        return native(value, pertoken_scale, bias)[:rows]

    return matmul


def install(layer):
    shared = layer.mlp.shared_experts.gate_up_proj
    impl = layer.self_attn.dsa_attn.dsa_attn.impl
    cv = impl.cv_wkv
    assert shared.bias is None and not shared.gather_output
    assert not cv._has_communication
    assert not cv._is_w8a8_dynamic and not cv._is_mxfp8_dynamic
    assert shared.weight.dtype == cv.weight.dtype == torch.bfloat16
    pad_projection(shared)
    cv.matmul = cv_matmul(cv.matmul)

    if impl.compress_ratio == 4:
        indexer = impl.indexer.weights_proj
        assert indexer.bias is None and indexer.weight.dtype == torch.bfloat16
        pad_projection(indexer)
