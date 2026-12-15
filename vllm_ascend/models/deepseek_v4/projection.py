# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stabilize small BF16 projections using a common GEMM row count."""

from types import MethodType

SMALL_ROWS = 16


def projection_input(x):
    import torch
    import torch.nn.functional as functional

    assert x.ndim == 2 and x.dtype == torch.bfloat16
    rows = x.shape[0]
    if 0 < rows < SMALL_ROWS:
        x = functional.pad(x, (0, 0, 0, SMALL_ROWS - rows))
    return x, rows


def shared_forward(native):
    def forward(module, x):
        value, rows = projection_input(x)
        output, bias = native(value)
        return output[:rows], bias

    return forward


def cv_matmul(native):
    def matmul(x, pertoken_scale=None, bias=None):
        assert pertoken_scale is None and bias is None
        value, rows = projection_input(x)
        return native(value, pertoken_scale, bias)[:rows]

    return matmul


def weights_forward(native):
    def forward(module, x):
        value, rows = projection_input(x)
        return native(value)[:rows]

    return forward


def install(layer):
    import torch

    shared = layer.mlp.shared_experts.gate_up_proj
    impl = layer.self_attn.dsa_attn.dsa_attn.impl
    cv = impl.cv_wkv
    assert shared.bias is None and not shared.gather_output
    assert not cv._has_communication
    assert not cv._is_w8a8_dynamic and not cv._is_mxfp8_dynamic
    assert shared.weight.dtype == cv.weight.dtype == torch.bfloat16
    shared.forward = MethodType(shared_forward(shared.forward), shared)
    cv.matmul = cv_matmul(cv.matmul)

    if impl.compress_ratio == 4:
        indexer = impl.indexer.weights_proj
        assert indexer.bias is None and indexer.weight.dtype == torch.bfloat16
        indexer.forward = MethodType(weights_forward(indexer.forward), indexer)
