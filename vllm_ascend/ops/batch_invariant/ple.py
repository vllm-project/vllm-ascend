# SPDX-License-Identifier: Apache-2.0
"""Token-local PLE gating with a fixed last-dimension reduction."""

import math

import torch


def ple_gate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps):
    """Materialize the BF16 boundaries of the upstream per-stream gate."""
    width = value.shape[-1]
    dtype = hidden.dtype

    def normalize(x, weight):
        grouped = x.unflatten(-1, (-1, width)).float()
        variance = torch.sum(grouped.square(), dim=-1, keepdim=True) / width
        normalized = (grouped * torch.rsqrt(variance + eps)).flatten(-2)
        return (normalized * (1.0 + weight.float())).to(dtype)

    k = normalize(key, norm_key_w)
    q = normalize(hidden, norm_query_w)
    products = (k * q).unflatten(-1, (-1, width))
    dot = torch.sum(products.float(), dim=-1, keepdim=True).to(dtype)
    score = (dot.float() / math.sqrt(width)).to(dtype)
    magnitude = score.float().abs().clamp_min(1e-6).sqrt().to(dtype)
    gate = torch.sigmoid((score.sign() * magnitude).float()).to(dtype)
    gated = (gate * value.unsqueeze(-2)).flatten(-2)
    return gated, normalize(gated, norm_conv_w)
