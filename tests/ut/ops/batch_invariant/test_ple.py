# SPDX-License-Identifier: Apache-2.0
"""The same PLE gate must see the same reductions across different packed batches."""

import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.batch_invariant.ple import ple_gate


@pytest.mark.parametrize("rows", [1, 24, 33])
@pytest.mark.parametrize("width", [32, 2048])
def test_ple_gate_interleaved_projection_and_batch_order(rows, width):
    rng = torch.Generator().manual_seed(26956)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    streams = 4
    hidden_dim = width * streams
    hidden = tensor(rows, hidden_dim)
    projection = tensor(rows, hidden_dim + width)
    weights = [tensor(hidden_dim) for _ in range(3)]
    eps = 1e-6

    def run(x, kv):
        key, value = kv.split([hidden_dim, width], dim=-1)
        return ple_gate(key, value, x, *weights, eps)

    gated, normed = run(hidden, projection)
    order = torch.arange(rows).flip(0).repeat(3)
    mixed = run(hidden[order], projection[order])
    for expected, actual in zip((gated, normed), mixed):
        assert torch.equal(actual.view(torch.int16), expected[order].view(torch.int16))

    def norm(x, w):
        parts = x.float().reshape(rows, streams, width)
        inv_rms = torch.rsqrt(parts.square().mean(-1, keepdim=True) + eps)
        return ((parts * inv_rms).flatten(1) * (1 + w.float())).bfloat16()

    key, value = projection.split([hidden_dim, width], dim=-1)
    prod = norm(key, weights[0]) * norm(hidden, weights[1])
    dot = prod.float().reshape(rows, streams, width).sum(-1).bfloat16()
    score = (dot.float() / math.sqrt(width)).bfloat16()
    root = score.abs().float().clamp_min(eps).sqrt().bfloat16()
    gate = torch.sigmoid((root * score.sign()).float()).bfloat16()
    expected = (gate.unsqueeze(-1) * value.unsqueeze(1)).flatten(1)
    assert torch.equal(gated, expected)
    assert torch.equal(normed, norm(expected, weights[2]))


@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("custom_op", [False, True])
def test_ple_keeps_short_conv_and_residual_ownership(monkeypatch, sequence_parallel, custom_op):
    from vllm_ascend.attention.batch_invariant import ple

    calls = []
    hidden = torch.full((2, 8), 2.0, dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.zeros(8), eps=1e-6)

    class Embedding:
        ngram_embedding = SimpleNamespace(dequantize=lambda x, dtype: x.to(dtype))

        def __call__(self, ids, starts, context):
            assert ids.shape == (2,)
            return torch.ones(2, 12)

    class Projection:
        output_sizes = (8, 4)

        def __call__(self, x):
            return x, None

    def conv(x, residual, outer, prefix=None):
        calls.append((outer is None, prefix))
        residual.add_(x)
        if outer is not None:
            residual.add_(outer)

    ops = SimpleNamespace()
    if custom_op:
        ops.qwen4_exp_ple_short_conv = conv
    monkeypatch.setattr(ple, "torch", SimpleNamespace(ops=SimpleNamespace(vllm=ops), zeros_like=torch.zeros_like))
    monkeypatch.setattr(ple, "sp_all_gather", lambda x: x)
    monkeypatch.setattr(ple, "sp_shard", lambda x: x)
    layer = SimpleNamespace(
        use_sequence_parallel=sequence_parallel,
        norm_key=norm,
        norm_conv=norm,
        norm_query=norm,
        prefix="layer.ple",
        ple_embedding=Embedding(),
        kv_proj=Projection(),
        _short_conv=conv,
    )
    layer._apply_short_conv = partial(ple.BatchInvariantPLELayer._apply_short_conv, layer)
    actual = ple.BatchInvariantPLELayer.forward(layer, hidden, torch.arange(2), None, None)
    gated, conv_input = ple_gate(
        torch.ones_like(hidden), torch.ones_like(hidden[:, :4]), hidden, norm.weight, norm.weight, norm.weight, norm.eps
    )
    assert torch.equal(actual, (gated + conv_input) + hidden)
    assert calls == [(sequence_parallel, layer.prefix if custom_op else None)]
