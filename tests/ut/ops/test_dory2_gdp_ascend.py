# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent FP32 GDP oracle and Ascend decode replay checks."""

from importlib import import_module
from importlib.util import find_spec

import pytest
import torch
import torch.nn.functional as F


def _reference(conv, b, a, a_log, bias, state, slots, steps, groups):
    """Evaluate the recurrence as batched matrix-vector and outer products on CPU."""
    tokens = len(slots)
    _, heads, v, k = state.shape
    values, keys, query = conv.float().split([steps * heads * v, steps * groups * k, groups * k], dim=1)
    values = values.reshape(tokens, steps, heads, v)
    beta = b.float().reshape(tokens, steps, heads, 1).sigmoid()
    decay = torch.exp(-a_log.float().exp() * F.softplus(a.float() + bias.float()))

    def normalize(x):
        x = x.reshape(tokens, -1, groups, k).repeat_interleave(heads // groups, dim=2)
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    keys, query = normalize(keys), normalize(query)
    updated = state.float().clone()
    output = torch.zeros(tokens, heads, v, dtype=torch.float32)
    for row, slot in enumerate(slots):
        if slot <= 0:
            continue
        h = updated[slot] * decay[row, :, None, None]
        for step in range(steps):
            key = keys[row, step]
            residual = values[row, step] - torch.bmm(h, key.unsqueeze(-1)).squeeze(-1)
            h = h + torch.einsum("hv,hk->hvk", beta[row, step] * residual, key)
        updated[slot] = h
        output[row] = torch.bmm(h, query[row, 0].unsqueeze(-1)).squeeze(-1) / k**0.5
    return output, updated


@pytest.mark.parametrize("steps", [2, 3])
def test_reference_scalar(steps):
    # Zero logits halve the old state once and give each write strength 1/2.
    state = torch.tensor([7.0, 4.0]).reshape(2, 1, 1, 1)
    conv = torch.ones(1, 2 * steps + 1)
    zeros = torch.zeros(1)
    out, cache = _reference(conv, torch.zeros(1, steps), zeros[:, None], zeros, zeros, state, [1], steps, 1)
    key = (1 + 1e-6) ** -0.5
    retention = 1 - key * key / 2
    expected = 2 * retention**steps + (1 - retention**steps) / key
    torch.testing.assert_close(cache.flatten(), torch.tensor([7.0, expected]))
    torch.testing.assert_close(out.flatten(), torch.tensor([expected * key]))


@pytest.mark.parametrize("steps", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k,v", [(64, 32), (61, 37), (257, 33)])
def test_gdp_replay(steps, dtype, k, v):
    if not hasattr(torch, "npu") and find_spec("torch_npu") is not None:
        import_module("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required for GDP replay")
    from vllm_ascend.ops.triton.mamba.gated_delta_product import fused_recurrent_gated_delta_product

    rng = torch.Generator().manual_seed(42)
    tokens, groups, heads = 4, 2, 4
    width = steps * heads * v + (steps + 1) * groups * k
    projection = torch.zeros(tokens, width + (steps + 1) * heads, dtype=dtype, device="npu")
    conv, b, a = projection.split([width, steps * heads, heads], dim=-1)
    a_log = torch.randn(heads, generator=rng)
    bias = torch.randn(heads, generator=rng, dtype=dtype)
    # Head 0 retains about 1/e of its state even though 1 + exp(-20) rounds to 1 in FP32.
    a_log[0], bias[0] = 20, 0
    # Exercise non-unit 1D strides for A_log and dt_bias.
    log_storage = torch.full((heads * 2,), float("nan"), device="npu")
    log_storage[::2].copy_(a_log)
    log_npu = log_storage[::2]
    bias_storage = torch.full((heads * 2,), float("nan"), dtype=dtype, device="npu")
    bias_storage[::2].copy_(bias)
    bias_npu = bias_storage[::2]
    # Keep row strides, nonzero storage offsets and padding between state pages.
    size = heads * v * k
    pages = torch.randn(5, size + 16, generator=rng) * 0.1
    pages[1, :size].zero_()
    storage = pages.to("npu")
    state = storage[:, :size].view(5, heads, v, k)
    table = torch.zeros(tokens, 3, device="npu", dtype=torch.int32)
    slots = table[:, 1]
    out = torch.empty(tokens + 1, heads, v, device="npu", dtype=dtype)

    def decode(n):
        return fused_recurrent_gated_delta_product(
            conv[:n],
            b[:n],
            a[:n],
            log_npu,
            bias_npu,
            state,
            out,
            num_householder=steps,
            num_groups=groups,
            num_heads=heads,
            state_dim=k,
            head_dim=v,
            ssm_state_indices=slots[:n],
        )

    out.fill_(11)
    assert decode(0) is None
    assert torch.all(out.cpu() == 11)
    assert decode(tokens) is None  # Compile the capture layout with null slots.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        decode(tokens)

    expected = pages[:, :size].view(5, heads, v, k)
    for ids in ([2, 0, -1, 1], [0, 1, 2, -1]):
        data = torch.randn(projection.shape, generator=rng, dtype=dtype)
        data[:, -heads] = -20
        data[0, -1] = 25  # Exercise the positive softplus tail.
        pieces = data.split([width, steps * heads, heads], dim=-1)
        ref, expected = _reference(*pieces, a_log, bias, expected, ids, steps, groups)
        projection.copy_(data)
        slots.copy_(torch.tensor(ids, dtype=torch.int32))
        out.fill_(11)
        graph.replay()
        torch.npu.synchronize()
        actual, cache = out.cpu(), storage.cpu()
        tol = (1e-2, 3e-6) if dtype == torch.bfloat16 else (1e-4, 3e-6)
        torch.testing.assert_close(actual[:tokens].float(), ref, rtol=tol[0], atol=tol[1])
        torch.testing.assert_close(cache[:, :size].view_as(expected), expected, rtol=1e-4, atol=3e-6)
        assert torch.all(actual[:tokens][torch.tensor(ids) <= 0] == 0)
        assert torch.all(actual[tokens:] == 11)
        assert torch.equal(cache[[0, 3, 4]], pages[[0, 3, 4]])
        assert torch.equal(cache[:, size:], pages[:, size:])
