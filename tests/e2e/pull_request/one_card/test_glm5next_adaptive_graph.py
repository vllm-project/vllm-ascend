# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay GLM short convolution and KDA with different verification lengths."""

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.kda import recurrent_kda


def _reference_conv(x, weight, conv, slots, lengths, accepted):
    convolved = []
    start = 0
    for row, length, count in zip(slots, lengths, accepted):
        offset = count - 1
        history = conv[row[0], offset : offset + weight.shape[0] - 1]
        window = torch.cat((history, x[start : start + length]))
        conv[row[0], : window.shape[0] - 1] = window[1:]
        windows = window.float().unfold(0, weight.shape[0], 1)
        convolved.append(F.silu((windows * weight.float().T).sum(-1)))
        start += length
    return torch.cat(convolved).bfloat16()


def _reference_kda(qkv, state, slots, lengths, accepted, gate, beta, a_log, bias):
    """Resume from the accepted checkpoint and save each new token's state."""
    outputs: list[torch.Tensor] = []
    for row, length, count in zip(slots, lengths, accepted):
        h = state[row[count - 1], 0]
        for i in range(length):
            token = len(outputs)
            q, k, v = qkv[token].float().chunk(3)
            q = q * torch.rsqrt(q.square().sum() + 1e-6) * q.numel() ** -0.5
            k = k * torch.rsqrt(k.square().sum() + 1e-6)
            decay = -4.0 * torch.sigmoid(a_log.exp() * (gate[0, token, 0].float() + bias))
            h = h * decay.exp()
            delta = beta[0, token, 0].float().sigmoid() * (v - h @ k)
            h = h + torch.outer(delta, k)
            state[row[i], 0] = h
            outputs.append(h @ q)
    return torch.stack(outputs)


@pytest.mark.parametrize("num_spec", [5, 7])
@torch.inference_mode()
def test_glm5next_adaptive_graph_replays_shorter_than_previous_acceptance(num_spec):
    device = torch.device("npu:0")
    dim, width = 128, num_spec + 1
    tokens = 2 * width
    generator = torch.Generator().manual_seed(24843)
    # Slot zero belongs to the padded request. Live requests have disjoint
    # checkpoint rows, with the first slot also addressing their conv history.
    slots = torch.arange(1, tokens + 1, dtype=torch.int32).reshape(2, width)
    table = F.pad(slots, (0, 0, 0, 1)).to(device)
    starts = torch.tensor([0, 1, 2, 2], dtype=torch.int32, device=device)
    counts = torch.ones(3, dtype=torch.int32, device=device)
    weight = torch.tensor([0.125, -0.25, 0.5, 0.25], dtype=torch.bfloat16)[:, None].repeat(1, 3 * dim)
    conv = torch.randint(-4, 5, (tokens + 1, width + 2, 3 * dim), generator=generator).bfloat16()
    state = torch.randn(tokens + 1, 1, dim, dim, generator=generator) * 0.1
    gate = torch.randn(1, tokens, 1, dim, generator=generator).bfloat16() - 1
    beta = torch.randn(1, tokens, 1, generator=generator).bfloat16()
    a_log, bias = torch.tensor([0.25]), torch.linspace(-0.5, 0.5, dim)
    d_conv, d_state, d_weight = conv.to(device), state.to(device), weight.to(device)
    d_gate, d_beta, d_log, d_bias = (t.to(device) for t in (gate, beta, a_log, bias))
    x = torch.zeros(tokens, 3 * dim, dtype=torch.bfloat16, device=device)
    conv_out = torch.zeros_like(x)

    def forward():
        qkv = causal_conv1d(
            x,
            d_weight,
            d_conv,
            starts,
            table,
            run_mode=1,
            num_accepted_tokens=counts,
            output_buffer=conv_out,
            use_upstream_conv=True,
            max_query_len=width,
        )
        q, k, v = qkv.view(1, tokens, 3, dim).split(1, dim=2)
        return recurrent_kda(
            q,
            k,
            v,
            d_gate,
            d_beta,
            d_state,
            starts,
            table,
            d_log,
            d_bias,
            -4.0,
            counts,
            use_upstream_recurrent=True,
        )

    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        forward()
        with torch.npu.graph(graph, stream=stream):
            actual = forward()
    torch.npu.synchronize()
    d_conv.copy_(conv)
    d_state.copy_(state)

    # Each accepted count refers to the *previous* step. In particular, the
    # second replay reads checkpoint five while verifying just two new tokens.
    for lengths, accepted in (
        ((width, 1), (1, 1)),
        ((2, width), (5, 1)),
        ((1, 1), (2, width)),
        ((width, width), (1, 1)),
    ):
        live = sum(lengths)
        inputs = torch.randint(-4, 5, x.shape, generator=generator).bfloat16()
        x.copy_(inputs)
        starts.copy_(torch.tensor([0, lengths[0], live, live], dtype=torch.int32))
        counts.copy_(torch.tensor([*accepted, 1], dtype=torch.int32))
        conv_out.zero_()
        graph.replay()
        torch.npu.synchronize()
        qkv = conv_out.cpu()
        expected_conv = _reference_conv(inputs, weight, conv, slots, lengths, accepted)
        torch.testing.assert_close(qkv[:live], expected_conv, atol=1e-3, rtol=1e-2)
        assert torch.count_nonzero(qkv[live:]) == 0
        torch.testing.assert_close(d_conv.cpu(), conv, atol=0, rtol=0)
        # Compare recurrence on identical BF16 inputs so a one-ULP difference
        # in SiLU rounding cannot accumulate across replayed checkpoints.
        expected = _reference_kda(qkv, state, slots, lengths, accepted, gate, beta, a_log, bias)
        torch.testing.assert_close(actual[0, :live, 0].float().cpu(), expected, atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(d_state.cpu(), state, atol=1e-3, rtol=1e-2)
