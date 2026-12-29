# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay GLM short convolution and KDA with different verification lengths."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.kda import recurrent_kda
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, kda_recoverssm_verify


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


def _reference_kda(qkv, state, slots, lengths, accepted, gate, beta, a_log, bias, commit_lens=None):
    """Save all checkpoints, or fold only the sampled prefix into a single RecoverSSM checkpoint."""
    outputs: list[torch.Tensor] = []
    for req, (row, length, count) in enumerate(zip(slots, lengths, accepted)):
        h = state[row[count - 1], 0]
        for i in range(length):
            token = len(outputs)
            q, k, v = qkv[token].float().chunk(3)
            q = q * torch.rsqrt(q.square().sum() + 1e-6) * q.numel() ** -0.5
            k = k * torch.rsqrt(k.square().sum() + 1e-6)
            decay = (-4.0 * torch.sigmoid(a_log.exp() * (gate[0, token, 0].float() + bias))).exp()
            h = h * decay
            delta = beta[0, token, 0].float().sigmoid() * (v - h @ k)
            h = h + torch.outer(delta, k)
            if commit_lens is None:
                state[row[i], 0] = h
            elif i < commit_lens[req]:
                # Verify runs in FP32. Commit reads the saved BF16 decay and normalized key.
                saved_key = k.bfloat16().float()
                state[row[0], 0] = state[row[0], 0] * decay.bfloat16().float() + torch.outer(delta, saved_key)
            outputs.append(h @ q)
    return torch.stack(outputs)


@pytest.mark.parametrize("num_spec", [5, 7])
@pytest.mark.parametrize("path", ["recurrent", "recoverssm", "native"])
@torch.inference_mode()
def test_glm5next_adaptive_graph_replays_shorter_than_previous_acceptance(num_spec, path):
    if path == "native" and not get_current_hardware_profile().supports(HardwareCapability.KDA_NATIVE_CROSS_STEP_READ):
        pytest.skip("This device does not support native KDA cross-step reads")
    recover = path == "recoverssm"
    device = torch.device("npu:0")
    dim, width = 128, num_spec + 1
    tokens = 2 * width
    generator = torch.Generator().manual_seed(24843)
    # Slot zero belongs to the padded request. Live requests have disjoint
    # checkpoint rows, with the first slot also addressing their conv history.
    slots = torch.arange(1, tokens + 1, dtype=torch.int32).reshape(2, width)
    if recover:
        slots = slots[:, :1]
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
    if recover:
        from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

        records = AscendKDARecords.allocate(len(table), 1, width, dim, x.dtype, device)
        storage = d_conv.transpose(1, 2) if is_conv_state_dim_first() else d_conv
        layer = SimpleNamespace(kv_cache=(storage, d_state), recoverssm_records=records)
        context = KDARecoverSSMCommitContext.create([layer], spec_query_len=width, max_num_reqs=len(table))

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
        if recover:
            return kda_recoverssm_verify(
                q,
                k,
                v,
                d_gate,
                d_beta,
                d_log,
                d_bias,
                -4.0,
                d_state,
                records.correction,
                records.key_gate,
                starts,
                table[:, 0],
                width,
                decay_cache=records.decay_cache,
                normalized_key_cache=records.normalized_key_cache,
            )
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
            use_upstream_recurrent=path == "recurrent",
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

    # After accepting five tokens, replay a two-token query. RecoverSSM has
    # already compacted the accepted prefix, so its next forward always starts at offset zero.
    accepted = (1, 1)
    for lengths, sampled in (
        ((width, 1), (5, 1)),
        ((2, width), (2, width)),
        ((1, 1), (1, 1)),
        ((width, width), (width, width)),
    ):
        live = sum(lengths)
        inputs = torch.randint(-4, 5, x.shape, generator=generator).bfloat16()
        x.copy_(inputs)
        starts.copy_(torch.tensor([0, lengths[0], live, live], dtype=torch.int32))
        counts.copy_(torch.tensor([*accepted, 1], dtype=torch.int32))
        conv_out.zero_()
        if recover:
            before_verify = d_state.clone()
        graph.replay()
        torch.npu.synchronize()
        qkv = conv_out.cpu()
        expected_conv = _reference_conv(inputs, weight, conv, slots, lengths, accepted)
        torch.testing.assert_close(qkv[:live], expected_conv, atol=1e-3, rtol=1e-2)
        assert torch.count_nonzero(qkv[live:]) == 0
        torch.testing.assert_close(d_conv.cpu(), conv, atol=0, rtol=0)
        if recover:
            torch.testing.assert_close(d_state, before_verify, atol=0, rtol=0)
            # The sampler only returns counts for live requests. Commit outside the captured forward.
            context.commit(torch.tensor(sampled, dtype=torch.int32, device=device), table[:-1, 0], starts[:-1])
            history = weight.shape[0] - 1
            for row, count in zip(slots, sampled):
                conv[row[0], :history] = conv[row[0], count - 1 : count - 1 + history].clone()
            torch.testing.assert_close(d_conv.cpu(), conv, atol=0, rtol=0)
        # Compare recurrence on identical BF16 inputs so a one-ULP difference
        # in SiLU rounding cannot accumulate across replayed checkpoints.
        expected = _reference_kda(
            qkv, state, slots, lengths, accepted, gate, beta, a_log, bias, sampled if recover else None
        )
        torch.testing.assert_close(actual[0, :live, 0].float().cpu(), expected, atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(d_state.cpu(), state, atol=1e-3, rtol=1e-2)
        if not recover:
            accepted = sampled
