# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 chunk32 adapter: strided QKV, variable lengths, VK state and decode."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda

pytestmark = pytest.mark.skipif("Ascend950" not in torch.npu.get_device_name(), reason="Requires Ascend950")


def assert_relative_error(actual, expected, name):
    actual, expected = actual.cpu().double(), expected.cpu().double()
    assert torch.isfinite(actual).all()
    relative = (actual - expected).square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-12)
    print(f"{name}: relative RMS={relative.item():.6f}")
    # Cross-chunk acceptance for BF16 resident state; not model accuracy.
    assert relative < 0.01, (name, relative.item())


def make_inputs(tokens, heads, sequences):
    # Match convolution's packed output and the resulting non-contiguous views.
    mixed = torch.randn(tokens, 3, heads, 128, dtype=torch.bfloat16, device="npu")
    q, k, v = (mixed[:, i].unsqueeze(0) for i in range(3))
    gate = torch.randn_like(q)
    bfg = torch.randn(tokens, heads + 2 * heads * 128, dtype=torch.bfloat16, device="npu")
    beta = bfg[:, :heads].unsqueeze(0)
    state = torch.randn(sequences, heads, 128, 128, device="npu") * 0.01
    a_log = torch.linspace(-1, 1, heads, device="npu")
    dt_bias = torch.zeros(heads * 128, device="npu")
    return q, k, v, gate, beta, state, a_log, dt_bias


def prefill(inputs, cu_seqlens, chunk_size, lower_bound):
    q, k, v, gate, beta, state, a_log, dt_bias = inputs
    indices = tuple(
        value
        for seq, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:]))
        for chunk in range((end - start + chunk_size - 1) // chunk_size)
        for value in (seq, chunk)
    )
    return run_chunk_kda(
        q,
        k,
        v,
        gate,
        beta if chunk_size == 32 else beta.float().sigmoid(),
        state.clone(),
        cu_seqlens,
        indices,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        chunk_size=chunk_size,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=chunk_size == 32,
    )


def reference(inputs, cu_seqlens, lower_bound):
    q, k, v, gate, beta, initial, a_log, dt_bias = (x.cpu().double() for x in inputs)
    # Match the public BF16 normalized-Q/K boundary of the existing path.
    q, k = ((x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16().double() for x in (q, k))
    decay = (
        lower_bound * torch.sigmoid(a_log.exp()[None, None, :, None] * (gate + dt_bias.reshape(1, 1, -1, 128)))
    ).exp()
    beta = beta.sigmoid()
    output = torch.empty_like(v)
    final = []
    for seq, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        state = initial[seq].transpose(-1, -2).clone()
        for token in range(start, end):
            key = k[0, token]
            state *= decay[0, token, :, :, None]
            residual = v[0, token] - (key[..., None] * state).sum(-2)
            state += (beta[0, token, :, None] * key)[..., None] * residual[:, None, :]
            output[0, token] = (q[0, token, :, :, None] * state).sum(-2) * 128**-0.5
        final.append(state.transpose(-1, -2))
    return output, torch.stack(final)


@pytest.mark.parametrize(
    "cu_seqlens,heads", [((0, 1), 2), ((0, 31), 2), ((0, 32), 2), ((0, 33), 2), ((0, 1, 32, 65), 2), ((0, 24576), 12)]
)
@pytest.mark.parametrize("lower_bound", [-5.0, -1.0])
@torch.inference_mode()
def test_chunk32_prefill_then_decode(cu_seqlens, heads, lower_bound):
    torch.manual_seed(20261210)
    sequences = len(cu_seqlens) - 1
    inputs = make_inputs(cu_seqlens[-1], heads, sequences)
    initial = inputs[5].clone()
    output32, state32 = prefill(inputs, cu_seqlens, 32, lower_bound)
    output64, state64 = prefill(inputs, cu_seqlens, 64, lower_bound)
    assert_relative_error(output32, output64, "prefill output vs chunk64")
    assert_relative_error(state32, state64, "prefill state vs chunk64")
    torch.testing.assert_close(inputs[5], initial)
    if cu_seqlens[-1] <= 65:
        expected, final = reference(inputs, cu_seqlens, lower_bound)
        assert_relative_error(output32, expected, "prefill output vs recurrence")
        assert_relative_error(state32, final, "prefill state vs recurrence")

    q, k, v, gate, beta, _, a_log, dt_bias = make_inputs(sequences, heads, sequences)
    offsets = torch.arange(sequences + 1, dtype=torch.int32, device="npu")
    slots = torch.arange(sequences, dtype=torch.int32, device="npu")
    decoded = []
    for state in (state32, state64):
        decoded.append(
            run_recurrent_kda(
                q,
                k,
                v,
                gate,
                beta.float().sigmoid(),
                state,
                offsets,
                slots,
                a_log,
                dt_bias,
                lower_bound=lower_bound,
            )
        )
    assert_relative_error(decoded[0], decoded[1], "decode output")
    assert_relative_error(state32, state64, "decode state")
