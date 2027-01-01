# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU comparisons for the Ascend PLE speculative (MTP) short convolution."""

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.models.qwen4_exp.common.ops.ple import ple_conv as upstream_ple_conv
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.ops.triton_ple import ple_conv_spec


def _check_output_accuracy(expected: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    atol = rtol = 2**-9 if expected.dtype == torch.float16 else 2**-6
    max_abs_limit = 0.1 if expected.dtype == torch.float16 else 1.0
    expected_fp32 = expected.float()
    abs_error = (expected_fp32 - actual.float()).abs()
    within_tolerance = abs_error <= atol + rtol * expected_fp32.abs()
    pass_ratio = torch.count_nonzero(within_tolerance).item() / expected.numel()
    max_abs = abs_error.max().item()
    assert pass_ratio >= 0.99, f"only {pass_ratio:.6%} of elements meet the mixed tolerance"
    assert max_abs <= max_abs_limit, f"max absolute error {max_abs} exceeds {max_abs_limit}"
    return pass_ratio, max_abs


@pytest.mark.parametrize(
    "dtype,channels,kernel_size,dilation,spec_query_len,mapped,outer_enabled",
    [
        # Pair dtype and mapped/outer mode while retaining both modes at each shape.
        (torch.bfloat16, 1031, 3, 2, 2, True, True),
        (torch.float16, 1031, 3, 2, 2, False, False),
        (torch.bfloat16, 256, 4, 3, 3, True, True),
        (torch.float16, 256, 4, 3, 3, False, False),
        (torch.bfloat16, 257, 4, 1, 4, False, False),
        (torch.float16, 257, 4, 1, 4, True, True),
    ],
)
def test_spec_matches_upstream(dtype, channels, kernel_size, dilation, spec_query_len, mapped, outer_enabled):
    torch.manual_seed(2026)
    num_reqs = 5
    tokens = num_reqs * spec_query_len
    state_len = (kernel_size - 1) * dilation
    state_width = state_len + spec_query_len - 1
    inputs = torch.randn(tokens, channels, device="npu", dtype=dtype)
    weights = torch.randn(channels, kernel_size, device="npu", dtype=dtype)
    # Ascend kernels use the SD layout [slots, window, channels].
    state = torch.randn(num_reqs + 1, state_width, channels, device="npu", dtype=dtype)
    residual = torch.randn_like(inputs)
    outer = torch.randn_like(inputs) if outer_enabled else None
    slots = torch.arange(1, num_reqs + 1, device="npu", dtype=torch.int32)
    slots[-1] = NULL_BLOCK_ID
    query_start_loc = torch.arange(0, tokens + 1, spec_query_len, device="npu", dtype=torch.int32)
    num_accepted = (torch.arange(num_reqs, device="npu", dtype=torch.int32) % spec_query_len) + 1
    token_indices = torch.arange(tokens - 1, -1, -1, device="npu", dtype=torch.int32) if mapped else None
    kwargs = dict(
        inputs=inputs,
        conv_weights=weights,
        state_indices=slots,
        outer_residual=outer,
        dilation=dilation,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        spec_query_len=spec_query_len,
        token_indices=token_indices,
    )
    original_inputs, original_weights = inputs.clone(), weights.clone()
    expected, actual = residual.clone(), residual.clone()
    expected_state, actual_state = state.clone(), state.clone()
    upstream_ple_conv(
        **kwargs,
        residual=expected,
        conv_state=expected_state.transpose(1, 2),
        mode="spec",
    )
    ple_conv_spec(**kwargs, residual=actual, conv_state=actual_state)
    torch.npu.synchronize()

    pass_ratio, max_abs = _check_output_accuracy(expected, actual)
    state_exact = torch.equal(expected_state, actual_state)
    print(
        f"SPEC dtype={dtype} C={channels} K={kernel_size} dilation={dilation} nspec={spec_query_len} "
        f"mapped={mapped} outer={outer_enabled} pass_ratio={pass_ratio:.6%} max_abs={max_abs:.6f} "
        f"state_exact={state_exact}",
        flush=True,
    )
    assert state_exact
    assert torch.equal(inputs, original_inputs)
    assert torch.equal(weights, original_weights)


@pytest.mark.parametrize("width", [4, 8])
def test_spec_empty_slot_preserves_history_after_long_acceptance(width):
    # A base-only request must roll back and append one token. The padded
    # request has a valid state index but must leave its entire window intact.
    channels = 256
    inputs = torch.full((1, channels), -1.0, device="npu", dtype=torch.bfloat16)
    state = torch.arange(width + 1, device="npu", dtype=torch.int32).to(inputs.dtype)
    state = state.view(1, -1, 1).expand(3, -1, channels).contiguous()
    expected = state.clone()
    expected[1, 0] = state[1, width]
    expected[1, 1] = inputs[0]

    ple_conv_spec(
        inputs=inputs,
        residual=torch.zeros_like(inputs),
        conv_state=state,
        conv_weights=inputs.new_ones((channels, 3)),
        state_indices=torch.tensor([1, 2], device="npu", dtype=torch.int32),
        outer_residual=None,
        dilation=1,
        query_start_loc=torch.tensor([0, 1, 1], device="npu", dtype=torch.int32),
        num_accepted_tokens=torch.tensor([width, width], device="npu", dtype=torch.int32),
        spec_query_len=width,
    )
    assert torch.equal(state, expected)


@pytest.mark.parametrize("width", [4, 8])
@torch.inference_mode()
def test_qwen4_adaptive_ple_gdn_graph_recovery(width):
    """Replay one graph after full acceptance, a base-only step and rejection."""
    device = torch.device("npu")
    init_device_properties_triton()
    rows, channels, dim = 2 * width, 256, 128
    slots = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32, device=device)
    table = torch.arange(1, 5 * width + 1, dtype=torch.int32, device=device).reshape(5, width)
    starts = torch.tensor([0, width, width + 1, width + 3, width + 4, width + 4], dtype=torch.int32, device=device)
    counts = torch.ones(5, device=device, dtype=torch.int32)
    x = torch.empty(rows, channels, device=device, dtype=torch.bfloat16)
    x.zero_()
    ple_out = torch.zeros_like(x)
    weight = torch.tensor([0.25, -0.5, 1.0], dtype=x.dtype).repeat(channels, 1).to(device)
    conv = torch.arange(6 * (width + 1)).reshape(6, -1, 1).expand(-1, -1, channels).bfloat16().contiguous()
    ple_state, gdn_conv = conv.to(device), conv.to(device)
    q = x.new_zeros((1, rows, 1, dim))
    q[..., 0] = 1
    value = torch.zeros_like(q)
    gate = torch.zeros(1, rows, 1, device=device)
    beta = torch.full_like(gate, 0.5)
    state = torch.zeros(5 * width + 1, 1, dim, dim, device=device)
    kernel = weight.T.contiguous()

    def forward():
        ple_conv_spec(
            x,
            ple_out,
            ple_state,
            weight,
            slots,
            None,
            dilation=1,
            query_start_loc=starts,
            num_accepted_tokens=counts,
            spec_query_len=width,
        )
        convolved = causal_conv1d_update_varlen(
            x,
            gdn_conv,
            kernel,
            conv_state_indices=slots,
            num_accepted_tokens=counts,
            query_start_loc=starts,
            max_query_len=width,
            activation="silu",
        )
        recurrent, _ = fused_recurrent_gated_delta_rule(
            q=q,
            k=q,
            v=value,
            g=gate,
            beta=beta,
            scale=1.0,
            initial_state=state,
            inplace_final_state=True,
            cu_seqlens=starts,
            ssm_state_indices=table,
            num_accepted_tokens=counts,
        )
        return convolved, recurrent

    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        forward()
        with torch.npu.graph(graph, stream=stream):
            conv_out, recurrent = forward()
    torch.npu.synchronize()
    ple_state.copy_(conv)
    gdn_conv.copy_(conv)
    state.zero_()
    expected_state = torch.zeros(state.shape)
    accepted = [1] * 5
    a = [width, 1, 2, 1, 0]
    b = [1, 2, 1, width, 0]
    for step, lengths in enumerate((a, b, a, [1, 1, 1, 1, 0], [0] * 5)):
        starts.copy_(torch.tensor([0, *lengths]).cumsum(0))
        counts.copy_(torch.tensor(accepted))
        inputs = (torch.arange(rows) + step + 1).view(-1, 1).expand(-1, channels).bfloat16().contiguous()
        x.copy_(inputs)
        value.copy_(inputs[:, :dim].reshape(1, rows, 1, dim))
        graph.replay()
        torch.npu.synchronize()

        offset = 0
        for req, length in enumerate(lengths):
            if length == 0:
                continue
            slot = req + 1
            previous = accepted[req] - 1
            history = conv[slot, previous : previous + 2]
            window = torch.cat((history, inputs[offset : offset + length]))
            conv[slot, : length + 1] = window[1:]
            expected = torch.nn.functional.silu(
                window[:-2].float() * 0.25 - window[1:-1].float() * 0.5 + window[2:].float()
            ).bfloat16()
            for output in (ple_out, conv_out):
                torch.testing.assert_close(output[offset : offset + length].cpu(), expected, atol=0.02, rtol=0.01)
            # Unit Q/K along axis zero and beta=1/2 give a scalar moving average.
            base = 1 + req * width
            h = expected_state[base + previous, 0, :, 0].clone()
            for j in range(length):
                h = (h + inputs[offset + j, :dim].float()) / 2
                expected_state[base + j, 0, :, 0] = h
                torch.testing.assert_close(recurrent[0, offset + j, 0].cpu(), h.bfloat16(), atol=0.02, rtol=0.01)
            offset += length
        torch.testing.assert_close(ple_state.cpu(), conv, atol=0, rtol=0)
        torch.testing.assert_close(gdn_conv.cpu(), conv, atol=0, rtol=0)
        torch.testing.assert_close(state.cpu(), expected_state, atol=1e-5, rtol=1e-5)
        accepted = [max(1, length - int(step == 2)) for length in lengths]

