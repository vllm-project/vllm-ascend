# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card NPU accuracy and stability tests for fused_kda_gate."""

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.ops.triton.kda.kda import fused_kda_gate  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5)


def _kda_gate_reference(
    g: torch.Tensor,
    A: torch.Tensor,
    head_k_dim: int,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    lower_bound: float | None = None,
) -> torch.Tensor:
    orig_shape = g.shape[:-1]
    h = A.numel()
    g_f64 = g.detach().cpu().double().view(-1, h, head_k_dim)
    if g_bias is not None:
        g_f64 = g_f64 + g_bias.detach().cpu().double().view(1, h, head_k_dim)
    a_f64 = A.detach().cpu().double().reshape(1, h, 1).exp()
    if lower_bound is not None:
        out = lower_bound * torch.sigmoid(a_f64 * g_f64)
    else:
        out = -a_f64 * F.softplus(g_f64, beta=beta, threshold=threshold)
    return out.float().view(*orig_shape, h, head_k_dim)


@pytest.mark.skipif(get_ascend_device_type() not in SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_kda_gate_rfc27461_negative_tail_repro():
    """Exact RFC #27461 repro: 16 channels, A_log=18, g=-18 must yield ~-1, not 0."""
    init_device_properties_triton()
    device = "npu"
    head_k_dim = 16
    g = torch.full((4, head_k_dim), -18.0, dtype=torch.float32, device=device)
    A = torch.tensor([18.0], dtype=torch.float32, device=device)

    actual = fused_kda_gate(g, A, head_k_dim=head_k_dim)
    expected = _kda_gate_reference(g, A, head_k_dim=head_k_dim)

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
    assert torch.allclose(actual.cpu(), torch.full_like(expected, -1.0), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(get_ascend_device_type() not in SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
@pytest.mark.parametrize("beta,threshold", [(1.0, 20.0), (0.5, 2.0), (2.0, 20.0), (1.0, 100.0)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_fused_kda_gate_softplus_tail_cliff_and_thresholds(beta: float, threshold: float, has_bias: bool):
    """Cover negative tail, -16.6355 cancellation cliff, threshold boundary, and large positive values."""
    init_device_properties_triton()
    device = "npu"
    values = [
        -40.0,
        -25.0,
        -20.0,
        -18.0,
        -16.6356,
        -16.6355,
        -10.0,
        -5.0,
        0.0,
        1.0,
        4.0,
        10.0,
        19.9,
        20.0,
        20.1,
        90.0,
    ]
    head_k_dim = len(values)
    g = torch.tensor([values, values], dtype=torch.float32, device=device)
    # Use larger A_log on negative-tail head to amplify any underflow error.
    A = torch.tensor([18.0, 0.0], dtype=torch.float32, device=device)
    g = g.repeat(1, 2)  # [T=2, H=2 * D=16]
    g_bias = torch.full((2 * head_k_dim,), 0.25, dtype=torch.float32, device=device) if has_bias else None

    actual = fused_kda_gate(g, A, head_k_dim=head_k_dim, g_bias=g_bias, beta=beta, threshold=threshold)
    expected = _kda_gate_reference(g, A, head_k_dim=head_k_dim, g_bias=g_bias, beta=beta, threshold=threshold)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(get_ascend_device_type() not in SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
@pytest.mark.parametrize(
    "tokens,head_k_dim,dtype,beta,lower_bound",
    [
        # Pairwise coverage of aligned and ragged D (> BLOCK_D=128), non-BT-aligned tokens,
        # beta != 1.0 (extra g_scaled live tile in UB), all dtypes, and bounded/unbounded paths.
        (64, 128, torch.bfloat16, 1.0, None),
        (64, 128, torch.float16, 1.0, -5.0),
        (65, 192, torch.bfloat16, 1.0, None),
        (64, 256, torch.float32, 2.0, None),
        (65, 257, torch.float16, 1.0, None),
        (65, 257, torch.bfloat16, 1.0, -5.0),
        (64, 512, torch.bfloat16, 1.0, None),
        (64, 512, torch.float32, 1.0, -5.0),
    ],
)
def test_fused_kda_gate_production_widths_and_ub_headroom(
    tokens: int, head_k_dim: int, dtype: torch.dtype, beta: float, lower_bound
):
    """Ensure aligned and ragged widths up to D=512 compile within Ascend UB and match FP64 reference."""
    init_device_properties_triton()
    torch.manual_seed(0)
    device = "npu"
    heads = 4
    g = torch.randn(tokens, heads * head_k_dim, dtype=dtype, device=device) * 4.0
    A = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
    g_bias = torch.randn(heads * head_k_dim, dtype=torch.float32, device=device) * 0.1

    actual = fused_kda_gate(g, A, head_k_dim=head_k_dim, g_bias=g_bias, beta=beta, lower_bound=lower_bound)
    expected = _kda_gate_reference(g, A, head_k_dim=head_k_dim, g_bias=g_bias, beta=beta, lower_bound=lower_bound)

    assert actual.shape == (tokens, heads, head_k_dim)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, rtol=2**-10, atol=2**-16)


@pytest.mark.skipif(get_ascend_device_type() not in SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_kda_gate_nonfinite_propagation():
    """Verify -inf -> 0, +inf -> -inf, and NaN -> NaN without spurious cross-lane corruption."""
    init_device_properties_triton()
    device = "npu"
    values = [float("-inf"), -110.0, 0.0, 1000.0, float("inf"), float("nan"), -18.0, 20.0]
    g = torch.tensor([values], dtype=torch.float32, device=device)
    A = torch.tensor([0.0], dtype=torch.float32, device=device)

    actual = fused_kda_gate(g, A, head_k_dim=len(values)).cpu().reshape(-1)
    assert actual[0].item() == 0.0
    assert actual[1].item() == 0.0
    assert torch.isclose(actual[2], torch.tensor(-math.log(2.0)), rtol=1e-5, atol=1e-6)
    assert torch.isclose(actual[3], torch.tensor(-1000.0), rtol=1e-5, atol=1e-5)
    assert actual[4].item() == float("-inf")
    assert torch.isnan(actual[5]).item()
    assert torch.isclose(
        actual[6], -F.softplus(torch.tensor(-18.0, dtype=torch.float64)).float(), rtol=1e-5, atol=1e-12
    )
    assert torch.isclose(actual[7], torch.tensor(-20.0), rtol=1e-5, atol=1e-5)
