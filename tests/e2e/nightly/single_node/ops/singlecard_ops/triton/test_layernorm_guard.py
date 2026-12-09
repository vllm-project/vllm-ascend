# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.triton.fla.layernorm_guard import LayerNormFn


def _layernorm_gated_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    z: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool,
    is_rms_norm: bool,
    activation: str,
) -> torch.Tensor:
    x_f = x.float()
    z_f = z.float()
    gate = torch.sigmoid(z_f) if activation == "sigmoid" else F.silu(z_f)
    if not norm_before_gate:
        x_f = x_f * gate

    orig_shape = x_f.shape
    x_g = x_f.reshape(-1, orig_shape[-1] // group_size, group_size)
    if is_rms_norm:
        var = (x_g * x_g).mean(dim=-1, keepdim=True)
        x_hat = x_g * torch.rsqrt(var + eps)
    else:
        mean = x_g.mean(dim=-1, keepdim=True)
        var = ((x_g - mean) ** 2).mean(dim=-1, keepdim=True)
        x_hat = (x_g - mean) * torch.rsqrt(var + eps)

    y = x_hat.reshape(orig_shape) * weight.float()
    if bias is not None:
        y = y + bias.float()
    if norm_before_gate:
        y = y * gate
    return y.to(x.dtype)


@pytest.mark.parametrize("activation", ["sigmoid", "swish", "silu"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("is_rms_norm", [False, True])
@pytest.mark.parametrize("group_size", [96, 128])
@torch.inference_mode()
def test_layernorm_guard_activation_and_partial_group(activation, norm_before_gate, is_rms_norm, group_size):
    torch.manual_seed(0)
    device = "npu:0"
    rows = 4
    cols = group_size * 2
    eps = 1e-6

    x = torch.randn(rows, cols, dtype=torch.bfloat16, device=device)
    z = torch.randn(rows, cols, dtype=torch.bfloat16, device=device)
    weight = torch.randn(cols, dtype=torch.bfloat16, device=device)
    bias = torch.randn(cols, dtype=torch.bfloat16, device=device)

    actual = LayerNormFn.apply(
        x,
        weight,
        bias,
        z,
        eps,
        group_size,
        norm_before_gate,
        is_rms_norm,
        activation,
    )
    expected = _layernorm_gated_ref(
        x.cpu(),
        weight.cpu(),
        bias.cpu(),
        z.cpu(),
        eps,
        group_size,
        norm_before_gate,
        is_rms_norm,
        activation,
    )

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=2e-2, rtol=2e-2)
