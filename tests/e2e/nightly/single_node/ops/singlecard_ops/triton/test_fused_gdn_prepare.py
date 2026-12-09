# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare, gdn_layer_norm_scatter_npu


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 31, 32, 33, 128, 307, 3584])
@pytest.mark.parametrize("qkv_width,num_v_heads", [(5120, 24), (10240, 48)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_gdn_prepare(num_tokens: int, dtype: torch.dtype, qkv_width: int, num_v_heads: int):
    torch.manual_seed(0)
    device = "npu"
    head_v_dim = 128
    z_width = num_v_heads * head_v_dim

    mixed_qkvz = torch.randn(
        (num_tokens, qkv_width + z_width),
        dtype=dtype,
        device=device,
    )
    mixed_ba = torch.randn(
        (num_tokens, 2 * num_v_heads),
        dtype=dtype,
        device=device,
    )
    if num_tokens:
        special = torch.tensor([float("nan"), float("inf"), -float("inf")], device=device, dtype=dtype)
        mixed_qkvz[-1, :3] = special
        mixed_qkvz[-1, qkv_width : qkv_width + 3] = special
        mixed_ba[-1, :3] = special
        mixed_ba[-1, num_v_heads : num_v_heads + 3] = special

    mixed_qkv, z, b, a, core_attn_out = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        num_v_heads,
        head_v_dim,
    )

    torch.testing.assert_close(mixed_qkv, mixed_qkvz[:, :qkv_width], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(z, mixed_qkvz[:, qkv_width:].reshape_as(z), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(b, mixed_ba[:, :num_v_heads], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(a, mixed_ba[:, num_v_heads:], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(core_attn_out, torch.zeros_like(core_attn_out), rtol=0, atol=0)

    assert mixed_qkv.is_contiguous()
    assert b.is_contiguous()
    assert a.is_contiguous()
    assert core_attn_out.is_contiguous()
    if num_tokens > 0:
        assert z.untyped_storage().data_ptr() == mixed_qkvz.untyped_storage().data_ptr()
        assert z.storage_offset() == qkv_width
        if num_tokens > 1:
            assert z.stride(0) == mixed_qkvz.stride(0)

    supplied_core_attn_out = torch.full_like(core_attn_out, float("nan"))
    *_, reused_core_attn_out = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        num_v_heads,
        head_v_dim,
        core_attn_out=supplied_core_attn_out,
    )
    assert reused_core_attn_out.data_ptr() == supplied_core_attn_out.data_ptr()
    torch.testing.assert_close(reused_core_attn_out, torch.zeros_like(reused_core_attn_out), rtol=0, atol=0)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 2**-9), (torch.bfloat16, 2**-6)])
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
def test_gdn_layer_norm_scatter(dtype, tol, activation):
    torch.manual_seed(1)
    x = torch.randn(5, 3, 128, device="npu", dtype=dtype)
    z = torch.randn(5, 4, 128, device="npu", dtype=dtype)[:, 1:]
    weight = torch.randn(128, device="npu", dtype=dtype)
    indices = torch.tensor([3, 0, 100, 4, 1, 2], device="npu", dtype=torch.int64)
    valid = torch.tensor([True, True, False, True, True, True], device="npu")
    eps = 1e-6

    xf, zf = x.cpu().float(), z.cpu().float()
    normalized = xf * (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.cpu().float()
    gate = zf.sigmoid() if activation == "sigmoid" else torch.nn.functional.silu(zf)
    expected = torch.zeros(indices.numel(), 3, 128, dtype=dtype)
    expected[valid.cpu()] = (normalized * gate)[indices.cpu()[valid.cpu()]].to(dtype)
    out = torch.empty_like(expected, device="npu")
    actual = gdn_layer_norm_scatter_npu(x, z, weight, eps, indices, valid, activation=activation, out=out)
    assert actual is out
    torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)
