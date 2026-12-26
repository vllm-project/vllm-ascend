# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare
from vllm_ascend.ops.triton.qwen4_exp.gdn_layer_norm_scatter import gdn_layer_norm_scatter_npu


@pytest.mark.parametrize(
    "num_tokens,qkv_width,num_v_heads,dtype,strided",
    [
        (0, 5120, 24, torch.bfloat16, False),
        (1, 10240, 48, torch.float16, False),
        (31, 5120, 24, torch.bfloat16, True),
        (31, 10240, 48, torch.float16, True),
        (32, 5120, 24, torch.float16, False),
        (33, 5120, 24, torch.float16, True),
        (33, 10240, 48, torch.bfloat16, True),
        (3584, 10240, 48, torch.bfloat16, False),
    ],
)
def test_fused_gdn_prepare(num_tokens, qkv_width, num_v_heads, dtype, strided):
    torch.manual_seed(0)
    device = "npu"
    head_v_dim = 128
    z_width = num_v_heads * head_v_dim

    packed_width = qkv_width + z_width
    ba_width = 2 * num_v_heads
    mixed_qkvz = torch.randn((num_tokens, packed_width + (16 if strided else 0)), dtype=dtype, device=device)
    mixed_ba = torch.randn(
        (num_tokens, ba_width + (8 if strided else 0)), dtype=torch.float32 if strided else dtype, device=device
    )
    supplied_out = None
    if strided:
        mixed_qkvz = mixed_qkvz[:, :packed_width]
        mixed_ba = mixed_ba[:, 4 : 4 + ba_width]
        supplied_out = torch.full((num_tokens, num_v_heads, head_v_dim), float("nan"), dtype=dtype, device=device)
    if num_tokens:
        special = torch.tensor([float("nan"), float("inf"), -float("inf")], device=device)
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
        core_attn_out=supplied_out,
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

    if supplied_out is not None:
        assert core_attn_out is supplied_out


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


@pytest.mark.parametrize("scatter_output", [True, False])
def test_gdn_layer_norm_long_pure_pcp_prefill(scatter_output):
    # Qwen4-35B-A3B with PCP2 and TP1 has 16 local V heads. Test the large-row
    # launch on a strided gate view, including a partial final tile.
    torch.manual_seed(4)
    tokens, heads, dim = 513, 16, 128
    x = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device="npu")
    packed = torch.randn(tokens, 6144, dtype=x.dtype, device=x.device)
    z = packed[:, 4096:].view_as(x)
    weight = torch.randn(dim, dtype=x.dtype, device=x.device)
    restore = torch.randperm(tokens, dtype=torch.int64).to(x.device)
    indices = restore.cpu().argsort().to(x.device) if scatter_output else None
    mask = torch.ones_like(indices, dtype=torch.bool) if indices is not None else None
    actual = gdn_layer_norm_scatter_npu(x, z, weight, 1e-6, indices, mask, restore_idx=restore)

    xf = x.cpu().float()
    norm = xf * (xf.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * weight.cpu().float()
    expected = norm * torch.nn.functional.silu(z.cpu().float()[restore.cpu()])
    if indices is not None:
        expected = expected[indices.cpu()]
    torch.testing.assert_close(actual.cpu(), expected.to(x.dtype), rtol=2**-6, atol=2**-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_gdn_prepare_with_pcp_restore_idx(dtype):
    torch.manual_seed(2)
    device, num_tokens, qkv_width, num_v_heads, head_v_dim = "npu", 12, 5120, 24, 128
    mixed_qkvz = torch.randn((num_tokens, qkv_width + num_v_heads * head_v_dim), dtype=dtype, device=device)
    mixed_ba = torch.randn((num_tokens, 2 * num_v_heads), dtype=torch.float32, device=device)
    restore_idx = torch.tensor([0, 6, 1, 7, 2, 8, 3, 9, 4, 0, 0, 0], dtype=torch.int64, device=device)

    mixed_qkv, z, b, a, core = fused_gdn_prepare(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim, restore_idx=restore_idx
    )
    torch.testing.assert_close(mixed_qkv, mixed_qkvz.index_select(0, restore_idx)[:, :qkv_width], rtol=0, atol=0)
    torch.testing.assert_close(b, mixed_ba.index_select(0, restore_idx)[:, :num_v_heads], rtol=0, atol=0)
    torch.testing.assert_close(a, mixed_ba.index_select(0, restore_idx)[:, num_v_heads:], rtol=0, atol=0)
    torch.testing.assert_close(z, mixed_qkvz[:, qkv_width:].reshape_as(z), rtol=0, atol=0)
    assert z.untyped_storage().data_ptr() == mixed_qkvz.untyped_storage().data_ptr()
    torch.testing.assert_close(core, torch.zeros_like(core), rtol=0, atol=0)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 2**-9), (torch.bfloat16, 2**-6)])
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@pytest.mark.parametrize("scatter_output", [True, False])
def test_gdn_layer_norm_scatter_rank_ordered_z(dtype, tol, activation, scatter_output):
    torch.manual_seed(3)
    device, eps = "npu", 1e-6
    restore_idx = torch.tensor([0, 3, 1, 4, 5], dtype=torch.int64, device=device)
    scatter_idx = torch.tensor([0, 2, 0, 1, 3, 4], dtype=torch.int64, device=device)
    scatter_valid = torch.tensor([True, True, False, True, True, True], device=device)
    x = torch.randn(5, 3, 128, device=device, dtype=dtype)
    z_rank_major = torch.randn(6, 4, 128, device=device, dtype=dtype)[:, 1:]
    weight = torch.randn(128, device=device, dtype=dtype)

    xf, zf = x.cpu().float(), z_rank_major.cpu().index_select(0, restore_idx.cpu()).float()
    norm = xf * (xf.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.cpu().float()
    gate = zf.sigmoid() if activation == "sigmoid" else torch.nn.functional.silu(zf)
    logical = (norm * gate).to(dtype)

    if scatter_output:
        expected = torch.zeros(6, 3, 128, dtype=dtype)
        expected[scatter_valid.cpu()] = logical[scatter_idx.cpu()[scatter_valid.cpu()]]
        actual = gdn_layer_norm_scatter_npu(
            x, z_rank_major, weight, eps, scatter_idx, scatter_valid, activation=activation, restore_idx=restore_idx
        )
    else:
        expected = logical
        actual = gdn_layer_norm_scatter_npu(
            x, z_rank_major, weight, eps, None, None, activation=activation, restore_idx=restore_idx
        )
    torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)
