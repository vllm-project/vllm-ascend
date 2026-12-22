# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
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


@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@pytest.mark.parametrize(
    "rank_rows",
    [
        pytest.param([0, 7, 1, 6, 2, 5, 3, 4], id="pcp4"),
        pytest.param([0, 3, 4, 5, 10, 11, 1, 2, 6, 7, 8, 9], id="pcp2-requests-4-and-8"),
    ],
)
def test_pcp_prepare_and_norm_scatter_preserve_gate_rows(rank_rows, activation):
    torch.manual_seed(2)
    tokens, width, heads, dim = len(rank_rows), 5120, 24, 128
    order = torch.tensor(rank_rows, device="cpu")
    scatter = order.to("npu")
    restore = order.argsort().to("npu")
    valid = torch.ones(tokens, dtype=torch.bool, device="npu")
    qkvz = torch.randn(tokens, width + heads * dim, dtype=torch.bfloat16, device="npu")
    ba = torch.randn(tokens, 2 * heads, device="npu")
    packed = qkvz[scatter]
    qkv, z, b, a, _ = fused_gdn_prepare(packed, ba[scatter], width, heads, dim, restore_idx=restore)
    torch.testing.assert_close(qkv, qkvz[:, :width], rtol=0, atol=0)
    torch.testing.assert_close(b, ba[:, :heads], rtol=0, atol=0)
    torch.testing.assert_close(a, ba[:, heads:], rtol=0, atol=0)
    assert z.data_ptr() == packed[:, width:].data_ptr()

    # The TP1 baseline applies gated RMSNorm to logical rows before selecting each rank's output.
    x = torch.randn(tokens, heads, dim, dtype=qkvz.dtype, device="npu")
    weight = torch.randn(dim, dtype=qkvz.dtype, device="npu")
    logical_z = qkvz[:, width:].reshape_as(z)
    logical_out, _, _ = layer_norm_fwd_npu(
        x.reshape(-1, dim),
        weight,
        None,
        1e-6,
        z=logical_z,
        norm_before_gate=True,
        is_rms_norm=True,
        activation=activation,
    )
    logical = gdn_layer_norm_scatter_npu(x, z, weight, 1e-6, None, None, activation=activation, restore_idx=restore)
    combined = gdn_layer_norm_scatter_npu(
        x, z, weight, 1e-6, scatter, valid, activation=activation, restore_idx=restore
    )
    torch.testing.assert_close(logical, logical_out.reshape_as(x))
    torch.testing.assert_close(combined, logical_out.reshape_as(x)[scatter])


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
