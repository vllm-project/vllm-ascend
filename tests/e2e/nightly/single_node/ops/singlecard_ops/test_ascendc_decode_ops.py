#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import gc

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.fused_moe.gate_linear import _ascend_gate_linear_bf16_fp32
from vllm_ascend.ops.triton import sharded_indexer
from vllm_ascend.ops.triton.dcp import dcp_a2a
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

_SKIP_UNSUPPORTED_DEVICE = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Direct AscendC decode kernels are built only for A2/A3",
)


def _ref_pack_dcp_output_lse(
    partial_output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    softmax_sum: torch.Tensor | None = None,
    output_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference DCP BF16 pack matching dcp_a2a._encode_lse_fields."""
    num_tokens, num_heads, head_dim = partial_output.shape
    local_heads = num_heads // dcp_size
    out_f = partial_output.cpu()
    lse_f = softmax_lse.cpu().float().squeeze(-1)
    if softmax_sum is not None:
        lse_f = lse_f + torch.log(softmax_sum.cpu().float().squeeze(-1))
    if output_mask is not None:
        m = output_mask.cpu()
        out_f = out_f.clone()
        out_f[m] = 0
        lse_f = torch.where(m[:, None], torch.full_like(lse_f, -float("inf")), lse_f)

    bits = lse_f.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp_u = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    sig = frac | torch.where(exp_u == 0, torch.zeros_like(frac), torch.full_like(frac, 0x800000))
    invalid = exp_u >= 255
    is_zero = (bits & 0x7FFFFFFF) == 0
    c_int = torch.clamp(exp_u, min=1) + 1
    sign_f = torch.where((bits >> 31) != 0, -1.0, 1.0)
    f0 = torch.where(invalid, 0.0, torch.where(is_zero, 128.0, sign_f * c_int.float()))
    f1 = torch.where(invalid, 0.0, ((sig >> 16) & 0xFF).float())
    f2 = torch.where(invalid, 0.0, ((sig >> 8) & 0xFF).float())
    f3 = torch.where(invalid, 0.0, (sig & 0xFF).float())
    lse_bf16 = torch.stack([f0, f1, f2, f3], dim=-1).to(torch.bfloat16)
    packed = torch.cat([out_f, lse_bf16], dim=-1)
    return packed.permute(1, 0, 2).contiguous().view(dcp_size, local_heads, num_tokens, head_dim + 4)


def _ref_combine_fp32(
    partial_outputs: list[torch.Tensor],
    lses: list[torch.Tensor],
    local_output: torch.Tensor | None = None,
    local_lse: torch.Tensor | None = None,
    local_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 LSE-weighted combine."""
    outs = [t.cpu().float() for t in partial_outputs]
    lse_list = [lse_t.cpu().float().squeeze(-1) for lse_t in lses]
    if local_output is not None and local_lse is not None:
        loc_l = local_lse.cpu().float().squeeze(-1)
        if local_mask is not None:
            loc_l = torch.where(local_mask.cpu()[:, None], torch.full_like(loc_l, -float("inf")), loc_l)
        outs.append(local_output.cpu().float())
        lse_list.append(loc_l)
    stacked_o = torch.stack(outs, dim=0)  # [R, T, H, D]
    stacked_l = torch.stack(lse_list, dim=0)  # [R, T, H]
    valid = torch.isfinite(stacked_l)
    safe_l = torch.where(valid, stacked_l, torch.full_like(stacked_l, -float("inf")))
    max_l = safe_l.max(dim=0, keepdim=True).values
    any_valid = torch.isfinite(max_l)
    safe_max = torch.where(any_valid, max_l, torch.zeros_like(max_l))
    w = torch.where(valid, torch.exp(torch.where(valid, stacked_l - safe_max, torch.zeros_like(stacked_l))), 0.0)
    w_sum = w.sum(dim=0, keepdim=True)
    denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
    clean_o = torch.where(valid.unsqueeze(-1), stacked_o, torch.zeros_like(stacked_o))
    merged = (clean_o * w.unsqueeze(-1)).sum(dim=0) / denom.squeeze(0).unsqueeze(-1)
    return merged.to(torch.bfloat16)


def _ref_merge_owner_cpu(
    packed: torch.Tensor, rows: int, world: int, owner: int, interleave: int, topk: int
) -> torch.Tensor:
    """Exact CPU reference for presorted owner-sharded Top-K merge."""
    p = packed.cpu().view(world, rows, topk, 2)
    out = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    for r in range(rows):
        cands = []
        for w in range(world):
            ids = p[w, r, :, 0].tolist()
            scores = p[w, r, :, 1].contiguous().view(torch.float32).tolist()
            for gid, sc in zip(ids, scores):
                if gid >= 0 and sc == sc and abs(sc) < float("inf"):
                    sc_norm = 0.0 if sc == 0.0 else sc
                    cands.append((-sc_norm, gid, w))
        cands.sort()
        winners = cands[:topk]
        local_ids = []
        for _, gid, w in winners:
            if w == owner:
                blk = gid // interleave
                loc = (blk // world) * interleave + (gid - blk * interleave)
                local_ids.append(loc)
        if local_ids:
            out[r, 0, : len(local_ids)] = torch.tensor(local_ids, dtype=torch.int32)
    return out


def _decode_packed_lse_fp32(lse_bf16: torch.Tensor) -> torch.Tensor:
    """Decode the 4-BF16 packed LSE lane back to FP32."""
    c = lse_bf16[..., 0].float()
    hi = lse_bf16[..., 1].float()
    mid = lse_bf16[..., 2].float()
    lo = lse_bf16[..., 3].float()
    valid = c != 0.0
    sign = torch.where(c < 0.0, -1.0, 1.0)
    safe_exp = c.abs() - 128.0
    sig = hi * 65536.0 + mid * 256.0 + lo
    return torch.where(valid, sign * sig * torch.exp2(safe_exp - 23.0), torch.full_like(c, -float("inf")))


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "num_tokens,num_heads,head_dim,dcp_size", [(1, 16, 512, 8), (13, 64, 512, 16), (36, 16, 128, 1), (512, 16, 1024, 8)]
)
@pytest.mark.parametrize("head_major", [False, True])
@pytest.mark.parametrize("from_stats", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
@torch.inference_mode()
def test_dcp_pack_output_lse_accuracy(num_tokens, num_heads, head_dim, dcp_size, head_major, from_stats, use_mask):
    torch.manual_seed(42)
    out = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
    lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 10.0 - 5.0
    if head_major:
        out = out.transpose(0, 1).contiguous().transpose(0, 1)
        lse = lse.transpose(0, 1).contiguous().transpose(0, 1)
    # Inject special values: 0.0, -0.0, -inf, NaN
    lse[0, 0, 0] = 0.0
    if num_heads > 1:
        lse[0, 1, 0] = -0.0
    if num_heads > 2:
        lse[0, 2, 0] = -float("inf")
    if num_heads > 3:
        lse[0, 3, 0] = float("nan")

    softmax_sum = None
    if from_stats:
        softmax_sum = torch.rand(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 4.0 + 0.25
        # Mix strides: keep softmax_sum token-major even when lse is head-major.
    output_mask = None
    if use_mask:
        output_mask = (torch.arange(num_tokens, device="npu") % 5) == 0

    actual = dcp_a2a.pack_dcp_output_lse(
        out, lse, dcp_size, scatter_dim=1, softmax_sum=softmax_sum, output_mask=output_mask
    )
    expected = _ref_pack_dcp_output_lse(out, lse, dcp_size, softmax_sum=softmax_sum, output_mask=output_mask)
    if from_stats:
        # Hardware Ln may differ by <= 1 ULP in FP32; verify payload bit-exact and decoded LSE within 1e-5.
        assert torch.equal(actual.cpu()[..., :head_dim], expected[..., :head_dim])
        d_act = _decode_packed_lse_fp32(actual.cpu()[..., head_dim:])
        d_exp = _decode_packed_lse_fp32(expected[..., head_dim:])
        finite = torch.isfinite(d_exp)
        assert torch.equal(torch.isfinite(d_act), finite)
        torch.testing.assert_close(d_act[finite], d_exp[finite], atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(actual.cpu(), expected)


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "dcp_size,num_tokens,num_heads,head_dim",
    [(1, 4, 4, 128), (8, 13, 4, 512), (16, 36, 4, 512), (8, 4, 2, 1024), (16, 512, 1, 512)],
)
@pytest.mark.parametrize("has_local", [False, True])
@pytest.mark.parametrize("use_local_mask", [False, True])
@torch.inference_mode()
def test_dcp_lse_combine_accuracy_and_extreme_lse(dcp_size, num_tokens, num_heads, head_dim, has_local, use_local_mask):
    if use_local_mask and not has_local:
        return
    torch.manual_seed(123)
    partials = [
        torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu") for _ in range(dcp_size)
    ]
    lses = [
        torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0 - 2.0 for _ in range(dcp_size)
    ]
    # Test extreme negative LSE (-200.0) with invalid peer rank to guard against exp(+inf) * 0 = NaN.
    if dcp_size >= 2:
        for r in range(dcp_size - 1):
            lses[r][0, 0, 0] = -200.0 - r
        lses[dcp_size - 1][0, 0, 0] = -float("inf")
        partials[dcp_size - 1][0, 0, :] = float("nan")
    # Test all-invalid row when num_tokens >= 2.
    if num_tokens >= 2:
        for r in range(dcp_size):
            lses[r][1, 0, 0] = -float("inf")

    packed_ranks = [
        torch.ops._C_ascend.dcp_pack_output_lse(partials[r], lses[r], 1, None, None) for r in range(dcp_size)
    ]
    recv = torch.cat(packed_ranks, dim=0).contiguous()

    local_out, local_lse, local_mask = None, None, None
    if has_local:
        local_out = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
        local_out = local_out.transpose(0, 1).contiguous().transpose(0, 1)
        local_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0 - 2.0
        if num_tokens >= 2:
            local_lse[1, 0, 0] = -float("inf")
        if use_local_mask:
            local_mask = (torch.arange(num_tokens, device="npu") % 3) == 0

    actual = dcp_a2a.fused_dcp_lse_combine(
        recv,
        head_dim,
        scatter_dim=1,
        return_lse=False,
        local_output=local_out,
        local_lse=local_lse,
        local_output_mask=local_mask,
    )
    expected = _ref_combine_fp32(partials, lses, local_out, local_lse, local_mask)
    assert not torch.isnan(actual.cpu()).any(), "dcp_lse_combine produced NaN"
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=2e-2, rtol=2e-2)


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "world,owner,interleave,rows,mode",
    [
        (1, 0, 128, 4, "uniform"),
        (3, 1, 64, 5, "uniform"),
        (8, 3, 1, 8, "skewed"),
        (16, 7, 128, 12, "uniform"),
        (16, 2, 128, 6, "ties"),
        (16, 5, 128, 4, "skewed"),
        (32, 15, 64, 4, "uniform"),
        (16, 0, 128, 0, "uniform"),
    ],
)
@torch.inference_mode()
def test_sharded_indexer_merge_owner_exact(world, owner, interleave, rows, mode):
    torch.manual_seed(7)
    topk = sharded_indexer.MAX_FUSED_TOPK
    packed = torch.empty((world * rows, topk, 2), dtype=torch.int32)
    for w in range(world):
        for r in range(rows):
            n_valid = topk if (r % 3 != 2) else (topk // 4)
            local_ids = torch.arange(n_valid, dtype=torch.int32) * 2
            blk = local_ids // interleave
            gids = local_ids + (blk * (world - 1) + w) * interleave
            if mode == "ties":
                scores = torch.full((n_valid,), 1.5 if (r % 2 == 0) else -0.0, dtype=torch.float32)
            elif mode == "skewed":
                base = 10.0 if w == (owner + 1) % world else 0.0
                scores = torch.randn(n_valid, dtype=torch.float32) + base
            else:
                scores = torch.randn(n_valid, dtype=torch.float32)
            # Sort descending by score, ascending by gid.
            order = sorted(range(n_valid), key=lambda i: (-float(scores[i].item()), int(gids[i].item())))
            ids_sorted = torch.full((topk,), -1, dtype=torch.int32)
            sc_sorted = torch.full((topk,), -float("inf"), dtype=torch.float32)
            if n_valid > 0:
                idx_t = torch.tensor(order, dtype=torch.long)
                ids_sorted[:n_valid] = gids[idx_t]
                sc_sorted[:n_valid] = scores[idx_t]
            packed[w * rows + r, :, 0] = ids_sorted
            packed[w * rows + r, :, 1] = sc_sorted.view(torch.int32)

    packed_npu = packed.npu()
    actual = sharded_indexer.merge_packed_candidates(
        packed_npu,
        rows,
        world,
        topk,
        local_rank=owner,
        interleave=interleave,
        presorted=True,
        owner_sharded=True,
    )
    expected = _ref_merge_owner_cpu(packed, rows, world, owner, interleave, topk)
    assert torch.equal(actual.cpu(), expected)


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 8, 12, 16])
@pytest.mark.parametrize(
    "k,n", [(256, 16), (768, 128), (7168, 256), (7168, 896), (7168, 1536), (7168, 2048), (12288, 256)]
)
@pytest.mark.parametrize("out_fp32", [True, False])
@torch.inference_mode()
def test_tiny_m_bf16_gemv_accuracy(m, k, n, out_fp32):
    torch.manual_seed(99)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="npu") * 0.05
    w = torch.randn(n, k, dtype=torch.bfloat16, device="npu") * 0.05
    actual = torch.ops._C_ascend.tiny_m_bf16_gemv(x, w, out_fp32)
    expected_f32 = (x.float() @ w.float().t()).cpu()
    if out_fp32:
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual.cpu(), expected_f32, atol=5e-3, rtol=1e-2)
    else:
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual.cpu().float(), expected_f32.to(torch.bfloat16).float(), atol=2e-2, rtol=2e-2)


@_SKIP_UNSUPPORTED_DEVICE
@torch.inference_mode()
def test_gate_linear_custom_op_and_aclgraph_replay():
    """Verify AscendGateLinear custom op (M<=16 vs M>16) and ACLGraph capture/replay for all 4 ops."""
    torch.manual_seed(2026)
    x_tiny = torch.randn(4, 7168, dtype=torch.bfloat16, device="npu") * 0.05
    x_large = torch.randn(32, 7168, dtype=torch.bfloat16, device="npu") * 0.05
    w = torch.randn(896, 7168, dtype=torch.bfloat16, device="npu") * 0.05

    y_tiny = _ascend_gate_linear_bf16_fp32(x_tiny, w)
    y_large = _ascend_gate_linear_bf16_fp32(x_large, w)
    torch.testing.assert_close(y_tiny.cpu(), (x_tiny.float() @ w.float().t()).cpu(), atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(y_large.cpu(), (x_large.float() @ w.float().t()).cpu(), atol=5e-3, rtol=1e-2)

    # Verify Meta / FakeTensorMode symbolic tracing.
    with FakeTensorMode():
        po = torch.empty(4, 64, 512, dtype=torch.bfloat16, device="npu:0")
        lse = torch.empty(4, 64, 1, dtype=torch.float32, device="npu:0")
        send = torch.ops._C_ascend.dcp_pack_output_lse(po, lse, 16, None, None)
        assert send.shape == (16, 4, 4, 516)
        comb = torch.ops._C_ascend.dcp_lse_combine(send, 512, None, None, None)
        assert comb.shape == (4, 4, 512)
        pk = torch.empty(16 * 4, 2048, 2, dtype=torch.int32, device="npu:0")
        mo = torch.empty(4, 1, 2048, dtype=torch.int32, device="npu:0")
        torch.ops._C_ascend.sharded_indexer_merge_owner(pk, mo, 4, 16, 0, 128, 2048)
        gm = torch.ops._C_ascend.tiny_m_bf16_gemv(
            torch.empty(4, 7168, dtype=torch.bfloat16, device="npu:0"),
            torch.empty(896, 7168, dtype=torch.bfloat16, device="npu:0"),
            True,
        )
        assert gm.shape == (4, 896) and gm.dtype == torch.float32

    # ACLGraph capture + replay of all 4 AscendC ops.
    po_g = torch.randn(4, 64, 512, dtype=torch.bfloat16, device="npu")
    lse_g = torch.randn(4, 64, 1, dtype=torch.float32, device="npu")
    pk_g = torch.full((16 * 4, 2048, 2), -1, dtype=torch.int32, device="npu")
    out_m_eager = torch.empty((4, 1, 2048), dtype=torch.int32, device="npu")
    out_m_graph = torch.empty((4, 1, 2048), dtype=torch.int32, device="npu")

    # Eager baseline
    s_ref = torch.ops._C_ascend.dcp_pack_output_lse(po_g, lse_g, 16, None, None)
    c_ref = torch.ops._C_ascend.dcp_lse_combine(s_ref, 512, None, None, None)
    torch.ops._C_ascend.sharded_indexer_merge_owner(pk_g, out_m_eager, 4, 16, 0, 128, 2048)
    g_ref = torch.ops.vllm.ascend_gate_linear_bf16_fp32(x_tiny, w)
    torch.npu.synchronize()

    # Warmup + Capture
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        s_g = torch.ops._C_ascend.dcp_pack_output_lse(po_g, lse_g, 16, None, None)
        c_g = torch.ops._C_ascend.dcp_lse_combine(s_g, 512, None, None, None)
        torch.ops._C_ascend.sharded_indexer_merge_owner(pk_g, out_m_graph, 4, 16, 0, 128, 2048)
        g_g = torch.ops.vllm.ascend_gate_linear_bf16_fp32(x_tiny, w)
    graph.replay()
    torch.npu.synchronize()

    assert torch.equal(s_g.cpu(), s_ref.cpu())
    assert torch.equal(c_g.cpu(), c_ref.cpu())
    assert torch.equal(out_m_graph.cpu(), out_m_eager.cpu())
    assert torch.equal(g_g.cpu(), g_ref.cpu())

    gc.collect()
    torch.npu.empty_cache()
