# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
from vllm_ascend.models.glm5next.ops import causal_conv1d as conv_mod
from vllm_ascend.models.glm5next.ops import direct_kda_3in1_a3 as mod
from vllm_ascend.models.glm5next.ops import kda as glm_kda_ops


def _make_fake_o_norm(dev: torch.device, eps: float = 1e-6):
    def _forward_native(self, x, g):
        return x

    _forward_native.__module__ = "vllm.third_party.flash_linear_attention.ops.kda"
    cls = type(
        "FusedRMSNormGated",
        (),
        {
            "__module__": "vllm.third_party.flash_linear_attention.ops.kda",
            "forward_native": _forward_native,
        },
    )
    obj = cls()
    obj._forward_method = obj.forward_native
    obj.activation = "sigmoid"
    obj.bias = None
    obj.norm_before_gate = True
    obj.group_size = None
    obj.weight = torch.ones(128, dtype=torch.float32, device=dev)
    obj.eps = eps
    obj._forward_hooks = {}
    obj._forward_pre_hooks = {}
    return obj


def test_direct_kda_3in1_device_odd_head_and_packed_strides_parity(monkeypatch):
    """Device parity for fused 3-in-1 with odd H=5, packed strides, padding, shared-page, and low-norm Q/K."""
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    try:
        import torch_npu

        is_a3 = device_type_from_runtime_soc(int(torch_npu.npu.get_soc_version())) == AscendDeviceType.A3
    except Exception:
        is_a3 = False
    if not is_a3:
        pytest.skip("Ascend 910C A3 device required")

    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    dev = torch.device("npu:0")
    assert mod.preload_direct_kda_3in1_ext(dev) is True
    aiv_cores = mod._get_vector_core_count()
    assert aiv_cores >= 1

    def _ref_3in1(
        qkv_raw,
        cw,
        cs,
        g1,
        beta,
        g2,
        ss,
        cu,
        cidx,
        sidx,
        acc,
        a_log,
        dt_bias,
        onw,
        eps,
        lb,
        *,
        null_conv_slot_id: int = -1,
    ):
        T, dim = qkv_raw.shape
        H = g1.shape[2]
        proj = H * 128
        cs_out = cs.clone()
        ss_out = ss.clone().float()
        out = torch.zeros((1, T, H, 128), dtype=torch.bfloat16)
        wf = cw.float()
        exp_a = torch.exp(a_log.float())
        dt = dt_bias.float().view(H, 128)
        onw_f = onw.float()
        scale = 128.0**-0.5
        B = cu.numel() - 1
        for b in range(B):
            s0, s1 = int(cu[b]), int(cu[b + 1])
            seq_len = s1 - s0
            if seq_len <= 0:
                continue
            cslot = int(cidx[b])
            conv_valid = 0 <= cslot < cs.shape[0] and cslot != null_conv_slot_id
            if conv_valid:
                init_off = min(max(int(acc[b]) - 1, 0), cs.shape[1] - 3)
                window = torch.cat([cs[cslot, init_off : init_off + 3], qkv_raw[s0:s1]], dim=0)
                cs_out[cslot, : 2 + seq_len] = window[1 : 3 + seq_len]
                win_f = window.float()
                conv_y = torch.empty((seq_len, dim), dtype=torch.bfloat16)
                for t in range(seq_len):
                    y = ((win_f[t] * wf[0] + win_f[t + 1] * wf[1]) + win_f[t + 2] * wf[2]) + win_f[t + 3] * wf[3]
                    conv_y[t] = (y / (1.0 + torch.exp(-y))).to(torch.bfloat16)
                q_s, k_s, v_s = conv_y.split(proj, dim=-1)
                q_s = q_s.view(seq_len, H, 128).float()
                k_s = k_s.view(seq_len, H, 128).float()
                v_s = v_s.view(seq_len, H, 128).float()
            else:
                q_s = torch.zeros((seq_len, H, 128), dtype=torch.float32)
                k_s = torch.zeros((seq_len, H, 128), dtype=torch.float32)
                v_s = torch.zeros((seq_len, H, 128), dtype=torch.float32)
            cur = ss_out[int(sidx[b, int(acc[b]) - 1])].clone()
            for step in range(seq_len):
                tok = s0 + step
                qv, kv, vv = q_s[step], k_s[step], v_s[step]
                # Match stock fla_npu.ops.ascendc.recurrent_kda Q/K L2 normalization:
                # exact x / sqrt(sum(x^2)) with zero-norm guard (verified on NPU at 1e-8..1e-4).
                qn = torch.sqrt((qv * qv).sum(dim=-1, keepdim=True))
                kn = torch.sqrt((kv * kv).sum(dim=-1, keepdim=True))
                qv = torch.where(qn > 0, qv * (scale / qn), qv * scale)
                kv = torch.where(kn > 0, kv / kn, kv)
                decay = torch.exp(lb * torch.sigmoid(exp_a[:, None] * (g1[0, tok].float() + dt)))
                bv = torch.sigmoid(beta[0, tok].float())[:, None]
                decayed = cur * decay[:, None, :]
                delta = (vv - (decayed * kv[:, None, :]).sum(dim=-1)) * bv
                cur = decayed + delta[:, :, None] * kv[:, None, :]
                ss_out[int(sidx[b, step])] = cur
                attn = (cur * qv[:, None, :]).sum(dim=-1).to(torch.bfloat16).float()
                rstd = torch.rsqrt((attn * attn).mean(dim=-1, keepdim=True) + eps)
                out[0, tok] = ((attn * rstd) * onw_f[None, :] * torch.sigmoid(g2[tok].float())).to(torch.bfloat16)
        return out, cs_out, ss_out

    torch.manual_seed(31)
    for heads, stride, b, seq_len in ((5, 2181, 2, 3), (4, 1796, 3, 4), (8, 3336, 2, 4)):
        dim = 3 * heads * 128
        proj = heads * 128
        tokens = b * seq_len
        packed = torch.randn((tokens, stride), dtype=torch.bfloat16, device=dev) * 0.2
        qkv_raw = packed[:, :dim]
        raw_beta = packed[:, dim : dim + heads].unsqueeze(0)
        raw_gate1 = torch.randn((1, tokens, heads, 128), dtype=torch.bfloat16, device=dev) * 0.2
        gate2 = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=dev) * 0.2
        cw = torch.randn((4, dim), dtype=torch.bfloat16, device=dev) * 0.2
        cs_back = torch.randn((b + 2, 8, dim), dtype=torch.bfloat16, device=dev) * 0.2
        cs_init = cs_back[:, :6, :].clone()
        cs_got = cs_back[:, :6, :]
        ss_init = torch.randn((tokens + 2, heads, 128, 128), dtype=torch.float32, device=dev) * 0.05
        ss_got = ss_init.clone()
        cu = torch.arange(0, tokens + 1, seq_len, dtype=torch.int32, device=dev)
        cidx = torch.arange(b, dtype=torch.int32, device=dev)
        sidx = torch.arange(tokens, dtype=torch.int32, device=dev).view(b, seq_len)
        acc = torch.ones((b,), dtype=torch.int32, device=dev)
        a_log = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.1
        dt_bias = torch.randn((proj,), dtype=torch.float32, device=dev) * 0.1
        o_norm = _make_fake_o_norm(dev, eps=1e-6)
        out_got = mod.try_direct_kda_3in1(
            qkv_raw,
            cw,
            cs_got,
            raw_gate1,
            raw_beta,
            gate2,
            ss_got,
            cu,
            cidx,
            sidx,
            a_log,
            dt_bias,
            o_norm,
            lower_bound=-5.0,
            num_accepted_tokens=acc,
            num_spec=seq_len - 1,
            max_seq_len_per_req=seq_len,
        )
        assert out_got is not None
        torch.npu.synchronize()
        out_ref, cs_ref, ss_ref = _ref_3in1(
            qkv_raw.cpu(),
            cw.cpu(),
            cs_init.cpu(),
            raw_gate1.cpu(),
            raw_beta.cpu(),
            gate2.cpu(),
            ss_init.cpu(),
            cu.cpu(),
            cidx.cpu(),
            sidx.cpu(),
            acc.cpu(),
            a_log.cpu(),
            dt_bias.cpu(),
            o_norm.weight.cpu(),
            1e-6,
            -5.0,
        )
        torch.testing.assert_close(out_got.cpu().float(), out_ref.float(), atol=3e-2, rtol=3e-2)
        assert torch.equal(cs_got.cpu(), cs_ref)
        torch.testing.assert_close(ss_got.cpu(), ss_ref, atol=3e-3, rtol=3e-3)

    # Plain decode at T == B == 3 with interior inactive row cu=[0,1,1,2] and distinct input rows:
    # 3-in-1 must fall back (returning None) so stock 2D Conv1d maps request 2 to input row 2.
    heads_p = 4
    dim_p = 3 * heads_p * 128
    qkv_p = torch.zeros((3, dim_p), dtype=torch.bfloat16, device=dev)
    qkv_p[0].fill_(0.25)
    qkv_p[1].fill_(-0.75)
    qkv_p[2].fill_(0.50)
    cw_p = torch.randn((4, dim_p), dtype=torch.bfloat16, device=dev) * 0.2
    cs_p_back = torch.randn((4, 5, dim_p), dtype=torch.bfloat16, device=dev) * 0.2
    cs_p_init = cs_p_back[:, :3, :].clone()
    cs_p = cs_p_back[:, :3, :]
    g1_p = torch.randn((1, 3, heads_p, 128), dtype=torch.bfloat16, device=dev) * 0.2
    beta_p = torch.randn((1, 3, heads_p), dtype=torch.bfloat16, device=dev) * 0.2
    g2_p = torch.randn((3, heads_p, 128), dtype=torch.bfloat16, device=dev) * 0.2
    ss_p = torch.randn((4, heads_p, 128, 128), dtype=torch.float32, device=dev) * 0.05
    cu_p = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=dev)
    cidx_p = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    sidx_p = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    a_log_p = torch.randn((heads_p,), dtype=torch.float32, device=dev) * 0.1
    dt_p = torch.randn((heads_p * 128,), dtype=torch.float32, device=dev) * 0.1
    o_norm_p = _make_fake_o_norm(dev, eps=1e-6)
    assert (
        mod.try_direct_kda_3in1(
            qkv_p,
            cw_p,
            cs_p,
            g1_p,
            beta_p,
            g2_p,
            ss_p,
            cu_p,
            cidx_p,
            sidx_p,
            a_log_p,
            dt_p,
            o_norm_p,
            lower_bound=-5.0,
            num_accepted_tokens=None,
            num_spec=0,
            max_seq_len_per_req=1,
            all_rows_active_single_token=False,
        )
        is None
    )
    assert torch.equal(cs_p.cpu(), cs_p_init.cpu())
    # Verify stock non-contiguous 2D Conv1d uses input row 2 (not row 1) for request 2's persistent state.
    cs_stock_back = cs_p_back.clone()
    cs_stock_ref = cs_stock_back[:, :3, :]
    conv_mod.causal_conv1d(qkv_p, cw_p, cs_stock_ref, cu_p, cidx_p, run_mode=1, num_accepted_tokens=None)
    torch.npu.synchronize()
    assert torch.equal(cs_stock_ref[2, 2].cpu(), qkv_p[2].cpu())
    assert torch.equal(cs_stock_ref[1].cpu(), cs_p_init[1].cpu())

    # ACLGraph capture/replay regression for plain T == B == 3:
    # Capture with all-active cu=[0,1,2,3] and all_rows_active_single_token=True must refuse
    # 3-in-1 (both Python wrapper and direct C++ binding) so the graph captures the separate
    # 2D-safe Conv1d path, and mutating cu in-place to [0,1,1,2] before replay still updates
    # slot 2 from row 2 (not row 1) and leaves inactive slot 1 untouched.
    cu_cap = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    cs_cap_back = cs_p_back.clone()
    cs_cap = cs_cap_back[:, :3, :]
    out_cap_buf = torch.empty((1, 3, heads_p, 128), dtype=torch.bfloat16, device=dev)
    native_3in1 = torch.ops._C_ascend.glm5next_direct_kda_3in1
    cap_py_res = "unset"
    cap_cpp_res = "unset"
    cap_conv_out = None
    g_plain = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(g_plain):
        cap_py_res = mod.try_direct_kda_3in1(
            qkv_p,
            cw_p,
            cs_cap,
            g1_p,
            beta_p,
            g2_p,
            ss_p,
            cu_cap,
            cidx_p,
            sidx_p,
            a_log_p,
            dt_p,
            o_norm_p,
            lower_bound=-5.0,
            num_accepted_tokens=None,
            output_buffer=out_cap_buf,
            num_spec=0,
            max_seq_len_per_req=1,
            all_rows_active_single_token=True,
        )
        cap_cpp_res = native_3in1(
            qkv_p,
            cw_p,
            cs_cap,
            g1_p,
            beta_p,
            g2_p,
            ss_p,
            cu_cap,
            cidx_p,
            sidx_p,
            None,
            a_log_p,
            dt_p,
            o_norm_p.weight,
            out_cap_buf,
            128.0**-0.5,
            -5.0,
            1e-6,
            aiv_cores,
            True,
            True,
        )
        cap_conv_out = conv_mod.causal_conv1d(qkv_p, cw_p, cs_cap, cu_cap, cidx_p, run_mode=1, num_accepted_tokens=None)
    assert cap_py_res is None, "Plain T == B 3-in-1 must fall back during ACLGraph capture"
    assert cap_cpp_res is None, "Plain T == B 3-in-1 C++ binding must fall back during ACLGraph capture"
    assert cap_conv_out is not None
    cs_cap_back.copy_(cs_p_back)
    cu_cap.copy_(cu_p)
    g_plain.replay()
    torch.npu.synchronize()
    assert torch.equal(cs_cap[2, 2].cpu(), qkv_p[2].cpu())
    assert torch.equal(cs_cap[1].cpu(), cs_p_init[1].cpu())

    # Speculative T == B must fall back cleanly in the C++ binding (stock 2D Conv1d parity).
    cu_spec_eq = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    cidx_spec_eq = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    sidx_spec_eq = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=dev)
    acc_spec_eq = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    cs_eq_back = torch.randn((4, 8, dim_p), dtype=torch.bfloat16, device=dev) * 0.2
    cs_eq = cs_eq_back[:, :6, :]
    cs_eq_init = cs_eq.clone()
    ss_eq = ss_p.clone()
    assert (
        mod.try_direct_kda_3in1(
            qkv_p[:2],
            cw_p,
            cs_eq,
            g1_p[:, :2],
            beta_p[:, :2],
            g2_p[:2],
            ss_eq,
            cu_spec_eq,
            cidx_spec_eq,
            sidx_spec_eq,
            a_log_p,
            dt_p,
            o_norm_p,
            lower_bound=-5.0,
            num_accepted_tokens=acc_spec_eq,
            num_spec=1,
            max_seq_len_per_req=1,
        )
        is None
    )
    assert torch.equal(cs_eq.cpu(), cs_eq_init.cpu())
    assert torch.equal(ss_eq.cpu(), ss_p.cpu())

    # 1) Padded output (actual_tokens < total_tokens) AND zero live tokens (actual_tokens == 0)
    #    exercising ZeroPaddingRows on device.
    heads_z = 4
    dim_z = 3 * heads_z * 128
    packed_z = torch.randn((5, 1796), dtype=torch.bfloat16, device=dev) * 0.2
    qkv_z = packed_z[:, :dim_z]
    beta_z = packed_z[:, dim_z : dim_z + heads_z].unsqueeze(0)
    g1_z = torch.randn((1, 5, heads_z, 128), dtype=torch.bfloat16, device=dev) * 0.2
    g2_z = torch.randn((5, heads_z, 128), dtype=torch.bfloat16, device=dev) * 0.2
    cw_z = torch.randn((4, dim_z), dtype=torch.bfloat16, device=dev) * 0.2
    cs_z_back = torch.randn((4, 8, dim_z), dtype=torch.bfloat16, device=dev) * 0.2
    cs_z_init = cs_z_back[:, :6, :].clone()
    cs_z_got = cs_z_back[:, :6, :]
    ss_z_init = torch.randn((12, heads_z, 128, 128), dtype=torch.float32, device=dev) * 0.05
    ss_z_got = ss_z_init.clone()
    cu_z = torch.tensor([0, 3, 5, 5], dtype=torch.int32, device=dev)
    cidx_z = torch.tensor([1, 2, -1], dtype=torch.int32, device=dev)
    sidx_z = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int32, device=dev)
    acc_z = torch.tensor([1, 1, 1], dtype=torch.int32, device=dev)
    a_log_z = torch.randn((heads_z,), dtype=torch.float32, device=dev) * 0.1
    dt_z = torch.randn((heads_z * 128,), dtype=torch.float32, device=dev) * 0.1
    o_norm_z = _make_fake_o_norm(dev, eps=1e-6)
    out_z_buf = torch.full((1, 9, heads_z, 128), 7.5, dtype=torch.bfloat16, device=dev)
    out_z_got = mod.try_direct_kda_3in1(
        qkv_z,
        cw_z,
        cs_z_got,
        g1_z,
        beta_z,
        g2_z,
        ss_z_got,
        cu_z,
        cidx_z,
        sidx_z,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_z,
        output_buffer=out_z_buf,
        num_spec=3,
        max_seq_len_per_req=3,
    )
    assert out_z_got is out_z_buf
    torch.npu.synchronize()
    out_z_ref, cs_z_ref, ss_z_ref = _ref_3in1(
        qkv_z.cpu(),
        cw_z.cpu(),
        cs_z_init.cpu(),
        g1_z.cpu(),
        beta_z.cpu(),
        g2_z.cpu(),
        ss_z_init.cpu(),
        cu_z.cpu(),
        cidx_z.cpu(),
        sidx_z.cpu(),
        acc_z.cpu(),
        a_log_z.cpu(),
        dt_z.cpu(),
        o_norm_z.weight.cpu(),
        1e-6,
        -5.0,
    )
    torch.testing.assert_close(out_z_got[0, :5].cpu().float(), out_z_ref[0, :5].float(), atol=3e-2, rtol=3e-2)
    assert torch.equal(out_z_got[0, 5:].cpu(), torch.zeros((4, heads_z, 128), dtype=torch.bfloat16))
    assert torch.equal(cs_z_got.cpu(), cs_z_ref)
    torch.testing.assert_close(ss_z_got.cpu(), ss_z_ref, atol=3e-3, rtol=3e-3)

    # Zero live tokens (T=4, B=2, cu=[0, 0, 0], max_seq_len_per_req=2):
    # bridge dispatches to kernel and ZeroPaddingRows(0) zeros all output rows while leaving states untouched.
    cs_zero_back = cs_z_back.clone()
    cs_zero_got = cs_zero_back[:, :6, :]
    cs_zero_init = cs_zero_got.clone()
    ss_zero_got = ss_z_init.clone()
    cu_zero = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    cidx_zero = torch.tensor([0, 0], dtype=torch.int32, device=dev)
    sidx_zero = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=dev)
    acc_zero = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    out_zero_buf = torch.full((1, 6, heads_z, 128), 7.5, dtype=torch.bfloat16, device=dev)
    out_zero_got = mod.try_direct_kda_3in1(
        qkv_z[:4],
        cw_z,
        cs_zero_got,
        g1_z[:, :4],
        beta_z[:, :4],
        g2_z[:4],
        ss_zero_got,
        cu_zero,
        cidx_zero,
        sidx_zero,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_zero,
        output_buffer=out_zero_buf,
        num_spec=3,
        max_seq_len_per_req=2,
        null_conv_slot_id=0,
    )
    assert out_zero_got is out_zero_buf
    torch.npu.synchronize()
    assert torch.equal(out_zero_got.cpu(), torch.zeros_like(out_zero_got.cpu()))
    assert torch.equal(cs_zero_got.cpu(), cs_zero_init.cpu())
    assert torch.equal(ss_zero_got.cpu(), ss_z_init.cpu())

    # 2) Shared-page interleaved Conv1d/SSM state storage exercising conv_ssm_disjoint() in binding.
    num_pages = 8
    conv_len_sp = 6
    conv_slot_bytes = conv_len_sp * dim_z * 2
    ssm_slot_bytes = heads_z * 128 * 128 * 4
    page_bytes = conv_slot_bytes + ssm_slot_bytes
    page_pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=dev)
    cs_sp = torch.as_strided(
        page_pool.view(torch.bfloat16).reshape(-1),
        size=(num_pages, conv_len_sp, dim_z),
        stride=(page_bytes // 2, dim_z, 1),
        storage_offset=0,
    )
    ss_sp = torch.as_strided(
        page_pool.view(torch.float32).reshape(-1),
        size=(num_pages, heads_z, 128, 128),
        stride=(page_bytes // 4, 128 * 128, 128, 1),
        storage_offset=conv_slot_bytes // 4,
    )
    cs_sp.copy_(torch.randn((num_pages, conv_len_sp, dim_z), dtype=torch.bfloat16, device=dev) * 0.2)
    ss_sp.copy_(torch.randn((num_pages, heads_z, 128, 128), dtype=torch.float32, device=dev) * 0.05)
    cs_sp_init = cs_sp.clone()
    ss_sp_init = ss_sp.clone()
    cu_sp = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
    cidx_sp = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    sidx_sp = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device=dev)
    acc_sp = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    out_sp_got = mod.try_direct_kda_3in1(
        qkv_z,
        cw_z,
        cs_sp,
        g1_z,
        beta_z,
        g2_z,
        ss_sp,
        cu_sp,
        cidx_sp,
        sidx_sp,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_sp,
        num_spec=3,
        max_seq_len_per_req=3,
    )
    assert out_sp_got is not None
    torch.npu.synchronize()
    out_sp_ref, cs_sp_ref, ss_sp_ref = _ref_3in1(
        qkv_z.cpu(),
        cw_z.cpu(),
        cs_sp_init.cpu(),
        g1_z.cpu(),
        beta_z.cpu(),
        g2_z.cpu(),
        ss_sp_init.cpu(),
        cu_sp.cpu(),
        cidx_sp.cpu(),
        sidx_sp.cpu(),
        acc_sp.cpu(),
        a_log_z.cpu(),
        dt_z.cpu(),
        o_norm_z.weight.cpu(),
        1e-6,
        -5.0,
    )
    torch.testing.assert_close(out_sp_got.cpu().float(), out_sp_ref.float(), atol=3e-2, rtol=3e-2)
    assert torch.equal(cs_sp.cpu(), cs_sp_ref)
    torch.testing.assert_close(ss_sp.cpu(), ss_sp_ref, atol=3e-3, rtol=3e-3)

    # Same-page truly overlapping Conv1d/SSM pair (32B-aligned, delta = conv_slot_bytes - 4096 < conv_slot_bytes):
    # conv_ssm_disjoint() must reject (return None) and leave BOTH Conv1d and SSM states bit-for-bit untouched.
    overlap_offset_bytes = conv_slot_bytes - 4096
    assert overlap_offset_bytes > 0 and (overlap_offset_bytes % 32) == 0
    ss_ov = torch.as_strided(
        page_pool.view(torch.float32).reshape(-1),
        size=(num_pages, heads_z, 128, 128),
        stride=(page_bytes // 4, 128 * 128, 128, 1),
        storage_offset=overlap_offset_bytes // 4,
    )
    cs_ov_init = cs_sp.clone()
    ss_ov_init = ss_ov.clone()
    out_ov = mod.try_direct_kda_3in1(
        qkv_z,
        cw_z,
        cs_sp,
        g1_z,
        beta_z,
        g2_z,
        ss_ov,
        cu_sp,
        cidx_sp,
        sidx_sp,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_sp,
        num_spec=3,
        max_seq_len_per_req=3,
    )
    assert out_ov is None
    torch.npu.synchronize()
    assert torch.equal(cs_sp.cpu(), cs_ov_init.cpu())
    assert torch.equal(ss_ov.cpu(), ss_ov_init.cpu())

    # 3) Contiguous and strided convolution-state sentinel handling.
    cu_null = torch.tensor([0, 3, 5, 5], dtype=torch.int32, device=dev)
    cidx_null = torch.tensor([0, 1, 0], dtype=torch.int32, device=dev)
    sidx_null = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int32, device=dev)
    acc_null = torch.tensor([1, 1, 1], dtype=torch.int32, device=dev)

    # With null_conv_slot_id=0: slot 0 is reserved NULL_BLOCK_ID and must remain untouched.
    cs_null0_back = cs_z_back.clone()
    cs_null0 = cs_null0_back[:, :6, :]
    cs_null0_init = cs_null0.clone()
    ss_null0 = ss_z_init.clone()
    out_null0 = mod.try_direct_kda_3in1(
        qkv_z,
        cw_z,
        cs_null0,
        g1_z,
        beta_z,
        g2_z,
        ss_null0,
        cu_null,
        cidx_null,
        sidx_null,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_null,
        num_spec=3,
        max_seq_len_per_req=3,
        null_conv_slot_id=0,
    )
    assert out_null0 is not None
    torch.npu.synchronize()
    out_null0_ref, cs_null0_ref, ss_null0_ref = _ref_3in1(
        qkv_z.cpu(),
        cw_z.cpu(),
        cs_null0_init.cpu(),
        g1_z.cpu(),
        beta_z.cpu(),
        g2_z.cpu(),
        ss_z_init.cpu(),
        cu_null.cpu(),
        cidx_null.cpu(),
        sidx_null.cpu(),
        acc_null.cpu(),
        a_log_z.cpu(),
        dt_z.cpu(),
        o_norm_z.weight.cpu(),
        1e-6,
        -5.0,
        null_conv_slot_id=0,
    )
    assert torch.equal(cs_null0[0].cpu(), cs_null0_init[0].cpu())
    assert torch.equal(cs_null0.cpu(), cs_null0_ref)
    torch.testing.assert_close(out_null0.cpu().float(), out_null0_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(ss_null0.cpu(), ss_null0_ref, atol=3e-3, rtol=3e-3)

    # With null_conv_slot_id=-1 (staged path): slot 0 is a normal live slot and MUST be updated.
    cs_nullm1_back = cs_z_back.clone()
    cs_nullm1 = cs_nullm1_back[:, :6, :]
    cs_nullm1_init = cs_nullm1.clone()
    ss_nullm1 = ss_z_init.clone()
    out_nullm1 = mod.try_direct_kda_3in1(
        qkv_z,
        cw_z,
        cs_nullm1,
        g1_z,
        beta_z,
        g2_z,
        ss_nullm1,
        cu_null,
        cidx_null,
        sidx_null,
        a_log_z,
        dt_z,
        o_norm_z,
        lower_bound=-5.0,
        num_accepted_tokens=acc_null,
        num_spec=3,
        max_seq_len_per_req=3,
        null_conv_slot_id=-1,
    )
    assert out_nullm1 is not None
    torch.npu.synchronize()
    out_nullm1_ref, cs_nullm1_ref, ss_nullm1_ref = _ref_3in1(
        qkv_z.cpu(),
        cw_z.cpu(),
        cs_nullm1_init.cpu(),
        g1_z.cpu(),
        beta_z.cpu(),
        g2_z.cpu(),
        ss_z_init.cpu(),
        cu_null.cpu(),
        cidx_null.cpu(),
        sidx_null.cpu(),
        acc_null.cpu(),
        a_log_z.cpu(),
        dt_z.cpu(),
        o_norm_z.weight.cpu(),
        1e-6,
        -5.0,
        null_conv_slot_id=-1,
    )
    assert not torch.equal(cs_nullm1[0].cpu(), cs_nullm1_init[0].cpu())
    assert torch.equal(cs_nullm1.cpu(), cs_nullm1_ref)
    torch.testing.assert_close(out_nullm1.cpu().float(), out_nullm1_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(ss_nullm1.cpu(), ss_nullm1_ref, atol=3e-3, rtol=3e-3)

    # 4) Low-norm (~1e-4) Q/K device parity comparing 3-in-1 directly against stock fla_npu
    #    (causal_conv1d + recurrent_kda + gated RMSNorm), where sum(x^2) ~ 1e-8 << 1e-6.
    heads_l = 4
    dim_l = 3 * heads_l * 128
    proj_l = heads_l * 128
    b_l, seq_l = 2, 3
    tokens_l = b_l * seq_l
    qkv_low = torch.randn((tokens_l, dim_l), dtype=torch.bfloat16, device=dev) * 2e-5
    cw_low = torch.full((4, dim_l), 0.25, dtype=torch.bfloat16, device=dev)
    cs_low_back = torch.randn((4, 8, dim_l), dtype=torch.bfloat16, device=dev) * 2e-5
    cs_low_stock_back = cs_low_back.clone()
    cs_low_stock = cs_low_stock_back[:, :6, :]
    cs_low_init = cs_low_back[:, :6, :].clone()
    cs_low_got = cs_low_back[:, :6, :]
    g1_low = torch.randn((1, tokens_l, heads_l, 128), dtype=torch.bfloat16, device=dev) * 0.2
    beta_low = torch.randn((1, tokens_l, heads_l), dtype=torch.bfloat16, device=dev) * 0.2
    g2_low = torch.randn((tokens_l, heads_l, 128), dtype=torch.bfloat16, device=dev) * 0.2
    ss_low_init = torch.randn((tokens_l + 2, heads_l, 128, 128), dtype=torch.float32, device=dev) * 0.5
    ss_low_got = ss_low_init.clone()
    ss_low_stock = ss_low_init.clone()
    cu_low = torch.tensor([0, 3, 6], dtype=torch.int32, device=dev)
    cidx_low = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    sidx_low = torch.arange(tokens_l, dtype=torch.int32, device=dev).view(b_l, seq_l)
    acc_low = torch.ones((b_l,), dtype=torch.int32, device=dev)
    a_log_low = torch.randn((heads_l,), dtype=torch.float32, device=dev) * 0.1
    dt_low = torch.randn((proj_l,), dtype=torch.float32, device=dev) * 0.1
    o_norm_low = _make_fake_o_norm(dev, eps=1e-6)

    out_low_got = mod.try_direct_kda_3in1(
        qkv_low,
        cw_low,
        cs_low_got,
        g1_low,
        beta_low,
        g2_low,
        ss_low_got,
        cu_low,
        cidx_low,
        sidx_low,
        a_log_low,
        dt_low,
        o_norm_low,
        lower_bound=-5.0,
        num_accepted_tokens=acc_low,
        num_spec=seq_l - 1,
        max_seq_len_per_req=seq_l,
    )
    assert out_low_got is not None

    conv_low_stock = conv_mod.causal_conv1d(
        qkv_low, cw_low, cs_low_stock, cu_low, cidx_low, run_mode=1, num_accepted_tokens=acc_low
    )
    q_ls, k_ls, v_ls = conv_low_stock.split(proj_l, dim=-1)
    q_ls_4d = q_ls.reshape(1, tokens_l, heads_l, 128)
    k_ls_4d = k_ls.reshape(1, tokens_l, heads_l, 128)
    v_ls_4d = v_ls.reshape(1, tokens_l, heads_l, 128)
    assert float(q_ls_4d.float().norm(dim=-1).max().cpu()) < 1e-3
    assert float(k_ls_4d.float().norm(dim=-1).max().cpu()) < 1e-3
    attn_low_stock = glm_kda_ops.recurrent_kda(
        q_ls_4d,
        k_ls_4d,
        v_ls_4d,
        g1_low,
        beta_low,
        ss_low_stock,
        cu_low,
        sidx_low,
        a_log_low,
        dt_low,
        -5.0,
        acc_low,
    )
    torch.npu.synchronize()
    attn_f = attn_low_stock.cpu().float()
    rstd_f = torch.rsqrt((attn_f * attn_f).mean(dim=-1, keepdim=True) + 1e-6)
    out_low_stock = (
        (attn_f * rstd_f)
        * o_norm_low.weight.cpu().float()[None, None, None, :]
        * torch.sigmoid(g2_low.cpu().float())[None, :]
    ).to(torch.bfloat16)

    out_low_ref, cs_low_ref, ss_low_ref = _ref_3in1(
        qkv_low.cpu(),
        cw_low.cpu(),
        cs_low_init.cpu(),
        g1_low.cpu(),
        beta_low.cpu(),
        g2_low.cpu(),
        ss_low_init.cpu(),
        cu_low.cpu(),
        cidx_low.cpu(),
        sidx_low.cpu(),
        acc_low.cpu(),
        a_log_low.cpu(),
        dt_low.cpu(),
        o_norm_low.weight.cpu(),
        1e-6,
        -5.0,
    )
    torch.testing.assert_close(out_low_got.cpu().float(), out_low_stock.float(), atol=3e-2, rtol=3e-2)
    assert torch.equal(cs_low_got.cpu(), cs_low_stock.cpu())
    torch.testing.assert_close(ss_low_got.cpu(), ss_low_stock.cpu(), atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(out_low_got.cpu().float(), out_low_ref.float(), atol=3e-2, rtol=3e-2)
    assert torch.equal(cs_low_got.cpu(), cs_low_ref)
    torch.testing.assert_close(ss_low_got.cpu(), ss_low_ref, atol=3e-3, rtol=3e-3)
