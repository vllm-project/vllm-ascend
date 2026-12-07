# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Single-card Atlas A3 NPU accuracy, null-slot, and ACLGraph tests for fused 3-in-1 KDA."""

from __future__ import annotations

import gc

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.ops import direct_kda_3in1_a3
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.kda import recurrent_kda

A3_ONLY = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3,
    reason="Fused AscendC 3-in-1 KDA kernel targets Atlas A3 (Ascend910_93*)",
)


@pytest.fixture(scope="module", autouse=True)
def _require_direct_kda_3in1_custom_op():
    if not hasattr(torch, "npu") or not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("Fused AscendC 3-in-1 KDA kernel targets Atlas A3 (Ascend910_93*)")
    from vllm_ascend.utils import enable_custom_op, register_ascend_fla_customop

    assert enable_custom_op() is True
    register_ascend_fla_customop()
    assert hasattr(torch.ops._C_ascend, "glm5next_direct_kda_3in1")
    yield
    gc.collect()
    if torch.npu.is_available():
        torch.npu.empty_cache()


def _make_paged_conv_state(slots: int, state_len: int, dim: int, seed: int = 11) -> torch.Tensor:
    torch.manual_seed(seed)
    pad = 16
    raw = (torch.randn(slots, state_len * dim + pad, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
    return torch.as_strided(raw, (slots, state_len, dim), (state_len * dim + pad, dim, 1))


def _clone_paged_conv_state(ref: torch.Tensor) -> torch.Tensor:
    slots, state_len, dim = ref.shape
    pad = 16
    raw = torch.cat([ref.reshape(slots, -1).clone(), torch.zeros(slots, pad, dtype=ref.dtype, device=ref.device)], 1)
    return torch.as_strided(raw, (slots, state_len, dim), (state_len * dim + pad, dim, 1))


def _make_o_norm(head_dim: int):
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    with set_current_vllm_config(VllmConfig()):
        norm = FusedRMSNormGated(head_dim, activation="sigmoid").npu()
    with torch.inference_mode(False), torch.no_grad():
        init_w = torch.linspace(0.75, 1.25, head_dim, dtype=torch.float32, device=norm.weight.device)
        norm.weight.copy_(init_w.to(norm.weight.dtype))
    return norm


@A3_ONLY
@pytest.mark.parametrize("num_heads", [16, 8])
@pytest.mark.parametrize("batch_size", [2, 4])
def test_direct_kda_3in1_spec_verify_and_null_slot_match_stock(num_heads: int, batch_size: int):
    assert direct_kda_3in1_a3.preload_direct_kda_3in1_ext(torch.device("npu:0")) is True
    head_dim = 128
    num_spec = 3
    q_len = num_spec + 1
    tokens = batch_size * q_len
    proj = num_heads * head_dim
    dim = 3 * proj
    slots = batch_size * q_len + 4

    with torch.inference_mode(False), torch.no_grad():
        torch.manual_seed(123)
        qkv = (torch.randn(tokens, dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
        conv_w = (torch.randn(4, dim, dtype=torch.float32) * 0.1).to(torch.bfloat16).npu()
        conv_s_ref = _make_paged_conv_state(slots, 6, dim, seed=17)
        conv_s_fused = _clone_paged_conv_state(conv_s_ref)
        null_slot_before = conv_s_fused[0].clone()
        g1 = (torch.randn(1, tokens, num_heads, head_dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
        beta = (torch.randn(1, tokens, num_heads, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu()
        g2 = (torch.randn(tokens, num_heads, head_dim, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu()
        ssm_ref = (torch.randn(slots, num_heads, head_dim, head_dim, dtype=torch.float32) * 0.05).npu()
        ssm_fused = ssm_ref.clone()
        cu = torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device="npu")
        # Include reserved null_block_id=0 on request 0 to verify slot 0 is never read or overwritten.
        conv_idx = torch.arange(0, batch_size, dtype=torch.int32, device="npu")
        ssm_idx = torch.arange(1, tokens + 1, dtype=torch.int32, device="npu").view(batch_size, q_len)
        num_acc = torch.full((batch_size,), 2, dtype=torch.int32, device="npu")
        a_log = (torch.randn(1, 1, num_heads, 1, dtype=torch.float32) * 0.2 - 1.0).npu()
        dt_bias = (torch.randn(proj, dtype=torch.float32) * 0.1).npu()
        o_norm = _make_o_norm(head_dim)
        out_fused = torch.empty((1, tokens, num_heads, head_dim), dtype=torch.bfloat16, device="npu")

    with torch.inference_mode():
        qkv_conv = causal_conv1d(qkv, conv_w, conv_s_ref, cu, conv_idx, run_mode=1, num_accepted_tokens=num_acc)
        q, k, v = [t.reshape(1, tokens, num_heads, head_dim) for t in qkv_conv.split(proj, dim=-1)]
        ref_rec = recurrent_kda(q, k, v, g1, beta, ssm_ref, cu, ssm_idx, a_log, dt_bias, -5.0, num_acc)
        ref_out = o_norm(ref_rec, g2)

        res = direct_kda_3in1_a3.try_direct_kda_3in1(
            qkv,
            conv_w,
            conv_s_fused,
            g1,
            beta,
            g2,
            ssm_fused,
            cu,
            conv_idx,
            ssm_idx,
            a_log,
            dt_bias,
            o_norm,
            lower_bound=-5.0,
            num_accepted_tokens=num_acc,
            output_buffer=out_fused,
            num_spec=num_spec,
            max_seq_len_per_req=q_len,
        )
        assert res is not None
        torch.npu.synchronize()

    torch.testing.assert_close(conv_s_fused[0].cpu(), null_slot_before.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(res.cpu().float(), ref_out.cpu().float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(conv_s_fused.cpu().float(), conv_s_ref.cpu().float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ssm_fused.cpu(), ssm_ref.cpu(), rtol=2e-2, atol=2e-2)


@A3_ONLY
def test_direct_kda_3in1_aclgraph_replay_with_mutated_metadata_and_plain_decode_capture_fallback():
    assert direct_kda_3in1_a3.preload_direct_kda_3in1_ext(torch.device("npu:0")) is True
    num_heads, head_dim, num_spec = 16, 128, 3
    q_len = num_spec + 1
    batch_size = 3
    tokens = batch_size * q_len
    proj = num_heads * head_dim
    dim = 3 * proj
    slots = tokens + 8

    with torch.inference_mode(False), torch.no_grad():
        torch.manual_seed(77)
        qkv = (torch.randn(tokens, dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
        conv_w = (torch.randn(4, dim, dtype=torch.float32) * 0.1).to(torch.bfloat16).npu()
        conv_s_fused = _make_paged_conv_state(slots, 6, dim, seed=29)
        g1 = (torch.randn(1, tokens, num_heads, head_dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
        beta = (torch.randn(1, tokens, num_heads, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu()
        g2 = (torch.randn(tokens, num_heads, head_dim, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu()
        ssm_fused = (torch.randn(slots, num_heads, head_dim, head_dim, dtype=torch.float32) * 0.05).npu()
        cu = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device="npu")
        conv_idx = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
        ssm_idx = torch.arange(1, tokens + 1, dtype=torch.int32, device="npu").view(batch_size, q_len)
        num_acc = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
        a_log = (torch.randn(1, 1, num_heads, 1, dtype=torch.float32) * 0.2 - 1.0).npu()
        dt_bias = (torch.randn(proj, dtype=torch.float32) * 0.1).npu()
        o_norm = _make_o_norm(head_dim)
        out_fused = torch.empty((1, tokens, num_heads, head_dim), dtype=torch.bfloat16, device="npu")

    graph = torch.npu.NPUGraph()
    try:
        with torch.inference_mode(), torch.npu.graph(graph):
            captured = direct_kda_3in1_a3.try_direct_kda_3in1(
                qkv,
                conv_w,
                conv_s_fused,
                g1,
                beta,
                g2,
                ssm_fused,
                cu,
                conv_idx,
                ssm_idx,
                a_log,
                dt_bias,
                o_norm,
                lower_bound=-5.0,
                num_accepted_tokens=num_acc,
                output_buffer=out_fused,
                num_spec=num_spec,
                max_seq_len_per_req=q_len,
            )
            assert captured is out_fused

        # Replay 1 & Replay 2: independently mutate metadata and inputs between replays,
        # verifying outputs, zeroed padding rows, conv_state, and ssm_state against stock.
        replay_configs = (
            (
                [0, 3, 7, 7],
                [4, 5, 0],
                [[6, 7, 8, 9], [10, 11, 12, 13], [0, 0, 0, 0]],
                [2, 1, 1],
                7,
                101,
            ),
            (
                [0, 4, 6, 9],
                [6, 0, 7],
                [[2, 3, 4, 5], [8, 9, 10, 11], [12, 13, 14, 15]],
                [3, 2, 1],
                9,
                202,
            ),
        )
        for cu_vals, cidx_vals, sidx_vals, acc_vals, active, seed in replay_configs:
            with torch.inference_mode(False), torch.no_grad():
                torch.manual_seed(seed)
                qkv.copy_((torch.randn(tokens, dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu())
                g1.copy_(
                    (torch.randn(1, tokens, num_heads, head_dim, dtype=torch.float32) * 0.2).to(torch.bfloat16).npu()
                )
                beta.copy_((torch.randn(1, tokens, num_heads, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu())
                g2.copy_((torch.randn(tokens, num_heads, head_dim, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu())
                cu.copy_(torch.tensor(cu_vals, dtype=torch.int32, device="npu"))
                conv_idx.copy_(torch.tensor(cidx_vals, dtype=torch.int32, device="npu"))
                ssm_idx.copy_(torch.tensor(sidx_vals, dtype=torch.int32, device="npu"))
                num_acc.copy_(torch.tensor(acc_vals, dtype=torch.int32, device="npu"))
                conv_s_ref = _clone_paged_conv_state(conv_s_fused)
                ssm_ref = ssm_fused.clone()

            with torch.inference_mode():
                graph.replay()
                torch.npu.synchronize()
                qkv_conv = causal_conv1d(
                    qkv[:active], conv_w, conv_s_ref, cu, conv_idx, run_mode=1, num_accepted_tokens=num_acc
                )
                q, k, v = [t.reshape(1, active, num_heads, head_dim) for t in qkv_conv.split(proj, dim=-1)]
                ref_rec = recurrent_kda(
                    q, k, v, g1[:, :active], beta[:, :active], ssm_ref, cu, ssm_idx, a_log, dt_bias, -5.0, num_acc
                )
                ref_out = o_norm(ref_rec, g2[:active])
                torch.testing.assert_close(
                    out_fused[:, :active].cpu().float(), ref_out.cpu().float(), rtol=2e-2, atol=2e-2
                )
                assert torch.all(out_fused[:, active:].cpu() == 0)
                torch.testing.assert_close(conv_s_fused.cpu().float(), conv_s_ref.cpu().float(), rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(ssm_fused.cpu(), ssm_ref.cpu(), rtol=2e-2, atol=2e-2)
    finally:
        graph.reset()
        torch.npu.synchronize()

    # Plain decode at T == B must match stock eagerly when all_rows_active_single_token=True,
    # and MUST fall back (return None) during ACLGraph capture.
    dec_b = 3
    with torch.inference_mode(False), torch.no_grad():
        dec_cu = torch.arange(0, dec_b + 1, dtype=torch.int32, device="npu")
        dec_cidx = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
        dec_sidx = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
        dec_out = torch.empty((1, dec_b, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
        dec_conv_ref = _clone_paged_conv_state(conv_s_fused)
        dec_ssm_ref = ssm_fused.clone()
    with torch.inference_mode():
        qkv_dec_conv = causal_conv1d(qkv[:dec_b], conv_w, dec_conv_ref, dec_cu, dec_cidx, run_mode=1)
        dq, dk, dv = [t.reshape(1, dec_b, num_heads, head_dim) for t in qkv_dec_conv.split(proj, dim=-1)]
        dec_ref_rec = recurrent_kda(
            dq, dk, dv, g1[:, :dec_b], beta[:, :dec_b], dec_ssm_ref, dec_cu, dec_sidx, a_log, dt_bias, -5.0
        )
        dec_ref_out = o_norm(dec_ref_rec, g2[:dec_b])
        eager_dec = direct_kda_3in1_a3.try_direct_kda_3in1(
            qkv[:dec_b],
            conv_w,
            conv_s_fused,
            g1[:, :dec_b],
            beta[:, :dec_b],
            g2[:dec_b],
            ssm_fused,
            dec_cu,
            dec_cidx,
            dec_sidx,
            a_log,
            dt_bias,
            o_norm,
            lower_bound=-5.0,
            num_accepted_tokens=None,
            output_buffer=dec_out,
            num_spec=0,
            max_seq_len_per_req=1,
            all_rows_active_single_token=True,
        )
        assert eager_dec is dec_out
        torch.npu.synchronize()
    torch.testing.assert_close(eager_dec.cpu().float(), dec_ref_out.cpu().float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(conv_s_fused.cpu().float(), dec_conv_ref.cpu().float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ssm_fused.cpu(), dec_ssm_ref.cpu(), rtol=2e-2, atol=2e-2)

    # Plain decode with an interior empty request (T=2 < B=3) must index 1D ssm_indices by packed token offset.
    with torch.inference_mode(False), torch.no_grad():
        emp_cu = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device="npu")
        emp_cidx = torch.tensor([4, 0, 5], dtype=torch.int32, device="npu")
        emp_sidx = torch.tensor([4, 5, 6], dtype=torch.int32, device="npu")
        emp_out = torch.empty((1, 2, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
        emp_conv_ref = _clone_paged_conv_state(conv_s_fused)
        emp_ssm_ref = ssm_fused.clone()
    with torch.inference_mode():
        qkv_emp_conv = causal_conv1d(qkv[:2], conv_w, emp_conv_ref, emp_cu, emp_cidx, run_mode=1)
        eq, ek, ev = [t.reshape(1, 2, num_heads, head_dim) for t in qkv_emp_conv.split(proj, dim=-1)]
        emp_ref_rec = recurrent_kda(
            eq, ek, ev, g1[:, :2], beta[:, :2], emp_ssm_ref, emp_cu, emp_sidx, a_log, dt_bias, -5.0
        )
        emp_ref_out = o_norm(emp_ref_rec, g2[:2])
        emp_res = direct_kda_3in1_a3.try_direct_kda_3in1(
            qkv[:2],
            conv_w,
            conv_s_fused,
            g1[:, :2],
            beta[:, :2],
            g2[:2],
            ssm_fused,
            emp_cu,
            emp_cidx,
            emp_sidx,
            a_log,
            dt_bias,
            o_norm,
            lower_bound=-5.0,
            num_accepted_tokens=None,
            output_buffer=emp_out,
            num_spec=0,
            max_seq_len_per_req=1,
            all_rows_active_single_token=False,
        )
        assert emp_res is emp_out
        torch.npu.synchronize()
    torch.testing.assert_close(emp_res.cpu().float(), emp_ref_out.cpu().float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(conv_s_fused.cpu().float(), emp_conv_ref.cpu().float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ssm_fused.cpu(), emp_ssm_ref.cpu(), rtol=2e-2, atol=2e-2)

    # Direct torch.ops call with num_accepted=None, T=2 < B=3, cu=[0,2,2,2] must write BOTH
    # per-step SSM slots (rank-1 [4,5] and rank-2 [[4,5],[0,0],[0,0]]) and latest 3 conv rows.
    for mt_sidx in (
        torch.tensor([4, 5], dtype=torch.int32, device="npu"),
        torch.tensor([[4, 5], [0, 0], [0, 0]], dtype=torch.int32, device="npu"),
    ):
        with torch.inference_mode(False), torch.no_grad():
            mt_cu = torch.tensor([0, 2, 2, 2], dtype=torch.int32, device="npu")
            mt_cidx = torch.tensor([6, 0, 0], dtype=torch.int32, device="npu")
            mt_out = torch.empty((1, 2, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
            mt_conv_ref = _clone_paged_conv_state(conv_s_fused)
            mt_ssm_ref = ssm_fused.clone()
        with torch.inference_mode():
            qkv_mt_conv = causal_conv1d(qkv[:2], conv_w, mt_conv_ref, mt_cu, mt_cidx, run_mode=1)
            mq, mk, mv = [t.reshape(1, 2, num_heads, head_dim) for t in qkv_mt_conv.split(proj, dim=-1)]
            mt_ref_rec = recurrent_kda(
                mq, mk, mv, g1[:, :2], beta[:, :2], mt_ssm_ref, mt_cu, mt_sidx, a_log, dt_bias, -5.0
            )
            mt_ref_out = o_norm(mt_ref_rec, g2[:2])
            mt_res = torch.ops._C_ascend.glm5next_direct_kda_3in1(
                qkv[:2],
                conv_w,
                conv_s_fused,
                g1[:, :2],
                beta[:, :2],
                g2[:2],
                ssm_fused,
                mt_cu,
                mt_cidx,
                mt_sidx,
                None,
                a_log,
                dt_bias,
                o_norm.weight,
                mt_out,
                float(head_dim**-0.5),
                -5.0,
                float(o_norm.eps),
                40,
                True,
                False,
            )
            assert mt_res is mt_out
            torch.npu.synchronize()
        torch.testing.assert_close(mt_res.cpu().float(), mt_ref_out.cpu().float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(conv_s_fused.cpu().float(), mt_conv_ref.cpu().float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ssm_fused[4].cpu(), mt_ssm_ref[4].cpu(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(ssm_fused[5].cpu(), mt_ssm_ref[5].cpu(), rtol=2e-2, atol=2e-2)

    cap_graph = torch.npu.NPUGraph()
    try:
        with torch.inference_mode(), torch.npu.graph(cap_graph):
            cap_dec = direct_kda_3in1_a3.try_direct_kda_3in1(
                qkv[:dec_b],
                conv_w,
                conv_s_fused,
                g1[:, :dec_b],
                beta[:, :dec_b],
                g2[:dec_b],
                ssm_fused,
                dec_cu,
                dec_cidx,
                dec_sidx,
                a_log,
                dt_bias,
                o_norm,
                lower_bound=-5.0,
                num_accepted_tokens=None,
                output_buffer=dec_out,
                num_spec=0,
                max_seq_len_per_req=1,
                all_rows_active_single_token=True,
            )
            assert cap_dec is None
            # Enqueue one trivial op so aclmdlRICaptureEnd never sees an empty graph.
            dec_out.zero_()
    finally:
        cap_graph.reset()
        torch.npu.synchronize()
