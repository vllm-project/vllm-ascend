# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

"""Regression tests for batched [B, H, T] decay/beta indexing in FLA chunk kernels (RFC #27461 §3)."""

import math

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from vllm_ascend.ops.triton.fla.chunk_delta_hupdate import chunk_gated_delta_rule_fwd_hupdate
from vllm_ascend.ops.triton.fla.chunk_o import chunk_fwd_o
from vllm_ascend.ops.triton.fla.wy_fast import recompute_w_u_fwd
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def _init_triton_device_properties():
    init_device_properties_triton()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_chunk_delta_h_batched_decay_offset_and_optional_args():
    # RFC #27461 §3 exact repro: B=2, H=2, T=64 with decay=-1 only for batch=1, head=0.
    # Use K=128, V=128 (the kernel hardcodes two 128x64 V-tiles at v_start1=0, v_start2=64).
    B, T, H, K, V = 2, 64, 2, 128, 128
    k = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device=DEVICE)
    w = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device=DEVICE)
    u = torch.zeros((B, T, H, V), dtype=torch.bfloat16, device=DEVICE)
    g = torch.zeros((B, H, T), dtype=torch.float32, device=DEVICE)
    g[1, 0, :] = -1.0
    h0 = torch.ones((B, H, K, V), dtype=torch.float32, device=DEVICE)

    _, v_new, ht = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=h0, output_final_state=True, save_new_value=True
    )
    assert v_new is not None and ht is not None
    expected = torch.ones((B, H, K, V), dtype=torch.float32)
    expected[1, 0] = math.exp(-1.0)
    torch.testing.assert_close(ht.cpu(), expected, rtol=1e-4, atol=1e-4)

    # Guard g=None and save_new_value=False.
    _, v_none, ht_nog = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=None, initial_state=h0, output_final_state=True, save_new_value=False
    )
    assert v_none is None and ht_nog is not None
    torch.testing.assert_close(ht_nog.cpu(), h0.cpu(), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_chunk_fwd_o_batched_decay_offset_and_none_g():
    B, T, H, K, V = 2, 64, 2, 64, 64
    q = torch.zeros((B, T, H, K), dtype=torch.float32, device=DEVICE)
    q[:, :, :, 0] = 1.0
    k = torch.zeros((B, T, H, K), dtype=torch.float32, device=DEVICE)
    v = torch.zeros((B, T, H, V), dtype=torch.float32, device=DEVICE)
    h = torch.ones((B, 1, H, K, V), dtype=torch.float32, device=DEVICE)
    # chunk_fwd_o expects g in [B, T, H] and transposes to [B, H, T] internally.
    g = torch.zeros((B, T, H), dtype=torch.float32, device=DEVICE)
    g[1, :, 0] = -1.0

    o = chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=1.0)
    expected = torch.ones((B, T, H, V), dtype=torch.float32)
    expected[1, :, 0, :] = math.exp(-1.0)
    torch.testing.assert_close(o.cpu(), expected, rtol=1e-4, atol=1e-4)

    o_nog = chunk_fwd_o(q=q, k=k, v=v, h=h, g=None, scale=1.0)
    torch.testing.assert_close(o_nog.cpu(), torch.ones_like(expected), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_recompute_w_u_fwd_batched_indexing():
    B, T, H, K, V = 2, 64, 2, 64, 64
    k = torch.ones((B, T, H, K), dtype=torch.float32, device=DEVICE)
    v = torch.ones((B, T, H, V), dtype=torch.float32, device=DEVICE)
    A = torch.eye(T, dtype=torch.float32, device=DEVICE).view(1, T, 1, T).expand(B, T, H, T).contiguous()
    beta = torch.ones((B, T, H), dtype=torch.float32, device=DEVICE)
    beta[1, :, 0] = 2.0
    g_cumsum = torch.zeros((B, H, T), dtype=torch.float32, device=DEVICE)
    g_cumsum[1, 0, :] = -1.0

    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, g_cumsum=g_cumsum, A=A)
    expected_u = torch.ones((B, T, H, V), dtype=torch.float32)
    expected_u[1, :, 0, :] = 2.0
    expected_w = torch.ones((B, T, H, K), dtype=torch.float32)
    expected_w[1, :, 0, :] = 2.0 * math.exp(-1.0)
    torch.testing.assert_close(u.cpu(), expected_u, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w.cpu(), expected_w, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_chunk_delta_hupdate_batched_decay_offset_and_none_g():
    B, T, H, K, V = 2, 64, 2, 64, 64
    k = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device=DEVICE)
    w = torch.zeros((B, T, H, K), dtype=torch.bfloat16, device=DEVICE)
    u = torch.zeros((B, T, H, V), dtype=torch.bfloat16, device=DEVICE)
    g = torch.zeros((B, H, T), dtype=torch.float32, device=DEVICE)
    g[1, 0, :] = -1.0

    h_upd = chunk_gated_delta_rule_fwd_hupdate(k=k, w=w, u=u, g=g)
    eye = torch.eye(K, dtype=torch.float32)
    torch.testing.assert_close(h_upd[0, 0, 0].cpu(), eye, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[0, 1, 0].cpu(), eye, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[0, 1, 1].cpu(), eye, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[1, 1, 0].cpu(), eye * math.exp(-1.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_upd[1, 1, 1].cpu(), eye, rtol=1e-4, atol=1e-4)

    h_upd_nog = chunk_gated_delta_rule_fwd_hupdate(k=k, w=w, u=u, g=None)
    torch.testing.assert_close(h_upd_nog[1, 1, 0].cpu(), eye, rtol=1e-4, atol=1e-4)
