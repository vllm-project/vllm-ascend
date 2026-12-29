# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch

from vllm_ascend.ops.add_rms_norm_qkv import can_use_add_rms_norm_qkv


def _make_inputs(hidden=1536, total_out=2560, t=1):
    x = torch.empty(t, hidden, dtype=torch.bfloat16)
    residual = torch.empty(t, hidden, dtype=torch.bfloat16)
    gamma = torch.empty(hidden, dtype=torch.bfloat16)
    weight = torch.empty(total_out, hidden, dtype=torch.bfloat16)
    return x, residual, gamma, weight


def test_can_use_add_rms_norm_qkv_accepts_supported_shapes():
    x, residual, gamma, weight = _make_inputs()
    assert can_use_add_rms_norm_qkv(x, residual, gamma, weight, 1e-6)

    x2, residual2, gamma2, weight2 = _make_inputs(hidden=2048)
    assert can_use_add_rms_norm_qkv(x2, residual2, gamma2, weight2, 1e-6)

    x3, residual3, gamma3, weight3 = _make_inputs(hidden=16, total_out=12288)
    assert can_use_add_rms_norm_qkv(x3, residual3, gamma3, weight3, 1e-6)


def test_can_use_add_rms_norm_qkv_rejects_unsupported_inputs():
    x, residual, gamma, weight = _make_inputs()
    assert not can_use_add_rms_norm_qkv(x.float(), residual, gamma, weight, 1e-6)
    assert not can_use_add_rms_norm_qkv(x, residual.float(), gamma, weight, 1e-6)
    assert not can_use_add_rms_norm_qkv(x, residual, gamma.float(), weight, 1e-6)
    assert not can_use_add_rms_norm_qkv(x, residual, gamma, weight.float(), 1e-6)

    x_t2, residual_t2, _, _ = _make_inputs(t=2)
    assert not can_use_add_rms_norm_qkv(x_t2, residual_t2, gamma, weight, 1e-6)

    x_bad, residual_bad, gamma_bad, weight_bad = _make_inputs(hidden=1537)
    assert not can_use_add_rms_norm_qkv(x_bad, residual_bad, gamma_bad, weight_bad, 1e-6)

    x_big, residual_big, gamma_big, weight_big = _make_inputs(hidden=2064)
    assert not can_use_add_rms_norm_qkv(x_big, residual_big, gamma_big, weight_big, 1e-6)

    assert not can_use_add_rms_norm_qkv(x, residual, gamma, weight[:2554].contiguous(), 1e-6)
    assert not can_use_add_rms_norm_qkv(x, residual, gamma, weight, -1.0)
    assert not can_use_add_rms_norm_qkv(x, residual, gamma, weight, 1)
    assert not can_use_add_rms_norm_qkv(x, residual.to("meta"), gamma, weight, 1e-6)
