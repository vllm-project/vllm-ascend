# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import pytest
import torch

import vllm_ascend.ops.triton.kda.kda as kda_module


class _FakeKernel:
    def __init__(self, fill_value: float | None = None):
        self.launches: list[tuple[object, tuple[object, ...], dict[str, object]]] = []
        self.fill_value = fill_value

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))
            if self.fill_value is not None and "o" in kwargs:
                kwargs["o"].fill_(self.fill_value)

        return launch


@pytest.fixture()
def fake_recurrent_kernel(monkeypatch):
    fake = _FakeKernel(fill_value=3.5)
    monkeypatch.setattr(kda_module, "fused_recurrent_gated_delta_rule_fwd_kernel", fake)
    monkeypatch.setattr(kda_module, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(kda_module, "get_ub_size_bytes", lambda: 192 * 1024)
    return fake


@pytest.mark.parametrize(
    "k_dim,v_dim,ub_bytes,expected_bv",
    [
        (128, 128, 192 * 1024, 64),
        (256, 256, 192 * 1024, 32),
        (64, 64, 192 * 1024, 64),
        (96, 96, 192 * 1024, 64),
        (128, 128, 128 * 1024, 32),
        (128, 16, 192 * 1024, 16),
    ],
)
def test_select_recurrent_kda_bv(k_dim, v_dim, ub_bytes, expected_bv):
    assert kda_module._select_recurrent_kda_bv(k_dim, v_dim, ub_bytes) == expected_bv


def test_fused_gate_sigmoid_beta_and_direct_out_writeback(fake_recurrent_kernel):
    q = torch.zeros(1, 4, 32, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 4, 32, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 4, 32, 128, dtype=torch.bfloat16)
    raw_g = torch.zeros(1, 4, 32, 128, dtype=torch.bfloat16)
    raw_beta = torch.zeros(1, 4, 32, dtype=torch.bfloat16)
    a_log = torch.zeros(32, dtype=torch.float32)
    g_bias = torch.zeros(32 * 128, dtype=torch.float32)
    state = torch.zeros(5, 32, 128, 128, dtype=torch.float32)
    cu = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    slots = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    out = torch.empty_like(v)

    result, _ = kda_module.fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=raw_beta,
        scale=1,
        initial_state=state,
        cu_seqlens=cu,
        ssm_state_indices=slots,
        out=out,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=g_bias,
        compute_gate=True,
        lower_bound=-4.0,
    )

    assert result is out
    assert torch.all(result == 3.5)
    assert len(fake_recurrent_kernel.launches) == 1
    grid, _args, kwargs = fake_recurrent_kernel.launches[0]
    assert grid == (1, 2, 4 * 32)
    assert kwargs["BV"] == 64
    assert kwargs["BK"] == 128
    assert kwargs["o"] is out
    assert isinstance(kwargs["scale"], float) and kwargs["scale"] == 1.0
    assert kwargs["stride_indices_tok"] == 0
    assert kwargs["COMPUTE_GATE"] is True
    assert kwargs["SIGMOID_BETA"] is True
    assert kwargs["lower_bound"] == -4.0
    assert kwargs["multibuffer"] is True


def test_gqa_output_uses_v_shape_and_unsafe_out_falls_back_to_copy(fake_recurrent_kernel):
    q = torch.zeros(1, 2, 8, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 8, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 2, 32, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, 2, 32, 128, dtype=torch.bfloat16)
    beta = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
    state = torch.zeros(3, 32, 128, 128, dtype=torch.float32)
    cu = torch.tensor([0, 1, 2], dtype=torch.long)
    slots = torch.tensor([1, 2], dtype=torch.long)

    # 1. Non-contiguous output slice triggers fallback allocation + copy_
    backing = torch.zeros(1, 2, 32, 256, dtype=torch.bfloat16)
    out_slice = backing[..., :128]
    result, _ = kda_module.fused_recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=state, cu_seqlens=cu, ssm_state_indices=slots, out=out_slice
    )
    assert result is out_slice
    assert torch.all(out_slice == 3.5)
    assert torch.all(backing[..., 128:] == 0)
    kwargs = fake_recurrent_kernel.launches[-1][2]
    assert kwargs["o"].shape == v.shape and kwargs["o"] is not out_slice

    # 2. Mismatched out dtype falls back to fresh v.dtype allocation + copy_
    out_fp32 = torch.zeros_like(v, dtype=torch.float32)
    result2, _ = kda_module.fused_recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=state, cu_seqlens=cu, ssm_state_indices=slots, out=out_fp32
    )
    assert result2 is out_fp32
    assert torch.all(out_fp32 == 3.5)
    kwargs2 = fake_recurrent_kernel.launches[-1][2]
    assert kwargs2["o"].dtype == v.dtype and kwargs2["o"] is not out_fp32

    # 3. Output aliasing input storage falls back to avoid cross-program read/write race
    result3, _ = kda_module.fused_recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=state, cu_seqlens=cu, ssm_state_indices=slots, out=v
    )
    assert result3 is v
    assert torch.all(v == 3.5)
    kwargs3 = fake_recurrent_kernel.launches[-1][2]
    assert kwargs3["o"] is not v


def test_compute_gate_validation_errors(fake_recurrent_kernel):
    q = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, 2, 4, 128, dtype=torch.bfloat16)
    beta = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    state = torch.zeros(3, 4, 128, 128, dtype=torch.float32)

    with pytest.raises(ValueError, match="compute_gate requires a_log"):
        kda_module.fused_recurrent_kda(q, q, v, g, beta, initial_state=state, compute_gate=True)

    with pytest.raises(ValueError, match="head dim mismatch"):
        kda_module.fused_recurrent_kda(q, q, v, g, beta, initial_state=state, compute_gate=True, a_log=torch.zeros(8))

    with pytest.raises(ValueError, match="head dim mismatch"):
        g_wrong_heads = torch.zeros(1, 2, 2, 128, dtype=torch.bfloat16)
        kda_module.fused_recurrent_kda(
            q, q, v, g_wrong_heads, beta, initial_state=state, compute_gate=True, a_log=torch.zeros(2)
        )

    with pytest.raises(ValueError, match="feature dim mismatch"):
        g_wrong_k = torch.zeros(1, 2, 4, 64, dtype=torch.bfloat16)
        kda_module.fused_recurrent_kda(
            q, q, v, g_wrong_k, beta, initial_state=state, compute_gate=True, a_log=torch.zeros(4)
        )

    with pytest.raises(ValueError, match="bias size mismatch"):
        kda_module.fused_recurrent_kda(
            q, q, v, g, beta, initial_state=state, compute_gate=True, a_log=torch.zeros(4), g_bias=torch.zeros(16)
        )


def test_final_state_allocation_and_inplace_guards(fake_recurrent_kernel):
    # Non-varlen B > 1 with initial_state=None must allocate B * T slots, not T.
    q = torch.zeros(2, 3, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(2, 3, 4, 128, dtype=torch.bfloat16)
    g = torch.zeros(2, 3, 4, 128, dtype=torch.bfloat16)
    beta = torch.zeros(2, 3, 4, dtype=torch.bfloat16)

    _out, final_state = kda_module.fused_recurrent_kda(q, q, v, g, beta, initial_state=None, inplace_final_state=True)
    assert final_state.shape == (6, 4, 128, 128)
    assert final_state.dtype == torch.float32
    kwargs = fake_recurrent_kernel.launches[-1][2]
    assert kwargs["INPLACE_FINAL_STATE"] is False
    assert kwargs["ht"] is final_state

    # initial_state smaller than B * T with ssm_state_indices=None must NOT be reused in place.
    small_init = torch.zeros(2, 4, 128, 128, dtype=torch.bfloat16)
    _out2, final_state2 = kda_module.fused_recurrent_kda(
        q, q, v, g, beta, initial_state=small_init, inplace_final_state=True, ssm_state_indices=None
    )
    assert final_state2 is not small_init
    assert final_state2.shape == (6, 4, 128, 128)
    assert final_state2.dtype == torch.bfloat16
    kwargs2 = fake_recurrent_kernel.launches[-1][2]
    assert kwargs2["INPLACE_FINAL_STATE"] is False


def test_empty_inputs_skip_kernel_launch(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(kda_module, "fused_recurrent_gated_delta_rule_fwd_kernel", fake)
    monkeypatch.setattr(
        kda_module,
        "init_device_properties_triton",
        lambda: pytest.fail("empty input should not initialize device properties"),
    )

    q = torch.zeros(1, 0, 4, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 0, 4, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, 0, 4, 128, dtype=torch.bfloat16)
    beta = torch.zeros(1, 0, 4, dtype=torch.bfloat16)
    cu = torch.tensor([0], dtype=torch.long)

    o, final_state = kda_module.fused_recurrent_kda(q, q, v, g, beta, cu_seqlens=cu, initial_state=None)
    assert len(fake.launches) == 0
    assert o.shape == (1, 0, 4, 128)
    assert final_state.shape == (0, 4, 128, 128)
