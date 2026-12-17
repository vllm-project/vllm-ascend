# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the GDN ssm_state INT8 quantization helpers.

Covers the pure-torch quantization/dequantization references (the semantic
contract the Triton kernels and the fused operator must reproduce), the
decode scratch-cycle helpers, the first-occurrence remap, the pool layout
validation and the fused-wrapper precondition checks that fire before any
device operator is touched.
"""

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.ops import gdn_state_quant as gsq
from vllm_ascend.ops.gdn_fused_recurrent import fused_recurrent_decode
from vllm_ascend.ops.triton.mamba.state_quant import validate_quant_state_layout

# ---------------------------------------------------------------------------
# quantization reference semantics
# ---------------------------------------------------------------------------


def test_quantize_rows_symmetric_range_and_rounding():
    torch.manual_seed(7)
    src = torch.randn(2, 3, 16)
    q, scale = gsq.quantize_state_rows(src)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float32
    # one scale per (head, Dv) group, kept as a trailing 1-dim
    assert scale.shape == (*src.shape[:-1], 1)
    # amax/127 per (head, Dv-row) group along Dk
    amax = src.abs().amax(dim=-1, keepdim=True)
    torch.testing.assert_close(scale, torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)))
    assert q.abs().max() <= 127
    # dequantized values stay within one quantization step of the source
    deq = gsq.dequantize_state_rows(q, scale, torch.float32)
    assert torch.all((deq - src).abs() <= scale + 1e-6)


def test_quantize_rows_zero_amax_keeps_scale_one():
    src = torch.randn(1, 2, 8)
    src[0, 0] = 0.0
    q, scale = gsq.quantize_state_rows(src)
    assert float(scale[0, 0]) == 1.0
    assert int(q[0, 0].abs().max()) == 0


@pytest.mark.parametrize("bits,qmax", [(4, 7), (6, 31), (8, 127)])
def test_quantize_rows_qmax_by_bits(bits, qmax, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_BITS", str(bits))
    src = torch.randn(3, 16) * 10
    q, scale = gsq.quantize_state_rows(src)
    assert q.abs().max() <= qmax
    torch.testing.assert_close(scale, src.abs().amax(dim=-1, keepdim=True) / qmax)


def test_quantize_rows_rejects_unsupported_bits(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_BITS", "5")
    with pytest.raises(ValueError, match="VLLM_ASCEND_GDN_STATE_BITS"):
        gsq.gdn_state_qmax()


def test_envs_switch_defaults():
    assert envs.VLLM_ASCEND_GDN_STATE_QUANT is False
    assert envs.VLLM_ASCEND_GDN_STATE_BITS == 8
    assert envs.VLLM_ASCEND_GDN_FUSED_RECURRENT is False


def test_envs_switch_bool_parsing(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    assert envs.VLLM_ASCEND_GDN_STATE_QUANT is True
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "0")
    assert envs.VLLM_ASCEND_GDN_STATE_QUANT is False
    # _bool_env rejects values other than 1/0 instead of guessing
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "true")
    with pytest.raises(ValueError, match="VLLM_ASCEND_GDN_STATE_QUANT"):
        _ = envs.VLLM_ASCEND_GDN_STATE_QUANT


def test_quantize_rows_round_half_away_from_zero():
    # Exactly-at-half values round away from zero. amax == qmax keeps
    # scale == 1 so the half values below sit exactly on rounding boundaries.
    src = torch.tensor([[[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.0, 127.0]]])
    q, scale = gsq.quantize_state_rows(src)
    torch.testing.assert_close(scale, torch.ones_like(scale))
    assert q[0, 0].tolist() == [-3, -2, -1, 1, 2, 3, 126, 127]


# ---------------------------------------------------------------------------
# gather/scatter (torch fallback path)
# ---------------------------------------------------------------------------


def _make_pools(rows=8, nv=2, dv=3, dk=6, device="cpu", seed=7):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.randint(-127, 128, (rows, nv, dv, dk), generator=gen).to(torch.int8).to(device)
    scale = (torch.rand(rows, nv, dv, 1, generator=gen) * 0.9 + 0.1).to(torch.float32).to(device)
    return state, scale


def test_dequant_gather_matches_torch_reference(monkeypatch):
    state, scale = _make_pools()
    indices = torch.tensor([3, 1, 4])
    expected = state[indices].to(torch.float32) * scale[indices]
    # force the torch fallback (no triton launch on CPU)
    monkeypatch.setattr(gsq, "_TRITON_STATE_QUANT_AVAILABLE", False)
    rows = gsq.dequant_gather_rows(state, scale, indices)
    torch.testing.assert_close(rows, expected)


def test_quant_scatter_round_trip(monkeypatch):
    state, scale = _make_pools()
    indices = torch.tensor([2, 5])
    src = torch.randn(2, 2, 3, 6)
    monkeypatch.setattr(gsq, "_TRITON_STATE_QUANT_AVAILABLE", False)
    gsq.quant_scatter_rows_(state, scale, indices, src)
    # fresh scales landed in the pool (amax/127 per group; zero groups keep 1.0)
    qmax = gsq.gdn_state_qmax()
    per_group_scale = src.abs().amax(dim=-1, keepdim=True) / qmax
    per_group_scale = torch.where(per_group_scale > 0, per_group_scale, torch.ones_like(per_group_scale))
    torch.testing.assert_close(scale[indices], per_group_scale)
    # dequantized scatter stays within one quantization step of the source
    deq = state[indices].to(torch.float32) * scale[indices]
    assert torch.all((deq - src).abs() <= scale[indices] + 1e-6)


def test_quant_decode_begin_commit_round_trip(monkeypatch):
    state, scale = _make_pools()
    indices = torch.tensor([1, 3])
    monkeypatch.setattr(gsq, "_TRITON_STATE_QUANT_AVAILABLE", False)
    rows, remap = gsq.quant_decode_begin(state, scale, indices)
    assert remap.dtype == indices.dtype
    assert remap.tolist() == [0, 1]
    torch.testing.assert_close(rows, state[indices].to(torch.float32) * scale[indices])
    # kernel-leg stand-in: perturb the scratch, commit requantizes the pool
    rows = rows + 0.25
    gsq.quant_decode_commit(state, scale, indices, rows)
    deq = state[indices].to(torch.float32) * scale[indices]
    assert torch.all((deq - rows).abs() <= scale[indices] + 1e-6)


def test_first_occurrence_remap_first_wins_and_pad_maps_tail():
    indices = torch.tensor([4, 2, 4, 9, 2])
    remap = gsq.first_occurrence_remap(indices, num_slots=16, pad_slot_id=9)
    assert remap.tolist() == [0, 1, 0, 5, 1]
    # duplicate references share the first-occurrence scratch row
    assert remap[2] == remap[0]
    assert remap[4] == remap[1]
    # pad row maps to the garbage tail row (num_refs == 5)
    assert remap[3] == 5


def test_first_occurrence_remap_no_pad_all_real():
    indices = torch.tensor([7, 3, 7, 7])
    remap = gsq.first_occurrence_remap(indices, num_slots=16, pad_slot_id=None)
    assert remap.tolist() == [0, 1, 0, 0]


def test_first_occurrence_remap_handles_2d():
    indices = torch.tensor([[5, 5], [1, 5]])
    remap = gsq.first_occurrence_remap(indices, num_slots=8, pad_slot_id=None)
    assert remap.tolist() == [[0, 0], [2, 0]]


# ---------------------------------------------------------------------------
# pool layout validation
# ---------------------------------------------------------------------------


def test_validate_layout_accepts_paired_pools():
    state, scale = _make_pools()
    validate_quant_state_layout(state, scale)


def test_validate_layout_rejects_wrong_state_dtype():
    state, scale = _make_pools()
    with pytest.raises(ValueError, match="int8"):
        validate_quant_state_layout(state.to(torch.float16), scale)


def test_validate_layout_rejects_mismatched_groups():
    state, scale = _make_pools(nv=2, dv=3)
    bad_scale = scale[:, :, :2]  # wrong group count
    with pytest.raises(ValueError, match="scalars per row"):
        validate_quant_state_layout(state, bad_scale)


def test_validate_layout_rejects_noncontiguous_scale_row():
    state, _ = _make_pools()
    wide = torch.zeros(8, 2, 3, 2)
    scale = wide[:, :, :, :1]
    with pytest.raises(ValueError, match="contiguous"):
        validate_quant_state_layout(state, scale)


def test_validate_layout_rejects_out_of_range_dk():
    state, scale = _make_pools(dk=8192)
    with pytest.raises(ValueError, match="Dk"):
        validate_quant_state_layout(state, scale)


# ---------------------------------------------------------------------------
# fused wrapper preconditions (all fire before the device operator)
# ---------------------------------------------------------------------------


def _fused_args(state, scale):
    t, nk, nv, dk, dv = 2, 1, 2, 6, 4
    query = torch.randn(t, nk, dk).to(torch.bfloat16)
    key = torch.randn(t, nk, dk).to(torch.bfloat16)
    value = torch.randn(t, nv, dv).to(torch.bfloat16)
    beta = torch.rand(t, nv).to(torch.bfloat16)
    asl = torch.tensor([0, 1, 1], dtype=torch.int32)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    return query, key, value, beta, state, scale, asl, indices


def test_fused_wrapper_requires_pools():
    query, key, value, beta, state, scale, asl, indices = _fused_args(*_make_pools())
    with pytest.raises(RuntimeError, match="VLLM_ASCEND_GDN_STATE_QUANT"):
        fused_recurrent_decode(query, key, value, beta, None, None, asl, indices)


def test_fused_wrapper_rejects_fp_state_pool():
    state, scale = _make_pools()
    query, key, value, beta, _, _, asl, indices = _fused_args(state, scale)
    with pytest.raises(RuntimeError, match="int8 quantized pool"):
        fused_recurrent_decode(query, key, value, beta, state.to(torch.float32), scale, asl, indices)


def test_fused_wrapper_rejects_non_fp32_scale():
    state, scale = _make_pools()
    query, key, value, beta, _, _, asl, indices = _fused_args(state, scale)
    with pytest.raises(RuntimeError, match="fp32"):
        fused_recurrent_decode(query, key, value, beta, state, scale.to(torch.bfloat16), asl, indices)


def test_fused_wrapper_rejects_non_8bit_range(monkeypatch):
    state, scale = _make_pools()
    query, key, value, beta, _, _, asl, indices = _fused_args(state, scale)
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_BITS", "6")
    with pytest.raises(RuntimeError, match="8-bit"):
        fused_recurrent_decode(query, key, value, beta, state, scale, asl, indices)


def test_fused_wrapper_rejects_strided_state_pool():
    state, scale = _make_pools()
    padded = torch.zeros(16, 2, 3, 6, dtype=torch.int8)
    view = padded[::2]  # stride(0) > row size: strided view, non-contiguous
    query, key, value, beta, _, _, asl, indices = _fused_args(state, scale)
    with pytest.raises(RuntimeError, match="contiguous"):
        fused_recurrent_decode(query, key, value, beta, view, scale, asl, indices)
