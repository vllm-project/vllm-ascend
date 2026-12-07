# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for pure AscendC GDN RecoverSSM Python wrappers."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops import gdn_recoverssm_ascendc as ops_mod


def _make_fake_c_ascend() -> SimpleNamespace:
    return SimpleNamespace(
        gdn_recoverssm_compact=MagicMock(),
        gdn_recoverssm_verify_fp32=MagicMock(),
        gdn_recoverssm_commit_fp32=MagicMock(),
        gdn_recoverssm_step_meta=MagicMock(),
        gdn_recoverssm_pack_verify=MagicMock(),
        gdn_recoverssm_verify_bf16_cube=MagicMock(),
        gdn_recoverssm_commit_bf16=MagicMock(),
    )


def test_has_ascendc_recoverssm_ops(monkeypatch):
    fake = _make_fake_c_ascend()
    monkeypatch.setattr(torch.ops, "_C_ascend", fake, raising=False)
    assert ops_mod.has_ascendc_recoverssm_ops() is True

    monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(), raising=False)
    assert ops_mod.has_ascendc_recoverssm_ops() is False


@pytest.mark.parametrize(
    ("channels", "history", "align", "expected"),
    [
        (2560, 3, False, 2560),
        (2560, 3, True, 2560),
        (6144, 3, False, 1024),
        (2048, 3, True, 1024),
        (0, 3, False, None),
        (2560, 0, False, None),
        (13, 3, False, None),
    ],
)
def test_select_compact_tile(channels, history, align, expected):
    assert ops_mod.select_compact_tile(channels, history, align) == expected


def test_compact_dispatch_and_validation(monkeypatch):
    fake = _make_fake_c_ascend()
    monkeypatch.setattr(torch.ops, "_C_ascend", fake, raising=False)

    conv_ref = torch.empty((4, 2560, 7), dtype=torch.bfloat16)
    base_addrs = torch.zeros((2,), dtype=torch.int64)
    block_strides = torch.zeros((2,), dtype=torch.int64)
    dim_strides = torch.ones((2,), dtype=torch.int64)
    token_strides = torch.full((2,), 2560, dtype=torch.int64)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    lens = torch.tensor([4, 3], dtype=torch.int32)
    finals = torch.tensor([3, 4], dtype=torch.int32)
    bounds = torch.zeros((2,), dtype=torch.int32)
    recov = torch.zeros((2,), dtype=torch.int32)

    ops_mod.gdn_recoverssm_compact(
        conv_ref,
        base_addrs,
        block_strides,
        dim_strides,
        token_strides,
        indices,
        lens,
        finals,
        bounds,
        recov,
        conv_history_len=3,
        align_mode=True,
        dim_stride=1,
    )
    fake.gdn_recoverssm_compact.assert_called_once()
    call_args = fake.gdn_recoverssm_compact.call_args.args
    assert call_args[8:16] == (2, 2, 1, 0, 2560, 3, 2560, True)

    with pytest.raises(ValueError, match="Unsupported AscendC compact geometry"):
        ops_mod.gdn_recoverssm_compact(
            conv_ref,
            base_addrs,
            block_strides,
            dim_strides,
            token_strides,
            indices,
            lens,
            finals,
            bounds,
            recov,
            conv_history_len=3,
            align_mode=False,
            dim_stride=2,
        )


def test_verify_and_commit_fp32_dispatch(monkeypatch):
    fake = _make_fake_c_ascend()
    monkeypatch.setattr(torch.ops, "_C_ascend", fake, raising=False)

    tokens, rows, hk, hv = 8, 2, 4, 16
    a_log = torch.zeros((hv,), dtype=torch.float32)
    a = torch.zeros((tokens, hv), dtype=torch.bfloat16)
    b = torch.zeros((tokens, hv), dtype=torch.bfloat16)
    dt_bias = torch.zeros((hv,), dtype=torch.bfloat16)
    q = torch.zeros((1, tokens, hk, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, tokens, hk, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, tokens, hv, 128), dtype=torch.bfloat16)
    state = torch.zeros((4, hv, 128, 128), dtype=torch.float32)
    replay = torch.zeros((4, hv, 4, 257), dtype=torch.float32)
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    idx = torch.tensor([1, 2], dtype=torch.int32)

    out = ops_mod.gdn_recoverssm_verify_fp32(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        checkpoint_state=state,
        replay_cache=replay,
        query_start_loc=qsl,
        state_indices=idx,
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    assert out.shape == v.shape
    fake.gdn_recoverssm_verify_fp32.assert_called_once()

    table = torch.zeros((2, 2, 3), dtype=torch.int64)
    lens = torch.tensor([4, 3], dtype=torch.int32)
    finals = torch.tensor([2, 3], dtype=torch.int32)
    bounds = torch.zeros((2,), dtype=torch.int32)
    recov = torch.zeros((2,), dtype=torch.int32)
    ops_mod.gdn_recoverssm_commit_fp32(
        state, replay, table, idx, lens, finals, bounds, recov, spec_query_len=4, align_mode=False
    )
    fake.gdn_recoverssm_commit_fp32.assert_called_once()


def test_verify_and_commit_bf16_dispatch(monkeypatch):
    fake = _make_fake_c_ascend()
    monkeypatch.setattr(torch.ops, "_C_ascend", fake, raising=False)

    fake_npu = SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(npu_stream=123),
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    tokens, rows = 8, 2
    a_log = torch.zeros((24,), dtype=torch.float32)
    exp_a_log = ops_mod.prepare_verify_exp_a_log(a_log)
    assert exp_a_log.shape == (24,) and exp_a_log.dtype == torch.float32

    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    idx = torch.tensor([1, 2], dtype=torch.int32)
    state = torch.zeros((4, 24, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((4, 24, 4, 257), dtype=torch.float32)

    meta = ops_mod.prepare_verify_step_meta(
        qsl, idx, pages=4, state_stride=state.stride(0), tokens=tokens
    )
    assert meta.shape == (2 * rows + 1, 4)
    fake.gdn_recoverssm_step_meta.assert_called_once()

    a = torch.zeros((tokens, 24), dtype=torch.bfloat16)
    b = torch.zeros((tokens, 24), dtype=torch.bfloat16)
    dt_bias = torch.zeros((24,), dtype=torch.float32)
    q = torch.zeros((1, tokens, 8, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, tokens, 8, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, tokens, 24, 128), dtype=torch.bfloat16)
    z = torch.zeros((1, tokens, 24, 128), dtype=torch.bfloat16)
    nw = torch.ones((128,), dtype=torch.bfloat16)

    out = ops_mod.gdn_recoverssm_verify_bf16(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        checkpoint_state=state,
        replay_cache=replay,
        query_start_loc=qsl,
        state_indices=idx,
        spec_query_len=4,
        z=z,
        norm_weight=nw,
        norm_eps=1e-6,
        norm_activation="sigmoid",
        exp_a_log=exp_a_log,
        step_meta=meta,
    )
    assert out.shape == v.shape
    fake.gdn_recoverssm_pack_verify.assert_called_once()
    fake.gdn_recoverssm_verify_bf16_cube.assert_called_once()
    # norm_mode == 2 for sigmoid
    assert fake.gdn_recoverssm_verify_bf16_cube.call_args.args[-1] == 2

    table = torch.zeros((2, 2, 4), dtype=torch.int64)
    lens = torch.tensor([4, 3], dtype=torch.int32)
    finals = torch.tensor([2, 3], dtype=torch.int32)
    bounds = torch.zeros((2,), dtype=torch.int32)
    recov = torch.zeros((2,), dtype=torch.int32)
    ops_mod.gdn_recoverssm_commit_bf16(
        state, replay, table, idx, lens, finals, bounds, recov, spec_query_len=4, align_mode=True
    )
    fake.gdn_recoverssm_commit_bf16.assert_called_once()
