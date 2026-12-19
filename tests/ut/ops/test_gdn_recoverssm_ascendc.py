# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for pure AscendC GDN RecoverSSM Python wrappers."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops import gdn_recoverssm_ascendc as ops_mod


@pytest.fixture
def fake_ops(monkeypatch):
    ops = MagicMock()
    monkeypatch.setattr(torch.ops, "_C_ascend", ops)
    return ops


def test_verify_no_rows_preserves_supplied_output():
    empty = torch.empty(0)
    q = torch.empty((1, 4, 8, 128), dtype=torch.bfloat16)
    v = torch.empty((1, 4, 16, 128), dtype=torch.bfloat16)
    kwargs = dict(
        checkpoint_state=empty,
        replay_cache=empty,
        query_start_loc=torch.tensor([0]),
        state_indices=torch.empty(0, dtype=torch.int32),
        spec_query_len=4,
    )
    verify = ops_mod.gdn_recoverssm_verify_bf16
    assert torch.count_nonzero(verify(empty, empty, empty, empty, q, q, v, **kwargs)) == 0
    out = torch.full_like(v, 7)
    assert verify(empty, empty, empty, empty, q, q, v, out=out, **kwargs) is out
    assert torch.all(out == 7)


def test_recoverssm_backend_support():
    supports = ops_mod.supports_recoverssm
    assert supports(torch.bfloat16, 16, 32, 128, 128, 4)
    assert supports(torch.bfloat16, 8, 24, 128, 128, 4)
    assert not supports(torch.float32, 8, 24, 128, 128, 4)
    assert not supports(torch.bfloat16, 8, 20, 128, 128, 4)
    assert supports(torch.bfloat16, 8, 24, 128, 128, 3)
    assert supports(torch.bfloat16, 8, 16, 128, 128, 2)
    assert not supports(torch.bfloat16, 8, 24, 128, 128, 1)
    assert not supports(torch.bfloat16, 8, 24, 128, 128, 5)


def test_has_ascendc_recoverssm_ops(fake_ops):
    assert ops_mod.has_ascendc_recoverssm_ops()
    del fake_ops.gdn_recoverssm_prepare_metadata
    assert not ops_mod.has_ascendc_recoverssm_ops()


@pytest.mark.parametrize(
    ("channels", "history", "align", "expected"),
    [
        (2560, 3, False, 2560),
        (2560, 20, True, 512),
        (6144, 3, False, 1024),
        (2048, 3, True, 1024),
        (128, 363, True, 128),  # Two BF16 buffers plus metadata exactly fill the UB budget.
        (128, 364, True, None),
        (0, 3, False, None),
        (2560, 0, False, None),
        (13, 3, False, None),
    ],
)
def test_select_compact_tile(channels, history, align, expected):
    assert ops_mod.select_compact_tile(channels, history, align) == expected


def test_compact_dispatch_and_validation(fake_ops):
    conv = torch.empty((4, 2560, 7), dtype=torch.bfloat16)
    addresses, blocks, dims, strides = torch.empty((4, 2), dtype=torch.int64)
    indices, lengths, finals, bounds, recovery = torch.empty((5, 2), dtype=torch.int32)
    args = (conv, addresses, blocks, dims, strides, indices, lengths, finals, bounds, recovery)
    ops_mod.gdn_recoverssm_compact(*args, conv_history_len=3, align_mode=True, dim_stride=1)
    for stride in (None, 2):
        with pytest.raises(ValueError, match="Unsupported AscendC compact geometry"):
            ops_mod.gdn_recoverssm_compact(*args, conv_history_len=3, align_mode=False, dim_stride=stride)
    fake_ops.gdn_recoverssm_compact.assert_called_once_with(
        conv, addresses, blocks, strides, indices, lengths, finals, bounds, recovery, 0, 3, 2560, True
    )


@pytest.mark.parametrize(("hk", "hv", "shared"), [(8, 24, True), (16, 32, False)])
def test_verify_and_commit_bf16_dispatch(monkeypatch, fake_ops, hk, hv, shared):
    fake_npu = SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(npu_stream=123),
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    tokens, rows = 8, 2
    a_log = torch.zeros((hv,), dtype=torch.float32)
    exp_a_log = ops_mod.prepare_verify_exp_a_log(a_log)
    torch.testing.assert_close(exp_a_log, torch.ones_like(a_log))

    qsl = torch.tensor([0, 4, 8], dtype=torch.int32)
    idx = torch.tensor([1, 2], dtype=torch.int32)
    state = torch.empty((4, hv, 128, 128), dtype=torch.bfloat16)
    replay = torch.empty((4, hv, 4, 257), dtype=torch.float32)

    meta = None
    if shared:
        meta = ops_mod.prepare_verify_step_meta(qsl, idx, pages=4, state_stride=state.stride(0), tokens=tokens)
        assert meta.shape == (rows + 1, 4)

    a = torch.zeros((tokens, 2 * hv), dtype=torch.bfloat16)[:, :hv]
    b = torch.zeros((1, hv), dtype=a.dtype).expand_as(a)
    dt_bias = torch.zeros((hv,), dtype=torch.bfloat16)
    q = torch.zeros((1, tokens, hk, 128), dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.zeros((1, tokens, hv, 128), dtype=torch.bfloat16)
    z = torch.empty_like(v)
    nw = torch.ones((128,), dtype=torch.bfloat16)

    inputs = (a_log, a, b, dt_bias, q, k, v)
    kwargs = dict(
        checkpoint_state=state,
        replay_cache=replay,
        query_start_loc=qsl,
        state_indices=idx,
        spec_query_len=4,
        z=z,
        norm_weight=nw,
        norm_eps=1e-6,
        exp_a_log=exp_a_log if shared else None,
        step_meta=meta,
    )
    with pytest.raises(ValueError, match="gated RMSNorm"):
        ops_mod.gdn_recoverssm_verify_bf16(*inputs, **kwargs, norm_activation=None)
    out = ops_mod.gdn_recoverssm_verify_bf16(*inputs, **kwargs)
    # The mocked kernel leaves every token untouched, just like padding.
    assert out.shape == v.shape and out.is_contiguous()
    assert torch.count_nonzero(out) == 0
    fake_ops.gdn_recoverssm_prepare_metadata.assert_called_once()
    fake_ops.gdn_recoverssm_verify_bf16.assert_called_once()
    args = fake_ops.gdn_recoverssm_verify_bf16.call_args.args
    assert args[2].stride() == a.stride()
    assert args[3].is_contiguous()
    assert args[4].dtype == args[5].dtype == torch.float32
    assert args[6] is fake_ops.gdn_recoverssm_prepare_metadata.call_args.args[2]
    assert args[8].shape == (rows * hk, 4 * (4 + 4 + 2))  # Four tokens with padded gates and Q/K norms.
    assert args[-2:] == (False, 2)

    table = torch.zeros((2, 2, 4), dtype=torch.int64)
    lens = torch.tensor([4, 3], dtype=torch.int32)
    finals = torch.tensor([2, 3], dtype=torch.int32)
    bounds = torch.zeros((2,), dtype=torch.int32)
    recov = torch.zeros((2,), dtype=torch.int32)
    ops_mod.gdn_recoverssm_commit_bf16(
        state, replay, table, idx, lens, finals, bounds, recov, spec_query_len=4, align_mode=True
    )
    fake_ops.gdn_recoverssm_commit_bf16.assert_called_once()
    assert fake_ops.gdn_recoverssm_commit_bf16.call_args.args[-1] is True
