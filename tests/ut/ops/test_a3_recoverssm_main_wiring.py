# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for standalone A3 GDN RecoverSSM wiring and compatibility fixes."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.attention import gdn as gdn_module
from vllm_ascend.attention import recoverssm_gdn as recoverssm_gdn_module
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_commit as commit_module
from vllm_ascend.ops.triton.mamba import compact_conv_state as compact_module
from vllm_ascend.worker.v2.kv_connector import MambaCopyKVConnector

_FAKE_TRITON = SimpleNamespace(
    cdiv=lambda a, b: (a + b - 1) // b,
    next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(),
)


def _make_dummy_gdn_layer(blocks: int = 8, num_k_heads: int = 4, num_v_heads: int = 12, spec_query_len: int = 4):
    dk = dv = 128
    channels = 2 * num_k_heads * dk + num_v_heads * dv
    conv_shape = (
        (blocks, channels, spec_query_len + 2) if is_conv_state_dim_first() else (blocks, spec_query_len + 2, channels)
    )
    conv = torch.zeros(conv_shape, dtype=torch.bfloat16)
    checkpoint = torch.zeros((blocks, num_v_heads, dv, dk), dtype=torch.bfloat16)
    replay = torch.zeros((blocks, num_v_heads, spec_query_len, dv + dk + 1), dtype=torch.float32)
    return SimpleNamespace(
        kv_cache=(conv, checkpoint, replay),
        num_k_heads=num_k_heads,
        tp_size=1,
    )


def test_commit_context_binds_a3_tilelang_wrappers_and_reports_missing_package(monkeypatch):
    layer = _make_dummy_gdn_layer()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm", None)
    with pytest.raises(ImportError, match="tilelang_recoverssm"):
        GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=8, backend="a3_tilelang")

    wrapped_compact = Mock()
    wrapped_commit = Mock()
    wrap_compact = Mock(return_value=wrapped_compact)
    wrap_commit = Mock(return_value=wrapped_commit)
    fake_pkg = SimpleNamespace(
        verify_model=Mock(),
        wrap_commit=wrap_commit,
        wrap_compact=wrap_compact,
        prepare_verify_exp_a_log=Mock(),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm", fake_pkg)
    monkeypatch.setattr(recoverssm_gdn_module, "prepare_commit_plan", Mock())

    ctx = GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=8, backend="a3_tilelang")
    wrap_compact.assert_called_once_with(recoverssm_gdn_module.compact_conv_state)
    wrap_commit.assert_called_once_with(recoverssm_gdn_module.gdn_recoverssm_commit, backward=True)

    accepted = torch.tensor([2, 1], dtype=torch.int32)
    state_indices = torch.tensor([1, 2], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
    ctx.commit(accepted, state_indices, query_start_loc)
    wrapped_compact.assert_called_once()
    wrapped_commit.assert_called_once()


def test_initialize_gdn_recoverssm_backend_refreshes_exp_a_log_in_place(monkeypatch):
    verify_fn = Mock()
    fake_pkg = SimpleNamespace(
        verify_model=verify_fn,
        wrap_commit=Mock(),
        wrap_compact=Mock(),
        prepare_verify_exp_a_log=Mock(),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm", fake_pkg)

    class DummyGDNLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_gdn_recoverssm = True
            self.vllm_config = SimpleNamespace(additional_config={"gdn_recoverssm_backend": "a3_tilelang"})
            self.A_log = torch.nn.Parameter(torch.tensor([0.0, 1.0], dtype=torch.float32), requires_grad=False)
            self.dt_bias = torch.nn.Parameter(torch.tensor([0.5, -0.5], dtype=torch.float32), requires_grad=False)

    layer = DummyGDNLayer()
    gdn_module.initialize_gdn_recoverssm_backend(layer)
    assert layer._gdn_recoverssm_backend == "a3_tilelang"
    assert layer._gdn_recoverssm_verify is verify_fn
    initial_ptr = layer._recoverssm_exp_A_log_fp32.data_ptr()
    torch.testing.assert_close(layer._recoverssm_exp_A_log_fp32, torch.exp(layer.A_log))

    with torch.no_grad():
        layer.A_log.copy_(torch.tensor([2.0, -1.0], dtype=torch.float32))
    gdn_module._refresh_recurrent_gate_bias(layer)
    assert layer._recoverssm_exp_A_log_fp32.data_ptr() == initial_ptr
    torch.testing.assert_close(layer._recoverssm_exp_A_log_fp32, torch.exp(layer.A_log))


@pytest.mark.parametrize(
    ("is_a5", "dim_stride", "expected_block_d"),
    [
        (False, 1, 1024),
        (False, 9, 256),
        (True, 1, 4096),
    ],
)
def test_compact_conv_state_caps_non_950_contiguous_tile(monkeypatch, is_a5, dim_stride, expected_block_d):
    captured = {}

    class DummyLauncher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured["grid"] = grid
                captured["kwargs"] = kwargs

            return launch

    monkeypatch.setattr(compact_module, "is_950", lambda: is_a5)
    monkeypatch.setattr(compact_module, "triton", _FAKE_TRITON)
    monkeypatch.setattr(compact_module, "_compact_conv_state_kernel", DummyLauncher())

    conv_ref = torch.zeros((4, 10240, 9), dtype=torch.bfloat16)
    addrs = torch.zeros((1,), dtype=torch.int64)
    idx = torch.zeros((2,), dtype=torch.int32)
    compact_module.compact_conv_state(
        conv_ref,
        addrs,
        addrs,
        addrs,
        addrs,
        idx,
        idx,
        idx,
        idx,
        idx,
        conv_history_len=9,
        align_mode=False,
        dim_stride=dim_stride,
        null_block_id=0,
    )
    assert captured["kwargs"]["BLOCK_D"] == expected_block_d


@pytest.mark.parametrize(
    ("is_a5", "profile_tile", "align_mode", "expected_bv"),
    [
        (False, 32, True, 32),
        (False, 32, False, 32),
        (True, 32, False, 64),
    ],
)
def test_gdn_recoverssm_commit_uses_hardware_profile_value_tile(
    monkeypatch, is_a5, profile_tile, align_mode, expected_bv
):
    captured = {}

    class DummyLauncher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                captured["grid"] = grid
                captured["kwargs"] = kwargs

            return launch

    monkeypatch.setattr(commit_module, "is_950", lambda: is_a5)
    monkeypatch.setattr(commit_module, "triton", _FAKE_TRITON)
    monkeypatch.setattr(
        commit_module,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(gdn_recoverssm_commit_value_tile=profile_tile),
    )
    monkeypatch.setattr(commit_module, "get_ub_size_bytes", lambda: (256 if is_a5 else 192) * 1024)
    monkeypatch.setattr(commit_module, "_commit_gdn_state_kernel", DummyLauncher())
    monkeypatch.setattr(commit_module, "_commit_gdn_state_grouped_kernel", DummyLauncher())

    state = torch.zeros((4, 12, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((4, 12, 4, 257), dtype=torch.float32)
    table = torch.zeros((2, 2, 1), dtype=torch.int64)
    idx = torch.zeros((2,), dtype=torch.int32)
    commit_module.gdn_recoverssm_commit(
        state,
        replay,
        table,
        idx,
        idx,
        idx,
        idx,
        idx,
        spec_query_len=4,
        align_mode=align_mode,
    )
    assert captured["kwargs"]["BV"] == expected_bv


def test_mamba_copy_kv_connector_orders_before_finalize_step():
    events: list[str] = []
    inner = SimpleNamespace(
        pre_forward=lambda *args, **kwargs: events.append("inner_pre"),
        finish_forward=lambda: events.append("finish"),
        finalize_step=lambda: events.append("inner_finalize"),
    )
    wrapper = MambaCopyKVConnector(
        inner,
        copy_mamba_state=lambda: events.append("copy_mamba"),
        before_finalize_step=lambda: events.append("wait_recovery"),
    )
    wrapper.pre_forward(SimpleNamespace())
    wrapper.finalize_step()
    assert events == ["inner_pre", "copy_mamba", "wait_recovery", "inner_finalize"]
