# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Regression tests for the MiniMax-M3 VL fused allreduce + gemma norm shim.

Under sequence parallel the shim pads and reduce-scatters the hidden states;
the residual must follow the identical pad + shard so the row-wise residual
add inside ``norm`` sees matching token counts on both sides.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as ar_module
from vllm_ascend.models.minimax_m3 import minimax_m3_vl as vl_module

HIDDEN = 8


def _install_shim_mocks(monkeypatch, tp_size, sp_enabled, is_draft_model=False):
    seen = {"reduce_scatter_inputs": [], "all_reduce_called": False}

    def reduce_scatter(tensor, dim):
        seen["reduce_scatter_inputs"].append(tensor.shape[0])
        return tensor.chunk(tp_size, dim=dim)[0]

    def all_reduce(tensor):
        seen["all_reduce_called"] = True
        return tensor

    norm_calls = {}

    def norm(hidden_states, residual):
        norm_calls["hidden_rows"] = hidden_states.shape[0]
        norm_calls["residual_rows"] = residual.shape[0]
        norm_calls["hidden"] = hidden_states
        norm_calls["residual"] = residual
        return hidden_states, residual

    monkeypatch.setattr(vl_module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    if sp_enabled is None:
        # get_current_vllm_config raises AssertionError when no config context
        # is installed; the shim must degrade to the all-reduce path.
        def raise_no_config():
            raise AssertionError("no current vllm config")

        monkeypatch.setattr(vl_module, "get_current_vllm_config", raise_no_config)
    else:
        monkeypatch.setattr(
            vl_module,
            "get_current_vllm_config",
            lambda: SimpleNamespace(parallel_config=SimpleNamespace(use_sequence_parallel_moe=sp_enabled)),
        )
    monkeypatch.setattr(vl_module, "tensor_model_parallel_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(vl_module, "tensor_model_parallel_all_reduce", all_reduce)
    monkeypatch.setattr(vl_module, "_EXTRA_CTX", SimpleNamespace(is_draft_model=is_draft_model))
    monkeypatch.setattr(vl_module, "is_vl_model", lambda: True)
    return norm, seen, norm_calls


def _call_shim(rows, norm):
    hidden = torch.randn(rows, HIDDEN)
    residual = torch.randn(rows, HIDDEN)
    out_hidden, out_residual = ar_module.fused_allreduce_gemma_rms_norm(hidden, residual, norm)
    return hidden, residual, out_hidden, out_residual


def test_shim_replaces_vllm_module_entry():
    # Importing minimax_m3_vl installs the Ascend implementation on vLLM's
    # real module; guard the install itself against being dropped.
    assert ar_module.fused_allreduce_gemma_rms_norm.__module__ == vl_module.__name__


def test_sp_shards_residual_alongside_hidden_states(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=2, sp_enabled=True)
    _, _, out_hidden, out_residual = _call_shim(rows=4, norm=norm)

    assert seen["reduce_scatter_inputs"] == [4, 4]
    assert seen["all_reduce_called"] is False
    assert norm_calls["hidden_rows"] == norm_calls["residual_rows"] == 2
    # Rank-0 shard of the unpadded tensors.
    torch.testing.assert_close(out_hidden, norm_calls["hidden"])
    torch.testing.assert_close(out_residual, norm_calls["residual"])


def test_sp_pads_residual_before_sharding(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=2, sp_enabled=True)
    original_hidden, original_residual, _, out_residual = _call_shim(rows=3, norm=norm)

    # One row of padding before the reduce-scatter on both tensors.
    assert seen["reduce_scatter_inputs"] == [4, 4]
    assert norm_calls["hidden_rows"] == norm_calls["residual_rows"] == 2
    torch.testing.assert_close(out_residual, original_residual[:2])
    torch.testing.assert_close(norm_calls["hidden"], original_hidden.chunk(2, dim=0)[0])


def test_without_sp_uses_all_reduce_and_keeps_rows_aligned(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=2, sp_enabled=False)
    _call_shim(rows=4, norm=norm)

    assert seen["reduce_scatter_inputs"] == []
    assert seen["all_reduce_called"] is True
    assert norm_calls["hidden_rows"] == norm_calls["residual_rows"] == 4


def test_missing_config_context_degrades_to_all_reduce(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=2, sp_enabled=None)
    _call_shim(rows=4, norm=norm)

    assert seen["reduce_scatter_inputs"] == []
    assert seen["all_reduce_called"] is True
    assert norm_calls["hidden_rows"] == 4


def test_draft_vl_model_skips_sequence_parallel(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=2, sp_enabled=True, is_draft_model=True)
    _call_shim(rows=4, norm=norm)

    assert seen["reduce_scatter_inputs"] == []
    assert seen["all_reduce_called"] is True
    assert norm_calls["hidden_rows"] == 4


def test_single_rank_shards_nothing(monkeypatch):
    norm, seen, norm_calls = _install_shim_mocks(monkeypatch, tp_size=1, sp_enabled=True)
    _call_shim(rows=3, norm=norm)

    assert seen["reduce_scatter_inputs"] == []
    assert norm_calls["hidden_rows"] == 3
