# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang_recoverssm import dispatch


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("explicit_flag", [False, True])
def test_commit_dispatches_dynamic_batch_and_layers_by_default(monkeypatch, align, explicit_flag):
    ref = torch.empty((66, 24, 128, 128), device="meta", dtype=torch.bfloat16)
    replay = torch.empty((66, 24, 4, 257), device="meta", dtype=torch.float32)
    table = torch.empty((2, 2, 36), device="meta", dtype=torch.int64)
    source = torch.empty((64, 4), device="meta", dtype=torch.int32)[:, 0]
    plan = [torch.empty((64,), device="meta", dtype=torch.int32) for _ in range(4)]
    launch = Mock()
    build = Mock(return_value=SimpleNamespace(adapter=SimpleNamespace(_forward_from_prebuild_lib=launch)))
    original = Mock()
    monkeypatch.setattr(dispatch, "_is_a3", lambda device: True)
    monkeypatch.setattr(dispatch, "_commit_kernel", build)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda device: SimpleNamespace(npu_stream=9)), raising=False
    )

    wrapper = dispatch.wrap_commit(original, backward=True) if explicit_flag else dispatch.wrap_commit(original)
    wrapper(ref, replay, table, source, *plan, spec_query_len=4, align_mode=align)

    build.assert_called_once_with(align)
    assert launch.call_args.args[-3:] == (64, 36, 4)
    assert launch.call_args.kwargs == {"stream": 9}
    original.assert_not_called()


@pytest.mark.parametrize(
    ("channels", "history", "layers", "dim_stride"), [(10240, 9, 1, None), (10240, 9, 1, 1), (5120, 3, 36, 1)]
)
@pytest.mark.parametrize("align", [False, True])
def test_compact_accepts_channel_contiguous_tables(monkeypatch, channels, history, layers, dim_stride, align):
    ref = torch.empty((66, history + 3, channels), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    source = torch.empty((64, 4), device="meta", dtype=torch.int32)[:, 0]
    tables = [torch.empty((layers,), device="meta", dtype=torch.int64) for _ in range(4)]
    plan = [torch.empty((64,), device="meta", dtype=torch.int32) for _ in range(4)]
    launch = Mock()
    build = Mock(return_value=SimpleNamespace(adapter=SimpleNamespace(_forward_from_prebuild_lib=launch)))
    original = Mock()
    monkeypatch.setattr(dispatch, "_is_a3", lambda device: True)
    monkeypatch.setattr(dispatch, "_compact_kernel", build)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda device: SimpleNamespace(npu_stream=9)), raising=False
    )

    dispatch.wrap_compact(original)(
        ref, *tables, source, *plan, conv_history_len=history, align_mode=align, dim_stride=dim_stride, null_block_id=0
    )

    build.assert_called_once_with(channels, history, align, "int32")
    assert launch.call_args.args[-4:] == (64, layers, 4, 0)
    original.assert_not_called()


def test_compact_supports_keyword_args_and_fallback(monkeypatch):
    ref = torch.empty((66, 6, 5120), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    source = torch.empty((8,), device="meta", dtype=torch.int32)
    tables = [torch.empty((2,), device="meta", dtype=torch.int64) for _ in range(4)]
    plan = [torch.empty((8,), device="meta", dtype=torch.int32) for _ in range(4)]
    original = Mock(return_value="fallback")
    monkeypatch.setattr(dispatch, "_is_a3", lambda device: False)

    out = dispatch.wrap_compact(original)(
        conv_state_ref=ref,
        conv_state_base_addrs=tables[0],
        conv_state_block_strides=tables[1],
        conv_state_dim_strides=tables[2],
        conv_state_token_strides=tables[3],
        state_indices=source,
        commit_lens=plan[0],
        final_state_indices=plan[1],
        boundary_state_indices=plan[2],
        boundary_recovery_lens=plan[3],
        conv_history_len=3,
        align_mode=True,
        dim_stride=1,
        null_block_id=0,
    )
    assert out == "fallback"
    original.assert_called_once()


def test_is_a3_uses_device_type_not_hardcoded_sku(monkeypatch):
    from vllm_ascend.utils import AscendDeviceType

    dispatch._is_a3.cache_clear()
    monkeypatch.setattr(dispatch, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    assert dispatch._is_a3(torch.device("npu:0")) is True
    assert dispatch._is_a3(torch.device("cpu")) is False
    dispatch._is_a3.cache_clear()
    monkeypatch.setattr(dispatch, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    assert dispatch._is_a3(torch.device("npu:0")) is False
    dispatch._is_a3.cache_clear()
