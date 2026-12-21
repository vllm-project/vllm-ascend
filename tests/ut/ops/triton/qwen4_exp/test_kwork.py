# SPDX-License-Identifier: Apache-2.0
"""Dispatch tests for the QSA k_work Triton path."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.ops.triton.qwen4_exp.kwork import build_qsa_k_work


def _device(kind):
    return SimpleNamespace(type=kind)


def _metadata(query_start_len, seq_len, device_kind):
    device = _device(device_kind)
    query_start = SimpleNamespace(device=device, shape=(query_start_len,))
    seq_lens = SimpleNamespace(device=device, shape=(seq_len,))
    return SimpleNamespace(query_start_loc=query_start, seq_lens=seq_lens), query_start, seq_lens


def test_supported_metadata_build_dispatches_work_indices_to_triton(monkeypatch):
    calls = {}

    def fake_torch_builder(common, token_to_req, logical_positions, visible_blocks, slot_mapping, **kwargs):
        calls["torch_kwargs"] = kwargs
        return ("metadata",)

    def fake_kwork(query_start, seq_lens, out, compress_ratio):
        calls["kwork"] = (query_start, seq_lens, out, compress_ratio)

    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", fake_torch_builder)
    monkeypatch.setattr(qsa, "build_qsa_k_work", fake_kwork)
    monkeypatch.setattr(qsa, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: True))

    common, query_start, seq_lens = _metadata(9, 8, "npu")
    out = SimpleNamespace(device=_device("npu"))
    result = qsa._build_ascend_indexer_metadata(
        common,
        None,
        None,
        None,
        None,
        storage_block_size=128,
        compress_ratio=4,
        k_work_metadata_buffer=out,
        request_capacity=8,
    )

    assert result == ("metadata",)
    assert calls["torch_kwargs"]["k_work_metadata_buffer"] is None
    assert calls["torch_kwargs"]["compress_ratio"] == 4
    assert calls["torch_kwargs"]["request_capacity"] == 8
    assert calls["kwork"] == (query_start, seq_lens, out, 4)


@pytest.mark.parametrize(
    "query_start_len,seq_len,compress_ratio,device_kind,with_buffer,supported",
    [
        (34, 33, 4, "npu", True, True),  # > 32 requests falls back to torch
        (9, 8, 2, "npu", True, True),  # ratio != 4 falls back
        (9, 8, 4, "cpu", True, True),  # non-NPU tensors fall back
        (9, 8, 4, "npu", True, False),  # unsupported hardware falls back
        (9, 8, 4, "npu", False, True),  # no work buffer falls back
        (8, 8, 4, "npu", True, True),  # query_start shape mismatch falls back
        (1, 0, 4, "npu", True, True),  # zero requests falls back
    ],
)
def test_unsupported_cases_fall_back_to_torch_builder(
    monkeypatch, query_start_len, seq_len, compress_ratio, device_kind, with_buffer, supported
):
    calls = {}

    def fake_torch_builder(common, token_to_req, logical_positions, visible_blocks, slot_mapping, **kwargs):
        calls["torch_kwargs"] = kwargs
        return ("fallback",)

    def fail_kwork(*args, **kwargs):
        raise AssertionError("build_qsa_k_work must not be called on the fallback path")

    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", fake_torch_builder)
    monkeypatch.setattr(qsa, "build_qsa_k_work", fail_kwork)
    monkeypatch.setattr(qsa, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: supported))

    common, _, _ = _metadata(query_start_len, seq_len, device_kind)
    out = SimpleNamespace(device=_device(device_kind)) if with_buffer else None
    result = qsa._build_ascend_indexer_metadata(
        common,
        None,
        None,
        None,
        None,
        storage_block_size=128,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=out,
        request_capacity=max(seq_len, 1),
    )

    assert result == ("fallback",)
    assert calls["torch_kwargs"]["k_work_metadata_buffer"] is out
    assert calls["torch_kwargs"]["compress_ratio"] == compress_ratio


def test_build_qsa_k_work_skips_empty_output():
    build_qsa_k_work(None, None, torch.empty((0, 2), dtype=torch.int32), 4)
