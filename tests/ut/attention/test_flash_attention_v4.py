# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU checks for the flash-attention-npu v4 adapter.

The adapter is loaded directly from its file so the checks run without importing
the NPU model stack. Only ``torch`` (CPU) is needed.
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/flash_attention_v4.py"
CTX_MODULE = "vllm_ascend.ascend_forward_context"
FA4_MODULE_NAME = "flash_attn_npu_4"


@pytest.fixture()
def fa4(monkeypatch):
    package = types.ModuleType("vllm_ascend")
    package.__path__ = []
    ctx_module = types.ModuleType(CTX_MODULE)
    ctx_module._EXTRA_CTX = types.SimpleNamespace(capturing=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, CTX_MODULE, ctx_module)

    spec = importlib.util.spec_from_file_location("fa4_adapter_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_FA4_MODULE", None)
    monkeypatch.setattr(module, "_FA4_AVAILABLE", None)
    return module


@pytest.fixture()
def ctx(fa4):
    return sys.modules[CTX_MODULE]._EXTRA_CTX


def test_fa4_available_false_when_package_missing(fa4, monkeypatch):
    monkeypatch.delitem(sys.modules, FA4_MODULE_NAME, raising=False)
    monkeypatch.setattr(fa4.importlib.util, "find_spec", lambda name: None)

    assert fa4.fa4_available() is False
    # A negative answer is cached; the builder asks once per layer and step.
    assert fa4.fa4_available() is False


def test_fa4_available_true_when_module_is_registered(fa4, monkeypatch):
    monkeypatch.setitem(sys.modules, FA4_MODULE_NAME, types.ModuleType(FA4_MODULE_NAME))

    assert fa4.fa4_available() is True


def test_fa4_available_does_not_import_the_package(fa4, monkeypatch):
    monkeypatch.delitem(sys.modules, FA4_MODULE_NAME, raising=False)
    monkeypatch.setattr(fa4.importlib.util, "find_spec", lambda name: object())

    assert fa4.fa4_available() is True
    assert FA4_MODULE_NAME not in sys.modules


def _geometry(**overrides):
    geometry = {
        "device": torch.device("cpu"),
        "capture_size": 2,
        "max_qlen": 3,
        "num_heads": 8,
        "head_dim": 512,
        "block_table_width": 4,
        "dtype": torch.float16,
    }
    geometry.update(overrides)
    return geometry


def test_graph_buffers_build_cumulative_query_lengths(fa4):
    buffers = fa4.get_fa4_graph_buffers(**_geometry())

    assert buffers.cu_seqlens_q.dtype == torch.int32
    # One entry per capture row plus the leading zero.
    assert buffers.cu_seqlens_q.tolist() == [0, 3, 6]


def test_graph_buffers_are_cached_by_geometry(fa4):
    first = fa4.get_fa4_graph_buffers(**_geometry())
    second = fa4.get_fa4_graph_buffers(**_geometry())
    other = fa4.get_fa4_graph_buffers(**_geometry(max_qlen=1, capture_size=3))

    assert second is first
    assert other is not first
    assert other.cu_seqlens_q.tolist() == [0, 1, 2, 3]
    assert len(fa4._FA4_BUFFER_CACHE) == 2


def test_graph_buffer_cache_is_bounded(fa4):
    limit = fa4._FA4_BUFFER_CACHE_MAX
    for capture_size in range(limit + 1):
        fa4.get_fa4_graph_buffers(**_geometry(capture_size=capture_size))

    assert len(fa4._FA4_BUFFER_CACHE) == limit


def test_clear_graph_buffer_cache(fa4):
    fa4.get_fa4_graph_buffers(**_geometry())
    fa4.clear_fa4_buffer_cache()

    assert len(fa4._FA4_BUFFER_CACHE) == 0


def test_lookup_does_not_create_buffers(fa4):
    assert fa4.lookup_fa4_graph_buffers(**_geometry()) is None
    assert len(fa4._FA4_BUFFER_CACHE) == 0


def test_lookup_returns_precreated_buffers(fa4):
    created = fa4.get_fa4_graph_buffers(**_geometry())

    assert fa4.lookup_fa4_graph_buffers(**_geometry()) is created


def _scheduler_args():
    return {
        "num_heads": 8,
        "num_kv_heads": 2,
        "head_size": 512,
        "seqused_k": torch.tensor([3, 4], dtype=torch.int32),
        "cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "max_seqlen_q": 1,
        "max_seqlen_k": 9,
    }


def test_scheduler_metadata_rejects_capture_context(fa4, ctx, monkeypatch):
    monkeypatch.setattr(ctx, "capturing", True)

    with pytest.raises(RuntimeError, match="outside the capture stream"):
        fa4.get_fa4_scheduler_metadata(**_scheduler_args())


def test_scheduler_metadata_forwards_host_lengths(fa4, ctx, monkeypatch):
    monkeypatch.setattr(ctx, "capturing", False)
    fake_fa4 = types.SimpleNamespace(get_scheduler_metadata=Mock(return_value="metadata"))
    monkeypatch.setattr(fa4, "_load_fa4", lambda: fake_fa4)

    result = fa4.get_fa4_scheduler_metadata(**_scheduler_args())

    assert result == "metadata"
    kwargs = fake_fa4.get_scheduler_metadata.call_args.kwargs
    assert kwargs["nheads"] == 8
    assert kwargs["nheads_kv"] == 2
    assert kwargs["headdim"] == 512
    assert kwargs["num_splits"] == 1
    assert kwargs["max_seqlen_q"] == 1
    assert kwargs["max_seqlen_k"] == 9
    assert kwargs["causal"] is True


def test_scheduler_metadata_allows_missing_forward_context(fa4, monkeypatch):
    class _NoForwardContext:
        @property
        def capturing(self):
            raise AssertionError("Forward context is not set")

    monkeypatch.setattr(fa4, "_EXTRA_CTX", _NoForwardContext())
    fake_fa4 = types.SimpleNamespace(get_scheduler_metadata=Mock(return_value="metadata"))
    monkeypatch.setattr(fa4, "_load_fa4", lambda: fake_fa4)

    assert fa4.get_fa4_scheduler_metadata(**_scheduler_args()) == "metadata"


def test_varlen_op_forwards_paged_arguments(fa4, monkeypatch):
    op_result = torch.ones((2, 8, 512), dtype=torch.float16)
    fake_fa4 = types.SimpleNamespace(flash_attn_varlen_func=Mock(return_value=op_result))
    monkeypatch.setattr(fa4, "_load_fa4", lambda: fake_fa4)
    query = torch.zeros((2, 8, 512), dtype=torch.float16)
    key_cache = torch.zeros((16, 128, 2, 512), dtype=torch.float16)
    value_cache = torch.zeros_like(key_cache)
    out = torch.zeros((2, 8, 512), dtype=torch.float16)
    block_table = torch.zeros((2, 4), dtype=torch.int32)

    result = fa4.fa4_varlen_paged_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seqused_k=torch.tensor([3, 4], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=7,
        out=out,
        softmax_scale=0.125,
        scheduler_metadata="metadata",
    )

    assert result is out
    assert torch.equal(out, op_result)
    kwargs = fake_fa4.flash_attn_varlen_func.call_args.kwargs
    assert kwargs["max_seqlen_q"] == 1
    assert kwargs["max_seqlen_k"] == 7
    assert kwargs["seqused_k"].tolist() == [3, 4]
    assert kwargs["page_table"] is block_table
    assert kwargs["causal"] is True
    assert kwargs["num_splits"] == 1
    assert kwargs["scheduler_metadata"] == "metadata"
    assert "out" not in kwargs
