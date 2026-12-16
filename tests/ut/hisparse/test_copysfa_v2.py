# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Copy-SFA v2 routing: keyword-contract parity with v1 and loader guards."""

import sys
from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.hisparse.fused_ops as fused_ops
from vllm_ascend.hisparse.fused_ops import (
    _COPYSFA_V2_PACKAGE,
    C8_ROW_BYTES,
    LIM_CACHE_BLOCK_SIZE,
    AscendHiSparseFusedOps,
    FusedPlan,
)


class _Recorder:
    """Stands in for an operator entry point; records the keyword call."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


def _make_ops(v2: bool):
    ops = AscendHiSparseFusedOps.__new__(AscendHiSparseFusedOps)
    v1_copy_sfa = _Recorder()
    ops._native = SimpleNamespace(
        hisparse_fused_copy_sfa_c8=v1_copy_sfa,
        hisparse_c8_host_view=lambda dram, address, device: torch.zeros(1),
    )
    ops.resident_null_block = 0
    ops._copysfa_v2_requested = v2
    ops._copysfa_v2 = None
    ops._ensure_payload = lambda dtype: ops.copy_out
    ops.copy_out = torch.zeros(4, 4, 1, 512)
    ops.topk_src = torch.zeros(4, 1, 8, dtype=torch.int32)
    ops.topk_dst = torch.zeros(4, 1, 8, dtype=torch.int32)
    ops.topk_miss_counts = torch.zeros(4, dtype=torch.int32)
    ops.miss_src = torch.zeros(2, 1, 8, dtype=torch.int32)
    ops.miss_dst = torch.zeros(2, 1, 8, dtype=torch.int32)
    ops.miss_counts = torch.zeros(2, dtype=torch.int32)
    ops._host_view_key = None
    ops._host_view_opened = False
    return ops, v1_copy_sfa


def _make_inputs():
    plan = FusedPlan(
        num_decode_tokens=2,
        num_prefill_tokens=0,
        num_decodes=2,
        block_size=LIM_CACHE_BLOCK_SIZE,
        shared_rows=slice(0, 2),
        num_valid_rows=torch.tensor([2], dtype=torch.int32),
        pool_entries=torch.zeros(4, dtype=torch.int32),
        is_first_fill=torch.zeros(2, dtype=torch.int32),
        query_ends=torch.full((2,), 2, dtype=torch.int32),
        seq_lens=torch.full((2,), LIM_CACHE_BLOCK_SIZE, dtype=torch.int32),
        source_table=torch.zeros(2, 4, dtype=torch.int32),
        resident_table=torch.zeros(2, 4, dtype=torch.int32),
        hot_table=torch.zeros(2, 4, dtype=torch.int32),
    )
    hot = SimpleNamespace(attention_cache=torch.zeros(1, C8_ROW_BYTES, dtype=torch.int8))
    runtime = SimpleNamespace(
        hot=hot,
        host_cache=torch.zeros(LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES, dtype=torch.int8),
        cache_ops=SimpleNamespace(host_mapping=SimpleNamespace(address_of=lambda dram: 0)),
    )
    cache = SimpleNamespace(runtime=runtime)
    return plan, cache, torch.zeros(2, 1, 256), torch.zeros(2, 1, 256)


def test_v2_keyword_contract_matches_v1(monkeypatch, tmp_path):
    """The rewritten operator must receive exactly the v1 call, keys and values."""
    vendor = tmp_path / "vendors" / "customize"
    vendor.mkdir(parents=True)
    v2_entry = _Recorder()
    module = SimpleNamespace(vendor=str(vendor), hisparse_fused_scatter_copy_quant_sparse_flash_attention=v2_entry)
    monkeypatch.setitem(sys.modules, _COPYSFA_V2_PACKAGE, module)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(vendor))

    monkeypatch.setattr(fused_ops, "_rank_in_group", lambda: 0)
    ops_v1, v1_recorder = _make_ops(v2=False)
    ops_v2, _ = _make_ops(v2=True)
    plan, cache, query, query_rope = _make_inputs()

    ops_v1.copy_sfa(plan, cache, query, query_rope, 0.125)
    ops_v2.copy_sfa(plan, cache, query, query_rope, 0.125)

    assert len(v1_recorder.calls) == 1
    assert len(v2_entry.calls) == 1
    v1_call, v2_call = v1_recorder.calls[0], v2_entry.calls[0]
    assert set(v1_call) == set(v2_call)
    for key, v1_value in v1_call.items():
        v2_value = v2_call[key]
        if isinstance(v1_value, torch.Tensor):
            assert torch.equal(v1_value, v2_value), key
        else:
            assert v1_value == v2_value, key


def test_v2_loader_rejects_import_time_opp(monkeypatch, tmp_path):
    """A vendor dir appended after process start cannot be seen by CANN's
    tiling scan; the loader must fail fast instead of deferring EZ1008."""
    vendor = tmp_path / "appended"
    vendor.mkdir()
    monkeypatch.setitem(
        sys.modules,
        _COPYSFA_V2_PACKAGE,
        SimpleNamespace(vendor=str(vendor), hisparse_fused_scatter_copy_quant_sparse_flash_attention=_Recorder()),
    )
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path / "elsewhere"))

    ops, _ = _make_ops(v2=True)
    with pytest.raises(RuntimeError, match="ASCEND_CUSTOM_OPP_PATH"):
        ops._load_copysfa_v2()


def test_switch_source(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_HISPARSE_COPYSFA_V2", raising=False)
    assert fused_ops._copysfa_v2_requested() is False
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_COPYSFA_V2", "1")
    assert fused_ops._copysfa_v2_requested() is True
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_COPYSFA_V2", "false")
    assert fused_ops._copysfa_v2_requested() is False
