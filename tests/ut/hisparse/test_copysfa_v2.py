# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Copy-SFA single-path contract: the compiled operator's keyword call.

The rewritten upstream operator (formerly routed as "v2") is now the only
path: it ships inside the vllm-ascend wheel and the glue calls it directly.
These tests pin the keyword contract the glue must keep passing and the
loader guard when the extension lacks an operator.
"""

from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.hisparse.fused_ops as fused_ops
from vllm_ascend.hisparse.fused_ops import C8_ROW_BYTES, LIM_CACHE_BLOCK_SIZE, AscendHiSparseFusedOps, FusedPlan

_COPY_SFA_KEYS = {
    "query",
    "hbm_kv_bytes",
    "dram_kv_bytes",
    "source_block_table",
    "resident_block_table",
    "hot_block_table",
    "actual_seq_lengths_query",
    "actual_seq_lengths_key",
    "is_first_fill",
    "topk_src_ids",
    "topk_dst_slots",
    "topk_miss_counts",
    "copy_src_ids",
    "copy_dst_slots",
    "copy_counts",
    "scale_value",
    "attention_out",
    "resident_block_null_value",
}


class _Recorder:
    """Stands in for an operator entry point; records the keyword call."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


def _make_ops():
    ops = AscendHiSparseFusedOps.__new__(AscendHiSparseFusedOps)
    copy_sfa = _Recorder()
    host_views = []
    ops._native = SimpleNamespace(
        hisparse_fused_scatter_copy_quant_sparse_flash_attention=copy_sfa,
        hisparse_c8_host_view=lambda dram, address, device: host_views.append(address) or torch.zeros(1),
    )
    ops.resident_null_block = 0
    ops._ensure_payload = lambda dtype: ops.copy_out
    ops.copy_out = torch.zeros(4, 4, 1, 512)
    ops.topk_src = torch.zeros(4, 1, 8, dtype=torch.int32)
    ops.topk_dst = torch.zeros(4, 1, 8, dtype=torch.int32)
    ops.topk_miss_counts = torch.zeros(4, dtype=torch.int32)
    ops.miss_src = torch.zeros(2, 1, 8, dtype=torch.int32)
    ops.miss_dst = torch.zeros(2, 1, 8, dtype=torch.int32)
    ops.miss_counts = torch.zeros(2, dtype=torch.int32)
    ops._host_views = {}
    ops._host_view_opened = False
    ops.device = torch.device("cpu")
    return ops, copy_sfa, host_views


def _make_inputs(address: int = 0):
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
        cache_ops=SimpleNamespace(host_mapping=SimpleNamespace(address_of=lambda dram: address)),
    )
    cache = SimpleNamespace(runtime=runtime)
    return plan, cache, torch.zeros(2, 1, 256), torch.zeros(2, 1, 256)


def test_copy_sfa_keyword_contract(monkeypatch):
    """The compiled operator receives exactly the documented keyword set."""
    monkeypatch.setattr(fused_ops, "_stagger_step", lambda: 0)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)
    ops, recorder, host_views = _make_ops()
    plan, cache, query, query_rope = _make_inputs()

    out = ops.copy_sfa(plan, cache, query, query_rope, 0.125)

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert set(call) == _COPY_SFA_KEYS
    # The host pool enters as the device-address view of its pinned mapping.
    assert len(host_views) == 1
    # Values pinned where the glue derives them, not just forwards them.
    assert call["scale_value"] == 0.125
    assert call["resident_block_null_value"] == 0
    assert call["attention_out"] is out
    assert torch.equal(call["source_block_table"], plan.source_table)
    assert torch.equal(call["resident_block_table"], plan.resident_table)
    assert torch.equal(call["hot_block_table"], plan.hot_table)
    assert torch.equal(call["copy_src_ids"], ops.miss_src[: plan.num_decodes])
    assert torch.equal(call["copy_counts"], ops.miss_counts[: plan.num_decodes])


def test_host_view_serves_each_layer_address(monkeypatch):
    """Layers reach the pool through distinct registrations: every address is
    opened once by its layer's eager forward and then served, including to
    the captured graph (a single-slot cache thrashed across layers and made
    capture fail on the first layer)."""
    monkeypatch.setattr(fused_ops, "_stagger_step", lambda: 0)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)
    ops, _, host_views = _make_ops()
    plan_a, cache_a, query, query_rope = _make_inputs(address=0x1000)
    plan_b, cache_b, _, _ = _make_inputs(address=0x2000)

    ops.prepare_host_view(cache_a)
    ops.prepare_host_view(cache_b)
    ops.copy_sfa(plan_a, cache_a, query, query_rope, 0.125)
    ops.copy_sfa(plan_b, cache_b, query, query_rope, 0.125)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: True)
    ops.copy_sfa(plan_a, cache_a, query, query_rope, 0.125)

    assert host_views == [0x1000, 0x2000]


def test_host_view_unwarmed_address_raises_under_capture(monkeypatch):
    """A device address first seen under capture raises instead of opening:
    the graph would otherwise bake an address no eager forward validated."""
    monkeypatch.setattr(fused_ops, "_stagger_step", lambda: 0)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: True)
    ops, _, _ = _make_ops()
    _, cache, _, _ = _make_inputs(address=0x1000)

    with pytest.raises(RuntimeError, match="graph capture"):
        ops.prepare_host_view(cache)


def test_load_native_names_the_missing_operator(monkeypatch):
    """A namespace without one operator fails with its name, not a KeyError."""
    ops, _, _ = _make_ops()
    ops._native = None
    namespace = SimpleNamespace(
        hisparse_fused_quant_lightning_indexer_manage=lambda **kwargs: None,
        hisparse_c8_host_view=lambda host, address, device: torch.zeros(1),
    )
    monkeypatch.setattr(fused_ops, "_native_namespace", lambda: namespace)
    with pytest.raises(RuntimeError, match="hisparse_fused_scatter_copy_quant_sparse_flash_attention"):
        ops._load_native()
