# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.spec_decode.dfly_paged_c8 import merge_paged_c8_partitions
from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator


def make_planner(monkeypatch):
    planner = object.__new__(dfly_speculator.AscendFlashDFlySpeculator)
    source = Mock(layer_name="target.0", kv_storage_width=C8_ROW_BYTES, dfly_c8_scratch_pages=0)
    planner.kv_layers = (source, source)  # Reused layers need one mirror, not two.
    planner.query_capacity = 16
    layout = SimpleNamespace(is_layer_compact=True, is_block_compact=True)
    planner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="fp8", num_gpu_blocks_override=None, get_resolved_kv_cache_layout=lambda: layout
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(original_max_model_len=1024),
        kv_transfer_config=None,
    )
    groups = [SimpleNamespace(max_allocated_blocks_per_request=lambda _: 16)]
    kv_spec = SimpleNamespace(block_size=64, cache_dtype_str="hy4_packed")
    monkeypatch.setattr(dfly_speculator, "is_950", lambda: True)
    monkeypatch.setattr(dfly_speculator, "HAS_TRITON", True)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention_vllm", object(), raising=False)
    monkeypatch.setattr(dfly_speculator.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(dfly_speculator, "get_group_layer_layouts", lambda _: {"target.0": kv_spec})
    monkeypatch.setattr(dfly_speculator, "_get_kv_cache_pool_bytes_per_block", lambda *_: 64_000)
    return planner, source, groups, layout, kv_spec


@pytest.mark.parametrize("override", [None, 17])
def test_mirror_and_scratch_share_the_physical_budget(monkeypatch, override):
    planner, source, groups, _, _ = make_planner(monkeypatch)
    available, block_bytes = 10_000_000, 64_000
    planner.vllm_config.cache_config.num_gpu_blocks_override = override
    budget = planner.reserve_kv_cache_memory(available, groups)
    page_bytes = 64 * C8_ROW_BYTES
    assert source.dfly_c8_scratch_pages == 8
    blocks = override if override is not None else budget // block_bytes
    assert blocks * (block_bytes + page_bytes) + 8 * page_bytes <= available
    if override is None:
        assert (blocks + 1) * (block_bytes + page_bytes) + 8 * page_bytes > available
    else:
        assert budget == available  # Core honors the explicit block override.
    # A second profile with less memory must discard the previous scratch plan.
    small_budget = 17 * block_bytes
    assert planner.reserve_kv_cache_memory(small_budget, groups) == small_budget
    assert source.dfly_c8_scratch_pages == 0


@pytest.mark.parametrize(
    "unsupported",
    ["pd", "hisparse", "bf16", "device", "triton", "layout", "packed", "kvpp", "provider", "cost", "capacity"],
)
def test_ineligible_cache_keeps_existing_budget_and_path(monkeypatch, unsupported):
    planner, source, groups, layout, kv_spec = make_planner(monkeypatch)
    config = planner.vllm_config
    if unsupported == "pd":
        config.kv_transfer_config = object()
    elif unsupported == "hisparse":
        config.attention_config.hisparse_config = object()
    elif unsupported == "bf16":
        config.cache_config.cache_dtype = "auto"
    elif unsupported == "device":
        monkeypatch.setattr(dfly_speculator, "is_950", lambda: False)
    elif unsupported == "triton":
        monkeypatch.setattr(dfly_speculator, "HAS_TRITON", False)
    elif unsupported == "layout":
        layout.is_block_compact = False
    elif unsupported == "packed":
        kv_spec.cache_dtype_str = "fp8"
    elif unsupported == "kvpp":
        monkeypatch.setattr(dfly_speculator.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=2))
    elif unsupported == "provider":
        source.allocate_dfly_c8_cache = None
    elif unsupported == "cost":
        monkeypatch.setattr(dfly_speculator, "_get_kv_cache_pool_bytes_per_block", lambda *_: None)
    elif unsupported == "capacity":
        planner.query_capacity = 0
    source.dfly_c8_scratch_pages = 8
    assert planner.reserve_kv_cache_memory(10_000_000, groups) == 10_000_000
    assert source.dfly_c8_scratch_pages == 0


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or not HAS_TRITON,
    reason="requires an installed CPU Triton interpreter",
)
@pytest.mark.parametrize("has_empty_stats", [False, True])
def test_merge_ignores_empty_partitions_and_applies_sink_once(has_empty_stats):
    values = torch.ones(4, 2, 16)
    maximum = torch.zeros(4, 2)
    sums = torch.ones_like(maximum)
    live = torch.tensor([False, True, False, False])
    if has_empty_stats:
        live[0] = True
        maximum[0, 0] = -torch.inf
        sums[0, 1] = 0
        values[0] = torch.nan
    output = merge_paged_c8_partitions(values, maximum, sums, live, torch.tensor([-torch.inf, 0.0]))
    expected = torch.tensor([[0.0, 0.0], [1.0, 0.5]]).unsqueeze(-1).expand_as(output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
