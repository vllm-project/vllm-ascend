# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash import dfly as draft_ops
from vllm_ascend.ops.triton.spec_decode import dfly_paged_c8 as paged_ops
from vllm_ascend.ops.triton.spec_decode.dfly_paged_c8 import merge_paged_c8_partitions
from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator


@pytest.mark.parametrize("control", ["active", "sources", "anchors"])
def test_metadata_rejects_short_controls_without_mutating_outputs(monkeypatch, control):
    monkeypatch.setattr(paged_ops, "HAS_TRITON", True)
    controls = {
        "active": torch.tensor([True, False]),
        "sources": torch.tensor([0, 0]),
        "anchors": torch.tensor([7, 0]),
    }
    controls[control] = controls[control][:1]
    indices = torch.full((2, 6, 10), -77, dtype=torch.int64)
    table = torch.full((2, 2), -77, dtype=torch.int32)
    assert not paged_ops.try_prepare_draft_c8_metadata(
        torch.ones(1, 4, dtype=torch.int64),
        torch.ones(1, 2, dtype=torch.int32),
        table,
        indices,
        controls["active"],
        controls["sources"],
        controls["anchors"],
        1,
        2,
        0,
    )
    assert table.eq(-77).all() and indices.eq(-77).all()


@pytest.mark.parametrize("operator", ["dual_rms_concat", "gated_residual", "rounded_add_rms_norm"])
def test_matrix_wrappers_reject_mismatched_rows_before_launch(operator):
    hidden, other = torch.zeros(2, 8), torch.zeros(3, 8)
    norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)
    with pytest.raises(ValueError):
        if operator == "dual_rms_concat":
            draft_ops.dual_rms_concat(hidden, other, norm, norm)
        elif operator == "gated_residual":
            draft_ops.gated_residual(hidden, other, torch.ones(8))
        else:
            draft_ops.rounded_add_rms_norm(hidden, other, norm)
    assert hidden.eq(0).all() and other.eq(0).all()


def test_compaction_rejects_a_different_candidate_width():
    with pytest.raises(ValueError, match="matching byte C8 rows"):
        draft_ops.compact_draft_c8_rows(torch.zeros(2, 7, C8_ROW_BYTES, dtype=torch.uint8), torch.zeros(2, 6).long())


@pytest.mark.parametrize("external", ["snapshot", "current"])
def test_metadata_keeps_external_device_gate_without_writing(monkeypatch, external):
    monkeypatch.setattr(paged_ops, "HAS_TRITON", True)
    inputs = {"snapshot": torch.zeros(1, 4, dtype=torch.int64), "current": torch.zeros(1, 2, dtype=torch.int32)}
    inputs[external] = inputs[external].to("meta")
    indices = torch.full((2, 6, 10), -77, dtype=torch.int64)
    table = torch.full((2, 2), -77, dtype=torch.int32)
    assert not paged_ops.try_prepare_draft_c8_metadata(
        inputs["snapshot"],
        inputs["current"],
        table,
        indices,
        torch.tensor([True, False]),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        1,
        2,
        0,
    )
    assert table.eq(-77).all() and indices.eq(-77).all()


@pytest.mark.parametrize("unavailable", ["triton", "target_rows", "target_columns", "output_width"])
def test_metadata_capacity_fallback_leaves_outputs_untouched(monkeypatch, unavailable):
    monkeypatch.setattr(paged_ops, "HAS_TRITON", unavailable != "triton")
    current = torch.ones(1, 2, dtype=torch.int32)
    if unavailable == "target_rows":
        current = current[:0]
    elif unavailable == "target_columns":
        current = current[:, :1]
    indices = torch.full((2, 6, 9 if unavailable == "output_width" else 10), -77, dtype=torch.int64)
    table = torch.full((2, 2), -77, dtype=torch.int32)
    assert not paged_ops.try_prepare_draft_c8_metadata(
        torch.ones(1, 4, dtype=torch.int64),
        current,
        table,
        indices,
        torch.tensor([True, False]),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        1,
        2,
        0,
    )
    assert table.eq(-77).all() and indices.eq(-77).all()


@pytest.mark.parametrize("queries,candidates,columns", [(0, 8, 2), (65, 66, 2), (6, 6, 2), (6, 8, 0)])
def test_partition_metadata_rejects_geometry_before_allocating(queries, candidates, columns):
    with pytest.raises(ValueError, match="Paged C8"):
        paged_ops.prepare_paged_c8_metadata(
            torch.zeros(1, queries, candidates, dtype=torch.int32),
            torch.zeros(1, queries, dtype=torch.int32),
            torch.zeros(1, columns, dtype=torch.int32),
            64,
            3,
            index_alignment=128,
        )


@pytest.mark.parametrize("columns,column_stride", [(32, 1), (129, 2), (2080, 2)])
def test_partition_workspace_abi_and_large_table_tiling(monkeypatch, columns, column_stride):
    """CPU covers allocation/launch planning; NPU E2E checks buffer contents."""
    monkeypatch.setattr(
        paged_ops,
        "triton",
        SimpleNamespace(
            cdiv=lambda size, tile: (size + tile - 1) // tile,
            next_power_of_2=lambda size: 1 << (size - 1).bit_length(),
        ),
    )
    metadata, copy_table = Mock(), Mock()
    monkeypatch.setattr(paged_ops, "_prepare_partitioned_c8_metadata_kernel", {(3,): metadata})
    monkeypatch.setattr(
        paged_ops,
        "_copy_partitioned_c8_block_tables_kernel",
        {
            (3, (columns + 127) // 128): copy_table,
        },
    )
    table = torch.zeros(3, columns * column_stride, dtype=torch.int32)[:, ::column_stride]
    outputs = paged_ops.prepare_paged_c8_metadata(
        torch.zeros(3, 6, 2054, dtype=torch.int32),
        torch.zeros(3, 6, dtype=torch.int64),
        table,
        64,
        3 * columns,
        index_alignment=128,
    )
    expected = [
        ((36, 1, 1, 2048), torch.int32),
        ((36, columns), torch.int32),
        ((36,), torch.int32),
        ((36,), torch.bool),
        ((18,), torch.int64),
    ]
    for output, (shape, dtype) in zip(outputs, expected):
        assert output.shape == shape and output.dtype == dtype and output.is_contiguous()
    # Large tables must use a bounded 128-column copy, not a giant UB tile.
    assert metadata.call_args.kwargs["TABLE_TILE"] == (32 if columns == 32 else 0)
    assert metadata.call_args.kwargs["TABLE_COLUMN_STRIDE"] == column_stride
    assert copy_table.call_count == (columns > 128)


@pytest.mark.parametrize("scratch_page", [-1, 1])
def test_scratch_bounds_are_checked_before_the_writer(scratch_page):
    cache = torch.full((64, C8_ROW_BYTES), 77, dtype=torch.uint8)

    def write(*args):
        raise AssertionError("scratch writer must not execute outside its allocation")

    with pytest.raises(ValueError, match="scratch pages exceed"):
        paged_ops.draft_paged_c8_attention(
            torch.empty(6, 32, 576, dtype=torch.bfloat16),
            cache,
            torch.zeros(1, 2, dtype=torch.int32),
            64,
            scratch_page,
            torch.empty(6, 1, 512, dtype=torch.float8_e4m3fn),
            torch.empty(6, 64, dtype=torch.bfloat16),
            torch.empty(6, 1, 4),
            torch.zeros(1, 6, dtype=torch.int64),
            torch.zeros(1, 6, 14, dtype=torch.int32),
            torch.zeros(32),
            0.1,
            write_cache=write,
        )
    assert cache.eq(77).all()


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
    return planner, source, Mock(return_value=groups), layout, kv_spec


@pytest.mark.parametrize("override", [None, 17])
def test_mirror_and_scratch_share_the_physical_budget(monkeypatch, override):
    planner, source, get_groups, _, _ = make_planner(monkeypatch)
    available, block_bytes = 10_000_000, 64_000
    planner.vllm_config.cache_config.num_gpu_blocks_override = override
    budget = planner.reserve_kv_cache_memory(available, get_groups)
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
    assert planner.reserve_kv_cache_memory(small_budget, get_groups) == small_budget
    assert source.dfly_c8_scratch_pages == 0


@pytest.mark.parametrize(
    "unsupported",
    ["pd", "hisparse", "bf16", "device", "triton", "empty", "layout", "packed", "kvpp", "provider", "cost", "capacity"],
)
def test_ineligible_cache_keeps_existing_budget_and_path(monkeypatch, unsupported):
    planner, source, get_groups, layout, kv_spec = make_planner(monkeypatch)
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
    elif unsupported == "empty":
        get_groups.return_value = []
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
    assert planner.reserve_kv_cache_memory(10_000_000, get_groups) == 10_000_000
    assert source.dfly_c8_scratch_pages == 0
    if unsupported in {"pd", "hisparse", "bf16", "device", "triton"}:
        get_groups.assert_not_called()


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
