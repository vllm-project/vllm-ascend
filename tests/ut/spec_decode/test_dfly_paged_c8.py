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
from vllm_ascend.ops.triton.hy_v4_flash import dfly_paged_c8 as paged_ops
from vllm_ascend.ops.triton.hy_v4_flash.dfly_paged_c8 import merge_paged_c8_partitions
from vllm_ascend.worker.v2.spec_decode.dfly import cache_config as cache_plan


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


@pytest.mark.parametrize("transfer", [False, True])
def test_builder_accounts_mirror_and_fixed_scratch_physically(monkeypatch, transfer):
    """Core budgets the linear mirror; loaded fixed storage is non-KV memory."""
    name = "model.layers.3.self_attn.attn"
    spec = SimpleNamespace(block_size=64, cache_dtype_str="hy4_packed")
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dfly",
            num_speculative_tokens=5,
            draft_model_config=SimpleNamespace(hf_text_config=SimpleNamespace(target_kv_layers=[3, 3])),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="fp8",
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_layer_compact=True, is_block_compact=True),
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=object() if transfer else None,
        scheduler_config=SimpleNamespace(max_num_seqs=128, max_num_batched_tokens=4096),
    )
    monkeypatch.setattr(cache_plan, "is_950", lambda: True)
    monkeypatch.setattr(cache_plan.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    monkeypatch.setattr(cache_plan, "get_group_layer_layouts", lambda _: {name: spec})
    monkeypatch.setattr(cache_plan, "_pool_bytes_per_block_from_builder", lambda *_: 64000)
    monkeypatch.setattr(cache_plan.AscendKVCacheConfigBuilder, "_get_pool_bytes_per_block", lambda *_: 64000)
    source = SimpleNamespace(
        layer_name=name,
        get_kv_cache_spec=lambda _: spec,
        allocate_dfly_c8_cache=lambda *_: None,
        dfly_c8_scratch_pages=0,
        dfly_c8_cache=None,
    )
    cache_plan.prepare_scratch_storage(config, [source, source], torch.device("cpu"))
    per_block = cache_plan.DFlyKVCacheConfigBuilder()._get_pool_bytes_per_block(config, [object()])
    if transfer:
        assert source.dfly_c8_cache is None and source.dfly_c8_scratch_pages == 0
        assert per_block == 64000
    else:
        assert source.dfly_c8_scratch_pages == 8
        scratch_bytes = source.dfly_c8_cache.numel()
        assert scratch_bytes == 8 * 64 * C8_ROW_BYTES
        assert per_block == 64000 + 64 * C8_ROW_BYTES
        physical = 10_000_000
        blocks = (physical - scratch_bytes) // per_block
        assert blocks * per_block + scratch_bytes <= physical
        assert (blocks + 1) * per_block + scratch_bytes > physical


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
