# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU allocation/dispatch contracts; numerical kernels live in nightly tests."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash import compact_draft_c8_rows as compact_ops
from vllm_ascend.ops.triton.hy_v4_flash import draft_paged_c8_attention as attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import dual_rms_concat as dual_ops
from vllm_ascend.ops.triton.hy_v4_flash import gated_residual as gate_ops
from vllm_ascend.ops.triton.hy_v4_flash import gather_paged_field as gather_ops
from vllm_ascend.ops.triton.hy_v4_flash import merge_paged_c8_partitions as merge_ops
from vllm_ascend.ops.triton.hy_v4_flash import prepare_draft_c8_metadata as metadata_ops
from vllm_ascend.ops.triton.hy_v4_flash import prepare_paged_c8_metadata as paged_ops
from vllm_ascend.ops.triton.hy_v4_flash import rounded_add_rms_norm as norm_ops
from vllm_ascend.ops.triton.hy_v4_flash.compact_draft_c8_rows import compact_draft_c8_rows
from vllm_ascend.ops.triton.linearnorm import fused_eh_norm as shared_norm_ops
from vllm_ascend.worker.v2.spec_decode.dfly import cache_config as cache_plan


@pytest.fixture
def host_triton():
    return SimpleNamespace(cdiv=lambda n, b: (n + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length())


@pytest.mark.parametrize(
    "invalid",
    ["active", "sources", "anchors", "snapshot_device", "current_device", "triton", "rows", "columns", "width"],
)
def test_metadata_rejection_preserves_outputs(monkeypatch, invalid):
    monkeypatch.setattr(metadata_ops, "HAS_TRITON", invalid != "triton")
    controls = {
        "active": torch.tensor([True, False]),
        "sources": torch.zeros(2).long(),
        "anchors": torch.zeros(2).long(),
    }
    if invalid in controls:
        controls[invalid] = controls[invalid][:1]
    snapshot, current = torch.ones(1, 4).long(), torch.ones(1, 2).int()
    if invalid == "snapshot_device":
        snapshot = snapshot.to("meta")
    elif invalid == "current_device":
        current = current.to("meta")
    elif invalid == "rows":
        current = current[:0]
    elif invalid == "columns":
        current = current[:, :1]
    indices = torch.full((2, 6, 9 if invalid == "width" else 10), -77, dtype=torch.int64)
    table = torch.full((2, 2), -77, dtype=torch.int32)
    assert not metadata_ops.try_prepare_draft_c8_metadata(
        snapshot, current, table, indices, **controls, num_reqs=1, batch=2, window=0
    )
    assert table.eq(-77).all() and indices.eq(-77).all()


@pytest.mark.parametrize(
    "module,kernel,grid,output_width",
    [
        (shared_norm_ops, "_fused_eh_norm_kernel", (2,), 16),
        (gate_ops, "_gated_residual_kernel", (1,), 8),
        (norm_ops, "_rounded_add_rms_kernel", (2,), 8),
    ],
)
def test_fusion_allocations_and_shape_rejection(monkeypatch, host_triton, module, kernel, grid, output_width):
    # Mock only the launch. Shape, dtype, fresh ownership and rejection are host contracts;
    # floating-point correctness is checked by the real nightly kernels.
    monkeypatch.setattr(module, "triton", host_triton)
    monkeypatch.setattr(module, kernel, {grid: Mock()})
    hidden = torch.zeros(2, 16)[:, ::2]
    norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)
    if module is shared_norm_ops:
        invoke = lambda other: dual_ops.dual_rms_concat(hidden, other, norm, norm)
    elif module is gate_ops:
        invoke = lambda other: module.gated_residual(hidden, other, torch.ones(8))
    else:
        invoke = lambda other: module.rounded_add_rms_norm(hidden, other, norm)
    outputs = invoke(torch.zeros_like(hidden))
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    for output in outputs:
        assert output.shape == (2, output_width) and output.dtype == hidden.dtype and output.is_contiguous()
        assert output.data_ptr() != hidden.data_ptr()
    assert len({o.data_ptr() for o in outputs}) == len(outputs)
    with pytest.raises(ValueError, match="matching shapes"):
        invoke(torch.zeros(3, 8))
    assert hidden.eq(0).all()


@pytest.mark.parametrize("operator", ["compaction", "gather", "merge"])
def test_read_only_wrappers_allocate_typed_outputs(monkeypatch, host_triton, operator):
    # Host-side shape/ownership contracts only. Real kernel values are checked
    # against independent references in nightly, without a duplicate CPU JIT.
    if operator == "compaction":
        rows = torch.zeros(2, 7, C8_ROW_BYTES, dtype=torch.uint8)
        selected = torch.zeros(2, 6, 7, dtype=torch.int32)
        monkeypatch.setattr(compact_ops, "triton", host_triton)
        monkeypatch.setattr(compact_ops, "_compact_c8_indices_kernel", {(2,): lambda *args: args[1].zero_()})
        outputs = compact_ops.compact_draft_c8_rows(rows, selected, share_history=True)
        shapes = [(2, 7, C8_ROW_BYTES), (12, 1, 1, 7), (12,), (12,)]
        dtypes = [torch.uint8, torch.int32, torch.int32, torch.bool]
        inputs = [rows, selected]
    elif operator == "gather":
        cache = torch.zeros(128, C8_ROW_BYTES, dtype=torch.uint8)
        table, positions = torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, 6, dtype=torch.int64)
        monkeypatch.setattr(gather_ops, "triton", host_triton)
        monkeypatch.setattr(gather_ops, "_gather_paged_field_kernel", {(1,): Mock()})
        outputs = (gather_ops.gather_paged_field(cache, table, positions, 64, 512, 640),)
        shapes, dtypes, inputs = [(2, 6, 128)], [torch.uint8], [cache, table, positions]
        empty = gather_ops.gather_paged_field(cache, table, positions[:, :0], 64, 512, 640)
        assert empty.shape == (2, 0, 128)
    else:
        context = torch.zeros(12, 1, 32, 512, dtype=torch.bfloat16)
        maximum, sums = torch.zeros(12, 32), torch.zeros(12, 32)
        live, sinks = torch.zeros(12, dtype=torch.bool), torch.zeros(32)
        monkeypatch.setattr(merge_ops, "triton", host_triton)
        monkeypatch.setattr(merge_ops, "_merge_attention_partitions_kernel", {(24,): Mock()})
        outputs = (merge_ops.merge_paged_c8_partitions(context, maximum, sums, live, sinks),)
        shapes, dtypes, inputs = [(6, 32, 512)], [torch.bfloat16], [context, maximum, sums, live, sinks]
        with pytest.raises(ValueError, match="complete partition pairs"):
            merge_ops.merge_paged_c8_partitions(context[:3], maximum, sums, live, sinks)
    for output, shape, dtype in zip(outputs, shapes, dtypes):
        assert output.shape == shape and output.dtype == dtype
        assert all(output.data_ptr() != source.data_ptr() for source in inputs)
    assert all(source.eq(0).all() for source in inputs)


def test_compaction_rejects_a_different_candidate_width():
    with pytest.raises(ValueError, match="matching byte C8 rows"):
        compact_draft_c8_rows(torch.zeros(2, 7, C8_ROW_BYTES, dtype=torch.uint8), torch.zeros(2, 6).long())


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
def test_partition_workspace_abi_and_large_table_tiling(monkeypatch, host_triton, columns, column_stride):
    """CPU covers allocation/launch planning; NPU E2E checks buffer contents."""
    monkeypatch.setattr(paged_ops, "triton", host_triton)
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
        attention_ops.draft_paged_c8_attention(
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


@pytest.mark.parametrize(
    "device,transfer", [(AscendDeviceType.A5, False), (AscendDeviceType.A5, True), (AscendDeviceType.A3, False)]
)
def test_builder_accounts_mirror_and_fixed_scratch_physically(monkeypatch, device, transfer):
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
    monkeypatch.setattr(cache_plan, "get_current_hardware_profile", lambda: get_hardware_profile(device))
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
    if transfer or device != AscendDeviceType.A5:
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
