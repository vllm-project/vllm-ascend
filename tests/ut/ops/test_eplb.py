# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.eplb.tensor_ops import (
    EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS,
    build_expert_replica_routing_table,
)
from vllm_ascend.ops.fused_moe.eplb import (
    map_to_physical,
    map_to_physical_for_ascend,
    record_expert_tokens,
)
from vllm_ascend.patch.platform.patch_fused_moe import _ascend_apply_eplb_mapping

from tests.ut.ops.test_eplb_utils import map_to_physical_with_out as _map_to_physical_with_out


def _eplb_inputs():
    logical_to_physical_map = torch.tensor(
        [[0, 4, -1], [1, 5, -1], [2, -1, -1]],
        dtype=torch.int64,
    )
    logical_replica_count = torch.tensor([2, 2, 1], dtype=torch.int64)
    return logical_to_physical_map, logical_replica_count


def test_build_expert_replica_routing_table_applies_rank_and_expert_offsets():
    logical_map, replica_count = _eplb_inputs()

    rank0_routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=0,
    )
    rank1_routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=1,
    )

    assert rank0_routing_table.shape == (EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 3)
    assert rank0_routing_table.dtype == torch.int32
    torch.testing.assert_close(
        rank0_routing_table[0],
        torch.tensor([0, 5, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(
        rank1_routing_table[0],
        torch.tensor([4, 1, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(rank0_routing_table[1], rank1_routing_table[0])


def test_map_to_physical_uses_periodic_rows():
    logical_map, replica_count = _eplb_inputs()
    routing_table = build_expert_replica_routing_table(
        logical_map,
        replica_count,
        ep_rank=0,
    )
    topk_ids = torch.zeros(
        (EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS + 1, 2),
        dtype=torch.int64,
    )
    topk_ids[:, 1] = 1

    physical_ids = map_to_physical(topk_ids, routing_table)

    assert physical_ids[0, 0] == 0
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS - 1, 0] == 4
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 0] == physical_ids[0, 0]
    assert physical_ids[EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS, 1] == physical_ids[0, 1]


def test_map_and_record_operator_counts():
    routing_table = torch.tensor(
        [[0, 3], [2, 1], [0, 3], [2, 1]],
        dtype=torch.int32,
    )
    topk_ids = torch.tensor(
        [[0, 1], [0, 1], [0, 1], [0, 1]],
        dtype=torch.int32,
    )
    expert_load = torch.zeros(4, dtype=torch.int32)

    physical_ids = map_to_physical_for_ascend(topk_ids, routing_table)

    torch.testing.assert_close(
        physical_ids,
        torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32),
    )
    counts = torch.tensor([2, 1, 1, 2], dtype=torch.int32)
    record_expert_tokens(counts, expert_load, torch.tensor(True), 1, 0)
    torch.testing.assert_close(expert_load, counts)
    record_expert_tokens(counts.cumsum(0), expert_load, torch.tensor(True), 0, 0)
    torch.testing.assert_close(expert_load, counts * 2)
    record_expert_tokens(counts, expert_load, torch.tensor(False), 1, 0)
    torch.testing.assert_close(expert_load, counts * 2)


def _make_eplb_router(routing_table: torch.Tensor) -> SimpleNamespace:
    """Build a minimal router for _ascend_apply_eplb_mapping on CPU."""
    return SimpleNamespace(
        eplb_state=SimpleNamespace(
            expert_replica_routing_table=routing_table,
            allgather_expert_replica_routing_table=None,
        ),
        _validate_eplb_state=lambda: None,
    )


@pytest.fixture
def cpu_eplb_router(monkeypatch):
    """Patch the op and use_allgather_eplb so _ascend_apply_eplb_mapping runs on CPU."""
    monkeypatch.setattr("vllm_ascend.patch.platform.patch_fused_moe.use_allgather_eplb", lambda: False)
    monkeypatch.setattr(torch.ops.vllm, "ascend_eplb_map_to_physical", _map_to_physical_with_out)
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    return _make_eplb_router(routing_table)


def test_ascend_apply_eplb_mapping_reuses_buffer_across_calls(cpu_eplb_router):
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out1 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids)
    ptr1 = out1.data_ptr()
    out2 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids)
    ptr2 = out2.data_ptr()

    assert ptr1 == ptr2, "buffer should be reused across calls with same shape/dtype"
    assert cpu_eplb_router._eplb_mapped_ids_buffer is not None
    torch.testing.assert_close(
        out2,
        torch.tensor([[0, 3], [2, 1]], dtype=torch.int64),
    )


def test_ascend_apply_eplb_mapping_reallocs_on_shape_change(cpu_eplb_router):
    topk_ids_2 = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out1 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_2)
    ptr1 = out1.data_ptr()

    topk_ids_3 = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int64)
    out2 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_3)
    ptr2 = out2.data_ptr()

    assert ptr1 != ptr2, "buffer should realloc on shape change"
    assert tuple(out2.shape) == (3, 2)


def test_ascend_apply_eplb_mapping_reuses_buffer_on_batch_shrink(cpu_eplb_router):
    """A smaller token count reuses the larger persistent buffer."""
    topk_ids_big = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=torch.int64)
    out_big = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_big)
    assert tuple(out_big.shape) == (3, 2)

    topk_ids_small = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out_small = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_small)

    assert out_small.data_ptr() == out_big.data_ptr(), "buffer should be reused on shrink"
    assert tuple(out_small.shape) == (2, 2)
    assert cpu_eplb_router._eplb_mapped_ids_buffer.shape[0] == 3
    torch.testing.assert_close(
        out_small,
        torch.tensor([[0, 3], [2, 1]], dtype=torch.int64),
    )


def test_ascend_apply_eplb_mapping_reallocs_on_dtype_change(cpu_eplb_router):
    topk_ids_i64 = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out1 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_i64)
    assert out1.dtype == torch.int64

    topk_ids_i32 = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    out2 = _ascend_apply_eplb_mapping(cpu_eplb_router, topk_ids_i32)
    assert out2.dtype == torch.int32


def test_map_to_physical_for_ascend_without_out_backward_compat():
    """Calling without out= still returns correct results (out=None path)."""
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)

    physical_ids = map_to_physical_for_ascend(topk_ids, routing_table)

    torch.testing.assert_close(
        physical_ids,
        torch.tensor([[0, 3], [2, 1]], dtype=torch.int32),
    )


def test_map_to_physical_for_ascend_cpu_path_writes_into_out():
    """The CPU fallback must honor the mutates_args=['out'] operator contract:
    write the mapping into ``out`` (casting to its dtype) and return it."""
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out = torch.empty((2, 2), dtype=torch.int32)

    result = map_to_physical_for_ascend(topk_ids, routing_table, out=out)

    assert result is out, "CPU path must return the caller's out buffer"
    torch.testing.assert_close(
        out,
        torch.tensor([[0, 3], [2, 1]], dtype=torch.int32),
    )


def test_map_to_physical_for_ascend_cpu_path_applies_out_dtype():
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)

    physical_ids = map_to_physical_for_ascend(topk_ids, routing_table, out_dtype=torch.int32)

    assert physical_ids.dtype == torch.int32
    torch.testing.assert_close(
        physical_ids,
        torch.tensor([[0, 3], [2, 1]], dtype=torch.int32),
    )


def test_map_to_physical_for_ascend_cpu_path_rejects_out_shape_mismatch():
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    out = torch.empty((3, 2), dtype=torch.int64)

    with pytest.raises(ValueError, match="out shape mismatch"):
        map_to_physical_for_ascend(topk_ids, routing_table, out=out)


def test_map_to_physical_fake_rejects_out_shape_mismatch():
    """The fake impl validates ``out`` so mismatches surface during compile/capture."""
    from vllm_ascend.ops.fused_moe.eplb import _map_to_physical_fake

    topk_ids = torch.empty((2, 2), dtype=torch.int64)
    routing_table = torch.empty((4, 3), dtype=torch.int32)
    out = torch.empty((3, 2), dtype=torch.int64)

    with pytest.raises(ValueError, match="out shape mismatch"):
        _map_to_physical_fake(topk_ids, routing_table, out=out)


def test_map_to_physical_for_ascend_empty_input_keeps_dtype_contract():
    """The empty-input return must match the fake impl and the nonempty path:
    with out_dtype (and no out) the dtype stays out_dtype even at zero tokens."""
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    empty_i64 = torch.empty((0, 2), dtype=torch.int64)

    assert map_to_physical_for_ascend(empty_i64, routing_table, out_dtype=torch.int32).dtype == torch.int32
    assert map_to_physical_for_ascend(empty_i64, routing_table).dtype == torch.int64


def test_map_to_physical_fake_empty_input_out_dtype_matches_eager():
    """Fake and eager impls must agree on the output dtype for a [0, K] input
    with an explicit out_dtype, so compile-time metadata never diverges from
    the runtime dtype."""
    from vllm_ascend.ops.fused_moe.eplb import _map_to_physical_fake

    routing_table = torch.empty((4, 3), dtype=torch.int32)
    empty_i64 = torch.empty((0, 2), dtype=torch.int64)

    assert _map_to_physical_fake(empty_i64, routing_table, out_dtype=torch.int32).dtype == torch.int32
    assert map_to_physical_for_ascend(empty_i64, routing_table, out_dtype=torch.int32).dtype == torch.int32


def test_map_to_physical_for_ascend_cpu_path_strided_out_writes_only_selected_columns():
    """A strided out view is legal on the CPU fallback (copy_ is stride-aware):
    the sentinel kept in the skipped columns proves nothing outside the view
    is written, in contrast with the flat-offset NPU kernel which must reject it."""
    routing_table = torch.tensor([[0, 3], [2, 1], [0, 3], [2, 1]], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    backing = torch.full((2, 4), -999, dtype=torch.int64)
    strided_out = backing[:, ::2]

    result = map_to_physical_for_ascend(topk_ids, routing_table, out=strided_out)

    assert result is strided_out
    torch.testing.assert_close(strided_out, torch.tensor([[0, 3], [2, 1]], dtype=torch.int64))
    torch.testing.assert_close(backing[:, 1::2], torch.full((2, 2), -999, dtype=torch.int64))
