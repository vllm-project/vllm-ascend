# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.eplb import map_to_physical_triton
from vllm_ascend.patch.platform.patch_fused_moe import _ascend_apply_eplb_mapping

NLE = 256
ROWS = 1024
TOPK = 6


def _routing_table() -> torch.Tensor:
    return torch.randint(0, NLE, (ROWS, NLE), device="npu", dtype=torch.int32)


def _topk_ids(num_tokens: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(0, NLE, (num_tokens, TOPK), device="npu", dtype=dtype)


def _make_eplb_router(routing_table: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        eplb_state=SimpleNamespace(
            expert_replica_routing_table=routing_table,
            allgather_expert_replica_routing_table=None,
        ),
        _validate_eplb_state=lambda: None,
    )


@pytest.fixture
def npu_eplb_router(monkeypatch):
    """Patch use_allgather_eplb to False so _ascend_apply_eplb_mapping uses
    expert_replica_routing_table deterministically, regardless of hardware profile."""
    monkeypatch.setattr("vllm_ascend.patch.platform.patch_fused_moe.use_allgather_eplb", lambda: False)
    torch.npu.set_device(0)
    return _make_eplb_router(_routing_table())


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_out_shape_mismatch_raises_on_npu():
    torch.npu.set_device(0)
    table = _routing_table()
    ids = _topk_ids(32, torch.int64)
    wrong_shape = torch.empty((16, TOPK), dtype=torch.int64, device="npu")

    with pytest.raises(ValueError, match="out shape mismatch"):
        map_to_physical_triton(ids, table, out=wrong_shape)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_out_dtype_fuses_cast_on_npu():
    """out_dtype=int32 produces int32 output matching the separate int64->int32 cast."""
    torch.npu.set_device(0)
    table = _routing_table()
    ids = _topk_ids(32, torch.int64)

    ref = map_to_physical_triton(ids, table)
    fused = map_to_physical_triton(ids, table, out_dtype=torch.int32)

    assert fused.dtype == torch.int32
    torch.testing.assert_close(fused, ref.to(torch.int32))


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_out_int32_buffer_matches_cast_on_npu():
    """Writing into a preallocated int32 buffer matches the int64 result cast to int32."""
    torch.npu.set_device(0)
    table = _routing_table()
    ids = _topk_ids(32, torch.int64)
    buf32 = torch.empty((32, TOPK), dtype=torch.int32, device="npu")

    ref = map_to_physical_triton(ids, table)
    map_to_physical_triton(ids, table, out=buf32)

    assert buf32.dtype == torch.int32
    torch.testing.assert_close(buf32, ref.to(torch.int32))


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_int64_out_matches_cpu_reference_on_npu():
    """int64 output (via tl.store widening) matches the CPU map_to_physical
    reference element-wise. Verifies that the int64 store path produces
    correct physical ids, including the -1 sentinel for invalid entries."""
    torch.npu.set_device(0)
    table = _routing_table().cpu()
    ids = _topk_ids(32, torch.int64).cpu()

    from vllm_ascend.ops.fused_moe.eplb import map_to_physical

    ref = map_to_physical(ids, table)

    table_npu = table.to("npu")
    ids_npu = ids.to("npu")
    buf_i64 = torch.empty((32, TOPK), dtype=torch.int64, device="npu")
    got = map_to_physical_triton(ids_npu, table_npu, out=buf_i64)

    assert got.dtype == torch.int64
    assert got.data_ptr() == buf_i64.data_ptr()
    torch.testing.assert_close(got.cpu(), ref)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_ascend_apply_eplb_mapping_reuses_buffer_on_npu(npu_eplb_router):
    """_ascend_apply_eplb_mapping reuses _eplb_mapped_ids_buffer across calls."""
    ids = _topk_ids(32, torch.int64)

    out1 = _ascend_apply_eplb_mapping(npu_eplb_router, ids)
    ptr1 = out1.data_ptr()
    out2 = _ascend_apply_eplb_mapping(npu_eplb_router, ids)
    ptr2 = out2.data_ptr()

    assert ptr1 == ptr2, "buffer should be reused across calls"
    assert npu_eplb_router._eplb_mapped_ids_buffer is not None
    torch.testing.assert_close(out1, out2)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_ascend_apply_eplb_mapping_reallocs_on_shape_change_on_npu(npu_eplb_router):
    ids_32 = _topk_ids(32, torch.int64)
    out1 = _ascend_apply_eplb_mapping(npu_eplb_router, ids_32)
    ptr1 = out1.data_ptr()

    ids_64 = _topk_ids(64, torch.int64)
    out2 = _ascend_apply_eplb_mapping(npu_eplb_router, ids_64)
    ptr2 = out2.data_ptr()

    assert ptr1 != ptr2, "buffer should realloc on shape change"
    assert tuple(out2.shape) == (64, TOPK)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_ascend_apply_eplb_mapping_reuses_buffer_on_batch_shrink_on_npu(npu_eplb_router):
    ids_64 = _topk_ids(64, torch.int64)
    out_big = _ascend_apply_eplb_mapping(npu_eplb_router, ids_64)
    ptr_big = out_big.data_ptr()

    ids_32 = _topk_ids(32, torch.int64)
    out_small = _ascend_apply_eplb_mapping(npu_eplb_router, ids_32)
    ptr_small = out_small.data_ptr()

    assert ptr_small == ptr_big, "buffer should be reused on shrink"
    assert tuple(out_small.shape) == (32, TOPK)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_ascend_apply_eplb_mapping_reallocs_on_dtype_change_on_npu(npu_eplb_router):
    ids_i64 = _topk_ids(32, torch.int64)
    out1 = _ascend_apply_eplb_mapping(npu_eplb_router, ids_i64)
    assert out1.dtype == torch.int64

    ids_i32 = _topk_ids(32, torch.int32)
    out2 = _ascend_apply_eplb_mapping(npu_eplb_router, ids_i32)
    assert out2.dtype == torch.int32


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_empty_input_honors_out_contract_on_npu():
    """With out= the empty-input early return must still return out, not topk_ids,
    so the mutates_args=['out'] in-place contract holds."""
    torch.npu.set_device(0)
    table = _routing_table()
    ids = torch.empty((0, TOPK), dtype=torch.int64, device="npu")
    buf = torch.empty((0, TOPK), dtype=torch.int64, device="npu")

    assert map_to_physical_triton(ids, table, out=buf) is buf
    assert map_to_physical_triton(ids, table) is ids


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_empty_input_out_dtype_keeps_dtype_contract_on_npu():
    """Empty input with out_dtype (and no out) must keep the nonempty-batch dtype:
    the fake impl and the nonempty triton path both return out_dtype here, so the
    eager path must not silently fall back to the input's dtype at zero tokens."""
    torch.npu.set_device(0)
    table = _routing_table()
    ids = torch.empty((0, TOPK), dtype=torch.int64, device="npu")

    assert map_to_physical_triton(ids, table, out_dtype=torch.int32).dtype == torch.int32
    assert map_to_physical_triton(ids, table).dtype == torch.int64


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_strided_out_raises_on_npu():
    """A non-contiguous out view must be rejected, not silently written through
    flat offsets that would clobber the skipped columns of the backing store."""
    torch.npu.set_device(0)
    table = _routing_table()
    ids = _topk_ids(32, torch.int64)
    backing = torch.empty((32, TOPK * 2), dtype=torch.int64, device="npu")
    strided_out = backing[:, ::2]

    with pytest.raises(ValueError, match="out must be contiguous"):
        map_to_physical_triton(ids, table, out=strided_out)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an available NPU")
def test_map_to_physical_triton_out_device_mismatch_raises_on_npu():
    torch.npu.set_device(0)
    table = _routing_table()
    ids = _topk_ids(32, torch.int64)
    cpu_buf = torch.empty((32, TOPK), dtype=torch.int64)

    with pytest.raises(ValueError, match="out device mismatch"):
        map_to_physical_triton(ids, table, out=cpu_buf)
