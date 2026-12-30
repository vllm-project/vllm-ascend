# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.compressor import compressor_triton
from vllm_ascend.ops.triton.compressor.compressor_triton import (
    _validate_ring_state_layout,
    compressor,
    compressor_from_projected,
    write_pcp_ring_rows,
)


class _KernelRecorder:
    def __init__(self, sink: dict, name: str):
        self._sink = sink
        self._name = name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self._sink[self._name] = {"grid": grid, "args": args, "kwargs": kwargs}

        return launch


def _strided_ring(shape: tuple[int, int, int], strides: tuple[int, int, int]) -> torch.Tensor:
    required = max(1, sum((dim - 1) * stride for dim, stride in zip(shape, strides)) + 1)
    backing = torch.zeros(required, dtype=torch.float32)
    return torch.as_strided(backing, shape, strides)


def test_validate_ring_state_layout_accepts_contiguous_and_padded():
    contiguous = _strided_ring((3, STATE_RING_ROWS, 1024), (32768, 1024, 1))
    assert _validate_ring_state_layout(contiguous, rows=STATE_RING_ROWS, row_width=1024) == 32768

    # 36,928 FP32 elements = 147,712 bytes (padded ring page stride).
    padded = _strided_ring((3, STATE_RING_ROWS, 1024), (36928, 1024, 1))
    assert _validate_ring_state_layout(padded, rows=STATE_RING_ROWS, row_width=1024) == 36928


@pytest.mark.parametrize(
    "shape,strides",
    [
        # Overlapping blocks (ShyRa1n's counterexample from #23515).
        ((3, STATE_RING_ROWS, 1024), (31744, 1024, 1)),
        # Zero/broadcast block stride.
        ((3, STATE_RING_ROWS, 1024), (0, 1024, 1)),
        # Non-dense inner rows.
        ((3, STATE_RING_ROWS, 1024), (36928, 1088, 1)),
        # Non-unit element stride.
        ((3, STATE_RING_ROWS, 1024), (65536, 2048, 2)),
    ],
)
def test_validate_ring_state_layout_rejects_invalid_strides(shape, strides):
    ring = _strided_ring(shape, strides)
    with pytest.raises(ValueError, match="dense rows and non-overlapping blocks"):
        _validate_ring_state_layout(ring, rows=STATE_RING_ROWS, row_width=1024)


def test_validate_ring_state_layout_rejects_bad_rank_and_shape():
    with pytest.raises(ValueError, match="Expected 3D"):
        _validate_ring_state_layout(torch.zeros(3, STATE_RING_ROWS, 1, 1024))
    with pytest.raises(ValueError, match="Expected non-empty ring pages"):
        _validate_ring_state_layout(torch.zeros(3, 0, 1024))
    with pytest.raises(ValueError, match="Expected 32 rows"):
        _validate_ring_state_layout(torch.zeros(3, 16, 1024), rows=STATE_RING_ROWS)
    with pytest.raises(ValueError, match="Expected ring row width 1024"):
        _validate_ring_state_layout(torch.zeros(3, STATE_RING_ROWS, 512), row_width=1024)


@pytest.mark.parametrize(
    "strides",
    [
        (31744, 1024, 1),  # Overlapping pages
        (36928, 1088, 1),  # Non-dense rows
        (65536, 2048, 2),  # Non-unit element stride
    ],
)
def test_all_entrypoints_reject_invalid_ring_layouts(strides):
    ring = _strided_ring((3, STATE_RING_ROWS, 1024), strides)
    x = torch.zeros(1, 2, 5120, dtype=torch.bfloat16)
    w = torch.zeros(512, 5120, dtype=torch.bfloat16)
    norm = torch.ones(512, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="dense rows and non-overlapping blocks"):
        compressor(x, w, w, ring, 2, norm)

    kv = torch.zeros(2, 512, dtype=torch.float32)
    out = torch.zeros(2, 512, dtype=torch.bfloat16)
    metadata = torch.zeros(5, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="dense rows and non-overlapping blocks"):
        compressor_from_projected(
            kv, kv, ring, metadata, out, max_query_len=0, num_cores=1, prev_rows=None, prev_row_indices=None
        )

    empty_idx = torch.empty(0, dtype=torch.int64)
    rows = torch.zeros(0, 1024, dtype=torch.float32)
    with pytest.raises(ValueError, match="dense rows and non-overlapping blocks"):
        write_pcp_ring_rows(rows, ring, metadata, empty_idx, empty_idx, empty_idx)


def test_compressor_forwards_padded_block_stride(monkeypatch):
    ring = _strided_ring((3, STATE_RING_ROWS, 1024), (36928, 1024, 1))
    recorded = {}

    monkeypatch.setattr(compressor_triton, "_meta_upload", lambda meta_np, dev: torch.from_numpy(meta_np).to(dev))
    monkeypatch.setattr(compressor_triton, "_cube_core_num", lambda: 8)
    monkeypatch.setattr(compressor_triton, "_proj_kernel", _KernelRecorder(recorded, "proj"))
    monkeypatch.setattr(compressor_triton, "_pool_kernel", _KernelRecorder(recorded, "pool"))
    monkeypatch.setattr(compressor_triton, "_cache_update_kernel", _KernelRecorder(recorded, "update"))

    x = torch.zeros(1, 4, 5120, dtype=torch.bfloat16)
    w = torch.zeros(512, 5120, dtype=torch.bfloat16)
    norm = torch.ones(512, dtype=torch.bfloat16)
    out = compressor(x, w, w, ring, 2, norm)

    assert out.shape == (1, 2, 512)
    assert recorded["pool"]["kwargs"]["cache_block_stride"] == 36928
    assert recorded["update"]["kwargs"]["cache_block_stride"] == 36928


def test_write_pcp_ring_rows_forwards_padded_block_stride(monkeypatch):
    ring = _strided_ring((3, STATE_RING_ROWS, 1024), (36928, 1024, 1))
    recorded = {}

    monkeypatch.setattr(compressor_triton, "_write_pcp_ring_rows_kernel", _KernelRecorder(recorded, "write"))

    rows = torch.zeros(2, 1024, dtype=torch.float32)
    metadata = torch.zeros(5, 1, dtype=torch.int32)
    idx = torch.tensor([0, 1], dtype=torch.int64)
    write_pcp_ring_rows(rows, ring, metadata, idx, torch.zeros_like(idx), idx)

    assert recorded["write"]["grid"] == (2,)
    assert recorded["write"]["kwargs"]["ring_block_stride"] == 36928


def test_write_pcp_ring_rows_rejects_mismatched_row_width_and_rank():
    ring = _strided_ring((3, STATE_RING_ROWS, 1024), (36928, 1024, 1))
    metadata = torch.zeros(5, 1, dtype=torch.int32)
    empty_idx = torch.empty(0, dtype=torch.int64)

    bad_rank_rows = torch.zeros(1, 2, 1024, dtype=torch.float32)
    with pytest.raises(ValueError, match="Expected 2D"):
        write_pcp_ring_rows(bad_rank_rows, ring, metadata, empty_idx, empty_idx, empty_idx)

    mismatched_rows = torch.zeros(2, 512, dtype=torch.float32)
    with pytest.raises(ValueError, match="Expected ring row width 512, got 1024"):
        write_pcp_ring_rows(mismatched_rows, ring, metadata, empty_idx, empty_idx, empty_idx)


def test_compressor_from_projected_padded_stride_and_validation():
    ring = _strided_ring((3, STATE_RING_ROWS, 1024), (36928, 1024, 1))
    kv = torch.zeros(0, 512, dtype=torch.float32)
    out = torch.full((0, 512), 1.0, dtype=torch.bfloat16)
    metadata = torch.zeros(5, 1, dtype=torch.int32)
    # Empty call accepts padded ring pages on CPU before the NPU guard.
    assert (
        compressor_from_projected(
            kv, kv, ring, metadata, out, max_query_len=0, num_cores=1, prev_rows=None, prev_row_indices=None
        )
        is out
    )

    kv_nonempty = torch.zeros(2, 512, dtype=torch.float32)
    out_nonempty = torch.zeros(2, 512, dtype=torch.bfloat16)

    # Non-contiguous controls, outputs, and prev_rows must still be rejected.
    bad_meta = torch.zeros(10, 1, dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="outputs and controls must be contiguous"):
        compressor_from_projected(
            kv_nonempty,
            kv_nonempty,
            ring,
            bad_meta,
            out_nonempty,
            max_query_len=2,
            num_cores=1,
            prev_rows=None,
            prev_row_indices=None,
        )

    bad_out = torch.zeros(4, 512, dtype=torch.bfloat16)[::2]
    with pytest.raises(ValueError, match="outputs and controls must be contiguous"):
        compressor_from_projected(
            kv_nonempty,
            kv_nonempty,
            ring,
            metadata,
            bad_out,
            max_query_len=2,
            num_cores=1,
            prev_rows=None,
            prev_row_indices=None,
        )

    bad_prev = torch.zeros(4, 1024, dtype=torch.float32)[::2]
    prev_idx = torch.tensor([-1], dtype=torch.int64)
    with pytest.raises(ValueError, match="outputs and controls must be contiguous"):
        compressor_from_projected(
            kv_nonempty,
            kv_nonempty,
            ring,
            metadata,
            out_nonempty,
            max_query_len=2,
            num_cores=1,
            prev_rows=bad_prev,
            prev_row_indices=prev_idx,
        )

    metadata_two = torch.zeros(5, 2, dtype=torch.int32)
    prev_rows_ok = torch.zeros(2, 1024, dtype=torch.float32)
    bad_prev_idx = torch.zeros(4, dtype=torch.int64)[::2]
    assert not bad_prev_idx.is_contiguous()
    with pytest.raises(ValueError, match="outputs and controls must be contiguous"):
        compressor_from_projected(
            kv_nonempty,
            kv_nonempty,
            ring,
            metadata_two,
            out_nonempty,
            max_query_len=2,
            num_cores=1,
            prev_rows=prev_rows_ok,
            prev_row_indices=bad_prev_idx,
        )

    meta_ring = torch.empty_strided((3, STATE_RING_ROWS, 1024), (36928, 1024, 1), dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="share one device"):
        compressor_from_projected(
            kv_nonempty,
            kv_nonempty,
            meta_ring,
            metadata,
            out_nonempty,
            max_query_len=2,
            num_cores=1,
            prev_rows=None,
            prev_row_indices=None,
        )
