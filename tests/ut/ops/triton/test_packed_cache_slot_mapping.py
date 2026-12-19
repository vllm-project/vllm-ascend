# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton import packed_cache_slot_mapping
from vllm_ascend.ops.triton.packed_cache_slot_mapping import (
    PackedCacheSlotMapping,
    _page_log2,
    build_packed_cache_slot_mapping,
    flush_packed_cache_slot_mappings,
)


class _RecordingKernel:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple, tuple, dict]] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _make_job(slot_dtype: torch.dtype, page_size: int, tokens: int = 8) -> PackedCacheSlotMapping:
    slots = torch.zeros(tokens, dtype=slot_dtype)
    positions = torch.arange(tokens, dtype=torch.int64)
    ends = torch.tensor([0, tokens], dtype=torch.int32)
    coordinates = torch.full((tokens, 2), -77, dtype=torch.int32)
    flat = torch.full((tokens,), -77, dtype=torch.int64)
    return PackedCacheSlotMapping(slots, positions, ends, tokens, 1, tokens, page_size, 2, False, coordinates, flat)


@pytest.mark.parametrize(
    ("page_size", "expected"),
    [
        (1, 0),
        (128, 7),
        (96, -1),
        (0, -1),
        (-64, -1),
    ],
)
def test_page_log2(page_size: int, expected: int) -> None:
    assert _page_log2(page_size) == expected


def test_build_packed_cache_slot_mapping_validates_inputs(monkeypatch) -> None:
    recorder = _RecordingKernel()
    monkeypatch.setattr(packed_cache_slot_mapping, "_build_packed_cache_slot_mapping_kernel", recorder)

    slots = torch.zeros(4, dtype=torch.int32)
    positions = torch.zeros(4, dtype=torch.int64)
    ends = torch.tensor([0, 4], dtype=torch.int32)
    coordinates = torch.empty((4, 2), dtype=torch.int32)
    flat = torch.empty(4, dtype=torch.int64)

    with pytest.raises(ValueError, match="compress_ratio"):
        build_packed_cache_slot_mapping(
            slots, positions, ends, 4, 1, 4, 128, 4, coordinates_output=coordinates, flat_output=flat
        )

    for invalid_page_size in (0, -128):
        with pytest.raises(ValueError, match="page_size must be positive"):
            build_packed_cache_slot_mapping(
                slots,
                positions,
                ends,
                4,
                1,
                4,
                invalid_page_size,
                1,
                coordinates_output=coordinates,
                flat_output=flat,
            )

    build_packed_cache_slot_mapping(
        slots, positions, ends, 0, 0, 0, 128, 2, coordinates_output=coordinates, flat_output=flat
    )
    assert not recorder.calls


@pytest.mark.parametrize(
    ("slot_dtype", "page_size", "expected_int32", "expected_log2"),
    [
        (torch.int32, 1, True, 0),
        (torch.int32, 128, True, 7),
        (torch.int64, 128, False, 7),
        (torch.int32, 96, True, -1),
        (torch.int64, 96, False, -1),
        (torch.int16, 64, False, 6),
    ],
)
def test_build_packed_cache_slot_mapping_specializes_slots_and_pow2(
    monkeypatch,
    slot_dtype: torch.dtype,
    page_size: int,
    expected_int32: bool,
    expected_log2: int,
) -> None:
    recorder = _RecordingKernel()
    monkeypatch.setattr(packed_cache_slot_mapping, "_build_packed_cache_slot_mapping_kernel", recorder)

    slots = torch.zeros(8, dtype=slot_dtype)
    positions = torch.zeros(8, dtype=torch.int64)
    ends = torch.tensor([0, 8], dtype=torch.int32)
    coordinates = torch.empty((8, 2), dtype=torch.int32)
    flat = torch.empty(8, dtype=torch.int64)

    build_packed_cache_slot_mapping(
        slots, positions, ends, 8, 1, 8, page_size, 2, coordinates_output=coordinates, flat_output=flat
    )

    assert len(recorder.calls) == 1
    _, _, kwargs = recorder.calls[0]
    assert kwargs["PAGE_SIZE"] == page_size
    assert kwargs["PAGE_LOG2"] == expected_log2
    assert kwargs["SLOTS_ARE_INT32"] is expected_int32


def test_flush_packed_cache_slot_mappings_specializes_batch_kernel_and_validates_page_size(monkeypatch) -> None:
    npu_stub = SimpleNamespace(is_current_stream_capturing=lambda: False)
    monkeypatch.setattr(torch, "npu", npu_stub, raising=False)

    recorder = _RecordingKernel()
    monkeypatch.setattr(packed_cache_slot_mapping, "_build_packed_cache_slot_mapping_batch_kernel", recorder)

    # Pass two non-overlapping invalid jobs so flush enters batch_key() instead of
    # returning early on len(entries) < 2.
    invalid_jobs = [_make_job(torch.int32, page_size=0), _make_job(torch.int32, page_size=-64)]
    assert all(job.batch_key() is None for job in invalid_jobs)
    with pytest.raises(ValueError, match="page_size must be positive"):
        flush_packed_cache_slot_mappings([(SimpleNamespace(), job) for job in invalid_jobs])
    assert not recorder.calls
    for job in invalid_jobs:
        assert torch.all(job.coordinates == -77)
        assert torch.all(job.flat_slots == -77)

    positions = torch.arange(8, dtype=torch.int64)
    ends = torch.tensor([0, 8], dtype=torch.int32)
    entries = []
    for slot_dtype, page_size in ((torch.int32, 128), (torch.int64, 128), (torch.int32, 96)):
        for _ in range(2):
            job = _make_job(slot_dtype, page_size)
            job.positions = positions
            job.query_start_loc = ends
            entries.append((SimpleNamespace(), job))

    flush_packed_cache_slot_mappings(entries)
    assert not entries
    assert [
        (grid[1], kwargs["SLOTS_ARE_INT32"], kwargs["PAGE_LOG2"], kwargs["PAGE_SIZE"])
        for grid, _, kwargs in recorder.calls
    ] == [
        (2, True, 7, 128),
        (2, False, 7, 128),
        (2, True, -1, 96),
    ]
