# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton import packed_cache_slot_mapping
from vllm_ascend.ops.triton.packed_cache_slot_mapping import (
    PackedCacheSlotMapping,
    build_grouped_slot_coordinates,
    flush_packed_cache_slot_mappings,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

requires_a5 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.skipif(get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires A2/A3")
@pytest.mark.parametrize(("dtype", "stride"), [(torch.int32, 1), (torch.int64, 2)])
def test_grouped_slot_coordinates(dtype, stride):
    # Five physical SWA groups in a different order from the source cache groups.
    groups = [8, 0, 11, 3, 5]
    sizes = torch.tensor([128, 64, 128, 64, 128])
    specs = torch.stack((torch.tensor(groups), sizes), dim=1).int().npu()
    capacity = 4096
    buffer = torch.full((len(groups) * capacity, 2), -77, dtype=torch.int32, device="npu")
    source = torch.arange(12 * capacity * stride, dtype=dtype).view(12, -1)
    if dtype == torch.int64:
        source[8] += 2**32
    source[:, ::8] = -1
    source[0, 2::8] = -5
    slots = source.npu()[:, ::stride]
    build_grouped_slot_coordinates(slots[:, :1], specs, buffer[: len(groups)].view(-1, 1, 2), warmup=True)
    assert torch.all(buffer.cpu() == -77)

    # Reuse the output across growing and shrinking batches, including partial tiles.
    for tokens in (0, 1, 128, 318, 4096, 257):
        buffer.fill_(-77)
        end = len(groups) * tokens
        coords = buffer[:end].view(len(groups), tokens, 2)
        build_grouped_slot_coordinates(slots[:, :tokens], specs, coords)
        selected = source[groups, : tokens * stride : stride]
        expected = torch.stack((selected // sizes[:, None], selected % sizes[:, None]), dim=-1)
        expected = torch.where(selected.unsqueeze(-1) >= 0, expected, -1).int()
        torch.testing.assert_close(coords.cpu(), expected, rtol=0, atol=0)
        assert torch.all(buffer[end:].cpu() == -77)


def _strided(values: torch.Tensor) -> torch.Tensor:
    storage = torch.empty(values.numel() * 2, dtype=values.dtype, device=values.device)
    result = storage[::2]
    result.copy_(values)
    return result


def _expected(
    slots: torch.Tensor,
    positions: torch.Tensor,
    valid_end: int,
    page_size: int,
    ratio: int,
    skip: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = (torch.arange(slots.numel()) < valid_end) & (slots >= 0)
    if ratio == 2:
        valid &= (slots.remainder(2) == 1) & (positions.remainder(2) == 1) & (not skip)
    physical = slots // ratio
    coordinates = torch.stack((physical // page_size, physical.remainder(page_size)), dim=-1)
    return torch.where(valid[:, None], coordinates, -1).to(torch.int32), torch.where(valid, physical, -1)


@requires_a5
@pytest.mark.parametrize(
    ("tokens", "actual_tokens", "query_end", "strided"),
    [
        (0, 0, 0, False),
        (33, 0, 33, True),
        (255, 255, 0, False),
        (257, 253, 256, True),
        (512, 512, 512, False),
        (1024, 1024, 1019, False),
    ],
)
def test_packed_cache_slots_batch_matches_single(tokens, actual_tokens, query_end, strided):
    # Use increasing logical positions, including both sides of a physical
    # page boundary. Strided page IDs are deliberately far apart.
    logical = torch.arange(tokens, dtype=torch.int64) + 119
    positions = logical ^ ((logical % 7) == 0).to(torch.int64)
    positions_npu = positions.npu()
    ends_npu = torch.tensor([0, query_end, tokens], dtype=torch.int32, device="npu")
    if strided:
        positions_npu, ends_npu = _strided(positions_npu), _strided(ends_npu)

    entries = []
    expected = []
    # Mix SWA with C2 and ensure each policy contains multiple independent
    # groups. Nonnegative tail slots emulate data left by a larger graph step.
    for index in range(13):
        page_size = 64 if index in (11, 12) else 128
        ratio = 1 if index < 7 else 2
        skip = index in (9, 10)
        page_table = 4099 + 917 * torch.arange(1 + (tokens + 119) // page_size).flip(0)
        page_table = _strided(page_table + 13 * index)
        slots = page_table[logical // page_size] * page_size + logical.remainder(page_size)
        slots[::13] = -1
        slots_npu = slots.npu()
        if strided:
            slots_npu = _strided(slots_npu)
        coordinates = torch.full((tokens + 3, 2), -77, dtype=torch.int32, device="npu")
        flat = torch.full((tokens + 3,), -77, dtype=torch.int64, device="npu")
        job = PackedCacheSlotMapping(
            slots_npu,
            positions_npu,
            ends_npu,
            tokens,
            1,
            actual_tokens,
            page_size,
            ratio,
            skip,
            coordinates[:tokens],
            flat[:tokens],
        )
        job.run()
        gold_coordinates, gold_flat = _expected(slots, positions, min(actual_tokens, query_end), page_size, ratio, skip)
        assert torch.equal(job.coordinates.cpu(), gold_coordinates)
        assert torch.equal(job.flat_slots.cpu(), gold_flat)
        coordinates.fill_(-77)
        flat.fill_(-77)
        entries.append((SimpleNamespace(), job))
        expected.append((coordinates, flat, slots))

    # Repeat on persistent outputs to exercise cached descriptors and detect
    # reads from a previous step after changing the source data.
    for iteration in range(2):
        if iteration:
            for (_, job), (_, _, slots) in zip(entries, expected):
                slots[1::19] = -1
                job.slots.copy_(slots)
        queued = entries.copy()
        flush_packed_cache_slot_mappings(queued)
        assert not queued
        for (_, job), (coordinates, flat, slots) in zip(entries, expected):
            gold_coordinates, gold_flat = _expected(
                slots, positions, min(actual_tokens, query_end), job.page_size, job.compress_ratio, job.skip_update
            )
            assert torch.equal(coordinates[:tokens].cpu(), gold_coordinates)
            assert torch.equal(flat[:tokens].cpu(), gold_flat)
            assert torch.all(coordinates[tokens:].cpu() == -77)
            assert torch.all(flat[tokens:].cpu() == -77)
            coordinates.fill_(-77)
            flat.fill_(-77)


@requires_a5
def test_packed_cache_slots_keep_compression_validation():
    values = torch.zeros(1, dtype=torch.int64, device="npu")
    ends = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    coordinates = torch.full((1, 2), -77, dtype=torch.int32, device="npu")
    flat = torch.full((1,), -77, dtype=torch.int64, device="npu")
    job = PackedCacheSlotMapping(values, values, ends, 1, 1, 1, 128, 0, False, coordinates, flat)
    with pytest.raises(ValueError, match="compress_ratio"):
        flush_packed_cache_slot_mappings([(SimpleNamespace(), job)])
    assert torch.all(coordinates.cpu() == -77)
    assert torch.all(flat.cpu() == -77)


@requires_a5
def test_packed_cache_slots_bucket_by_slot_dtype(monkeypatch):
    launches = []
    kernel = packed_cache_slot_mapping._build_packed_cache_slot_mapping_batch_kernel

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid[1], kwargs["SLOTS_ARE_INT32"]))
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(packed_cache_slot_mapping, "_build_packed_cache_slot_mapping_batch_kernel", RecordingKernel())
    tokens = 257
    positions = torch.arange(tokens, dtype=torch.int64)
    positions_npu = _strided(positions.npu())
    ends = torch.tensor([0, 249, tokens], dtype=torch.int32, device="npu")
    entries = []
    for index, dtype in enumerate((torch.int32, torch.int64, torch.int32, torch.int64, torch.int16)):
        base = 2**33 if dtype == torch.int64 else 0
        values = ((positions + index + base) * 2 + 1).to(dtype)
        values[::11] = -1
        values[::17] = -23
        coordinates = torch.full((tokens + 3, 2), -77, dtype=torch.int32, device="npu")
        flat = torch.full((tokens + 3,), -79, dtype=torch.int64, device="npu")
        job = PackedCacheSlotMapping(
            _strided(values.npu()), positions_npu, ends, tokens, 1, 251, 128, 2, False, coordinates, flat
        )
        expected_coords, expected_flat = _expected(values.to(torch.int64), positions, 249, 128, 2, False)
        entries.append((job, expected_coords, expected_flat))

    queued = [(SimpleNamespace(), job) for job, _, _ in entries]
    flush_packed_cache_slot_mappings(queued)
    assert not queued
    assert launches == [(2, True), (2, False)]
    for job, expected_coords, expected_flat in entries:
        assert torch.equal(job.coordinates[:tokens].cpu(), expected_coords)
        assert torch.equal(job.flat_slots[:tokens].cpu(), expected_flat)
        assert torch.all(job.coordinates[tokens:].cpu() == -77)
        assert torch.all(job.flat_slots[tokens:].cpu() == -79)


@requires_a5
def test_packed_cache_slots_keep_order_when_outputs_alias():
    positions = torch.arange(8, dtype=torch.int64, device="npu")
    ends = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    coordinates = torch.full((8, 2), -77, dtype=torch.int32, device="npu")
    flat = torch.full((8,), -77, dtype=torch.int64, device="npu")
    first = PackedCacheSlotMapping(positions, positions, ends, 8, 1, 8, 128, 1, False, coordinates, flat)
    second = PackedCacheSlotMapping(positions + 256, positions, ends, 8, 1, 8, 128, 1, False, coordinates, flat)
    flush_packed_cache_slot_mappings([(SimpleNamespace(), first), (SimpleNamespace(), second)])
    expected_coords, expected_flat = _expected(second.slots.cpu(), positions.cpu(), 8, 128, 1, False)
    assert torch.equal(coordinates.cpu(), expected_coords)
    assert torch.equal(flat.cpu(), expected_flat)


@requires_a5
@pytest.mark.parametrize("overlap", ["coordinates", "flat_slots"])
def test_packed_cache_slots_keep_order_for_offset_views(monkeypatch, overlap):
    tokens = 8
    positions = torch.arange(tokens, dtype=torch.int64, device="npu")
    ends = torch.tensor([0, tokens], dtype=torch.int32, device="npu")
    coordinates = torch.empty((2 * tokens, 2), dtype=torch.int32, device="npu")
    flat = torch.empty(2 * tokens, dtype=torch.int64, device="npu")
    coord_offset = 1 if overlap == "coordinates" else tokens
    flat_offset = 1 if overlap == "flat_slots" else tokens
    first = PackedCacheSlotMapping(
        positions, positions, ends, tokens, 1, tokens, 128, 1, False, coordinates[:tokens], flat[:tokens]
    )
    second = PackedCacheSlotMapping(
        positions + 256,
        positions,
        ends,
        tokens,
        1,
        tokens,
        128,
        1,
        False,
        coordinates[coord_offset : coord_offset + tokens],
        flat[flat_offset : flat_offset + tokens],
    )

    coordinates.fill_(-77)
    flat.fill_(-77)
    first.run()
    second.run()
    expected_coordinates, expected_flat = coordinates.cpu(), flat.cpu()
    coordinates.fill_(-77)
    flat.fill_(-77)

    # Any attempt to dispatch the batched Triton kernel fails at grid selection.
    monkeypatch.setattr(packed_cache_slot_mapping, "_build_packed_cache_slot_mapping_batch_kernel", None)
    entries = [(SimpleNamespace(), first), (SimpleNamespace(), second)]
    flush_packed_cache_slot_mappings(entries)
    assert not entries
    assert torch.equal(coordinates.cpu(), expected_coordinates)
    assert torch.equal(flat.cpu(), expected_flat)


@requires_a5
def test_packed_cache_slots_respect_replaced_device_backend():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, DecodeReplayPrefixViews

    positions = torch.arange(4, dtype=torch.int64, device="npu")
    ends = torch.tensor([0, 4], dtype=torch.int32, device="npu")
    request = SimpleNamespace(
        cache_kind="swa",
        causal=True,
        num_prefills=0,
        num_actual_reqs=1,
        num_input_tokens=4,
        num_actual_tokens=4,
        is_compressor_state=False,
        compress_ratio=1,
        storage_block_size=128,
        positions=positions,
        slot_mapping=None,
        flat_slot_mapping=None,
    )
    builder = object.__new__(AscendDSAV41MetadataBuilder)
    builder._uses_a5_packed_cache = True
    builder._slot_mapping_2d = torch.zeros((4, 2), dtype=torch.int32, device="npu")
    builder._flat_slot_mapping = torch.zeros(4, dtype=torch.int64, device="npu")
    builder._packed_slot_replay_views = DecodeReplayPrefixViews()
    builder.common_v41_metadata = {}

    def replacement(*args, coordinates_output, flat_output, **kwargs):
        assert args[0].data_ptr() == positions.data_ptr()
        coordinates_output.fill_(11)
        flat_output.fill_(14)
        return coordinates_output, flat_output

    builder._device_backend = SimpleNamespace(build_packed_cache_slot_mapping=replacement)
    queued: list[packed_cache_slot_mapping.PackedSlotGroup] = []
    builder._build_cache_slots(
        SimpleNamespace(slot_mapping=positions, query_start_loc=ends), request, packed_slot_groups=queued
    )
    assert not queued
    assert torch.all(request.slot_mapping.cpu() == 11)
    assert torch.all(request.flat_slot_mapping.cpu() == 14)
