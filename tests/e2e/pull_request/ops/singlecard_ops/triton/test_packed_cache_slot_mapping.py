# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton import packed_cache_slot_mapping
from vllm_ascend.ops.triton.packed_cache_slot_mapping import (
    PackedCacheSlotMapping,
    flush_packed_cache_slot_mappings,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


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


def test_non_a5_build_cache_slots_matches_eager_randomized(monkeypatch):
    from vllm_ascend.attention import dsa_v41
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, DecodeReplayPrefixViews

    launches: list[str] = []
    kernel = dsa_v41.build_packed_cache_slot_mapping

    def _recording_launch(*args, **kwargs):
        launches.append(args[0].device.type)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(dsa_v41, "build_packed_cache_slot_mapping", _recording_launch)

    def _run_builder(
        device: str,
        slots: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_kind: str,
        compress_ratio: int,
        storage_block_size: int,
        num_actual_reqs: int,
        num_input_tokens: int,
        num_actual_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        buf_len = num_input_tokens + 5
        builder = object.__new__(AscendDSAV41MetadataBuilder)
        builder._uses_a5_packed_cache = False
        builder._device_backend = None
        builder._slot_mapping_2d = torch.full((buf_len, 2), -77, dtype=torch.int32, device=device)
        builder._flat_slot_mapping = torch.full((buf_len,), -77, dtype=torch.int64, device=device)
        builder._packed_slot_replay_views = DecodeReplayPrefixViews()
        builder.common_v41_metadata = {}

        req = SimpleNamespace(
            cache_kind=cache_kind,
            causal=True,
            num_prefills=0,
            num_actual_reqs=num_actual_reqs,
            num_input_tokens=num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            is_compressor_state=False,
            compress_ratio=compress_ratio,
            storage_block_size=storage_block_size,
            positions=positions.to(device),
            slot_mapping=None,
            flat_slot_mapping=None,
        )
        common = SimpleNamespace(
            slot_mapping=slots.to(device),
            query_start_loc=query_start_loc.to(device),
        )
        builder._build_cache_slots(common, req)
        return (
            req.slot_mapping.cpu(),
            req.flat_slot_mapping.cpu(),
            builder._slot_mapping_2d[num_input_tokens:].cpu(),
            builder._flat_slot_mapping[num_input_tokens:].cpu(),
        )

    gen = torch.Generator().manual_seed(2026)
    configs = [
        ("swa", 1, 128),
        ("long_kv", 1, 128),
        ("long_kv", 2, 64),
        ("index_k", 2, 64),
        ("index_k", 2, 128),
    ]

    for trial in range(64):
        cache_kind, compress_ratio, storage_block_size = configs[trial % len(configs)]
        slot_dtype = torch.int32 if trial % 2 == 0 else torch.int64

        num_reqs = int(torch.randint(1, 9, (1,), generator=gen).item())
        req_lens = torch.randint(1, 40, (num_reqs,), generator=gen, dtype=torch.int32)
        query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32)
        query_start_loc[1:] = torch.cumsum(req_lens, dim=0)
        total_req_tokens = int(query_start_loc[-1].item())

        tail_pad = int(torch.randint(0, 65, (1,), generator=gen).item())
        num_input_tokens = total_req_tokens + tail_pad
        num_actual_reqs = int(torch.randint(0, num_reqs + 1, (1,), generator=gen).item())
        query_end = int(query_start_loc[num_actual_reqs].item())

        # Exercise all three orderings between num_actual_tokens and query_start_loc[num_actual_reqs].
        mode = trial % 3
        if mode == 0:
            num_actual_tokens = query_end
        elif mode == 1:
            num_actual_tokens = int(torch.randint(0, query_end + 1, (1,), generator=gen).item())
        else:
            num_actual_tokens = int(torch.randint(query_end, num_input_tokens + 1, (1,), generator=gen).item())
        valid_end = min(query_end, num_actual_tokens)

        positions = torch.randint(0, 100_000, (num_input_tokens,), generator=gen, dtype=torch.int64)
        # Include random negative PAD slots inside the active prefix as well as
        # standard -1 padding in the tail.
        slots = torch.randint(0, 200_000, (num_input_tokens,), generator=gen, dtype=slot_dtype)
        pad_mask = torch.rand((num_input_tokens,), generator=gen) < 0.15
        slots[pad_mask] = -1
        clean_slots = slots.clone()
        clean_slots[valid_end:] = -1

        npu_coords, npu_flat, npu_tail_c, npu_tail_f = _run_builder(
            "npu",
            clean_slots,
            positions,
            query_start_loc,
            cache_kind,
            compress_ratio,
            storage_block_size,
            num_actual_reqs,
            num_input_tokens,
            num_actual_tokens,
        )
        cpu_coords, cpu_flat, _, _ = _run_builder(
            "cpu",
            clean_slots,
            positions,
            query_start_loc,
            cache_kind,
            compress_ratio,
            storage_block_size,
            num_actual_reqs,
            num_input_tokens,
            num_actual_tokens,
        )
        assert torch.equal(npu_coords, cpu_coords)
        assert torch.equal(npu_flat, cpu_flat)
        assert torch.all(npu_tail_c == -77)
        assert torch.all(npu_tail_f == -77)

        # Also test non-negative stale slots in the tail [valid_end:].
        # For ratio=2, both paths mask tail tokens >= valid_end to -1;
        # for ratio=1, the Triton kernel intentionally masks [valid_end:] to -1
        # for graph safety while matching eager bit-for-bit on [:valid_end].
        dirty_slots = slots.clone()
        if valid_end < num_input_tokens:
            dirty_slots[valid_end:] = torch.randint(
                0, 200_000, (num_input_tokens - valid_end,), generator=gen, dtype=slot_dtype
            )
        npu_dirty_c, npu_dirty_f, _, _ = _run_builder(
            "npu",
            dirty_slots,
            positions,
            query_start_loc,
            cache_kind,
            compress_ratio,
            storage_block_size,
            num_actual_reqs,
            num_input_tokens,
            num_actual_tokens,
        )
        cpu_dirty_c, cpu_dirty_f, _, _ = _run_builder(
            "cpu",
            dirty_slots,
            positions,
            query_start_loc,
            cache_kind,
            compress_ratio,
            storage_block_size,
            num_actual_reqs,
            num_input_tokens,
            num_actual_tokens,
        )
        if compress_ratio == 2:
            assert torch.equal(npu_dirty_c, cpu_dirty_c)
            assert torch.equal(npu_dirty_f, cpu_dirty_f)
        else:
            assert torch.equal(npu_dirty_c[:valid_end], cpu_dirty_c[:valid_end])
            assert torch.equal(npu_dirty_f[:valid_end], cpu_dirty_f[:valid_end])
            assert torch.all(npu_dirty_c[valid_end:] == -1)
            assert torch.all(npu_dirty_f[valid_end:] == -1)

    # Every NPU build must dispatch through the Triton kernel, and no CPU build may.
    assert launches == ["npu"] * (64 * 2)
