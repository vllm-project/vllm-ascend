# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton import packed_cache_slot_mapping as mapping
from vllm_ascend.ops.triton.packed_cache_slot_mapping import (
    PackedCacheSlotMapping,
    flush_packed_cache_slot_mappings,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="Requires Ascend A2")


def _native_reference(slots, positions, actual_tokens, query_end, page_size, ratio, skip=False):
    # Match the pre-fusion Native metadata builder, not the packed kernel.
    valid = slots >= 0
    if ratio == 2:
        valid &= slots.remainder(2) == 1
        valid &= torch.arange(slots.numel()) < min(actual_tokens, query_end)
        valid &= positions.remainder(2) == 1
        valid &= not skip
    physical = slots.to(torch.int64) // ratio
    coordinates = torch.stack((physical // page_size, physical.remainder(page_size)), dim=-1)
    return torch.where(valid[:, None], coordinates, -1).to(torch.int32), torch.where(valid, physical, -1)


def _strided_npu(values):
    view = torch.empty(values.numel() * 2, dtype=values.dtype, device="npu")[::2]
    view.copy_(values)
    return view


@pytest.mark.parametrize("tokens", [0, 1, 33, 257])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("page_size", [64, 96, 128])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_native_single_and_batched_match_original(monkeypatch, tokens, ratio, page_size, slot_dtype):
    launches = []
    kernel = mapping._build_packed_cache_slot_mapping_batch_kernel

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid, kwargs["MASK_ALL_PADDED_ROWS"], kwargs["BLOCK_SIZE"]))
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(mapping, "_build_packed_cache_slot_mapping_batch_kernel", RecordingKernel())
    actual = max(0, tokens - 1)
    query_end = max(0, tokens - 3)
    positions = torch.arange(tokens, dtype=torch.int64) + 117
    positions[::5] += 1
    positions_dev = _strided_npu(positions)
    starts = _strided_npu(torch.tensor([0, query_end, tokens], dtype=torch.int32))
    entries = []
    references = []
    # Include nonnegative elements after the live bound. Native ratio=1
    # preserves them (upstream is responsible for PAD); ratio=2 masks them.
    for group in range(3):
        base = 2**33 if slot_dtype == torch.int64 else 2**29
        slots = torch.arange(tokens, dtype=slot_dtype) + base + group * 257
        slots[::11] = -23
        slots_dev = _strided_npu(slots)
        coords = torch.full((tokens + 2, 2), -77, dtype=torch.int32, device="npu")
        flat = torch.full((tokens + 2,), -77, dtype=torch.int64, device="npu")
        job = PackedCacheSlotMapping(
            slots_dev,
            positions_dev,
            starts,
            tokens,
            1,
            actual,
            page_size,
            ratio,
            False,
            coords[:tokens],
            flat[:tokens],
            mask_all_padded_rows=False,
        )
        gold_coords, gold_flat = _native_reference(slots, positions, actual, query_end, page_size, ratio)
        job.run()
        assert torch.equal(job.coordinates.cpu(), gold_coords)
        assert torch.equal(job.flat_slots.cpu(), gold_flat)
        coords.fill_(-77)
        flat.fill_(-77)
        entries.append((SimpleNamespace(), job))
        references.append((slots, coords, flat))

    record = None
    for step in range(2):
        if step:
            for (_, job), (slots, _, _) in zip(entries, references):
                slots[1::7] = -1
                job.slots.copy_(slots)
        queued = entries.copy()
        flush_packed_cache_slot_mappings(queued)
        assert not queued
        for (_, job), (slots, coords, flat) in zip(entries, references):
            gold_coords, gold_flat = _native_reference(slots, positions, actual, query_end, page_size, ratio)
            assert torch.equal(job.coordinates.cpu(), gold_coords)
            assert torch.equal(job.flat_slots.cpu(), gold_flat)
            assert torch.all(coords[tokens:].cpu() == -77)
            assert torch.all(flat[tokens:].cpu() == -77)
            coords.fill_(-77)
            flat.fill_(-77)
        if tokens:
            pointer_table = entries[0][0]._packed_slot_pointer_record[1]
            if record is not None:
                assert pointer_table is record
            record = pointer_table

    assert len(launches) == (2 if tokens else 0)
    for grid, mask_all, block_size in launches:
        assert grid[1] == 3
        assert not mask_all
        assert block_size == mapping._NATIVE_SLOT_BLOCK_SIZE


def test_native_builder_defers_until_flush():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, DecodeReplayPrefixViews

    tokens = 8
    positions = torch.arange(tokens, dtype=torch.int64, device="npu")
    starts = torch.tensor([0, 5, tokens], dtype=torch.int32, device="npu")
    groups = []
    requests = []
    for group in range(2):
        slots = positions + group * 128
        builder = object.__new__(AscendDSAV41MetadataBuilder)
        builder._uses_a5_packed_cache = False
        builder._use_native_slot_batch = True
        builder._device_metadata_in_graph = False
        builder._packed_slot_replay_views = DecodeReplayPrefixViews()
        builder._slot_mapping_2d = torch.full((tokens, 2), -77, dtype=torch.int32, device="npu")
        builder._flat_slot_mapping = torch.full((tokens,), -77, dtype=torch.int64, device="npu")
        builder.common_v41_metadata = {}
        request = SimpleNamespace(
            cache_kind="swa",
            causal=True,
            num_prefills=0,
            num_decodes=1,
            num_actual_reqs=1,
            num_input_tokens=tokens,
            num_actual_tokens=5,
            is_compressor_state=False,
            compress_ratio=1,
            storage_block_size=128,
            positions=positions,
            slot_mapping=None,
            flat_slot_mapping=None,
        )
        common = SimpleNamespace(slot_mapping=slots, query_start_loc=starts)
        builder._build_cache_slots(common, request, native_slot_groups=groups)
        assert request.slot_mapping.data_ptr() == builder._slot_mapping_2d.data_ptr()
        assert torch.all(request.slot_mapping.cpu() == -77)
        # A second metadata consumer in the same physical cache group shares
        # the original buffers and must not submit another job.
        builder._build_cache_slots(common, request, native_slot_groups=groups)
        requests.append((request, slots))
    assert len(groups) == 2
    flush_packed_cache_slot_mappings(groups)
    assert not groups
    for request, slots in requests:
        expected_coords, expected_flat = _native_reference(slots.cpu(), positions.cpu(), 5, 5, 128, 1)
        assert torch.equal(request.slot_mapping.cpu(), expected_coords)
        assert torch.equal(request.flat_slot_mapping.cpu(), expected_flat)


def test_native_and_packed_policies_use_separate_buckets():
    tokens = 8
    positions = torch.arange(tokens, dtype=torch.int64, device="npu")
    starts = torch.tensor([0, 5, tokens], dtype=torch.int32, device="npu")
    entries = []
    for mask_all in (False, True):
        for _ in range(2):
            job = PackedCacheSlotMapping(
                positions,
                positions,
                starts,
                tokens,
                1,
                5,
                128,
                1,
                False,
                torch.empty((tokens, 2), dtype=torch.int32, device="npu"),
                torch.empty(tokens, dtype=torch.int64, device="npu"),
                mask_all_padded_rows=mask_all,
            )
            entries.append((SimpleNamespace(), job))

    assert entries[0][1].batch_key() == entries[1][1].batch_key()
    assert entries[0][1].batch_key() != entries[2][1].batch_key()
    queued = entries.copy()
    flush_packed_cache_slot_mappings(queued)
    assert not queued
    for _, job in entries:
        expected = positions.cpu()
        if job.mask_all_padded_rows:
            expected[5:] = -1
        assert torch.equal(job.flat_slots.cpu(), expected)
