# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact single-card checks of SFA DCP planning, packing and restoration."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.dcp.sfa_on_demand import copy_kv, mark_hits_into_scratch  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _load_ops():
    device = torch.npu.current_device()
    name = torch.npu.get_device_name(device)
    if not name.startswith("Ascend910_93"):
        pytest.skip("SFA on-demand DCP requires the A3 extension")
    assert enable_custom_op()
    supported = name in ("Ascend910_9382", "Ascend910_9391")
    for owners in (2, 4, 8, 1, 3, 16):
        assert torch.ops._C_ascend.supports_sfa_dcp_on_demand(device, owners) is (supported and owners in (2, 4, 8))
    if not supported:
        pytest.skip(f"SFA on-demand DCP does not support {name}")


@pytest.mark.parametrize("cols,width", [(328, 2048), (329, 2051), (6144, 4096), (8192, 2051), (8193, 4096)])
def test_mark_union_and_sentinel(cols, width):
    # The table and TopK have padding between rows. Leave a guard immediately
    # after the single scratch sentinel, and a previous hit in the dictionary.
    table = torch.full((2, cols + 1), -1, dtype=torch.int32)
    table[:, :4] = torch.tensor([[1, 2, -1, 16], [6, 2, 7, 8]])
    table[:, cols - 1 :] = torch.tensor([8, 9])
    table = table.npu()[:, :cols]
    topk = torch.full((8, 1, width + 1), 129, dtype=torch.int32)
    topk[1, 0, :7] = torch.tensor([-1, 256, 384, cols * 128, 2**31 - 1, cols * 128 - 1, 0])
    topk[2:5, 0, 0] = 77  # Invalid requests and invisible rows cannot hit.
    topk[5, 0, :5] = torch.tensor([0, 128, 129, 1, 2])  # Odd partner 1 is visible.
    topk[6, 0, 3] = 3  # Odd partner 3 is outside the token bound.
    topk[7, 0, -2] = 256 + 11
    topk = topk.npu()[:, :, :width]
    requests = torch.tensor([0, 0, -1, 2, 0, 1, 1, 1], dtype=torch.int32).npu()
    visible = torch.tensor([width, width, width, width, 0, 3, 3, width], dtype=torch.int32).npu()
    expected = torch.zeros(16 * 128 + 2, dtype=torch.int32)
    expected[5], expected[-1] = 1, 73
    storage = expected.npu()

    def mark(rows):
        args = (topk[:rows], requests[:rows], visible[:rows], table)
        if cols <= 6144:
            torch.ops._C_ascend.sfa_dcp_mark_(*args, storage[:-1])
        else:
            mark_hits_into_scratch(*args, 128, storage[:-1])

    mark(1)
    expected[2 * 128 + 1] = 1
    expected[-2] = int(width == 2051)  # Only tile padding can set this bit.
    assert torch.equal(storage.cpu(), expected)
    mark(8)
    expected[[128, 2 * 128, 6 * 128, 6 * 128 + 1, 7 * 128 + 11, 9 * 128 - 1, -2]] = 1
    assert torch.equal(storage.cpu(), expected)


@pytest.mark.parametrize("owners", [2, 4, 8])
def test_native_mark_filters_repeated_batches(owners):
    # K=2048 fits two rows per input batch. Each A3 core sees multiple
    # full batches for one request before merging its private bitmap.
    rows, cols = 1024, 2056
    pages = torch.arange(cols, dtype=torch.int32).view(owners, -1).T.flatten()
    table = torch.stack((pages, pages.roll(1)))
    requests = torch.arange(rows, dtype=torch.int32) // (rows // 2)
    # Distinct offsets on eight consecutive pages expose a wrong WriteFour
    # source while revisiting bits 15 and 31 across cores. Each row also
    # introduces a distinct token twice in the same bitmap snapshot.
    columns = torch.arange(2046, dtype=torch.int32)
    common = columns * 128 + 15 + (columns % 8) * 16
    fresh = 262144 + torch.arange(rows, dtype=torch.int32)
    topk = torch.cat((common.expand(rows, -1), fresh[:, None].expand(-1, 2)), dim=1)
    expected = torch.zeros(cols * 128 + 1, dtype=torch.int32)
    for request in range(2):
        hits = torch.cat((common, fresh[requests == request])).long()
        expected[table[request, hits // 128] * 128 + hits % 128] = 1
    scratch = torch.zeros_like(expected, device="npu")
    torch.ops._C_ascend.sfa_dcp_mark_(topk.npu(), requests.npu(), (fresh + 1).npu(), table.npu(), scratch)
    assert torch.equal(scratch.cpu(), expected)


def test_wide_mark_striped_batch_and_partial_row_window():
    # 1366 rows of 3072 padded lanes cross the 2**22 stripe boundary.
    topk = torch.full((1367, 2051), 129, dtype=torch.int32)
    topk[0, 0], topk[-2, -1], topk[-1, 0] = 5, 7, 11
    table = torch.full((1, 6145), -1, dtype=torch.int32)
    table[0, :2] = torch.tensor([1, 0])
    requests = torch.zeros(1367, dtype=torch.int32, device="npu")
    scratch = torch.zeros(1025, dtype=torch.int32, device="npu")
    mark_hits_into_scratch(topk.npu(), requests, requests + 2051, table.npu(), 128, scratch)
    expected = torch.zeros(1025, dtype=torch.int32)
    expected[[1, 133, 135, 139, 1024]] = 1
    assert torch.equal(scratch.cpu(), expected)


@pytest.mark.parametrize("owners", [2, 4, 8])
@pytest.mark.parametrize("dtype,rank", [(torch.int32, 0), (torch.int64, -1)])
def test_count_and_scan_then_slots_rewrite_padding(owners, dtype, rank):
    rank %= owners
    length = 2 * 2048 + 128
    ids = torch.arange(length // 128, dtype=dtype) + (2**29 if dtype == torch.int32 else 2**42)
    ids[-1] = -1
    mask = torch.zeros(owners, length, dtype=torch.int32)
    mask[0, :2051] = 1
    if owners > 2:
        mask[owners // 2 - 1, ::7] = 1
    mask[-1, [0, 127, 128, 2047, 2048, 4096, -1]] = 1
    mask[-1, 128], mask[-1, 129] = 5, -1
    tile_ends = torch.empty(owners, 3, dtype=torch.int32, device="npu")
    owner_totals = torch.empty(owners, dtype=torch.int32, device="npu")
    local = torch.empty(2051, dtype=torch.int64, device="npu")
    dest = torch.empty(owners * local.numel(), dtype=torch.int32, device="npu")
    for step in range(2):
        if step:
            mask.zero_()  # Even an empty owner's entire old suffix must disappear.
        hits = mask.npu()
        torch.ops._C_ascend.sfa_dcp_count_and_scan_(hits, tile_ends, owner_totals)
        expected_tile_ends = (mask > 0).cumsum(1, dtype=torch.int32)[:, [2047, 4095, -1]]
        assert torch.equal(tile_ends.cpu(), expected_tile_ends)
        assert torch.equal(owner_totals.cpu(), expected_tile_ends[:, -1])
        torch.ops._C_ascend.sfa_dcp_slots_(hits, tile_ends, ids.npu(), rank, local, dest)
        expected = torch.full((owners, local.numel()), -1, dtype=torch.int32)
        physical = torch.full((local.numel(),), -1, dtype=torch.int64)
        for owner in range(owners):
            rows = (mask[owner] > 0).nonzero().flatten()
            expected[owner, : len(rows)] = owner * length + rows
            if rank == owner:
                physical[: len(rows)] = ids.long()[rows // 128] * 128 + rows % 128
        assert torch.equal(dest.cpu(), expected.flatten())
        assert torch.equal(local.cpu(), physical)


def test_invalid_owner_counts_and_layouts_are_rejected():
    mask = torch.zeros((3, 128), device="npu", dtype=torch.int32)
    tile_ends = mask.new_zeros((3, 1))
    owner_totals = mask.new_zeros(3)
    with pytest.raises(RuntimeError, match="Expected mask"):
        torch.ops._C_ascend.sfa_dcp_count_and_scan_(mask, tile_ends, owner_totals)
    with pytest.raises(RuntimeError, match="total per owner"):
        torch.ops._C_ascend.sfa_dcp_count_and_scan_(mask[:2], tile_ends[:2], owner_totals)
    ids, local = mask.new_zeros(1), mask.new_zeros(3, dtype=torch.int64)
    dest = mask.new_full((6,), -1)
    for rank, slots in ((2, dest), (1, dest[:-1])):
        with pytest.raises(RuntimeError, match="Expected rank"):
            torch.ops._C_ascend.sfa_dcp_slots_(mask[:2], tile_ends[:2], ids, rank, local, slots)

    # Six rows divide evenly across three unsupported owners, but not four supported owners.
    wire = torch.zeros((6, 1, 576), device="npu", dtype=torch.bfloat16)
    fields = tuple(wire.new_zeros((128, width)).view(1, 128, 1, width) for width in (512, 64))
    for owners in (3, 4):
        with pytest.raises(RuntimeError, match="destinations"):
            torch.ops._C_ascend.sfa_dcp_scatter_(wire, dest, *fields, owners)
        with pytest.raises(ValueError):
            copy_kv(fields, dest, wire, pack=False, field_major=True, owners=owners)


@pytest.mark.parametrize("owners", [2, 4, 8])
@pytest.mark.parametrize(
    "native,dtype,widths,field_major,rows",
    [
        (True, torch.bfloat16, (512, 64), True, 1027),
        (True, torch.float16, (512, 64), True, 19),
        (False, torch.bfloat16, (512, 64), True, 1027),
        (False, torch.float16, (512, 64), True, 515),
        (False, torch.bfloat16, (512, 64), False, 256),
        (False, torch.float16, (384, 64), False, 19),
        (False, torch.int8, (656,), False, 19),
        (False, torch.uint8, (656,), False, 8195),
    ],
)
def test_copy_exact_bytes(owners, native, dtype, widths, field_major, rows):
    # 8195 rows per owner exceeds the 65535-program limit of a row-sized grid.
    pages = rows // 128 + 2
    length = pages * 128
    generator = torch.Generator().manual_seed(941)
    local = torch.arange(rows, dtype=torch.int64) + 7
    local[[5, 6]] = local[[6, 5]]  # Interior permutation with consecutive endpoints.
    local[-7:-5] = torch.tensor([length, 2**43])
    live = rows - 5
    if not native:
        local[live:] = -1
    valid = (torch.arange(rows) < live) & (local < length)
    fields, planes = [], []
    for width in widths:
        size = width * dtype.itemsize
        gap = 0 if native else dtype.itemsize
        raw = torch.randint(256, (pages, 129 * (size + gap)), dtype=torch.uint8, generator=generator)

        def paged(x, gap=gap):
            return x.view(pages, 129, 1, -1)[:, :128, :, gap:]

        fields.append(paged(raw.npu()).view(dtype))
        plane = torch.zeros(rows, size, dtype=torch.uint8)
        plane[valid] = paged(raw).reshape(-1, size)[local[valid]]
        planes.append(plane)
    wire = torch.full((rows, 1, sum(widths)), 7, dtype=dtype, device="npu")
    if native:
        torch.ops._C_ascend.sfa_dcp_pack_(*fields, local.npu(), live, wire)
    else:
        copy_kv(tuple(fields), local.npu(), wire, pack=True, field_major=field_major, owners=1)
    expected = torch.cat([x.flatten() for x in planes]) if field_major else torch.cat(planes, -1).flatten()
    assert torch.equal(wire.view(torch.uint8).cpu().flatten(), expected)

    # Independent sender bytes detect swapped owners or an incorrect RoPE pitch.
    dest = torch.arange(owners, dtype=torch.int32)[:, None] * length + torch.arange(rows, dtype=torch.int32) + 7
    dest[:, [5, 6]] = dest[:, [6, 5]]
    if owners == 8:
        dest[2, 4], dest[5, -1], dest[7] = -1, owners * length, -1
    else:
        dest[0, 4], dest[1, -1] = -1, owners * length
    valid = (dest >= 0) & (dest < owners * length)
    payload = [torch.randint(256, (owners, rows, x.shape[-1]), dtype=torch.uint8, generator=generator) for x in planes]
    raw = torch.cat([x.flatten(1) for x in payload], 1) if field_major else torch.cat(payload, -1)
    gathered = raw.npu().view(dtype).view(owners * rows, 1, sum(widths))
    targets = [torch.full((owners * length, x.shape[-1]), 73, device="npu", dtype=torch.uint8) for x in planes]
    out = tuple(x.view(dtype).view(owners * pages, 128, 1, -1) for x in targets)
    if native:
        torch.ops._C_ascend.sfa_dcp_scatter_(gathered, dest.flatten().npu(), *out, owners)
    else:
        copy_kv(out, dest.npu(), gathered, pack=False, field_major=field_major, owners=owners)
    for result, source in zip(out, payload):
        restored = torch.full((owners * length, source.shape[-1]), 73, dtype=torch.uint8)
        restored[dest[valid].long()] = source[valid]
        assert torch.equal(result.view(torch.uint8).cpu().view_as(restored), restored)
