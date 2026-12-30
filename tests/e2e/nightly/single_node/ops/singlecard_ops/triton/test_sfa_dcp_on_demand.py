# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact single-card checks of SFA DCP planning, packing and restoration."""

from unittest.mock import patch

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm.triton_utils import HAS_TRITON  # noqa: E402

from vllm_ascend.attention.context_parallel import sfa_dcp_on_demand as demand  # noqa: E402
from vllm_ascend.ops.triton.dcp import sfa_dcp_mark  # noqa: E402
from vllm_ascend.ops.triton.dcp.sfa_on_demand import (  # noqa: E402
    build_slots,
    copy_kv,
    count_and_scan,
    mark_hits_into_scratch,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton  # noqa: E402
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, enable_custom_op  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _require_triton_on_a3():
    name = torch.npu.get_device_name(torch.npu.current_device())
    if not HAS_TRITON or name not in ("Ascend910_9382", "Ascend910_9391"):
        pytest.skip(f"SFA on-demand DCP requires Triton on a supported A3 device, found {name}")


@pytest.mark.parametrize("cols,width", [(328, 2048), (329, 2051), (6144, 4096), (8192, 2051), (8193, 4096)])
def test_mark_union_and_sentinel(cols, width, monkeypatch):
    init_device_properties_triton()
    # For 2048 columns only the first row of each group is sampled. The
    # unsampled request and both odd partners must survive the filter.
    cores = get_vectorcore_num()
    copies = cores if width == 2048 else (cores + 7) // 8
    dispatch = []
    try_mark = sfa_dcp_mark.try_mark_hits

    def record_mark(*args):
        used = try_mark(*args)
        dispatch.append(used)
        return used

    monkeypatch.setattr(sfa_dcp_mark, "try_mark_hits", record_mark)
    # The table and TopK have padding between rows. Leave a guard immediately
    # after the single scratch sentinel, and a previous hit in the dictionary.
    table = torch.full((2, cols + 1), -1, dtype=torch.int32)
    table[:, :4] = torch.tensor([[1, 2, -1, 16], [6, 2, 7, 8]])
    table[:, cols - 1 :] = torch.tensor([8, 9])
    table = table.npu()[:, :cols]
    topk = torch.full((8, 1, width + 1), 129, dtype=torch.int32)
    topk[1, 0, :8] = torch.tensor([-1, 256, 384, cols * 128, 2**31 - 1, cols * 128 - 1, 0, -(2**31)])
    topk[2:5, 0, 0] = 77  # Invalid requests and invisible rows cannot hit.
    topk[5, 0, :5] = torch.tensor([0, 128, 129, 1, 2])  # Odd partner 1 is visible.
    topk[6, 0, 3] = 3  # Odd partner 3 is outside the token bound.
    topk[7, 0, -2] = 256 + 11
    topk = topk.repeat(copies, 1, 1).npu()[:, :, :width]
    requests = torch.tensor([0, 0, -1, 2, 0, 1, 1, 1], dtype=torch.int32).repeat(copies).npu()
    visible = torch.tensor([width, width, width, width, 0, 3, 3, width], dtype=torch.int32).repeat(copies).npu()
    expected = torch.zeros(16 * 128 + 2, dtype=torch.int32)
    expected[5], expected[-1] = 1, 73
    storage = expected.npu()

    def mark(rows):
        args = (topk[:rows], requests[:rows], visible[:rows], table)
        mark_hits_into_scratch(*args, 128, storage[:-1])

    mark(1)
    expected[2 * 128 + 1] = 1
    expected[-2] = int(width == 2051)  # Only tile padding can set this bit.
    assert torch.equal(storage.cpu(), expected)
    mark(8)
    expected[[128, 2 * 128, 6 * 128, 6 * 128 + 1, 7 * 128 + 11, 9 * 128 - 1, -2]] = 1
    assert torch.equal(storage.cpu(), expected)
    # A full set of stripes must rediscover every hit, including the odd
    # partner, without inheriting any bits from the small-row fallback.
    storage[:-1].zero_()
    storage[5] = 1
    mark(len(topk))
    assert torch.equal(storage.cpu(), expected)
    bitmap = sfa_dcp_mark.tla is not None and (cols, width) in ((328, 2048), (6144, 4096))
    assert dispatch == [False, False, bitmap]


def test_mark_filter_switches_between_interleaved_requests():
    init_device_properties_triton()
    rows = 8 * get_vectorcore_num() + 3
    table = torch.tensor([[0, 2], [1, 2]], dtype=torch.int32, device="npu")
    requests = torch.arange(rows, dtype=torch.int32) % 2
    requests[8] = 1  # Sample token 63 for request 1 and token 31 for request 0.
    topk = torch.full((rows, 2048), 31, dtype=torch.int32)
    topk[requests == 1] = 63
    # Each of these rows contributes a hit present only in the other
    # request's sample. Reusing the previous lookup would drop the hit.
    topk[1] = 31
    topk[2] = 63
    topk[3, 0], topk[-1, 0] = 129, 131  # Aliased page and an uneven final range.
    topk, requests = topk.npu(), requests.npu()
    visible = torch.full_like(requests, 2048)
    expected = torch.zeros(3 * 128 + 1, dtype=torch.int32)
    expected[[31, 63, 128 + 31, 128 + 63, 256 + 1, 256 + 3]] = 1
    scratch = torch.zeros_like(expected, device="npu")
    mark_hits_into_scratch(topk, requests, visible, table, 128, scratch)
    assert torch.equal(scratch.cpu(), expected)

    topk.fill_(-1)
    scratch.zero_()
    expected.zero_()
    expected[-1] = 1
    mark_hits_into_scratch(topk, requests, visible, table, 128, scratch)
    assert torch.equal(scratch.cpu(), expected)


@pytest.mark.parametrize("owners", [2, 4, 8])
def test_mark_filters_repeated_batches(owners):
    # The final two rows form a partial group of eight. Only the first
    # is sampled, so the last row's unique token must survive filtering.
    rows, cols = 1026, 2064
    pages = torch.arange(cols, dtype=torch.int32).view(owners, -1).T.flatten()
    table = torch.stack((pages, pages.roll(1)))
    requests = torch.arange(rows, dtype=torch.int32) // (rows // 2)
    # Revisit the same rows across cores while introducing one new token
    # twice in each row. The second request has a different page mapping.
    columns = torch.arange(2046, dtype=torch.int32)
    common = columns * 128 + 15 + (columns % 8) * 16
    fresh = 262144 + torch.arange(rows, dtype=torch.int32)
    topk = torch.cat((common.expand(rows, -1), fresh[:, None].expand(-1, 2)), dim=1)
    expected = torch.zeros(cols * 128 + 1, dtype=torch.int32)
    for request in range(2):
        hits = torch.cat((common, fresh[requests == request])).long()
        expected[table[request, hits // 128] * 128 + hits % 128] = 1
    scratch = torch.zeros_like(expected, device="npu")
    mark_hits_into_scratch(topk.npu(), requests.npu(), (fresh + 1).npu(), table.npu(), 128, scratch)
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
    length = 4 * 2048 + {2: 1, 4: 7, 8: 15}[owners] * 128
    ids = torch.arange(length // 128, dtype=dtype) + (2**29 if dtype == torch.int32 else 2**42)
    ids[1], ids[15], ids[16], ids[-1] = torch.iinfo(dtype).min + 12345, -65537, torch.iinfo(dtype).max, -1
    mask = torch.zeros(owners, length, dtype=torch.int32)
    mask[0, :2051] = 1
    if owners > 2:
        mask[owners // 2 - 1, ::7] = 1
    mask[-1, [0, 127, 128, 2047, 2048, 4096, -1]] = 1
    mask[-1, 128], mask[-1, 129] = 5, -1
    mask[-1, 8192:] = 1  # A fully selected final tile can still be shorter than 2048 rows.
    tile_ends = torch.empty(owners, 5, dtype=torch.int32, device="npu")
    owner_totals = torch.empty(owners, dtype=torch.int32, device="npu")
    local = torch.empty(2051, dtype=torch.int64, device="npu")
    dest = torch.empty(owners * local.numel(), dtype=torch.int32, device="npu")
    for step in range(3):
        if step == 1:
            mask.clamp_(0, 1)  # The planner passes the same hits as binary membership.
        if step == 2:
            mask.zero_()  # Even an empty owner's entire old suffix must disappear.
        hits = mask.npu()
        count_and_scan(hits, tile_ends, owner_totals, binary=step > 0)
        expected_tile_ends = (mask > 0).cumsum(1, dtype=torch.int32)[:, [2047, 4095, 6143, 8191, -1]]
        assert torch.equal(tile_ends.cpu(), expected_tile_ends)
        assert torch.equal(owner_totals.cpu(), expected_tile_ends[:, -1])
        build_slots(hits, tile_ends, ids.npu(), rank, local, dest)
        expected = torch.full((owners, local.numel()), -1, dtype=torch.int32)
        physical = torch.full((local.numel(),), -1, dtype=torch.int64)
        for owner in range(owners):
            rows = (mask[owner] > 0).nonzero().flatten()
            expected[owner, : len(rows)] = owner * length + rows
            if rank == owner:
                physical[: len(rows)] = ids.long()[rows // 128] * 128 + rows % 128
        assert torch.equal(dest.cpu(), expected.flatten())
        assert torch.equal(local.cpu(), physical)


@pytest.mark.parametrize("binary,length", [(False, (1 << 24) + 4096), (True, (1 << 24) + 5120), (True, 128)])
def test_count_and_scan_keeps_odd_prefixes(binary, length):
    # One missing hit makes every inclusive end odd, even above 2**24.
    hit = 1 if binary else torch.iinfo(torch.int32).max
    mask = torch.full((2, length), hit, dtype=torch.int32, device="npu")
    mask[0, 0] = 0 if binary else torch.iinfo(torch.int32).min
    mask[1, :-1] = 0
    tile_ends = mask.new_empty((2, (length + 2047) // 2048))
    totals = mask.new_empty((2,))
    count_and_scan(mask, tile_ends, totals, binary=binary)

    expected = torch.zeros(tile_ends.shape, dtype=torch.int32)
    expected[0] = torch.arange(2048, length + 2048, 2048, dtype=torch.int32).clamp_max_(length) - 1
    expected[1, -1] = 1
    assert torch.equal(tile_ends.cpu(), expected)
    assert torch.equal(totals.cpu(), expected[:, -1])


def test_slots_keep_large_compact_offsets_and_rewrite_empty_owners():
    owners = 8
    length = (1 << 24) // owners + 128
    mask = torch.zeros((owners, length), dtype=torch.int32, device="npu")
    mask[-1, -3:] = 1
    ids = torch.arange(length // 128, dtype=torch.int64, device="npu")
    tile_ends = mask.new_empty((owners, (length + 2047) // 2048))
    totals = mask.new_empty((owners,))
    count_and_scan(mask, tile_ends, totals)
    assert totals.cpu().tolist() == [0] * (owners - 1) + [3]
    local = ids.new_full((4,), 27)
    dest = mask.new_full((owners * 4,), 27)
    build_slots(mask, tile_ends, ids, owners - 1, local, dest)
    assert local.cpu().tolist() == [length - 3, length - 2, length - 1, -1]
    end = mask.numel()
    assert dest.cpu().tolist() == [-1] * (4 * (owners - 1)) + [end - 3, end - 2, end - 1, -1]

    # An empty union still sends exactly one row per owner. Keep canaries
    # immediately beyond each output to catch a rounded-up DMA store.
    mask.zero_()
    count_and_scan(mask, tile_ends, totals)
    local.fill_(27)
    dest.fill_(27)
    build_slots(mask, tile_ends, ids, 0, local[:1], dest[:owners])
    assert local.cpu().tolist() == [-1, 27, 27, 27]
    assert dest.cpu().tolist() == [-1] * owners + [27] * (3 * owners)


def test_invalid_owner_counts_and_layouts_are_rejected():
    mask = torch.zeros((3, 128), device="npu", dtype=torch.int32)
    tile_ends = mask.new_zeros((3, 1))
    owner_totals = mask.new_zeros(3)
    with pytest.raises(ValueError, match="Expected mask"):
        count_and_scan(mask, tile_ends, owner_totals)
    with pytest.raises(ValueError, match="total per owner"):
        count_and_scan(mask[:2], tile_ends[:2], owner_totals)
    ids, local = mask.new_zeros(1), mask.new_zeros(3, dtype=torch.int64)
    dest = mask.new_full((6,), -1)
    for rank, slots in ((2, dest), (1, dest[:-1])):
        with pytest.raises(ValueError, match="Expected rank"):
            build_slots(mask[:2], tile_ends[:2], ids, rank, local, slots)

    # Different data pointers can still refer to the same storage. A write
    # into another program's unread input would corrupt the plan.
    with pytest.raises(ValueError, match="separate storage"):
        count_and_scan(mask[:2], mask[1, 8:10].view(2, 1), owner_totals[:2])
    with pytest.raises(ValueError, match="separate storage"):
        count_and_scan(mask[:2], tile_ends[:2], tile_ends[1:, 0])
    with pytest.raises(ValueError, match="separate storage"):
        build_slots(mask[:2], tile_ends[:2], ids, 0, local, mask[1, 8:14])
    with pytest.raises(ValueError, match="separate storage"):
        build_slots(mask[:2], tile_ends[:2], ids, 0, local, local.view(torch.int32))

    # Six rows divide evenly across three unsupported owners, but not four supported owners.
    wire = torch.zeros((6, 1, 576), device="npu", dtype=torch.bfloat16)
    fields = tuple(wire.new_zeros((128, width)).view(1, 128, 1, width) for width in (512, 64))
    for owners in (3, 4):
        with pytest.raises(ValueError):
            copy_kv(fields, dest, wire, pack=False, field_major=True, owners=owners)
    for live in (-1, 7):
        with pytest.raises(ValueError):
            copy_kv(fields, dest.long(), wire, pack=True, field_major=True, owners=1, live=live)


def test_wrappers_reject_cpu_and_internal_storage(monkeypatch):
    mask = torch.zeros((2, 128), device="npu", dtype=torch.int32)
    ends, totals = mask.new_zeros((2, 1)), mask.new_zeros(2)
    with pytest.raises(ValueError, match="same NPU"):
        count_and_scan(mask.cpu(), ends.cpu(), totals.cpu())

    ids = mask.new_zeros(1)
    local, dest = mask.new_zeros(1, dtype=torch.int64), mask.new_zeros(2)
    fields = tuple(mask.new_zeros((1, 128, 1, w), dtype=torch.bfloat16) for w in (512, 64))

    # Simulate contiguous-looking NZ inputs and outputs even when the
    # allocator is configured to create only ordinary layouts.
    def get_format(x):
        return ACL_FORMAT_FRACTAL_NZ if x is ids or x is totals or x is fields[1] else 0

    monkeypatch.setattr(torch_npu, "get_npu_format", get_format)
    with pytest.raises(ValueError, match="ND or NCHW"):
        mark_hits_into_scratch(ids.view(1, 1), ids, ids + 1, ids.view(1, 1), 128, mask.new_zeros(129))
    with pytest.raises(ValueError, match="ND or NCHW"):
        count_and_scan(mask, ends, totals)
    with pytest.raises(ValueError, match="ND or NCHW"):
        build_slots(mask, ends, ids, 0, local, dest)
    for pack, slots, owners in ((True, local, 1), (False, dest, 2)):
        wire = fields[0].new_zeros((slots.numel(), 1, 576))
        with pytest.raises(ValueError, match="ND or NCHW"):
            copy_kv(fields, slots, wire, pack=pack, field_major=True, owners=owners)


def test_mark_and_copy_reject_shared_storage_before_writing():
    storage = torch.zeros(8 + 128 + 1, dtype=torch.int32, device="npu")
    topk = storage[9:11].view(1, 2)
    request = storage.new_zeros(1)
    with pytest.raises(ValueError, match="separate storage"):
        mark_hits_into_scratch(topk, request, request + 2, request.view(1, 1), 128, storage[8:])
    assert not storage.cpu().any()

    fields = tuple(torch.zeros((1, 128, 1, w), dtype=torch.bfloat16, device="npu") for w in (512, 64))
    slots = torch.arange(6, dtype=torch.int32, device="npu")
    wire = fields[0].flatten()[16 : 16 + 6 * 576].view(6, 1, 576)
    wire.fill_(73)
    before = [field.cpu() for field in fields]
    with pytest.raises(ValueError, match="separate storage"):
        copy_kv(fields, slots.long(), wire, pack=True, field_major=True, owners=1)
    with pytest.raises(ValueError, match="separate storage"):
        copy_kv(fields, slots, wire, pack=False, field_major=True, owners=2)
    overlapping = (fields[0], fields[0][..., -64:])
    with pytest.raises(ValueError, match="separate storage"):
        copy_kv(overlapping, slots, wire.clone(), pack=False, field_major=True, owners=2)
    for field, expected in zip(fields, before):
        assert torch.equal(field.cpu(), expected)


def test_scatter_rejects_overlapping_rows_and_pages():
    width = 656
    row_stride = width + 1
    span = 127 * row_stride + width
    storage = torch.full((2 * span,), 73, device="npu", dtype=torch.uint8)
    wire = storage.new_zeros((4, 1, width))
    slots = torch.tensor([0, 1, 127, 128], device="npu", dtype=torch.int32)

    def field(page, row):
        return storage.as_strided((2, 128, 1, width), (page, row, width, 1))

    # Distinct slots can target the same row or share the last byte of a page.
    for output in (field(span, 0), field(span - 1, row_stride)):
        with pytest.raises(ValueError, match="must not overlap"):
            copy_kv((output,), slots, wire, pack=False, field_major=False, owners=2)
    assert storage.cpu().eq(73).all()

    # The final row needs no trailing padding. Check both sides of that boundary.
    output = field(span, row_stride)
    copy_kv((output,), slots, wire, pack=False, field_major=False, owners=2)
    actual = storage.cpu()
    assert not actual[span - width : span + width].any()
    assert actual[span - width - 1] == actual[span + width] == 73


@pytest.mark.parametrize("owners", [2, 4, 8])
@pytest.mark.parametrize(
    "dense,dtype,widths,field_major,rows",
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
def test_copy_exact_bytes(owners, dense, dtype, widths, field_major, rows):
    # 8195 rows per owner exceeds the 65535-program limit of a row-sized grid.
    pages = rows // 128 + 2
    length = pages * 128
    generator = torch.Generator().manual_seed(941)
    local = torch.arange(rows, dtype=torch.int64) + 7
    local[[5, 6]] = local[[6, 5]]  # Interior permutation with consecutive endpoints.
    local[-7:-5] = torch.tensor([length, 2**43])
    live = rows - 5
    if not field_major:
        local[live:] = -1
    valid = (torch.arange(rows) < live) & (local < length)
    fields, planes = [], []
    for width in widths:
        size = width * dtype.itemsize
        gap = 0 if dense else dtype.itemsize
        raw = torch.randint(256, (pages, 129 * (size + gap)), dtype=torch.uint8, generator=generator)

        def paged(x, gap=gap):
            return x.view(pages, 129, 1, -1)[:, :128, :, gap:]

        fields.append(paged(raw.npu()).view(dtype))
        plane = torch.zeros(rows, size, dtype=torch.uint8)
        plane[valid] = paged(raw).reshape(-1, size)[local[valid]]
        planes.append(plane)
    wire = torch.full((rows, 1, sum(widths)), 7, dtype=dtype, device="npu")
    # Both split packers must clear stale wire rows even when addresses
    # beyond the live prefix still point to valid cache rows.
    send_rows = live if field_major else None
    copy_kv(tuple(fields), local.npu(), wire, pack=True, field_major=field_major, owners=1, live=send_rows)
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
    # Keep dense destinations for TLA, and force the general split scatter
    # through a strided view with a guard word in every row.
    gap = dtype.itemsize if field_major and not dense else 0
    targets = [torch.full((owners * length, x.shape[-1] + gap), 73, device="npu", dtype=torch.uint8) for x in planes]
    out = tuple(x[:, gap:].view(dtype).view(owners * pages, 128, 1, -1) for x in targets)
    copy_kv(out, dest.npu(), gathered, pack=False, field_major=field_major, owners=owners)
    for result, source in zip(targets, payload):
        restored = torch.full(result.shape, 73, dtype=torch.uint8)
        restored[dest[valid].long(), gap:] = source[valid]
        assert torch.equal(result.cpu(), restored)


@pytest.mark.parametrize("owners,dtype", [(8, torch.bfloat16), (4, torch.bfloat16), (8, torch.float16)])
def test_restore_full_preserves_split_payload_bits_and_page_gaps(owners, dtype):
    pages, widths = 5, (512, 64)
    indices = torch.tensor([1, 3], dtype=torch.int64)
    rng = torch.Generator().manual_seed(941)
    planes = []
    for width in widths:
        words = torch.randint(-32768, 32768, (owners, len(indices), 128, width), dtype=torch.int16, generator=rng)
        # Signed zeros, infinities in each format and NaNs with nonzero payloads.
        words[..., :6] = torch.tensor([0, -32768, 0x7C00, 0x7F80, 0x7FC1, -63], dtype=torch.int16)
        planes.append(words)
    wire = torch.cat([x.flatten(1) for x in planes], dim=1).npu().view(dtype).view(owners * len(indices), -1)
    fields = tuple(
        wire.new_full((owners * pages * 128, width), 73, dtype=torch.int16).view(dtype).view(-1, 128, 1, width)
        for width in widths
    )
    transfer = demand.KVTransfer(fields, pages, demand.WireBufferPool(owners), torch.npu.current_stream())
    plan = demand.FullPlan(indices.npu())
    if owners == 8 and dtype == torch.bfloat16:
        assert enable_custom_op()
        op = torch.ops._C_ascend.npu_scatter_nd_update_sk
        with patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", wraps=op) as scatter:
            transfer._prepare_full(plan)
            transfer._restore_full(fields, plan, wire)
        assert [call.args[0].shape[1] for call in scatter.call_args_list] == [8192, 1024]
    else:
        with patch.object(demand, "_get_scatter_sk", side_effect=AssertionError("unexpected SK probe")):
            transfer._prepare_full(plan)
            assert plan.slots is not None
            transfer._scatter(fields, plan.slots, wire.view(-1, 1, sum(widths)))
    for field, plane in zip(fields, planes, strict=True):
        # The first and last pages of every owner and the interior gap retain their guard words.
        expected = torch.full((owners, pages, 128, plane.shape[-1]), 73, dtype=torch.int16)
        expected[:, indices] = plane
        assert torch.equal(field.view(torch.int16).cpu().view_as(expected), expected)


def test_selected_sk_preserves_owner_padding_and_cache_holes():
    assert enable_custom_op()
    owners, rows = 8, 14 * 1024
    length = rows + 128
    local = torch.arange(rows, dtype=torch.int64)
    local[rows // 2 :] += 128
    dest = torch.arange(owners, dtype=torch.int32)[:, None] * length + local.int()
    dest[2, -7:], dest[5] = -1, -1
    # Independent sender bytes expose any accidental writes from the RoPE plane or padded rows.
    rng = torch.Generator().manual_seed(941)
    raw = torch.randint(256, (owners, rows * 576 * 2), dtype=torch.uint8, generator=rng)
    wire = raw.npu().view(torch.bfloat16).view(-1, 1, 576)
    targets = tuple(
        torch.full((owners * length + 2, width), -7, device="npu", dtype=torch.bfloat16) for width in (512, 64)
    )
    # Keep one guard row on either side of each destination, including before slot zero.
    fields = tuple(target[1:-1].view(-1, 128, 1, target.shape[-1]) for target in targets)
    transfer = demand.KVTransfer(fields, length // 128, demand.WireBufferPool(owners), torch.npu.current_stream())
    transfer.plan = demand.KVPlan(local.npu(), dest.flatten().npu(), rows)
    with patch.object(
        torch.ops._C_ascend, "npu_scatter_nd_update_sk", wraps=torch.ops._C_ascend.npu_scatter_nd_update_sk
    ) as scatter:
        transfer._prepare_sk()
        transfer._scatter(fields, transfer.plan.dest, wire)
    assert scatter.call_count == 2
    valid = dest >= 0
    for target, plane in zip(targets, raw.split([rows * 512 * 2, rows * 64 * 2], dim=1), strict=True):
        expected = torch.full_like(target, -7, device="cpu").view(torch.uint8)
        expected[dest[valid].long() + 1] = plane.reshape(owners, rows, -1)[valid]
        assert torch.equal(target.view(torch.uint8).cpu(), expected)
