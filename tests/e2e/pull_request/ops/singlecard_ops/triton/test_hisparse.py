# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse Triton transfer, layout and invalidation accuracy tests."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse import recycled_invalidate as recycled
from vllm_ascend.hisparse.cache_ops import (
    HOST_PLAN_BITMAP_WORDS,
    HiSparseNPUOps,
    gather_resident_rows,
    pack_attention_rows,
    scatter_packed_kv,
)
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.hisparse.urma.layout import MAX_BATCH
from vllm_ascend.hisparse.urma.prefetch import UrmaDescriptorFrame, allocate_descriptor_bank
from vllm_ascend.ops.triton.hisparse import (
    _sync_cached_tokens_kernel,
    build_urma_c8_residual,
    build_urma_descriptors,
    sync_cached_tokens,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

requires_950 = pytest.mark.skipif(not is_950(), reason="requires Ascend 950 (A5)")


def _set_host_bitmap(plan):
    rows, width = plan.shape
    topk = width - HOST_PLAN_BITMAP_WORDS
    plan[:, topk:] = 0
    for word in range(2):
        block = plan[:, 1024 * word : 1024 * (word + 1)].reshape(rows, 32, 32)
        bits = (block != -1).any(dim=2).long() << torch.arange(32)
        plan[:, topk + word] = bits.sum(dim=1).int()


@requires_950
@pytest.mark.parametrize("limit", [0, 1, 2, 3, 3072])
def test_urma_c8_split_replay(limit):
    """Exercise two queries, a duplicate and a second request with the same Host ID."""
    rows, topk, page, stride, width = 4, 2048, 128, 544, 656
    bindings = _synthetic_urma_bindings()
    layouts = [(32, 256, width, page, stride * width)] * 3
    bank = allocate_descriptor_bank("npu", rows * topk)
    src = torch.full((rows, topk), -1, dtype=torch.int32)
    dst = torch.full_like(src, -1)
    mapped = torch.full_like(src, -1)
    plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32)
    plan[:, topk:] = 0
    src[0, 0], src[0, 1], src[2, 0] = 7, 3, 7
    dst[0, 0], dst[0, 1], dst[2, 0] = 129, 130, 131
    # Reverse the first request's order to exercise a change of owner on replay.
    source, dest = src.npu(), dst.npu()
    refs, indices = plan.npu(), mapped.npu()
    # Untouched destinations must retain the sentinel or their previous replay's owner.
    expected_owner = torch.full((256,), -2, dtype=torch.int32)
    owner = expected_owner.npu()
    counts = torch.zeros(rows, device="npu", dtype=torch.int32)
    residual = torch.empty_like(refs)

    def forward():
        build_urma_descriptors(source, dest, counts, bank, bindings, layouts, row_split=(owner, limit))
        build_urma_c8_residual(refs, indices, owner, residual, owner.numel(), stride, page)

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    for n in (3, 1, 0, 2, 3):
        order = [(7, 129), (3, 130)] if n == 3 else [(3, 130), (7, 129)]
        for col, (h, d) in enumerate(order):
            src[0, col], dst[0, col] = h, d
        source.copy_(src)
        dest.copy_(dst)
        taken = min(limit, n)
        counts.copy_(torch.tensor([min(n, 2), 0, max(n - 2, 0), 0], dtype=torch.int32))
        plan[:, :topk] = -1
        mapped.fill_(-1)
        expected = plan.clone()
        # Layout includes page gaps. The duplicate can be in a different bitmap word.
        compact = order + [(7, 131)]
        for pos, (host, d) in enumerate(compact[:n]):
            expected_owner[d] = host if pos < taken else -1
            row, col = [(0, 31), (0, 32), (2, 0)][pos]
            for q, j, ref in ((row, col, host), (row + 1, 2047 - col, -2 - host)):
                mapped[q, j] = stride + d % page
                plan[q, j] = ref
                if pos >= taken:
                    expected[q, j] = ref
        _set_host_bitmap(plan)
        _set_host_bitmap(expected)
        refs.copy_(plan)
        indices.copy_(mapped)
        graph.replay()
        hosts, targets = torch.tensor(compact, dtype=torch.int64)[:taken].T
        _assert_urma_packets(bank, bindings, layouts, src.numel(), hosts, targets)
        assert torch.equal(owner.cpu(), expected_owner)
        assert torch.equal(refs.cpu(), plan)
        assert torch.equal(residual.cpu(), expected)


@pytest.mark.parametrize("capture", [False, True])
@requires_950
def test_c8_bytes_reuse_existing_scatter_with_padding_and_page_gaps(capture):
    rows, pages, block, width = 5, 4, 128, 656
    raw = torch.full((pages, 2, block, width), 165, dtype=torch.uint8, device="npu")
    cache = raw[:, 1]
    values = torch.arange(rows * width, dtype=torch.int64).to(torch.uint8).reshape(rows, width).npu()
    slots_cpu = torch.tensor([257, -1, 0, 128, 511], dtype=torch.int64)
    slots = slots_cpu.npu()
    valid = torch.tensor([4], dtype=torch.int32, device="npu")

    def forward():
        scatter_packed_kv(values, values[:, :0], cache, slots, valid)

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
        for count in (4, 2):
            raw.fill_(165)
            values.bitwise_xor_(1)
            valid.fill_(count)
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = torch.full_like(raw, 165).cpu()
            payload = values.cpu()
            for row, slot in enumerate(slots_cpu.tolist()):
                if row < count and slot >= 0:
                    expected[slot // block, 1, slot % block] = payload[row]
            torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


@pytest.mark.parametrize("rows,topk,row_bytes", [(1, 17, 656), (4, 2048, 656), (16, 2048, 1152)])
@pytest.mark.parametrize("capture", [False, True])
@requires_950
def test_compact_refill_tiles_current_counts_and_preserves_page_gaps(rows, topk, row_bytes, capture):
    block = 128
    blocks = (rows * topk + block - 1) // block + 1
    host = allocate_mapped_host((blocks * block, row_bytes), torch.uint8)
    mapping = host._hisparse_registration
    host.copy_((torch.arange(host.shape[0], dtype=torch.int32) % 251).to(torch.uint8)[:, None].expand_as(host))
    backing = torch.full((blocks, 2, block, row_bytes), 203, dtype=torch.uint8, device="npu")
    hot = backing[:, 1]
    ops = HiSparseNPUOps(mapping)
    original_source = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk)
    original_destination = original_source + block
    original_source[:, 4] = -1
    original_source[:, 6] = host.shape[0] + 7
    original_destination[:, 2] = -1
    original_destination[:, 5] = blocks * block + 3
    source, destination = original_source.to("npu"), original_destination.to("npu")
    counts = torch.zeros(rows, dtype=torch.int32, device="npu")

    def forward():
        ops.hisparse_gather_compact(host, hot, source, destination, counts)

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
        # Cover invalid indices, the 128-column tile boundary, and reset to empty.
        test_counts = (0, 1, 7, topk, 0) if topk < 128 else (0, 1, 7, 127, 128, 129, topk, 0)
        for count in test_counts:
            backing.fill_(203)
            current = torch.full((rows,), count, dtype=torch.int32)
            if rows > 1:
                current[1] = -3
            if rows > 2 and count == topk:
                current[2] = topk + 3
            counts.copy_(current)
            source.copy_(original_source if count else torch.full_like(original_source, -1))
            destination.copy_(original_destination if count else torch.full_like(original_destination, -1))
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = torch.full(backing.shape, 203, dtype=torch.uint8)
            for row in range(rows):
                length = min(topk, max(0, int(current[row])))
                src = original_source[row, :length].long()
                dst = original_destination[row, :length].long()
                valid = (src >= 0) & (dst >= 0) & (dst < blocks * block)
                payload = torch.zeros((length, row_bytes), dtype=torch.uint8)
                from_host = valid & (src < host.shape[0])
                payload[from_host] = host[src[from_host]]
                expected[dst[valid] // block, 1, dst[valid] % block] = payload[valid]
            torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()


@requires_950
def test_plan_gather_respects_request_state_padding():
    host = allocate_mapped_host((32, 16), torch.float32)
    mapping = host._hisparse_registration
    host.copy_(torch.arange(host.numel(), dtype=torch.float32).view_as(host))
    hot = torch.full((8, 4, 16), -17.0, device="npu")
    ops = HiSparseNPUOps(mapping)
    source = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], device="npu", dtype=torch.int32)
    destination = source + 4
    mask = torch.ones_like(source, dtype=torch.int32)
    state = torch.tensor([0, -1], device="npu", dtype=torch.int32)
    attention = torch.empty_like(source)
    try:
        ops.hisparse_gather_plan(host, hot, source, destination, mask, state, attention, 8)
        torch.npu.synchronize()
        cache = hot.cpu().view(32, 16)
        torch.testing.assert_close(cache[5:13], host[1:9])
        torch.testing.assert_close(attention[1].cpu(), torch.full((8,), -1, dtype=torch.int32))
    finally:
        torch.npu.synchronize()
        mapping.close()


@contextmanager
def _invalidation_graph(forward):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        yield graph, stream
    finally:
        torch.npu.synchronize()
        graph.reset()


@pytest.mark.parametrize(
    ("hot_capacity", "write_repeats"),
    [(4, 1), (10240, 1), pytest.param(10240, 1024, id="sorted-4096-writes")],
)
@requires_950
def test_invalidate_hot_capacity_graph(hot_capacity, write_repeats):
    dgi = torch.arange(2 * hot_capacity, dtype=torch.int32, device="npu").view(2, hot_capacity)
    group_table = torch.tensor([dgi.data_ptr()], dtype=torch.int64, device=dgi.device)
    initial = dgi.cpu()
    states = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    requests = torch.tensor([0, 1, 1, -1], dtype=torch.int32, device="npu")
    written = torch.tensor([2 * hot_capacity - 1, 0, hot_capacity - 1, hot_capacity], dtype=torch.int64, device="npu")
    # Duplicate writes preserve the expected tags while exercising the sorted route.
    requests = requests.repeat(write_repeats)
    written = written.repeat(write_repeats)
    expected = initial.clone()
    expected[1, -1] = expected[0, 0] = expected[0, -1] = -1

    def forward():
        HiSparseNPUOps.hisparse_invalidate_written_slots(group_table, states, requests, written, *dgi.shape)

    forward()
    torch.npu.synchronize()
    torch.testing.assert_close(dgi.cpu(), expected)
    with _invalidation_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for _ in range(2):
            dgi.copy_(initial)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(dgi.cpu(), expected)


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 576), (torch.float8_e4m3fn, 656)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_rows", [1, 8, 9])
@requires_950
def test_gather_resident_rows_graph_replay(dtype, width, index_dtype, num_rows):
    stride = 3 * width
    raw = torch.arange(7 * width * dtype.itemsize, dtype=torch.int64).to(torch.uint8).to("npu:0")
    source = raw.view(dtype).as_strided((2, 2, width), (stride, width, 1), storage_offset=width)
    rows = torch.empty(num_rows, dtype=index_dtype, device="npu:0")
    destination = torch.empty((num_rows, width), dtype=dtype, device="npu:0")
    rows.copy_((torch.arange(num_rows, dtype=index_dtype, device="npu:0") % 5) - 1)
    gather_resident_rows(source, destination, rows)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            gather_resident_rows(source, destination, rows)
        for offset in (0, 2):
            values = (torch.arange(num_rows, dtype=index_dtype) + offset) % 5 - 1
            if index_dtype == torch.int64:
                values[0] = -(1 << 34)
            rows.copy_(values.to("npu:0"))
            raw.bitwise_xor_(1)
            graph.replay()
            torch.npu.synchronize()
            safe = values.long().clamp_min(0)
            expected = source.view(torch.uint8).cpu()[safe // 2, safe % 2]
            assert torch.equal(destination.view(torch.uint8).cpu(), expected)
    finally:
        torch.npu.synchronize()
        graph.reset()


@pytest.mark.parametrize("queries", [1, 3])
@pytest.mark.parametrize("capture", [False, True])
@requires_950
def test_packed_kv_scatter_and_attention_gather_model_geometry(queries, capture):
    """Check BF16 latent512/RoPE64, block128 and TopK2048 with shared-page gaps."""
    block, width, latent_width, topk = 128, 576, 512, 2048
    pages = 3
    backing = torch.full((pages, 2, block, width), -3, dtype=torch.bfloat16, device="npu")
    cache = backing[:, 1]
    values = torch.empty((4, width), dtype=torch.bfloat16, device="npu")
    slots = torch.tensor([0, -1, 128, 383], dtype=torch.int64, device="npu")
    valid = torch.empty(1, dtype=torch.int32, device="npu")
    pattern = torch.tensor([-1, 0, 128, 383, pages * block], dtype=torch.int32)
    ids = pattern.repeat((topk + pattern.numel() - 1) // pattern.numel())[:topk]
    indices = ids.expand(queries, -1).contiguous().to("npu")
    latent = torch.empty((queries, topk, 1, latent_width), dtype=torch.bfloat16, device="npu")
    rope = torch.empty((queries, topk, 1, width - latent_width), dtype=torch.bfloat16, device="npu")

    def forward():
        scatter_packed_kv(values[:, :latent_width], values[:, latent_width:], cache, slots, valid)
        pack_attention_rows(cache, indices, latent, rope, latent_width)

    def check(run):
        for count in (2, 4):
            payload = ((torch.arange(4 * width).view(4, width) + count) % 97).to(torch.bfloat16)
            values.copy_(payload)
            valid.fill_(count)
            backing.fill_(-3)
            run()
            torch.npu.synchronize()
            expected = torch.full(backing.shape, -3, dtype=torch.bfloat16)
            for token, slot in enumerate((0, -1, 128, 383)):
                if token < count and slot >= 0:
                    expected[slot // block, 1, slot % block] = payload[token]
            torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
            selected = expected[:, 1].reshape(-1, width)[ids.clamp(0, pages * block - 1).long()]
            selected[(ids < 0) | (ids >= pages * block)] = 0
            torch.testing.assert_close(
                latent.cpu(), selected[:, :latent_width].expand(queries, -1, -1).unsqueeze(2), rtol=0, atol=0
            )
            torch.testing.assert_close(
                rope.cpu(), selected[:, latent_width:].expand(queries, -1, -1).unsqueeze(2), rtol=0, atol=0
            )

    valid.fill_(0)
    values.zero_()
    if capture:
        with _invalidation_graph(forward) as (graph, stream):
            with torch.npu.graph(graph, stream=stream):
                forward()
            check(graph.replay)
    else:
        check(forward)


@pytest.mark.skipif(
    not torch.npu.is_available() or get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
    reason="requires A3 or A5",
)
@pytest.mark.parametrize(
    "hot,blocks,page_rows",
    [
        (14336, [3], 128),
        (2049, [4, 2, 3, 2], 1792),
        (14336, list(range(1, 1025)), 128),
        # Put the tail first so the boundary tags also cover the gap at block 1023.
        (14336, [1024, 1025, 1026, *range(1, 1023)], 128),
        (2049, list(range(64, -1, -2)), 128),
        (2049, list(range(1, 65, 2)), 128),
        # Two flag windows and a scalar tail on the same stream.
        (2049, [*range(1, 513, 2), *range(4097, 4865, 3), 8193], 128),
        (2049, [*range(1, 513, 2), 585], 1792),
        (2049, list(range(2**24 - 1, 2**24 - 513, -2)), 128),
        (2049, [2**24 - 1, 0], 128),
        (2049, [0, 2, 7], 1792),
        (14336, [2**24 - 1], 128),
        (2049, [0, 2, 4, 6, 8, 10, 12, 16], 128),
        (513, [17, 3, 1, 9, 5, 7, 11, 13, 15, 3], 128),
    ],
)
def test_recycled_groups(monkeypatch, hot, blocks, page_rows):
    monkeypatch.setattr(recycled, "get_tensor_model_parallel_rank", lambda: 0)
    tags = torch.arange(22 * 3 * hot, dtype=torch.int32).view(22, 3, hot) % (19 * page_rows)
    tags[:, :, :6] = torch.tensor([-1, 0, 383, 384, 511, 512])
    # Equal offsets in successive flag windows must select different slots.
    tags[:, :, 15:19] = torch.tensor([3, 4, 4099, 4100]) * page_rows
    tags[:, :, -3] = blocks[0] * page_rows - 1
    tags[:, :, -2] = blocks[0] * page_rows
    tags[:, :, -1] = blocks[0] * page_rows + (page_rows - 1)
    for i, block in enumerate((min(blocks), max(blocks), blocks[len(blocks) // 2])):
        tags[:, :, 6 + 3 * i : 9 + 3 * i] = torch.tensor(
            [block * page_rows - 1, block * page_rows, (block + 1) * page_rows - 1]
        )
    tables = [row.npu() for row in tags]
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(),
        backend=SimpleNamespace(is_current_stream_capturing=torch.npu.is_current_stream_capturing),
        kernel_block_size=page_rows,
        leader_runtimes=[SimpleNamespace(index_group=SimpleNamespace(device_global_indices=t)) for t in tables],
        _pending_invalid_block_ids=blocks,
    )
    owner = recycled.RecycledGroupInvalidator.bind(worker)
    assert owner is not None
    torch.testing.assert_close(torch.stack([t.cpu() for t in tables]), tags, rtol=0, atol=0)
    active = [2, 0]
    assert owner.try_call(worker, blocks, torch.tensor(active, device="npu", dtype=torch.int64))
    expected = tags.clone()
    for state in active:
        rows = expected[:, state]
        rows.masked_fill_(torch.isin(rows // page_rows, torch.tensor(blocks)), -1)
    torch.testing.assert_close(torch.stack([t.cpu() for t in tables]), expected, rtol=0, atol=0)


def _synthetic_urma_bindings():
    # The kernel only forms addresses. Never submit these synthetic packets for transfer.
    zero = 7 << 36
    return [(None, (i + 1) << 36, (i + 4) << 36, zero) for i in range(3)]


@pytest.mark.parametrize("topk", [257, 2048])
@pytest.mark.parametrize("case", ["shared", "different_host", "different_hot", "different_stride", "mixed"])
@requires_950
def test_urma_descriptors_match_compact_plan(topk, case):
    """Compare active fields against a CPU reference, including a partial last tile."""
    width, page = 656, 128
    bindings = _synthetic_urma_bindings()
    layouts = [
        (
            8 + (i if case in ("different_host", "mixed") else 0),
            130 + (i if case in ("different_hot", "mixed") else 0),
            width,
            page,
            page * width + (64 * i if case in ("different_stride", "mixed") else 0),
        )
        for i in range(3)
    ]
    counts = torch.tensor([topk + 1, -1, 0, 7], dtype=torch.int32)
    src = torch.arange(4 * topk, dtype=torch.int32).reshape(4, topk) % 11
    dst = torch.arange(4 * topk, dtype=torch.int32).reshape(4, topk) % 134
    src[-1, 0], dst[-1, 1] = -1, -1
    bank = allocate_descriptor_bank("npu", 8 * topk)
    build_urma_descriptors(src.npu(), dst.npu(), counts.npu(), bank, bindings, layouts)

    # Only the first row and seven entries of the last row survive count clamping.
    s = torch.cat((src[0], src[-1, :7])).long()
    d = torch.cat((dst[0], dst[-1, :7])).long()
    _assert_urma_packets(bank, bindings, layouts, src.numel(), s, d)


def _assert_urma_packets(bank, bindings, layouts, slots, s, d):
    used = s.numel()
    expected_batches = [s[i : i + MAX_BATCH].numel() for i in range(0, slots, MAX_BATCH)]
    for packet, (_, host, hot, zero), layout in zip(bank.cpu(), bindings, layouts, strict=True):
        host_rows, hot_rows, width, page, stride = layout
        frame = UrmaDescriptorFrame(packet, slots)
        sources, targets, lengths, batches = frame.columns(frame.npu)
        valid = (s >= 0) & (d >= 0) & (d < hot_rows)
        expected_src = torch.where(s < host_rows, host + s * width, zero)
        expected_dst = hot + (d // page) * stride + (d % page) * width
        assert batches.tolist() == expected_batches
        assert torch.equal(lengths[:used], valid.int() * width)
        assert torch.equal(sources[:used][valid], expected_src[valid])
        assert torch.equal(targets[:used][valid], expected_dst[valid])


@pytest.mark.parametrize("prefix_rows,diagnostic", [(0, False), (MAX_BATCH // 2048, False), (0, True)])
@requires_950
def test_urma_request_split_replay(prefix_rows, diagnostic):
    """Replay changing request boundaries with and without a full first descriptor batch."""
    rows, topk, width, page = prefix_rows + 5, 2048, 656, 128
    slots = rows * topk
    limit = prefix_rows * topk + 3072
    bindings = _synthetic_urma_bindings()
    layouts = [(slots, slots + page, width, page, 544 * width)] * 3
    bank = allocate_descriptor_bank("npu", slots)
    src = torch.arange(slots, dtype=torch.int32).reshape(rows, topk)
    dst = src + page
    source, destination = src.npu(), dst.npu()
    counts = torch.zeros(rows, dtype=torch.int32, device="npu")
    request_ids = torch.zeros_like(counts)
    num_valid = torch.zeros(1, dtype=torch.int32, device="npu")
    plan = torch.full((rows, topk + HOST_PLAN_BITMAP_WORDS), -1, dtype=torch.int32)
    plan[:, topk:] = 0
    original = plan.npu()
    residual = original.clone()
    trace = torch.zeros((1025, 4), dtype=torch.int32, device="npu") if diagnostic else None

    def forward():
        build_urma_descriptors(
            source,
            destination,
            counts,
            bank,
            bindings,
            layouts,
            request_split=(request_ids, num_valid, original, residual, limit),
            request_trace=trace,
        )

    with _invalidation_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        if diagnostic:
            trace.zero_()
            trace[0, 0] = 1023
            seen = 1023
        # Request IDs, compact counts, and the first query retained for C8.
        for ids, sizes, cutoff in (
            ([0, 1, 2, 2, 3], [1000, 1200, 1500, 0, 800], 2),  # Do not backfill with request 3.
            ([0, 0, 1, 1], [2048, 1024, 1, 0], 2),  # A complete request fits exactly.
            ([0, 0, 0, 1], [2048, 1025, 0, 1], 0),  # One request crosses K between queries.
            ([0, 1, 1, 2], [2048, 1025, 0, 1], 1),  # Change only the request IDs.
            # At exact K, clear the preceding duplicate whose sole bit was bit 31 of the second word.
            ([0, 0, 0], [2048, 1024, 0], 3),
            ([0, 0], [500, 0], 2),
            ([], [], 0),
        ):
            valid = prefix_rows + len(ids)
            end = prefix_rows + cutoff
            requests = torch.arange(rows, dtype=torch.int32)
            requests[prefix_rows:valid] = prefix_rows + torch.tensor(ids, dtype=torch.int32)
            requests[valid:] = int(requests[valid - 1]) if valid else 0
            # Leave stale counts and Host refs in padding to check the device-side valid length.
            lengths = torch.full((rows,), topk, dtype=torch.int32)
            lengths[prefix_rows:valid] = torch.tensor(sizes, dtype=torch.int32)
            mask = torch.arange(topk) < lengths[:, None]
            plan[:, :topk] = torch.where(mask, src, -1)
            for row, size in enumerate(sizes, start=prefix_rows):
                if size == 0:
                    # The reader has no compact writes, but needs the preceding query's Host row.
                    plan[row, topk - 1] = -2 - src[row - 1, 0]
            _set_host_bitmap(plan)
            request_ids.copy_(requests)
            counts.copy_(lengths)
            num_valid.fill_(valid)
            original.copy_(plan)
            graph.replay()
            torch.npu.synchronize()

            expected = torch.full_like(plan, -1)
            expected[:, topk:] = 0
            expected[end:valid] = plan[end:valid]
            assert torch.equal(original.cpu(), plan)
            assert torch.equal(residual.cpu(), expected)
            s, d = src[:end][mask[:end]].long(), dst[:end][mask[:end]].long()
            _assert_urma_packets(bank, bindings, layouts, slots, s, d)
            if diagnostic:
                samples = trace.cpu()
                assert int(samples[0, 0]) == seen + 1
                assert samples[1 + seen % 1024].tolist() == [int(lengths[:valid].sum()), s.numel(), valid, rows]
                seen += 1


def _sync_cached_tokens_reference(
    dgi: torch.Tensor, states: torch.Tensor, source: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Exact CPU reference for ``sync_cached_tokens``."""
    num_states, hot_size = dgi.shape
    out = torch.full_like(dgi, -1)
    reqs = min(states.numel(), source.size(0))
    last_req_for_state: dict[int, int] = {}
    for r in range(reqs):
        st = int(states[r])
        if 0 <= st < num_states:
            last_req_for_state[st] = r
    for st, r in last_req_for_state.items():
        first_page: dict[int, int] = {}
        for p, blk in enumerate(source[r].tolist()):
            if blk not in first_page:
                first_page[blk] = p
        for slot, tag in enumerate(dgi[st].tolist()):
            if tag < block_size:
                continue
            blk, off = divmod(tag, block_size)
            page = first_page.get(blk)
            if page is not None:
                cand = page * block_size + off
                if cand <= torch.iinfo(torch.int32).max:
                    out[st, slot] = cand
    return out


@requires_950
def test_sync_cached_tokens_exact_boundaries_and_single_specialization():
    """Verify exact CPU parity, edge layouts, duplicate states >256, and single JIT variant."""

    def _compiled_variants() -> int:
        if hasattr(_sync_cached_tokens_kernel, "device_caches"):
            return sum(len(v[0]) for v in _sync_cached_tokens_kernel.device_caches.values())
        cache = getattr(_sync_cached_tokens_kernel, "cache", {})
        return sum(len(v) if isinstance(v, dict) else 1 for v in cache.values())

    # Diverse runtime shapes, block sizes, non-multiple-of-128 tail slots, strided source,
    # and 4-byte unaligned state-slice pointer must compile only one Triton specialization.
    cases = [
        (128, 3, 2, 260, 48, True, False),  # >256 requests with duplicate states across REQ_TILE
        (96, 2, 2, 300, 40, False, True),  # non-pow2 block_size, tail slots, unaligned states[1:]
        (64, 4, 4, 512, 36, False, False),  # pow2 block_size, strided source, keep-hit + rebuild
    ]
    variants_after_first = None
    for idx, (block, num_states, req_cnt, hot_size, src_cols, dup_gt_256, offset_states) in enumerate(cases):
        if dup_gt_256:
            reqs = 260
            states_cpu = torch.full((reqs,), -1, dtype=torch.int32)
            states_cpu[0], states_cpu[1], states_cpu[258], states_cpu[259] = 1, 0, 1, num_states
        else:
            reqs = req_cnt
            states_cpu = torch.arange(reqs, dtype=torch.int32)
        src_full = torch.arange(1, reqs * (src_cols + 4) + 1, dtype=torch.int32).view(reqs, src_cols + 4)
        src_cpu = src_full[:, :src_cols]  # non-contiguous row stride
        if dup_gt_256:
            # Make req 258 use distinct Host blocks from req 0 so last-writer arbitration is observable.
            src_cpu[258] = torch.arange(50000, 50000 + src_cols, dtype=torch.int32)

        dgi_cpu = torch.full((num_states, hot_size), -1, dtype=torch.int32)
        cached_init = torch.full((num_states, hot_size), -1, dtype=torch.int32)
        for st in range(num_states):
            owner = 258 if (dup_gt_256 and st == 1) else (1 if (dup_gt_256 and st == 0) else min(st, reqs - 1))
            if dup_gt_256 and st == 2:
                cached_init[st].fill_(42)  # Untouched state row must stay intact.
                continue
            # Page-0 / negative sentinels, unmapped block, keep-hit, and stale rebuild entries.
            dgi_cpu[st, 0] = 0
            dgi_cpu[st, 1] = block - 1
            dgi_cpu[st, 2] = 999999 * block + 3
            for slot in range(3, min(hot_size, src_cols + 3)):
                page = (slot - 3) % src_cols
                off = (slot * 7) % block
                dgi_cpu[st, slot] = int(src_cpu[owner, page]) * block + off
                if slot % 2 == 0:
                    cached_init[st, slot] = page * block + off  # already valid -> keep_hit fast path
                else:
                    cached_init[st, slot] = ((page + 1) % src_cols) * block + off  # stale -> must rebuild
            dgi_cpu[st, hot_size - 1] = int(src_cpu[owner, src_cols - 1]) * block + (block - 1)

        dgi = dgi_cpu.npu()
        cached = cached_init.clone().npu()
        src_npu = src_full.npu()[:, :src_cols]
        if offset_states:
            states_buf = torch.cat([torch.tensor([-1], dtype=torch.int32), states_cpu]).npu()
            states_npu = states_buf[1:]
        else:
            states_npu = states_cpu.npu()

        sync_cached_tokens(dgi, cached, states_npu, src_npu, block)
        torch.npu.synchronize()

        expected = _sync_cached_tokens_reference(dgi_cpu, states_cpu, src_cpu, block)
        if dup_gt_256:
            expected[2] = cached_init[2]
        torch.testing.assert_close(cached.cpu(), expected, rtol=0, atol=0)
        if idx == 0:
            variants_after_first = _compiled_variants()
            assert variants_after_first >= 1
        else:
            assert _compiled_variants() == variants_after_first

    # Empty no-op and wrapper input validation.
    dgi_small = torch.full((1, 16), -1, dtype=torch.int32, device="npu")
    ct_small = torch.full((1, 16), 7, dtype=torch.int32, device="npu")
    src_small = torch.ones((1, 4), dtype=torch.int32, device="npu")
    sync_cached_tokens(dgi_small, ct_small, torch.empty((0,), dtype=torch.int32, device="npu"), src_small, 128)
    assert torch.all(ct_small.cpu() == 7).item()
    one_state = torch.zeros((1,), dtype=torch.int32, device="npu")
    with pytest.raises(ValueError):
        sync_cached_tokens(dgi_small, ct_small, one_state, src_small, 0)
    with pytest.raises(ValueError):
        sync_cached_tokens(dgi_small, ct_small[:, :8], one_state, src_small, 128)
