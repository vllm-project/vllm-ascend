# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Op-level gate for the decode CPU gather (A2/A3 NPU).

These tests exercise the production path ``hisparse_gather_compact`` with
``hisparse_cpu_gather.decode=true`` inside real ``torch.npu.NPUGraph`` captures on
a joined generic ``torch.Stream`` (the shape upstream uses for decode copy
streams). Full and piecewise captures record a HOST task; eager and warmup run
the direct CPU path. Replays update the plan in place and compare the whole
hot-cache slab byte-for-byte against the Triton kernel, a direct NumPy
reference, and gap/guard sentinels.

Geometry mirrors the A2 L8 C8 padded HMA pool: row_bytes 656, block 128,
hot_stride 4 x block x row_bytes = 335,872 bytes, attention_block_stride 512,
plus per-layer byte offsets. Covered:
  * cross-block segments never touch the gap; contiguous runs split at blocks;
  * counts clamp, stale columns, invalid source/destination, clear rows,
    duplicate destinations (last wins), empty plans, padding rows;
  * plan slices with offset > 0 and outside-slice guard sentinels;
  * >128 segments and the 256 KiB staging piece split;
  * batch 4 x top_k 2048 (radix sort path and rows*topk == capacity);
  * four copy streams concurrently plus a fifth overflowing arena;
  * multi-layer shared plan with different hot bases in one graph;
  * capture-period callbacks == 0, hot cache untouched until replay;
  * eager, PIECEWISE eager context and warmup run the direct CPU gather;
  * PIECEWISE graph capture records and replays the HOST task;
  * graph destroy/retire/release lifecycle and release refusal with a live graph;
  * replay error injection exits with code 1 and the fatal stage on stderr.
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import override_forward_context

from vllm_ascend.hisparse import decode_host_task
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

ROW_BYTES = 656
BLOCK = 128
GROUP_LAYERS = 4
HOT_STRIDE = GROUP_LAYERS * BLOCK * ROW_BYTES  # 335,872
ATTENTION_STRIDE = HOT_STRIDE // ROW_BYTES  # 512
MAX_ROWS = 4
MAX_TOPK = 2048
SENTINEL = 0x5A


@pytest.fixture(scope="module", autouse=True)
def _require_arch22():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires the arch22 gather kernel")
    if not decode_host_task.available():
        pytest.skip("libgather_row_decode_host_task.so is not built for this tree")
    try:
        probe = allocate_mapped_host((1,), torch.uint8)
    except Exception as exc:
        pytest.skip(f"HiSparse host mapping is unavailable on this node: {exc}")
    probe._hisparse_registration.close()
    torch.npu.set_device(0)
    assert decode_host_task.prepare(0, MAX_ROWS, MAX_TOPK) == 1
    yield
    torch.npu.synchronize()
    decode_host_task.release_all_after_shutdown()


def _host(host_rows=32, seed=5):
    host = allocate_mapped_host((host_rows, ROW_BYTES), torch.uint8)
    generator = torch.Generator().manual_seed(seed)
    host.copy_(torch.randint(0, 256, (host_rows, ROW_BYTES), generator=generator, dtype=torch.uint8))
    return host, host._hisparse_registration


def _slab(blocks, layer_offset=0, hot_stride=HOT_STRIDE, block=BLOCK, row_bytes=ROW_BYTES):
    raw_len = layer_offset + blocks * hot_stride
    raw = torch.full((raw_len,), SENTINEL, dtype=torch.uint8, device="npu")
    hot = torch.as_strided(raw, (blocks, block, row_bytes), (hot_stride, row_bytes, 1), layer_offset)
    return raw, hot


def _ops(mapping, *, decode=True, block=BLOCK, attention_stride=ATTENTION_STRIDE):
    return HiSparseNPUOps(
        mapping,
        attention_block_stride=attention_stride,
        decode_host_task=decode,
    )


def _npu_plan(source=None, destination=None, counts=None, *, rows, topk, device="npu:0"):
    tensors = []
    for name, value, shape, dtype in (
        ("source", source, (rows, topk), torch.int32),
        ("destination", destination, (rows, topk), torch.int32),
        ("counts", counts, (rows,), torch.int32),
    ):
        if value is None:
            tensor = torch.zeros(shape, dtype=dtype, device=device)
        else:
            tensor = torch.as_tensor(value, dtype=dtype, device=device)
        tensors.append(tensor)
    return tensors


def _capture(ops, host, hot, source, destination, counts, *, side=None, mode=CUDAGraphMode.NONE, capturing=True):
    side = torch.Stream(device="npu:0") if side is None else side
    graph = torch.npu.NPUGraph()
    ctx = SimpleNamespace(cudagraph_runtime_mode=mode, additional_kwargs={"capturing": capturing})
    with override_forward_context(ctx), side, torch.npu.graph(graph, stream=side):
        ops.hisparse_gather_compact(host, hot, source, destination, counts)
    return graph, side


def _triton_golden(
    mapping,
    host,
    source,
    destination,
    counts,
    *,
    blocks,
    layer_offset=0,
    hot_stride=HOT_STRIDE,
    block=BLOCK,
    row_bytes=ROW_BYTES,
):
    raw, hot = _slab(blocks, layer_offset, hot_stride, block, row_bytes)
    kernel_ops = _ops(mapping, decode=False, block=block, attention_stride=hot_stride // row_bytes)
    kernel_ops.hisparse_gather_compact(host, hot, source, destination, counts)
    torch.npu.synchronize()
    return raw


def _numpy_slab(
    host,
    source,
    destination,
    counts,
    *,
    rows,
    topk,
    host_rows,
    hot_rows,
    blocks,
    layer_offset=0,
    hot_stride=HOT_STRIDE,
    block=BLOCK,
    row_bytes=ROW_BYTES,
):
    raw_len = layer_offset + blocks * hot_stride
    slab = bytearray([SENTINEL]) * raw_len
    host_np = host.cpu().numpy().reshape(-1)
    source_np = source.cpu().numpy().reshape(-1)
    destination_np = destination.cpu().numpy().reshape(-1)
    counts_np = counts.cpu().numpy().reshape(-1)
    zeros = b"\x00" * row_bytes
    for row in range(rows):
        limit = min(max(int(counts_np[row]), 0), topk)
        base = row * topk
        for col in range(limit):
            src = int(source_np[base + col])
            dst = int(destination_np[base + col])
            if src < 0 or dst < 0 or dst >= hot_rows:
                continue
            offset = layer_offset + (dst // block) * hot_stride + (dst % block) * row_bytes
            if src >= host_rows:
                slab[offset : offset + row_bytes] = zeros
            else:
                slab[offset : offset + row_bytes] = host_np[src * row_bytes : (src + 1) * row_bytes].tobytes()
    return bytes(slab)


def _stats_snapshot():
    values = decode_host_task.stats()
    return {key: value for key, value in values.items() if not isinstance(value, list)}


def _delta(after, before, key):
    return after[key] - before[key]


def _assert_gap_untouched(raw, *, blocks, layer_offset, block=BLOCK, hot_stride=HOT_STRIDE, row_bytes=ROW_BYTES):
    """Every inter-block gap and the unused tail of the layer stay 0x5A."""
    data = raw.cpu().numpy()
    for block_index in range(blocks):
        gap_start = layer_offset + block_index * hot_stride + block * row_bytes
        gap_end = layer_offset + (block_index + 1) * hot_stride
        assert np.all(data[gap_start:gap_end] == SENTINEL), f"gap after block {block_index} was written"


def test_full_capture_replay_byte_parity_a2_geometry():
    host, mapping = _host()
    try:
        blocks, layer_offset = 4, 83968  # second layer of a 4-layer group
        hot_rows = blocks * BLOCK
        raw, hot = _slab(blocks, layer_offset)
        source, destination, counts = _npu_plan(
            source=[[0, 1, 20, 3, 4, 5, 6, 7], [8, -1, 9, 10, 0, 0, 0, 0]],
            destination=[[127, 128, 126, 0, 1, 128, 127, 2], [130, 129, 128, 511, 0, 0, 0, 0]],
            counts=[8, 4],
            rows=2,
            topk=8,
        )
        ops = _ops(mapping)
        before = _stats_snapshot()
        graph, _ = _capture(ops, host, hot, source, destination, counts)
        after_capture = _stats_snapshot()
        # Capture executes no callback and does not touch the hot cache.
        assert _delta(after_capture, before, "callbacks") == 0
        assert _delta(after_capture, before, "enqueue_armed") == 1
        assert _delta(after_capture, before, "graphs_live") == 1
        assert _delta(after_capture, before, "payloads_live") == 1
        assert ops.decode_host_task_staged == 1 and ops.decode_host_task_fallbacks == {}
        assert bool((raw == SENTINEL).all().item()), "HOST task must not run during capture"
        assert [payloads for _, payloads in decode_host_task.graph_info()] == [1]
        # One captured HOST task and three pre-recorded D2H MEMCPY tasks.
        capture_tasks = decode_host_task.task_types()
        assert capture_tasks.get("host", 0) == 1
        assert capture_tasks.get("memcpy", 0) >= 3

        # Replay 1: both rows, cross-block segments, duplicate dst 127/128, clear, skip.
        graph.replay()
        torch.npu.synchronize()
        after_replay = _stats_snapshot()
        assert _delta(after_replay, after_capture, "callbacks") == 1
        assert _delta(after_replay, after_capture, "errors") == 0
        assert _delta(after_replay, after_capture, "guard_skips") == 0
        assert _delta(after_replay, after_capture, "guard_query_errors") == 0
        assert _delta(after_replay, after_capture, "active_pairs") == 11  # 8 + 3 valid
        assert _delta(after_replay, after_capture, "segments") == 5
        # Staging batch H2D + value handshake: a non-empty callback submits at
        # least one batch and one signal; no batch fallback on A2/CANN 9.3.
        handshake_armed = _delta(after_capture, before, "enqueue_handshake")
        assert _delta(after_replay, after_capture, "batch_fallbacks") == 0
        if handshake_armed == 1:
            assert _delta(after_replay, after_capture, "handshake_signals") == 1
            assert _delta(after_replay, after_capture, "batch_h2d") >= 1
        expected = _numpy_slab(
            host,
            source,
            destination,
            counts,
            rows=2,
            topk=8,
            host_rows=32,
            hot_rows=hot_rows,
            blocks=blocks,
            layer_offset=layer_offset,
        )
        assert bytes(raw.cpu().numpy()) == expected
        _assert_gap_untouched(raw, blocks=blocks, layer_offset=layer_offset)

        # Replay 2: rewrite the plan in place on the device (no _version bump) and
        # replay the same graph; the callback must re-read the new plan.
        new_source, new_destination, new_counts = _npu_plan(
            source=[[15, 14, 13, 12, 11, 10, 999, 999], [999] * 8],
            destination=[[255, 254, 256, 257, 0, 8, 999, 999], [999] * 8],
            counts=[6, 0],
            rows=2,
            topk=8,
        )
        source.copy_(new_source)
        destination.copy_(new_destination)
        counts.copy_(new_counts)
        raw.fill_(SENTINEL)  # compare the new step against a fresh Triton slab
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        after_replay2 = _stats_snapshot()
        assert _delta(after_replay2, after_replay, "callbacks") == 1
        assert _delta(after_replay2, after_replay, "empty_callbacks") == 0
        assert torch.equal(
            raw,
            _triton_golden(mapping, host, source, destination, counts, blocks=blocks, layer_offset=layer_offset),
        ), "in-place plan update was not picked up by the replay callback"
        _assert_gap_untouched(raw, blocks=blocks, layer_offset=layer_offset)

        # Replay 3: empty plan; callback runs, only D2H, hot cache unchanged.
        counts.zero_()
        snapshot = raw.clone()
        graph.replay()
        torch.npu.synchronize()
        after_replay3 = _stats_snapshot()
        assert _delta(after_replay3, after_replay2, "callbacks") == 1
        assert _delta(after_replay3, after_replay2, "empty_callbacks") == 1
        # Empty plan: no H2D batch, but the captured wait still needs the signal.
        assert _delta(after_replay3, after_replay2, "batch_h2d") == 0
        if handshake_armed == 1:
            assert _delta(after_replay3, after_replay2, "handshake_signals") == 1
        assert torch.equal(raw, snapshot)

        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
        after_reset = _stats_snapshot()
        assert _delta(after_reset, after_replay3, "graphs_destroyed") == 1
        assert after_reset["graphs_live"] == 0
        assert after_reset["payloads_live"] == 0
        assert after_reset["retired_payloads"] >= 1
    finally:
        mapping.close()


def test_h2d_ordering_for_copy_stream_and_event_consumer():
    """The callback-side H2D sync and HOST task order same- and cross-stream consumers.

    * A D2D copy captured on the same copy stream right after the HOST task must
      see the new hot-cache bytes.
    * An event recorded on the copy stream after the gather (upstream
      ``_layer_ready_event`` analog), waited on by the compute/default stream,
      must also order a consumer copy after the H2D writes.
    """
    host, mapping = _host(seed=23)
    try:
        blocks = 2
        topk = 16
        rows = 1
        raw, hot = _slab(blocks, 0)
        out = torch.full_like(raw, 0x11)
        consumer = torch.full_like(raw, 0x22)
        ready = torch.npu.Event()
        source = np.arange(topk, dtype=np.int32).reshape(rows, topk) % 32
        destination = np.array([[127, 128, 129, 130, 131, 125, 126, 0, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
        counts = np.array([topk], dtype=np.int32)
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        ops = _ops(mapping)
        side = torch.Stream(device="npu:0")
        graph = torch.npu.NPUGraph()
        ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={"capturing": True})
        with override_forward_context(ctx), side, torch.npu.graph(graph, stream=side):
            ops.hisparse_gather_compact(host, hot, src_t, dst_t, cnt_t)
            out.copy_(raw)  # same copy-stream consumer after the HOST task
            ready.record(side)  # _layer_ready_event analog after the HOST task
        assert ops.decode_host_task_staged == 1 and ops.decode_host_task_fallbacks == {}
        # Replay 1 (original plan), replay 2/3 (in-place updated plans).
        plans = [
            (source, destination, counts, False),
            (
                (np.arange(topk, dtype=np.int32) + 5).reshape(rows, topk) % 32,
                np.arange(120, 120 + topk, dtype=np.int32).reshape(rows, topk),  # runs split at block 127/128
                np.array([topk], dtype=np.int32),
                True,
            ),
            (
                (np.arange(topk, dtype=np.int32) + 9).reshape(rows, topk) % 32,
                np.array([[250, 251, 252, 253, 254, 255, 0, 1, 2, 3, 4, 5, 6, 7, 120, 121]], dtype=np.int32),
                np.array([topk], dtype=np.int32),
                True,
            ),
        ]
        for index, (plan_source, plan_destination, plan_counts, update) in enumerate(plans):
            if update:
                src_t.copy_(torch.as_tensor(plan_source, dtype=torch.int32, device="npu"))
                dst_t.copy_(torch.as_tensor(plan_destination, dtype=torch.int32, device="npu"))
                cnt_t.copy_(torch.as_tensor(plan_counts, dtype=torch.int32, device="npu"))
                raw.fill_(SENTINEL)
                torch.npu.synchronize()
            graph.replay()
            # Cross-stream consumer: compute stream waits on the event recorded on
            # the copy stream after the HOST task.
            torch.npu.current_stream().wait_event(ready)
            consumer.copy_(raw)
            torch.npu.synchronize()
            golden = _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0)
            assert torch.equal(raw, golden)
            assert torch.equal(out, golden), "same-stream consumer ran before the H2D writes"
            assert torch.equal(consumer, golden), "cross-stream consumer ran before the H2D writes"
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_slice_offset_plan_and_padding_rows():
    """Captured plan slices carry their offset; rows outside the slice are never read."""
    host, mapping = _host()
    try:
        blocks, layer_offset = 2, 0
        hot_rows = blocks * BLOCK
        raw, hot = _slab(blocks, layer_offset)
        # Guard rows 0,1 and 5,6,7 would write to slot 200 if the callback read
        # before/after the captured slice [2:5]; the slice itself is rows 2..4.
        full_source = np.full((8, 8), 0, dtype=np.int32)
        full_destination = np.full((8, 8), 200, dtype=np.int32)
        full_counts = np.full((8,), 8, dtype=np.int32)
        full_counts[0:2] = 8
        full_counts[5:8] = 8
        full_counts[4] = 0  # padding row inside the captured slice: no write
        full_source[2:5] = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0]])
        full_destination[2:5] = np.array(
            [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27], [0, 0, 0, 0, 0, 0, 0, 0]]
        )
        full_source_t = torch.as_tensor(full_source, dtype=torch.int32, device="npu")
        full_destination_t = torch.as_tensor(full_destination, dtype=torch.int32, device="npu")
        full_counts_t = torch.as_tensor(full_counts, dtype=torch.int32, device="npu")
        source = full_source_t[2:5]
        destination = full_destination_t[2:5]
        counts = full_counts_t[2:5]
        assert source.data_ptr() > full_source_t.data_ptr()
        ops = _ops(mapping)
        graph, _ = _capture(ops, host, hot, source, destination, counts)
        graph.replay()
        torch.npu.synchronize()
        golden = _triton_golden(mapping, host, source, destination, counts, blocks=blocks, layer_offset=layer_offset)
        assert torch.equal(raw, golden)
        expected = _numpy_slab(
            host,
            source,
            destination,
            counts,
            rows=3,
            topk=8,
            host_rows=32,
            hot_rows=hot_rows,
            blocks=blocks,
            layer_offset=layer_offset,
        )
        assert bytes(raw.cpu().numpy()) == expected
        # Padding row 4 has counts 0: only slots 10..17 and 20..27 were written.
        data = raw.cpu().numpy()
        for slot in (0, 5, 100, 200):
            offset = layer_offset + (slot // BLOCK) * HOT_STRIDE + (slot % BLOCK) * ROW_BYTES
            assert np.all(data[offset : offset + ROW_BYTES] == SENTINEL), f"guard/padding slot {slot} was written"
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_counts_clamp_clear_invalid_and_duplicate_destinations():
    host, mapping = _host(host_rows=6)
    try:
        blocks, layer_offset = 2, 0
        hot_rows = blocks * BLOCK
        raw, hot = _slab(blocks, layer_offset)
        topk = 8
        rows = 4
        source = np.full((rows, topk), 999, dtype=np.int32)  # stale columns are garbage
        destination = np.full((rows, topk), -999, dtype=np.int32)
        counts = np.array([3, -2, 12, 5], dtype=np.int32)
        source[0, :3] = [0, 1, 20]  # src 20 >= host_rows 6 -> clear row
        destination[0, :3] = [1, 3, 1]  # duplicate dst 1 (last wins)
        source[2, :8] = [-1, 4, 5, 9, 7, 2, 3, 0]
        destination[2, :8] = [10, 11, 12, 64, 14, 15, 16, 17]  # dst 64 >= hot_rows -> skip
        source[3, :5] = [5, 1, 2, 3, 4]
        destination[3, :5] = [20, 20, 20, 21, 22]
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        ops = _ops(mapping)
        graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t)
        graph.replay()
        torch.npu.synchronize()
        expected = _numpy_slab(
            host,
            src_t,
            dst_t,
            cnt_t,
            rows=rows,
            topk=topk,
            host_rows=6,
            hot_rows=hot_rows,
            blocks=blocks,
            layer_offset=layer_offset,
        )
        assert bytes(raw.cpu().numpy()) == expected
        # Duplicate destinations are order-independent in Triton, so the NumPy
        # reference (last plan entry wins) is the golden here.
        data = raw.cpu().numpy()
        # Clear row at dst 1 written after src 0's copy; dst 1 must be zero.
        offset = layer_offset + (1 // BLOCK) * HOT_STRIDE + (1 % BLOCK) * ROW_BYTES
        assert np.all(data[offset : offset + ROW_BYTES] == 0)
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_many_segments_and_staging_piece_split():
    host, mapping = _host()
    try:
        ops = _ops(mapping)
        # (a) 200 isolated slots in a 4-block HMA slab: 200 segments, no run cap.
        blocks, layer_offset = 4, 0
        raw, hot = _slab(blocks, layer_offset)
        topk = 512
        rows = 1
        slots = np.arange(0, 400, 2, dtype=np.int32)
        source = np.zeros((rows, topk), dtype=np.int32)
        destination = np.full((rows, topk), 0, dtype=np.int32)
        counts = np.zeros(rows, dtype=np.int32)
        source[0, : slots.size] = np.arange(slots.size, dtype=np.int32) % 32
        destination[0, : slots.size] = slots
        counts[0] = slots.size
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        before = _stats_snapshot()
        graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t)
        graph.replay()
        torch.npu.synchronize()
        after = _stats_snapshot()
        assert _delta(after, before, "active_pairs") == 200
        assert _delta(after, before, "segments") == 200
        assert after["max_active_pairs"] >= 200
        assert after["max_segments"] >= 200
        assert torch.equal(
            raw, _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=layer_offset)
        )
        _assert_gap_untouched(raw, blocks=blocks, layer_offset=layer_offset)
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()

        # (b) block 512 > 399 staging slots: a contiguous 411-slot run splits at
        # max_piece_slots = 256KiB / 656 = 399.
        block, row_bytes = 512, ROW_BYTES
        stride = GROUP_LAYERS * block * row_bytes
        blocks = 2
        layer_offset = 0
        raw2, hot2 = _slab(blocks, layer_offset, hot_stride=stride, block=block)
        topk = 2048
        rows = 1
        count = 411
        source = np.arange(count, dtype=np.int32).reshape(1, count) % 32
        destination = np.arange(count, dtype=np.int32).reshape(1, count)
        counts = np.array([count], dtype=np.int32)
        src2, dst2, cnt2 = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        ops2 = _ops(mapping, block=block, attention_stride=stride // row_bytes)
        before = _stats_snapshot()
        graph2, _ = _capture(ops2, host, hot2, src2, dst2, cnt2)
        graph2.replay()
        torch.npu.synchronize()
        after = _stats_snapshot()
        assert _delta(after, before, "active_pairs") == 411
        assert _delta(after, before, "segments") == 2  # 399 + 12
        assert after["max_segments"] >= 2
        golden = _triton_golden(
            mapping, host, src2, dst2, cnt2, blocks=blocks, layer_offset=layer_offset, hot_stride=stride, block=block
        )
        assert torch.equal(raw2, golden)
        _assert_gap_untouched(raw2, blocks=blocks, layer_offset=layer_offset, hot_stride=stride, block=block)
        torch.npu.synchronize()
        graph2.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_staging_chunking_large_run_and_many_segments():
    """Chunked H2D: a callback packing >1 MiB of staging flushes and waits before reuse."""
    host, mapping = _host(seed=29)
    try:
        ops = _ops(mapping)
        # (a) 16 contiguous blocks -> 16 segments of 128 slots each (16 x 83,968 B =
        # 1,343,488 B > 1 MiB staging): staging chunk split + wait before reuse.
        blocks = 16
        topk = 2048
        raw, hot = _slab(blocks, 0)
        source = np.arange(topk, dtype=np.int32).reshape(1, topk) % 32
        destination = np.arange(topk, dtype=np.int32).reshape(1, topk)
        counts = np.array([topk], dtype=np.int32)
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=1, topk=topk)
        before = _stats_snapshot()
        graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t)
        graph.replay()
        torch.npu.synchronize()
        after = _stats_snapshot()
        assert _delta(after, before, "callbacks") == 1
        assert _delta(after, before, "active_pairs") == 2048
        assert _delta(after, before, "segments") == 16  # 128 slots / block, split at block gaps
        assert _delta(after, before, "h2d_bytes") == 2048 * ROW_BYTES
        assert _delta(after, before, "sync_sum_ns") > 0, "staging chunk split must wait before reusing staging"
        golden = _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0)
        assert torch.equal(raw, golden)
        _assert_gap_untouched(raw, blocks=blocks, layer_offset=0)
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()

        # (b) 1600 isolated single-row segments (1600 x 656 B = 1,049,600 B > 1 MiB):
        # the staging chunk is flushed mid-walk and the staging event is awaited
        # before the second chunk overwrites the buffer.
        blocks = 25
        topk = 2048
        raw2, hot2 = _slab(blocks, 0)
        count = 1600
        source = np.arange(count, dtype=np.int32).reshape(1, count) % 32
        destination = (2 * np.arange(count, dtype=np.int32)).reshape(1, count)  # even slots 0..2398, isolated
        counts = np.array([count], dtype=np.int32)
        src2 = torch.zeros((1, topk), dtype=torch.int32)
        dst2 = torch.zeros((1, topk), dtype=torch.int32)
        cnt2 = torch.zeros((1,), dtype=torch.int32)
        src2[0, :count] = torch.as_tensor(source, dtype=torch.int32)
        dst2[0, :count] = torch.as_tensor(destination, dtype=torch.int32)
        cnt2[0] = count
        src2, dst2, cnt2 = src2.to("npu"), dst2.to("npu"), cnt2.to("npu")
        before2 = _stats_snapshot()
        graph2, _ = _capture(ops, host, hot2, src2, dst2, cnt2)
        graph2.replay()
        torch.npu.synchronize()
        after2 = _stats_snapshot()
        assert _delta(after2, before2, "callbacks") == 1
        assert _delta(after2, before2, "active_pairs") == count
        assert _delta(after2, before2, "segments") == count
        assert _delta(after2, before2, "h2d_bytes") == count * ROW_BYTES
        assert _delta(after2, before2, "sync_sum_ns") > 0, "staging chunk split must wait before reuse"
        golden2 = _triton_golden(mapping, host, src2, dst2, cnt2, blocks=blocks, layer_offset=0)
        assert torch.equal(raw2, golden2)
        torch.npu.synchronize()
        graph2.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_batch4_topk2048_radix_path_and_capacity_boundary():
    host, mapping = _host(host_rows=64, seed=11)
    try:
        blocks, layer_offset = 64, 0  # 8192 physical slots exactly
        hot_rows = blocks * BLOCK
        topk = MAX_TOPK
        rows = MAX_ROWS
        rng = np.random.default_rng(20261216)
        # Unique destinations so Triton and the NumPy reference are both valid.
        destination = rng.permutation(hot_rows)[: rows * topk].astype(np.int32).reshape(rows, topk)
        source = rng.integers(0, 96, size=(rows, topk), dtype=np.int32)
        source[source >= 64] = 200  # clear rows (src >= host_rows) keep the pair valid
        source[0, :128] = 200  # clear rows (src >= host_rows)
        counts = np.full(rows, topk, dtype=np.int32)  # rows*topk == pair capacity 8192
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        raw, hot = _slab(blocks, layer_offset)
        ops = _ops(mapping)
        before = _stats_snapshot()
        graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t)
        graph.replay()
        torch.npu.synchronize()
        after = _stats_snapshot()
        valid_pairs = int(np.sum((source >= 0) & (destination >= 0)))
        assert _delta(after, before, "active_pairs") == valid_pairs
        assert valid_pairs == rows * topk  # capacity boundary reached exactly
        golden = _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=layer_offset)
        assert torch.equal(raw, golden)
        expected = _numpy_slab(
            host,
            src_t,
            dst_t,
            cnt_t,
            rows=rows,
            topk=topk,
            host_rows=64,
            hot_rows=hot_rows,
            blocks=blocks,
            layer_offset=layer_offset,
        )
        assert bytes(raw.cpu().numpy()) == expected
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_four_copy_streams_overflow_arena_and_multi_layer():
    host, mapping = _host(seed=13)
    try:
        ops = _ops(mapping)
        blocks = 2
        hot_rows = blocks * BLOCK
        layer_offsets = [0, 83968, 167936, 251904]  # 4 layers of one shared group
        topk = 16
        rows = 1
        sources = []
        destinations = []
        counts = []
        for index in range(5):
            sources.append(np.arange(topk, dtype=np.int32).reshape(rows, topk) % 32)
            destinations.append((np.arange(topk, dtype=np.int32).reshape(rows, topk) + index * 30) % hot_rows)
            counts.append(np.array([topk], dtype=np.int32))
        graphs = []
        slabs = []
        plans = []
        for index in range(4):
            raw, hot = _slab(blocks, layer_offsets[index])
            src_t, dst_t, cnt_t = _npu_plan(
                source=sources[index], destination=destinations[index], counts=counts[index], rows=rows, topk=topk
            )
            side = torch.Stream(device="npu:0")
            before = _stats_snapshot()
            graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t, side=side)
            after = _stats_snapshot()
            assert _delta(after, before, "enqueue_armed") == 1
            assert _delta(after, before, "callbacks") == 0
            graphs.append(graph)
            slabs.append(raw)
            plans.append((src_t, dst_t, cnt_t))
        # Replay all four graphs before synchronizing: four copy streams, four
        # dedicated arenas, concurrent HOST callbacks.
        before_replay = _stats_snapshot()
        for graph in graphs:
            graph.replay()
        torch.npu.synchronize()
        after_replay = _stats_snapshot()
        assert _delta(after_replay, before_replay, "callbacks") == 4
        assert _delta(after_replay, before_replay, "errors") == 0
        for index, (raw, (src_t, dst_t, cnt_t)) in enumerate(zip(slabs, plans)):
            golden = _triton_golden(
                mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=layer_offsets[index]
            )
            assert torch.equal(raw, golden), f"stream {index} slab differs from Triton"
            _assert_gap_untouched(raw, blocks=blocks, layer_offset=layer_offsets[index])

        # Fifth copy stream: more streams than dedicated arenas -> overflow arena
        # serialized by its mutex; still correct.
        raw5, hot5 = _slab(blocks, 0)
        src5, dst5, cnt5 = _npu_plan(
            source=sources[4], destination=destinations[4], counts=counts[4], rows=rows, topk=topk
        )
        side5 = torch.Stream(device="npu:0")
        graph5, _ = _capture(ops, host, hot5, src5, dst5, cnt5, side=side5)
        before5 = _stats_snapshot()
        graph5.replay()
        torch.npu.synchronize()
        after5 = _stats_snapshot()
        assert _delta(after5, before5, "callbacks") == 1
        assert torch.equal(raw5, _triton_golden(mapping, host, src5, dst5, cnt5, blocks=blocks, layer_offset=0))

        # Multi-layer shared plan: two layers of one group in a single graph, same
        # plan slice, different hot bases (layer offsets 0 and 83968).
        raw_a, hot_a = _slab(blocks, 0)
        raw_b, hot_b = _slab(blocks, 83968)
        src_m, dst_m, cnt_m = _npu_plan(
            source=np.arange(topk, dtype=np.int32).reshape(1, topk) % 32,
            destination=np.arange(topk, dtype=np.int32).reshape(1, topk),
            counts=np.array([topk], dtype=np.int32),
            rows=1,
            topk=topk,
        )
        side_m = torch.Stream(device="npu:0")
        graph_m = torch.npu.NPUGraph()
        ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={"capturing": True})
        before_m = _stats_snapshot()
        with override_forward_context(ctx), side_m, torch.npu.graph(graph_m, stream=side_m):
            ops.hisparse_gather_compact(host, hot_a, src_m, dst_m, cnt_m)
            ops.hisparse_gather_compact(host, hot_b, src_m, dst_m, cnt_m)
        after_capture_m = _stats_snapshot()
        assert _delta(after_capture_m, before_m, "enqueue_armed") == 2
        assert _delta(after_capture_m, before_m, "graphs_live") == 1
        assert _delta(after_capture_m, before_m, "payloads_live") == 2
        graph_m.replay()
        torch.npu.synchronize()
        after_m = _stats_snapshot()
        assert _delta(after_m, after_capture_m, "callbacks") == 2
        for raw_layer, offset in ((raw_a, 0), (raw_b, 83968)):
            assert torch.equal(
                raw_layer, _triton_golden(mapping, host, src_m, dst_m, cnt_m, blocks=blocks, layer_offset=offset)
            )

        torch.npu.synchronize()
        for graph in graphs:
            graph.reset()
        graph5.reset()
        graph_m.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


def test_eager_piecewise_and_warmup_use_cpu_gather():
    host, mapping = _host(seed=17)
    try:
        blocks, layer_offset = 2, 0
        raw, hot = _slab(blocks, layer_offset)
        topk = 8
        rows = 1
        source = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        destination = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        counts = np.array([8], dtype=np.int32)
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        ops = _ops(mapping)
        golden = _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0)
        before = _stats_snapshot()
        # Eager decode: forward context exists with mode NONE, nothing is capturing.
        with override_forward_context(SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)):
            ops.hisparse_gather_compact(host, hot, src_t, dst_t, cnt_t)
        torch.npu.synchronize()
        after_eager = _stats_snapshot()
        assert _delta(after_eager, before, "enqueue_armed") == 0
        assert _delta(after_eager, before, "callbacks") == 1
        assert ops.decode_host_task_staged == 1 and ops.decode_host_task_fallbacks == {}
        assert torch.equal(raw, golden)

        # PIECEWISE forward context outside capture: direct CPU gather.
        raw.fill_(SENTINEL)
        with override_forward_context(SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)):
            ops.hisparse_gather_compact(host, hot, src_t, dst_t, cnt_t)
        torch.npu.synchronize()
        after_piecewise = _stats_snapshot()
        assert _delta(after_piecewise, after_eager, "enqueue_armed") == 0
        assert _delta(after_piecewise, after_eager, "callbacks") == 1
        assert ops.decode_host_task_staged == 2 and ops.decode_host_task_fallbacks == {}
        assert torch.equal(raw, golden)

        # No forward context (FULL warmup / direct call): also not capturing.
        raw.fill_(SENTINEL)
        ops.hisparse_gather_compact(host, hot, src_t, dst_t, cnt_t)
        torch.npu.synchronize()
        after_warmup = _stats_snapshot()
        assert _delta(after_warmup, after_piecewise, "enqueue_armed") == 0
        assert _delta(after_warmup, after_piecewise, "callbacks") == 1
        assert ops.decode_host_task_staged == 3 and ops.decode_host_task_fallbacks == {}
        assert torch.equal(raw, golden)
    finally:
        mapping.close()


def test_piecewise_capture_replay_uses_cpu_gather():
    host, mapping = _host(seed=18)
    try:
        blocks, layer_offset = 2, 0
        raw, hot = _slab(blocks, layer_offset)
        topk = 8
        rows = 1
        source = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        destination = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        counts = np.array([8], dtype=np.int32)
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=rows, topk=topk)
        ops = _ops(mapping)
        before = _stats_snapshot()
        graph, _ = _capture(
            ops,
            host,
            hot,
            src_t,
            dst_t,
            cnt_t,
            mode=CUDAGraphMode.PIECEWISE,
            capturing=False,
        )
        try:
            after_capture = _stats_snapshot()
            assert _delta(after_capture, before, "enqueue_armed") == 1
            assert _delta(after_capture, before, "callbacks") == 0
            assert ops.decode_host_task_staged == 1 and ops.decode_host_task_fallbacks == {}
            assert bool((raw == SENTINEL).all().item()), "HOST task must not run during capture"
            graph.replay()
            torch.npu.synchronize()
            after_replay = _stats_snapshot()
            assert _delta(after_replay, after_capture, "callbacks") == 1
            assert torch.equal(
                raw, _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0)
            )
        finally:
            graph.reset()
            torch.npu.synchronize()
    finally:
        mapping.close()


def test_lifecycle_release_refuses_live_graph_then_frees_and_recaptures():
    host, mapping = _host(seed=19)
    try:
        blocks, layer_offset = 2, 0
        raw, hot = _slab(blocks, layer_offset)
        topk = 8
        source = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        destination = np.array([[0, 2, 4, 6, 8, 10, 12, 14]], dtype=np.int32)
        counts = np.array([8], dtype=np.int32)
        src_t, dst_t, cnt_t = _npu_plan(source=source, destination=destination, counts=counts, rows=1, topk=topk)
        ops = _ops(mapping)
        graph, _ = _capture(ops, host, hot, src_t, dst_t, cnt_t)
        # A live graph prevents arena release (would free streams/pinned buffers
        # that a later replay could still use).
        assert decode_host_task.release_all() == 0
        assert decode_host_task.quiesce() == 0  # drains DMA streams, reports in-flight callbacks
        graph.replay()
        torch.npu.synchronize()
        assert decode_host_task.quiesce() == 0
        assert torch.equal(raw, _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0))
        # Destroying the graph retires payloads; release is still safe only after
        # the device is synchronized and no graph is live.
        torch.npu.synchronize()
        graph.reset()
        torch.npu.synchronize()
        assert decode_host_task.release_all() == 1
        stats = decode_host_task.stats()
        assert stats["graphs_live"] == 0 and stats["arenas"] == 0 and stats["pinned_bytes"] == 0
        assert stats["in_flight"] == 0
        # Recapture after release: prepare rebuilds the arenas and the path works.
        assert decode_host_task.prepare(0, MAX_ROWS, MAX_TOPK) == 1
        raw2, hot2 = _slab(blocks, layer_offset)
        graph2, _ = _capture(ops, host, hot2, src_t, dst_t, cnt_t)
        graph2.replay()
        torch.npu.synchronize()
        assert torch.equal(raw2, _triton_golden(mapping, host, src_t, dst_t, cnt_t, blocks=blocks, layer_offset=0))
        torch.npu.synchronize()
        graph2.reset()
        torch.npu.synchronize()
    finally:
        mapping.close()


_ERROR_INJECT_SCRIPT = """
import sys
from types import SimpleNamespace
import torch, torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import override_forward_context
from vllm_ascend.hisparse import decode_host_task
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host

stage = int(sys.argv[1])
torch.npu.set_device(0)
assert decode_host_task.prepare(0, 1, 8) == 1
host = allocate_mapped_host((4, 656), torch.uint8)
mapping = host._hisparse_registration
raw = torch.full((2 * 335872 + 16,), 0x5A, dtype=torch.uint8, device="npu")
hot = torch.as_strided(raw, (2, 128, 656), (335872, 656, 1), 0)
source = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="npu")
destination = torch.tensor([[0, 1, 127, 128]], dtype=torch.int32, device="npu")
counts = torch.tensor([4], dtype=torch.int32, device="npu")
ops = HiSparseNPUOps(mapping, attention_block_stride=512, decode_host_task=True)
side = torch.Stream(device="npu:0")
graph = torch.npu.NPUGraph()
ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={"capturing": True})
with override_forward_context(ctx):
    with side:
        with torch.npu.graph(graph, stream=side):
            ops.hisparse_gather_compact(host, hot, source, destination, counts)
assert ops.decode_host_task_staged == 1, ops.decode_host_task_fallbacks
decode_host_task.debug_fail_stage(stage)
graph.replay()
torch.npu.synchronize()
print("UNREACHABLE: callback did not fail", flush=True)
sys.exit(0)
"""


@pytest.mark.parametrize(
    "stage,expected",
    [
        (1, "injected_host_read"),
        (2, "injected_build"),
        (3, "injected_pack"),
        (4, "injected_h2d"),
    ],
)
def test_replay_failure_is_fail_fast_in_subprocess(stage, expected):
    """Replay errors have no return channel: the worker must exit(1), not continue."""
    env = dict(os.environ)
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", "6,7")
    completed = subprocess.run(
        [sys.executable, "-u", "-c", _ERROR_INJECT_SCRIPT, str(stage)],
        capture_output=True,
        text=True,
        timeout=240,
        env=env,
    )
    assert completed.returncode == 1, f"stage {stage}: rc={completed.returncode} stderr={completed.stderr[-800:]}"
    assert f"[hisparse][hosttask] FATAL stage={expected}" in completed.stderr, completed.stderr[-800:]
    assert "UNREACHABLE" not in completed.stdout
