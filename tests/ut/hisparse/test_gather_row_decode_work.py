# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the decode HostTask work builder and HMA segmentation.

``gather_row_decode_work.h`` is compiled into the decode in-graph HostTask
library and into the test-only ``decode_work_api.cpp`` wrapper. These tests
drive its C entry points and compare against a direct NumPy/Python reference of
the Triton compact-counts semantics, including the real A2 HMA geometry
(row_bytes 656, hot_block 128, hot_stride 335,872 bytes = 4 dense blocks,
attention_block_stride 512) and layer byte offsets.
"""

import ctypes

import numpy as np
import pytest

# A2 L8 C8 geometry: 4 layers share one physical block so the hot stride is
# 4x the dense block and attention maps rows with block stride 512.
A2_ROW_BYTES = 656
A2_BLOCK = 128
A2_HOT_STRIDE = 4 * A2_BLOCK * A2_ROW_BYTES  # 335,872 bytes
A2_ATTENTION_BLOCK_STRIDE = A2_HOT_STRIDE // A2_ROW_BYTES  # 512 rows

CLEAR = 0xFFFFFFFF


def u64(value):
    return int(value) & 0xFFFFFFFFFFFFFFFF


@pytest.fixture(scope="module")
def lib(decode_work_library_path):
    handle = ctypes.CDLL(str(decode_work_library_path))
    ptr, i64 = ctypes.c_void_p, ctypes.c_int64
    lib = handle
    lib.gather_row_decode_work.argtypes = [ptr, ptr, ptr] + [i64] * 8 + [ptr, i64, ptr, ptr, i64, ptr]
    lib.gather_row_decode_work.restype = ctypes.c_int
    lib.gather_row_decode_pack.argtypes = [ptr, i64, ptr, ptr, i64, i64, i64, i64, i64, i64]
    lib.gather_row_decode_pack.restype = ctypes.c_int
    lib.gather_row_decode_pack_coalesced.argtypes = [ptr, i64, ptr, ptr, i64, i64, i64, i64, i64, i64]
    lib.gather_row_decode_pack_coalesced.restype = ctypes.c_int
    lib.gather_row_last_error.argtypes = []
    lib.gather_row_last_error.restype = ctypes.c_char_p
    return lib


def _last_error(lib) -> str:
    message = lib.gather_row_last_error()
    return message.decode() if message else ""


def slot_offset(slot, block, stride, row_bytes):
    return (slot // block) * stride + (slot % block) * row_bytes


def required_hot_bytes(hot_rows, block, stride, row_bytes):
    last = hot_rows - 1
    return (last // block) * stride + (last % block + 1) * row_bytes


def decode_work(
    lib,
    source,
    destination,
    counts,
    rows,
    topk,
    host_rows,
    hot_rows,
    block,
    stride,
    row_bytes,
    max_piece_slots,
    pair_capacity=None,
    segment_capacity=None,
):
    source = np.ascontiguousarray(source, dtype=np.int32)
    destination = np.ascontiguousarray(destination, dtype=np.int32)
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    pair_capacity = rows * topk if pair_capacity is None else pair_capacity
    segment_capacity = max(1, rows * topk) if segment_capacity is None else segment_capacity
    pairs = np.zeros(max(1, pair_capacity), dtype=np.int64)
    segments = np.zeros(max(4, 4 * segment_capacity), dtype=np.int64)
    pair_count = ctypes.c_int64()
    segment_count = ctypes.c_int64()
    rc = lib.gather_row_decode_work(
        source.ctypes.data,
        destination.ctypes.data,
        counts.ctypes.data,
        rows,
        topk,
        host_rows,
        hot_rows,
        block,
        stride,
        row_bytes,
        max_piece_slots,
        pairs.ctypes.data,
        pair_capacity,
        ctypes.byref(pair_count),
        segments.ctypes.data,
        segment_capacity,
        ctypes.byref(segment_count),
    )
    pair_list = pairs[: pair_count.value].copy()
    segment_list = segments[: 4 * segment_count.value].reshape(-1, 4).copy()
    return rc, pair_list, segment_list


def pack_segment(
    lib,
    host,
    host_rows,
    pairs,
    segment,
    row_bytes,
    staging_bytes=None,
    symbol="gather_row_decode_pack",
):
    begin, slots, pair_begin, pair_end = (int(value) for value in segment)
    size = slots * row_bytes
    staging = np.zeros(max(1, size if staging_bytes is None else staging_bytes), dtype=np.uint8)
    rc = getattr(lib, symbol)(
        staging.ctypes.data,
        len(staging),
        host.ctypes.data,
        pairs.ctypes.data,
        pair_begin,
        pair_end,
        begin,
        slots,
        host_rows,
        row_bytes,
    )
    return rc, staging


def reference_pairs(source, destination, counts, rows, topk, host_rows, hot_rows):
    """Triton compact-counts semantics, stable-sorted by destination slot."""
    source = np.asarray(source).reshape(-1)
    destination = np.asarray(destination).reshape(-1)
    counts = np.asarray(counts).reshape(-1)
    pairs = []
    for row in range(rows):
        requested = int(counts[row])
        limit = 0 if requested < 0 else min(requested, topk)
        base = row * topk
        for col in range(limit):
            src = int(source[base + col])
            dst = int(destination[base + col])
            if src < 0 or dst < 0 or dst >= hot_rows:
                continue
            src_word = CLEAR if src >= host_rows else src
            pairs.append((src_word << 32) | dst)
    pairs.sort(key=lambda pair: pair & 0xFFFFFFFF)
    return pairs


def reference_segments(pairs, block, stride, row_bytes, max_piece_slots):
    segments = []
    index = 0
    total = len(pairs)
    while index < total:
        begin = pairs[index] & 0xFFFFFFFF
        previous = begin
        slots = 1
        cursor = index
        while cursor < total and (pairs[cursor] & 0xFFFFFFFF) == begin:
            cursor += 1
        while cursor < total:
            next_slot = pairs[cursor] & 0xFFFFFFFF
            if next_slot != previous + 1:
                break
            if slot_offset(next_slot, block, stride, row_bytes) != (
                slot_offset(previous, block, stride, row_bytes) + row_bytes
            ):
                break
            if slots >= max_piece_slots:
                break
            next_cursor = cursor
            while next_cursor < total and (pairs[next_cursor] & 0xFFFFFFFF) == next_slot:
                next_cursor += 1
            previous = next_slot
            slots += 1
            cursor = next_cursor
        segments.append((begin, slots, index, cursor))
        index = cursor
    return segments


def expected_slab(
    source,
    destination,
    counts,
    rows,
    topk,
    host_rows,
    hot_rows,
    block,
    stride,
    row_bytes,
    host,
    layer_offset,
    slab_size,
):
    """Direct last-write-wins cache bytes; independent of the segment walk."""
    source = np.asarray(source).reshape(-1)
    destination = np.asarray(destination).reshape(-1)
    counts = np.asarray(counts).reshape(-1)
    host = np.asarray(host, dtype=np.uint8).reshape(-1)
    slab = bytearray([0xA5]) * slab_size
    zeros = b"\x00" * row_bytes
    for row in range(rows):
        requested = int(counts[row])
        limit = 0 if requested < 0 else min(requested, topk)
        base = row * topk
        for col in range(limit):
            src = int(source[base + col])
            dst = int(destination[base + col])
            if src < 0 or dst < 0 or dst >= hot_rows:
                continue
            offset = layer_offset + slot_offset(dst, block, stride, row_bytes)
            if src >= host_rows:
                slab[offset : offset + row_bytes] = zeros
            else:
                slab[offset : offset + row_bytes] = host[src * row_bytes : (src + 1) * row_bytes].tobytes()
    return bytes(slab)


def run_case(
    lib,
    *,
    source,
    destination,
    counts,
    rows,
    topk,
    host_rows,
    hot_rows,
    block,
    stride,
    row_bytes,
    host,
    layer_offset=0,
    max_piece_slots=None,
    slab_size=None,
    pack_symbol="gather_row_decode_pack",
):
    max_piece_slots = row_bytes * 400 if max_piece_slots is None else max_piece_slots
    if slab_size is None:
        slab_size = layer_offset + required_hot_bytes(hot_rows, block, stride, row_bytes)
    rc, pairs, segments = decode_work(
        lib, source, destination, counts, rows, topk, host_rows, hot_rows, block, stride, row_bytes, max_piece_slots
    )
    assert rc == 0, _last_error(lib)
    host = np.ascontiguousarray(host, dtype=np.uint8).reshape(host_rows, row_bytes)
    slab = bytearray([0xA5]) * slab_size
    actual = bytearray(slab)
    for segment in segments:
        begin, slots = int(segment[0]), int(segment[1])
        pack_rc, staging = pack_segment(lib, host, host_rows, pairs, segment, row_bytes, symbol=pack_symbol)
        assert pack_rc == 0, _last_error(lib)
        offset = layer_offset + slot_offset(begin, block, stride, row_bytes)
        actual[offset : offset + slots * row_bytes] = staging[: slots * row_bytes].tobytes()
    expected = expected_slab(
        source,
        destination,
        counts,
        rows,
        topk,
        host_rows,
        hot_rows,
        block,
        stride,
        row_bytes,
        host,
        layer_offset,
        slab_size,
    )
    expected_pairs = reference_pairs(source, destination, counts, rows, topk, host_rows, hot_rows)
    expected_segments = reference_segments(expected_pairs, block, stride, row_bytes, max_piece_slots)
    assert [u64(value) for value in pairs.tolist()] == expected_pairs
    assert [tuple(int(x) for x in segment) for segment in segments] == expected_segments
    assert bytes(actual) == expected
    return pairs, segments, bytes(actual), expected_segments


def make_host(host_rows, row_bytes, seed=3):
    generator = np.random.default_rng(seed)
    return generator.integers(0, 256, size=(host_rows, row_bytes), dtype=np.uint8)


def test_attention_mapping_matches_slot_bytes_for_a2_geometry():
    """attention_block_stride=512 is only a proof: physical bytes at SlotBytesAt."""
    for slot in list(range(0, 260)) + [2_667_647]:
        flat_row = (slot // A2_BLOCK) * A2_ATTENTION_BLOCK_STRIDE + (slot % A2_BLOCK)
        assert slot_offset(slot, A2_BLOCK, A2_HOT_STRIDE, A2_ROW_BYTES) == flat_row * A2_ROW_BYTES
    assert A2_HOT_STRIDE == A2_ATTENTION_BLOCK_STRIDE * A2_ROW_BYTES
    assert required_hot_bytes(2_667_648, A2_BLOCK, A2_HOT_STRIDE, A2_ROW_BYTES) == (
        20_840 * A2_HOT_STRIDE + 128 * A2_ROW_BYTES
    )


def test_cross_block_segment_never_overwrites_the_gap(lib):
    """slots 127 and 128 meet at a padded block boundary: two 656-byte DMAs."""
    rows, topk, host_rows, hot_rows = 1, 4, 8, 256
    source = np.array([[1, 2, 3, 4]], dtype=np.int32)
    destination = np.array([[127, 128, 127, 128]], dtype=np.int32)
    counts = np.array([2], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES)
    _, segments, _, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
        host=host,
    )
    assert [tuple(int(x) for x in seg) for seg in segments] == [(127, 1, 0, 1), (128, 1, 1, 2)]


def test_a2_hma_long_run_and_layer_offset(lib):
    """A run crossing block 0/1 splits at slot 128 and respects the layer offset."""
    rows, topk, host_rows, hot_rows = 1, 136, 64, 2 * A2_BLOCK
    source = np.arange(136, dtype=np.int32).reshape(1, 136) % host_rows
    destination = np.arange(136, dtype=np.int32).reshape(1, 136)
    counts = np.array([136], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES)
    layer_offset = 83968  # second layer of a 4-layer group
    _, segments, actual, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
        host=host,
        layer_offset=layer_offset,
    )
    assert [tuple(int(x) for x in seg) for seg in segments] == [(0, 128, 0, 128), (128, 8, 128, 136)]
    # The gap between layer1's block0 region and its block1 region stays 0xA5.
    layer_block0_end = layer_offset + A2_BLOCK * A2_ROW_BYTES
    next_block_start = layer_offset + A2_HOT_STRIDE
    assert actual[layer_block0_end:next_block_start] == b"\xa5" * (next_block_start - layer_block0_end)


def test_dense_layout_merges_slots_across_block_boundary(lib):
    """Without padding, contiguous slots merge even across a physical block."""
    block, row_bytes, host_rows = 8, 32, 4
    stride = block * row_bytes
    hot_rows = 32
    rows, topk = 2, 16
    source = (np.arange(rows * topk, dtype=np.int32) % host_rows).reshape(rows, topk)
    destination = np.arange(rows * topk, dtype=np.int32).reshape(rows, topk)
    counts = np.array([16, 16], dtype=np.int32)
    host = make_host(host_rows, row_bytes)
    _, segments, _, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
    )
    assert [tuple(int(x) for x in seg) for seg in segments] == [(0, 32, 0, 32)]


def test_scattered_plan_has_no_run_limit(lib):
    """200 isolated slots produce 200 segments; there is no 32/64/128 limit."""
    block, row_bytes, host_rows = 256, 16, 4
    stride = 4 * block * row_bytes
    hot_rows = 2 * block
    slots = np.arange(0, 400, 2, dtype=np.int32)
    rows, topk = 1, slots.size
    source = (np.arange(topk, dtype=np.int32) % host_rows).reshape(rows, topk)
    destination = slots.reshape(rows, topk)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, row_bytes)
    _, segments, _, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
    )
    assert len(segments) == 200
    assert all(int(seg[1]) == 1 for seg in segments)


def test_counts_clamp_stale_negative_clear_and_duplicate_destinations(lib):
    """Triton compact semantics: clamp counts, ignore stale columns, skip invalid,
    clear source >= host_rows, last plan entry wins on duplicate destinations."""
    block, row_bytes, host_rows, hot_rows = 8, 16, 6, 64
    stride = 2 * block * row_bytes
    topk = 8
    rows = 4
    source = np.full((rows, topk), 999, dtype=np.int32)  # stale columns hold garbage
    destination = np.full((rows, topk), -999, dtype=np.int32)
    counts = np.array([3, -2, 12, 5], dtype=np.int32)
    # row 0: src 0..2, dst 1,3,1 -> duplicate dst 1, last wins
    source[0, :3] = [0, 1, 2]
    destination[0, :3] = [1, 3, 1]
    # row 1: count < 0 -> nothing read even though columns are garbage
    # row 2: clamped to topk=8; mix of negative src, out-of-range dst, clear, valid
    source[2, :8] = [-1, 4, 5, 9, 7, 2, 3, 0]
    destination[2, :8] = [10, 11, 12, 64, 14, 15, 16, 17]
    # row 3: count 5, duplicate destination 20 (last wins), then valid 21
    source[3, :5] = [5, 1, 2, 3, 4]
    destination[3, :5] = [20, 20, 20, 21, 22]
    host = make_host(host_rows, row_bytes)
    pairs, _, _, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
    )
    # row 0: pairs (1,0),(3,1),(1,2) -> sorted stable by dst: 1->0, 1->2, 3->1
    # row 2: valid dst 11 (src 4), 12 (src 5), 14 (src >= host_rows -> clear),
    # 15 (src 2), 16 (src 3), 17 (src 0)
    # row 3: dst 20 -> src 5,1,2 (last 2 wins), dst 21 -> src 3, dst 22 -> src 4
    expected = [
        (0 << 32) | 1,
        (2 << 32) | 1,
        (1 << 32) | 3,
        (4 << 32) | 11,
        (5 << 32) | 12,
        (CLEAR << 32) | 14,
        (2 << 32) | 15,
        (3 << 32) | 16,
        (0 << 32) | 17,
        (5 << 32) | 20,
        (1 << 32) | 20,
        (2 << 32) | 20,
        (3 << 32) | 21,
        (4 << 32) | 22,
    ]
    assert [u64(value) for value in pairs.tolist()] == expected


def test_empty_plan_produces_no_segments(lib):
    rows, topk, host_rows, hot_rows = 2, 4, 4, 8
    source = np.zeros((rows, topk), dtype=np.int32)
    destination = np.zeros((rows, topk), dtype=np.int32)
    counts = np.zeros(rows, dtype=np.int32)
    rc, pairs, segments = decode_work(
        lib, source, destination, counts, rows, topk, host_rows, hot_rows, 8, 8 * 16, 16, 100
    )
    assert rc == 0
    assert pairs.size == 0
    assert segments.size == 0


def test_non_power_of_two_block_splits_at_address_gap(lib):
    """BlockShift returns -1 for non-power-of-two blocks; slot math still splits."""
    for block in (3, 96):
        row_bytes = 16
        stride = 2 * block * row_bytes
        hot_rows = 2 * block
        rows, topk, host_rows = 1, block + 2, 4
        source = (np.arange(topk, dtype=np.int32) % host_rows).reshape(1, topk)
        destination = np.arange(topk, dtype=np.int32).reshape(1, topk)
        counts = np.array([topk], dtype=np.int32)
        host = make_host(host_rows, row_bytes)
        _, segments, _, _ = run_case(
            lib,
            source=source,
            destination=destination,
            counts=counts,
            rows=rows,
            topk=topk,
            host_rows=host_rows,
            hot_rows=hot_rows,
            block=block,
            stride=stride,
            row_bytes=row_bytes,
            host=host,
        )
        assert [int(seg[1]) for seg in segments] == [block, 2]


def test_staging_piece_limit_splits_inside_one_block(lib):
    """A block larger than the 256 KiB staging slot is split at max_piece_slots."""
    row_bytes = 656
    block = 512
    stride = block * row_bytes
    hot_rows = block
    max_piece_slots = (256 * 1024) // row_bytes  # 399
    assert max_piece_slots == 399
    rows, topk, host_rows = 1, 411, 4
    source = (np.arange(topk, dtype=np.int32) % host_rows).reshape(1, topk)
    destination = np.arange(topk, dtype=np.int32).reshape(1, topk)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, row_bytes)
    _, segments, _, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
        max_piece_slots=max_piece_slots,
    )
    assert [tuple(int(x) for x in seg) for seg in segments] == [(0, 399, 0, 399), (399, 12, 399, 411)]


def test_slice_offset_plan_and_guard_sentinels(lib):
    """Plan slices with offset > 0: only the captured slice is read."""
    rows, topk, host_rows, hot_rows = 2, 4, 4, 32
    block, row_bytes = 8, 16
    stride = block * row_bytes
    full_source = np.full((8, topk), -5, dtype=np.int32)
    full_destination = np.full((8, topk), 7, dtype=np.int32)
    full_counts = np.array([9, 9, 2, 2, 9, 9], dtype=np.int32)
    full_source[2:4] = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int32)
    full_destination[2:4] = np.array([[4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.int32)
    source = full_source[2:4]
    destination = full_destination[2:4]
    counts = full_counts[2:4]
    host = make_host(host_rows, row_bytes)
    assert source.ctypes.data > full_source.ctypes.data
    assert counts.ctypes.data > full_counts.ctypes.data
    run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
    )


def test_pair_capacity_boundary_and_rejections(lib):
    rows, topk, host_rows, hot_rows = 4, 4, 4, 32
    source = (np.arange(rows * topk, dtype=np.int32) % host_rows).reshape(rows, topk)
    # Every slot is isolated (even destinations) so segment_capacity=1 is too small.
    destination = (2 * np.arange(rows * topk, dtype=np.int32)).reshape(rows, topk)
    counts = np.full(rows, topk, dtype=np.int32)
    rc, pairs, _ = decode_work(
        lib, source, destination, counts, rows, topk, host_rows, hot_rows, 8, 8 * 16, 16, 100, pair_capacity=16
    )
    assert rc == 0 and pairs.size == 16
    rc, _, _ = decode_work(
        lib, source, destination, counts, rows, topk, host_rows, hot_rows, 8, 8 * 16, 16, 100, pair_capacity=15
    )
    assert rc == -2
    assert "pair capacity" in _last_error(lib)
    # Segment capacity too small.
    rc, _, _ = decode_work(
        lib,
        source,
        destination,
        counts,
        rows,
        topk,
        host_rows,
        hot_rows,
        8,
        8 * 16,
        16,
        100,
        segment_capacity=1,
    )
    assert rc == -3
    assert "segment capacity" in _last_error(lib)


def test_pack_rejects_short_staging_and_bad_pair_ranges(lib):
    row_bytes, host_rows = 16, 4
    host = make_host(host_rows, row_bytes)
    pairs = np.array([(0 << 32) | 5, (1 << 32) | 7], dtype=np.int64)
    staging = np.zeros(32, dtype=np.uint8)
    rc = lib.gather_row_decode_pack(
        staging.ctypes.data, len(staging), host.ctypes.data, pairs.ctypes.data, 0, 2, 5, 2, host_rows, row_bytes
    )
    assert rc == -1  # pair slot 7 is outside [5, 7)
    pairs = np.array([(0 << 32) | 5, (1 << 32) | 6], dtype=np.int64)
    rc = lib.gather_row_decode_pack(
        staging.ctypes.data, 16, host.ctypes.data, pairs.ctypes.data, 0, 2, 5, 2, host_rows, row_bytes
    )
    assert rc == -1  # staging short
    pairs = np.array([(0 << 32) | 6, (1 << 32) | 5], dtype=np.int64)
    rc = lib.gather_row_decode_pack(
        staging.ctypes.data, len(staging), host.ctypes.data, pairs.ctypes.data, 0, 2, 5, 2, host_rows, row_bytes
    )
    assert rc == -1  # pairs must be slot-sorted
    pairs = np.array([(7 << 32) | 5], dtype=np.int64)
    rc = lib.gather_row_decode_pack(
        staging.ctypes.data, len(staging), host.ctypes.data, pairs.ctypes.data, 0, 1, 5, 2, host_rows, row_bytes
    )
    assert rc == -1  # source >= host_rows must already be encoded as a clear row


def test_clear_rows_zero_the_destination(lib):
    block, row_bytes, host_rows, hot_rows = 8, 16, 2, 16
    stride = block * row_bytes
    source = np.array([[0, 5, -1, 1]], dtype=np.int32)
    destination = np.array([[3, 4, 5, 6]], dtype=np.int32)
    counts = np.array([4], dtype=np.int32)
    host = make_host(host_rows, row_bytes, seed=9)
    _, _, actual, _ = run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=1,
        topk=4,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        host=host,
    )
    # dst 4 was cleared (src 5 >= host_rows 2); dst 5 was skipped (src < 0).
    offset = slot_offset(5, block, stride, row_bytes)
    assert actual[offset : offset + row_bytes] == b"\xa5" * row_bytes
    pool = np.frombuffer(actual, dtype=np.uint8)
    cleared_offset = slot_offset(4, block, stride, row_bytes)
    assert not pool[cleared_offset : cleared_offset + row_bytes].any()
    for dst, src in ((3, 0), (6, 1)):
        offset = slot_offset(dst, block, stride, row_bytes)
        assert actual[offset : offset + row_bytes] == host[src].tobytes()


# -- Production coalesced pack (gather_row_decode_pack_coalesced) ------------
#
# decode_host_task.cpp calls PackSegmentPairsCoalesced, not PackSegmentPairs.
# These differential tests drive the add-only CPU export from decode_work_api.cpp and
# require it to agree with PackSegmentPairs and with an independent reference on
# the real shapes (dense 128+2, steady 14-segment, >64-pair radix, duplicates,
# clears, block gaps, guarded staging bytes, invalid arguments).


def decode_plan(
    lib,
    *,
    source,
    destination,
    counts,
    rows,
    topk,
    host_rows,
    hot_rows,
    block,
    stride,
    row_bytes,
    max_piece_slots=None,
    segment_capacity=None,
):
    """Run the work builder and return (pairs, segments) for pack comparisons."""
    max_piece_slots = row_bytes * 400 if max_piece_slots is None else max_piece_slots
    rc, pairs, segments = decode_work(
        lib,
        source,
        destination,
        counts,
        rows,
        topk,
        host_rows,
        hot_rows,
        block,
        stride,
        row_bytes,
        max_piece_slots,
        segment_capacity=segment_capacity,
    )
    assert rc == 0, _last_error(lib)
    return pairs, segments


def reference_pack_segment(host, host_rows, pairs, segment, row_bytes):
    """Independent per-pair reference: duplicates last-wins, clears zero rows."""
    host_rows_view = np.ascontiguousarray(host, dtype=np.uint8).reshape(host_rows, row_bytes)
    begin, slots, pair_begin, pair_end = (int(value) for value in segment)
    expected = bytearray(slots * row_bytes)
    zeros = b"\x00" * row_bytes
    for index in range(pair_begin, pair_end):
        pair = u64(pairs[index])
        slot = pair & 0xFFFFFFFF
        source_word = pair >> 32
        offset = (slot - begin) * row_bytes
        if source_word == CLEAR:
            expected[offset : offset + row_bytes] = zeros
        else:
            expected[offset : offset + row_bytes] = host_rows_view[source_word].tobytes()
    return bytes(expected)


def pack_buffered(lib, symbol, host, host_rows, pairs, segment, row_bytes, *, staging_bytes=None, prefix=32, suffix=64):
    """Call one pack symbol with 0xA5 guard bytes around and after the span."""
    begin, slots, pair_begin, pair_end = (int(value) for value in segment)
    span = slots * row_bytes
    staging_bytes = span if staging_bytes is None else staging_bytes
    capacity = max(span, staging_bytes, 0)
    buffer = np.full(prefix + capacity + suffix, 0xA5, dtype=np.uint8)
    base = buffer.ctypes.data + prefix
    rc = getattr(lib, symbol)(
        base,
        staging_bytes,
        host.ctypes.data,
        pairs.ctypes.data,
        pair_begin,
        pair_end,
        begin,
        slots,
        host_rows,
        row_bytes,
    )
    prefix_ok = bytes(buffer[:prefix]) == b"\xa5" * prefix
    suffix_ok = bytes(buffer[prefix + staging_bytes :]) == b"\xa5" * suffix
    return rc, bytes(buffer[prefix : prefix + span]), prefix_ok and suffix_ok


def assert_segments_match_reference(lib, host, host_rows, pairs, segments, row_bytes):
    """Every segment: coalesced == plain == reference; guard bytes untouched."""
    assert len(segments) > 0
    for segment in segments:
        plain_rc, plain, plain_guard = pack_buffered(
            lib, "gather_row_decode_pack", host, host_rows, pairs, segment, row_bytes
        )
        coalesced_rc, coalesced, coalesced_guard = pack_buffered(
            lib, "gather_row_decode_pack_coalesced", host, host_rows, pairs, segment, row_bytes
        )
        assert plain_rc == 0, _last_error(lib)
        assert coalesced_rc == 0, _last_error(lib)
        assert plain_guard and coalesced_guard
        reference = reference_pack_segment(host, host_rows, pairs, segment, row_bytes)
        assert plain == coalesced == reference


def test_coalesced_pack_matches_plain_and_reference_for_dense_128_plus_2(lib):
    """dense/fresh shape: 130 random-source pairs, split 128 + 2 by the block gap."""
    rows, topk, host_rows, hot_rows = 1, 130, 512, 2 * A2_BLOCK
    generator = np.random.default_rng(11)
    source = generator.integers(0, host_rows, size=(rows, topk), dtype=np.int32)
    destination = np.arange(topk, dtype=np.int32).reshape(rows, topk)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
    )
    assert [tuple(int(value) for value in segment) for segment in segments] == [
        (0, 128, 0, 128),
        (128, 2, 128, 130),
    ]
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, A2_ROW_BYTES)
    # The production pack driven end to end through run_case must land the same
    # slab bytes as the direct last-write-wins reference.
    run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
        host=host,
        pack_symbol="gather_row_decode_pack_coalesced",
    )


def test_coalesced_pack_matches_plain_and_reference_for_steady_14_segments(lib):
    """steady shape: 35 pairs, 7x2 + 7x3 slots in 14 distinct 128-slot blocks."""
    rows, topk, host_rows, hot_rows = 1, 35, 1024, 64 * A2_BLOCK
    generator = np.random.default_rng(7)
    block_ids = generator.permutation(64)[:14]
    sizes = np.array([2] * 7 + [3] * 7, dtype=np.int32)
    generator.shuffle(sizes)
    parts = []
    for block, size in zip(block_ids, sizes):
        offset = int(generator.integers(0, A2_BLOCK - int(size) + 1))
        start = int(block) * A2_BLOCK + offset
        parts.append(np.arange(start, start + int(size), dtype=np.int32))
    destination = np.concatenate(parts).reshape(rows, topk)
    source = generator.integers(0, host_rows, size=(rows, topk), dtype=np.int32)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES, seed=13)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
    )
    assert len(segments) == 14
    assert sorted(int(segment[1]) for segment in segments) == [2] * 7 + [3] * 7
    assert sum(int(segment[1]) for segment in segments) == 35
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, A2_ROW_BYTES)
    run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
        host=host,
        pack_symbol="gather_row_decode_pack_coalesced",
    )


def test_coalesced_pack_matches_plain_and_reference_for_radix_plan_above_64_pairs(lib):
    """>64 pairs takes the 4-pass radix sort path; 130 dense + 100 scattered."""
    # Dense 130 pairs (already > 64) on the A2 geometry.
    rows, topk, host_rows, hot_rows = 1, 130, 256, 2 * A2_BLOCK
    generator = np.random.default_rng(23)
    source = generator.integers(0, host_rows, size=(rows, topk), dtype=np.int32)
    destination = np.arange(topk, dtype=np.int32).reshape(rows, topk)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES, seed=23)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
    )
    assert len(pairs) == 130 and len(segments) == 2
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, A2_ROW_BYTES)

    # Scattered 100 pairs over 8 blocks also takes the radix path.
    rows, topk, host_rows, hot_rows = 1, 100, 512, 8 * A2_BLOCK
    slots = generator.choice(hot_rows, size=topk, replace=False).astype(np.int32)
    source = generator.integers(0, host_rows, size=(rows, topk), dtype=np.int32)
    destination = slots.reshape(rows, topk)
    counts = np.array([topk], dtype=np.int32)
    host = make_host(host_rows, A2_ROW_BYTES, seed=29)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
    )
    assert len(pairs) == 100 and len(segments) <= 100
    assert sum(int(segment[1]) for segment in segments) == 100
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, A2_ROW_BYTES)
    run_case(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=rows,
        topk=topk,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=A2_BLOCK,
        stride=A2_HOT_STRIDE,
        row_bytes=A2_ROW_BYTES,
        host=host,
        pack_symbol="gather_row_decode_pack_coalesced",
    )


def test_coalesced_pack_duplicates_clears_and_runs(lib):
    """Duplicate destinations last-wins, clear rows zero, contiguous runs merge."""
    block, row_bytes, host_rows, hot_rows = 8, 16, 4, 16
    stride = block * row_bytes  # dense stride: slots 5..12 form one segment
    source = np.array([[1, 2, 0, 3, 7, 0, 1, 2, 5, 3, 4, 1]], dtype=np.int32)
    destination = np.array([[5, 6, 6, 7, 7, 8, 9, 10, 10, 11, 12, 12]], dtype=np.int32)
    counts = np.array([12], dtype=np.int32)
    host = make_host(host_rows, row_bytes, seed=31)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=1,
        topk=12,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        max_piece_slots=100,
    )
    assert [tuple(int(value) for value in segment) for segment in segments] == [(5, 8, 0, 12)]
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, row_bytes)
    _, staging, guard_ok = pack_buffered(
        lib, "gather_row_decode_pack_coalesced", host, host_rows, pairs, segments[0], row_bytes
    )
    assert guard_ok
    # dst 5: src 1; dst 6: last of src 2,0 -> 0; dst 7: last is clear (7>=4) -> 0;
    # dst 8: src 0; dst 9: src 1; dst 10: last is clear (5>=4) -> 0; dst 11: src 3;
    # dst 12: last of clear (4), src 1 -> 1.
    expected_rows = [
        host[1].tobytes(),
        host[0].tobytes(),
        b"\x00" * row_bytes,
        host[0].tobytes(),
        host[1].tobytes(),
        b"\x00" * row_bytes,
        host[3].tobytes(),
        host[1].tobytes(),
    ]
    assert staging == b"".join(expected_rows)

    # A clear row inside an otherwise address-contiguous run must flush the run
    # and zero only its slot; surrounding sources stay contiguous (coalesced
    # memcpy path) on both sides.
    source = np.array([[0, 4, 2, 3]], dtype=np.int32)  # src 4 >= host_rows: clear slot 1
    destination = np.array([[0, 1, 2, 3]], dtype=np.int32)
    counts = np.array([4], dtype=np.int32)
    pairs, segments = decode_plan(
        lib,
        source=source,
        destination=destination,
        counts=counts,
        rows=1,
        topk=4,
        host_rows=host_rows,
        hot_rows=hot_rows,
        block=block,
        stride=stride,
        row_bytes=row_bytes,
        max_piece_slots=100,
    )
    assert [tuple(int(value) for value in segment) for segment in segments] == [(0, 4, 0, 4)]
    assert_segments_match_reference(lib, host, host_rows, pairs, segments, row_bytes)
    _, staging, _ = pack_buffered(
        lib, "gather_row_decode_pack_coalesced", host, host_rows, pairs, segments[0], row_bytes
    )
    assert staging == host[0].tobytes() + b"\x00" * row_bytes + host[2].tobytes() + host[3].tobytes()


def test_coalesced_pack_guard_bytes_and_staging_span(lib):
    """Prefix/suffix guard bytes and staging beyond the segment span stay 0xA5."""
    block, row_bytes, host_rows, hot_rows = 8, 16, 4, 16
    stride = block * row_bytes
    host = make_host(host_rows, row_bytes, seed=37)
    pairs = np.array([(0 << 32) | 2, (1 << 32) | 3, (2 << 32) | 4], dtype=np.int64)
    segment = (2, 3, 0, 3)
    prefix, suffix, extra = 32, 64, 96
    span = 3 * row_bytes
    staging_bytes = span + extra
    expected = reference_pack_segment(host, host_rows, pairs, segment, row_bytes)
    for symbol in ("gather_row_decode_pack", "gather_row_decode_pack_coalesced"):
        buffer = np.full(prefix + staging_bytes + suffix, 0xA5, dtype=np.uint8)
        rc = getattr(lib, symbol)(
            buffer.ctypes.data + prefix,
            staging_bytes,
            host.ctypes.data,
            pairs.ctypes.data,
            0,
            3,
            2,
            3,
            host_rows,
            row_bytes,
        )
        assert rc == 0, _last_error(lib)
        assert bytes(buffer[:prefix]) == b"\xa5" * prefix
        assert bytes(buffer[prefix : prefix + span]) == expected
        assert bytes(buffer[prefix + span : prefix + staging_bytes]) == b"\xa5" * extra
        assert bytes(buffer[prefix + staging_bytes :]) == b"\xa5" * suffix


def test_coalesced_pack_invalid_argument_parity(lib):
    """Every rejected argument returns -1 with the same error on both pack paths."""
    row_bytes, host_rows = 16, 4
    host = make_host(host_rows, row_bytes, seed=41)
    valid_pairs = np.array([(0 << 32) | 0, (1 << 32) | 1], dtype=np.int64)

    def invoke(symbol, **overrides):
        pairs = overrides.pop("pairs", valid_pairs)
        buffer = np.full(128, 0xA5, dtype=np.uint8)
        staging_ptr = None if overrides.pop("null_staging", False) else buffer.ctypes.data
        host_ptr = None if overrides.pop("null_host", False) else host.ctypes.data
        pairs_ptr = None if overrides.pop("null_pairs", False) else pairs.ctypes.data
        rc = getattr(lib, symbol)(
            staging_ptr,
            overrides.pop("staging_bytes", 32),
            host_ptr,
            pairs_ptr,
            overrides.pop("pair_begin", 0),
            overrides.pop("pair_end", 2),
            overrides.pop("slot_begin", 0),
            overrides.pop("slot_count", 2),
            overrides.pop("host_rows", host_rows),
            overrides.pop("row_bytes", row_bytes),
        )
        assert not overrides, f"unused overrides: {overrides}"
        return rc, _last_error(lib), bytes(buffer) == b"\xa5" * 128

    cases = [
        ("null_staging", {"null_staging": True}),
        ("null_pairs", {"null_pairs": True}),
        ("null_host", {"null_host": True}),
        ("row_bytes_zero", {"row_bytes": 0}),
        ("row_bytes_negative", {"row_bytes": -1}),
        ("host_rows_zero", {"host_rows": 0}),
        ("host_rows_negative", {"host_rows": -1}),
        ("slot_begin_negative", {"slot_begin": -1}),
        ("slot_count_zero", {"slot_count": 0}),
        ("slot_count_negative", {"slot_count": -1}),
        ("pair_begin_negative", {"pair_begin": -1}),
        ("pair_end_before_begin", {"pair_begin": 1, "pair_end": 0}),
        # slot_count * row_bytes overflows int64.
        ("overflow_slot_bytes", {"pair_end": 0, "slot_count": 1 << 62, "row_bytes": 16}),
        # slot_begin + slot_count overflows int64 (row_bytes=1 passes the first check).
        ("overflow_slot_end", {"pair_end": 0, "slot_begin": 1, "slot_count": (1 << 63) - 1, "row_bytes": 1}),
        ("staging_short", {"staging_bytes": 31}),
        (
            "slot_outside_high",
            {"pairs": np.array([(0 << 32) | 2], dtype=np.int64), "pair_end": 1},
        ),
        (
            "slot_outside_low",
            {
                "pairs": np.array([(0 << 32) | 4], dtype=np.int64),
                "pair_end": 1,
                "slot_begin": 5,
                "slot_count": 2,
            },
        ),
        (
            "unsorted_slots",
            {"pairs": np.array([(0 << 32) | 1, (1 << 32) | 0], dtype=np.int64)},
        ),
        (
            "source_not_clear_encoded",
            {"pairs": np.array([(4 << 32) | 0], dtype=np.int64), "pair_end": 1, "slot_count": 1},
        ),
    ]
    for name, overrides in cases:
        plain_rc, plain_error, plain_unchanged = invoke("gather_row_decode_pack", **overrides)
        coal_rc, coal_error, coal_unchanged = invoke("gather_row_decode_pack_coalesced", **overrides)
        assert plain_rc == -1, name
        assert coal_rc == -1, name
        # Both functions validate each pair before copying it, so only an
        # out-of-order slot after a valid first pair can leave earlier rows
        # written before the -1; every other rejection must not touch staging.
        if name != "unsorted_slots":
            assert plain_unchanged and coal_unchanged, f"{name}: rejected pack wrote into staging"
        assert plain_error and plain_error == coal_error, f"{name}: {plain_error!r} vs {coal_error!r}"


def test_coalesced_pack_random_plans_vs_reference(lib):
    """Randomized plans (invalid columns, clears, duplicates, gaps) vs reference."""
    block, row_bytes, host_rows, hot_rows = 16, 16, 64, 256
    stride = 2 * block * row_bytes  # padded HMA stride: address gaps at block boundaries
    for seed in range(8):
        generator = np.random.default_rng(1000 + seed)
        rows = int(generator.integers(1, 4))
        topk = 32
        source = generator.integers(-3, host_rows + 3, size=(rows, topk), dtype=np.int32)
        destination = generator.integers(-2, hot_rows + 2, size=(rows, topk), dtype=np.int32)
        counts = generator.integers(-2, topk + 3, size=(rows,), dtype=np.int32)
        host = make_host(host_rows, row_bytes, seed=2000 + seed)
        pairs, segments = decode_plan(
            lib,
            source=source,
            destination=destination,
            counts=counts,
            rows=rows,
            topk=topk,
            host_rows=host_rows,
            hot_rows=hot_rows,
            block=block,
            stride=stride,
            row_bytes=row_bytes,
            max_piece_slots=100,
        )
        if pairs.size:
            assert_segments_match_reference(lib, host, host_rows, pairs, segments, row_bytes)
        else:
            assert segments.size == 0
        # End-to-end slab equality through the production pack.
        run_case(
            lib,
            source=source,
            destination=destination,
            counts=counts,
            rows=rows,
            topk=topk,
            host_rows=host_rows,
            hot_rows=hot_rows,
            block=block,
            stride=stride,
            row_bytes=row_bytes,
            host=host,
            max_piece_slots=100,
            pack_symbol="gather_row_decode_pack_coalesced",
        )
