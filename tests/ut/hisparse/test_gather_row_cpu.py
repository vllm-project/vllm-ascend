# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU accuracy tests for the standalone gather_row library (host to host).

``libgather_row_cpu.so`` (csrc/attention/gather_row/native.cpp) exposes a plain C
ABI that Python loads through ctypes, so this test needs no NPU and no CANN. The
row walk it drives (gather_row_impl.h) is the same one the host-to-device path
stages; tests/e2e/nightly/single_node/ops/singlecard_ops/test_gather_row_h2d.py
checks that path on NPU.
"""

import numpy as np
import pytest
import torch

from vllm_ascend.hisparse.gather_row import gather_row

SENTINEL = 0x5A
ATTENTION_SENTINEL = -12345


def reference(host, source, destination, counts, mask, state, attention, hot, block, attention_block):
    """NumPy reference of the Triton gather_rows_kernel semantics."""
    rows, topk = source.shape
    hot_rows, row_bytes = hot.shape
    stride = block * row_bytes
    flat = hot.reshape(-1)
    for row in range(rows):
        padding = state is not None and state[row] < 0
        count = topk if counts is None else max(0, min(topk, int(counts[row])))
        for col in range(count):
            dst = int(destination[row, col])
            if attention is not None:
                attention[row, col] = -1 if (padding or dst < 0) else (dst // block) * attention_block + dst % block
            if padding:
                continue
            if mask is not None and mask[row, col] == 0:
                continue
            src = int(source[row, col])
            if src < 0 or dst < 0 or dst >= hot_rows:
                continue
            offset = (dst // block) * stride + (dst % block) * row_bytes
            if src >= host.shape[0]:
                flat[offset : offset + row_bytes] = 0
            else:
                flat[offset : offset + row_bytes] = host[src]


def run_case(
    *,
    rows=32,
    topk=8,
    host_rows=64,
    row_bytes=512,
    block=8,
    attention_block=None,
    counts=None,
    mask=None,
    state=None,
    attention=False,
    threads=None,
    seed=5,
):
    hot_rows = max(rows * topk, 64)
    attention_block = block if attention_block is None else attention_block
    rng = np.random.default_rng(seed)

    host_np = rng.integers(0, 256, (host_rows, row_bytes), dtype=np.uint8)
    source_np = rng.integers(0, host_rows, (rows, topk), dtype=np.int32)
    destination_np = rng.permutation(hot_rows)[: rows * topk].reshape(rows, topk).astype(np.int32)
    counts_np = counts(rng) if callable(counts) else counts
    mask_np = mask(rng) if callable(mask) else mask
    state_np = state(rng) if callable(state) else state

    hot_ref = np.full((hot_rows, row_bytes), SENTINEL, dtype=np.uint8)
    attention_ref = np.full((rows, topk), ATTENTION_SENTINEL, dtype=np.int32) if attention else None
    reference(
        host_np, source_np, destination_np, counts_np, mask_np, state_np, attention_ref, hot_ref, block, attention_block
    )

    host = torch.from_numpy(host_np)
    hot = torch.full((hot_rows * row_bytes,), SENTINEL, dtype=torch.uint8)
    attention_t = torch.full((rows, topk), ATTENTION_SENTINEL, dtype=torch.int32) if attention else None

    def to_cpu(array):
        return None if array is None else torch.from_numpy(np.ascontiguousarray(array))

    out = gather_row(
        host,
        hot,
        to_cpu(source_np),
        to_cpu(destination_np),
        counts=to_cpu(counts_np),
        mask=to_cpu(None if mask_np is None else mask_np.astype(np.uint8)),
        state=to_cpu(state_np),
        attention=attention_t,
        host_rows=host_rows,
        hot_rows=hot_rows,
        row_bytes=row_bytes,
        hot_block=block,
        hot_stride_bytes=block * row_bytes,
        attention_block=attention_block,
        threads=threads,
    )
    assert out is hot, "the CPU path must return the hot cache for chaining"
    assert np.array_equal(hot.numpy(), hot_ref.reshape(-1)), "hot cache bytes differ from the reference"
    if attention:
        assert np.array_equal(attention_t.numpy(), attention_ref), "packed attention indices differ from the reference"
    return hot_ref, source_np, destination_np


@pytest.mark.parametrize("row_bytes, block", [(512, 8), (100, 3), (4096, 16), (16, 1)])
def test_compact_counts(row_bytes, block):
    run_case(row_bytes=row_bytes, block=block, counts=lambda rng: rng.integers(-1, 9, (32,), dtype=np.int32))


def test_compact_counts_with_attention():
    run_case(counts=lambda rng: rng.integers(0, 9, (32,), dtype=np.int32), attention=True, attention_block=16)


def test_mask_mode():
    run_case(mask=lambda rng: (rng.random((32, 8)) < 0.5).astype(np.int32))


def test_mask_mode_padding_rows_and_attention():
    run_case(
        mask=lambda rng: (rng.random((32, 8)) < 0.5).astype(np.int32),
        state=lambda rng: np.where(rng.random(32) < 0.3, -1, 2).astype(np.int32),
        attention=True,
        attention_block=32,
    )


def test_source_past_host_end_clears_destination():
    rng = np.random.default_rng(11)
    source = rng.integers(0, 64, (32, 8), dtype=np.int32)
    source[::2] = 512
    # run_case builds its own source; drive the clears through an explicit call.
    host = torch.zeros((64, 512), dtype=torch.uint8)
    hot = torch.full((64 * 8 * 512,), SENTINEL, dtype=torch.uint8)
    destination = torch.from_numpy(rng.permutation(512)[: 32 * 8].reshape(32, 8).astype(np.int32))
    gather_row(
        host,
        hot,
        torch.from_numpy(source),
        destination,
        counts=torch.full((32,), 8, dtype=torch.int32),
        host_rows=64,
        hot_rows=512,
        row_bytes=512,
        hot_block=8,
        hot_stride_bytes=8 * 512,
        attention_block=8,
    )
    written = hot.view(512, 512)[destination.reshape(-1).numpy()]
    assert np.all(written.numpy() == 0), "rows whose source is past the host cache must be cleared"


def test_destination_out_of_range_is_skipped_but_attention_is_written():
    rng = np.random.default_rng(3)
    hot_rows, rows, topk = 512, 32, 8
    destination = rng.permutation(hot_rows)[: rows * topk].reshape(rows, topk).astype(np.int32)
    destination[::3] = -1
    destination[1::3] = hot_rows + 7
    host = torch.zeros((64, 512), dtype=torch.uint8)
    hot = torch.full((hot_rows * 512,), SENTINEL, dtype=torch.uint8)
    source = torch.zeros((rows, topk), dtype=torch.int32)
    attention = torch.full((rows, topk), ATTENTION_SENTINEL, dtype=torch.int32)
    gather_row(
        host,
        hot,
        source,
        torch.from_numpy(destination),
        counts=torch.full((rows,), topk, dtype=torch.int32),
        attention=attention,
        host_rows=64,
        hot_rows=hot_rows,
        row_bytes=512,
        hot_block=8,
        hot_stride_bytes=8 * 512,
        attention_block=8,
    )
    attention_np = attention.numpy()
    # Only a negative destination is "invalid" for the attention write; a
    # destination past hot_rows still gets the packed index, exactly like the
    # Triton store that runs before the copy bound check.
    assert np.all(attention_np[destination < 0] == -1)
    valid = destination >= 0
    assert np.all(attention_np[valid] == (destination[valid] // 8 * 8 + destination[valid] % 8))


def test_empty_rows_is_a_noop():
    host = torch.zeros((8, 64), dtype=torch.uint8)
    hot = torch.full((64 * 64,), SENTINEL, dtype=torch.uint8)
    gather_row(
        host,
        hot,
        torch.zeros((0, 4), dtype=torch.int32),
        torch.zeros((0, 4), dtype=torch.int32),
        counts=torch.zeros((0,), dtype=torch.int32),
        host_rows=8,
        hot_rows=64,
        row_bytes=64,
        hot_block=8,
        hot_stride_bytes=8 * 64,
        attention_block=8,
    )
    assert np.all(hot.numpy() == SENTINEL), "a zero-row gather must not touch the cache"


def test_single_thread_and_pool_paths_agree():
    # Same inputs, serial and pooled: run_case asserts each output equals the
    # reference, so agreement is implied; the serial path must not regress.
    for threads in (1, 16):
        run_case(
            rows=512,
            topk=8,
            host_rows=256,
            row_bytes=512,
            counts=lambda rng: rng.integers(1, 9, (512,), dtype=np.int32),
            threads=threads,
        )


def test_invalid_thread_count_is_rejected():
    host = torch.zeros((8, 64), dtype=torch.uint8)
    hot = torch.zeros(8 * 64, dtype=torch.uint8)
    with pytest.raises(ValueError, match="threads must be a positive"):
        gather_row(
            host,
            hot,
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.int32),
            counts=torch.zeros((1,), dtype=torch.int32),
            host_rows=8,
            hot_rows=8,
            row_bytes=64,
            hot_block=8,
            hot_stride_bytes=8 * 64,
            threads=0,
        )


def test_layout_errors_are_reported():
    host = torch.zeros((8, 64), dtype=torch.uint8)
    hot = torch.zeros(8 * 64, dtype=torch.uint8)
    source = torch.zeros((2, 4), dtype=torch.int32)
    destination = torch.zeros((2, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="must cover one physical block"):
        gather_row(
            host,
            hot,
            source,
            destination,
            counts=torch.zeros((2,), dtype=torch.int32),
            host_rows=8,
            hot_rows=8,
            row_bytes=64,
            hot_block=8,
            hot_stride_bytes=8,
            attention_block=8,
        )


def test_overlapping_buffers_are_rejected():
    """Row copies use memcpy, so an in-place gather is rejected rather than undefined."""
    buffer = torch.zeros(16 * 64, dtype=torch.uint8)
    source = torch.zeros((1, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="must not overlap"):
        gather_row(
            buffer,
            buffer,
            source,
            source,
            host_rows=16,
            hot_rows=16,
            row_bytes=64,
            hot_block=8,
            hot_stride_bytes=8 * 64,
        )
