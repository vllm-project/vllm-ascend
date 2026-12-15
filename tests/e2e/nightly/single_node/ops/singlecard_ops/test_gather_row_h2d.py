# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accuracy tests for the CPU-driven host-to-device gather (``gather_row_h2d``).

The implementation lives in ``csrc/attention/gather_row/native.cpp`` and is driven
from ``vllm_ascend/hisparse/gather_row.py``: the CPU walks the plan, packs one
hole-free destination run into a pinned staging buffer in hot-cache byte order
and one contiguous DMA lands it in the device hot cache.

Two properties are checked:

* accepted plans: the device hot cache and the packed attention indices are
  byte-identical to a NumPy reference of the Triton ``gather_rows_kernel``;
* rejected plans: exactly the plans the staged path cannot serve - more destination
  runs than the descriptor budget, or a padded block stride one DMA would move the
  wrong bytes with - raise ``GatherNotStaged``, so the caller keeps the Triton
  implementation.

The host cache here is ordinary pageable host memory: the CPU is the only reader,
so the device never needs a mapping of it. One test cross-checks a dense plan
against the Triton kernel itself.
"""

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.gather_row import GatherNotStaged, gather_row_h2d

pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")

ROW_BYTES = 512
HOT_BLOCK = 8
HOST_ROWS = 4096
SENTINEL = 0x5A
ATTENTION_SENTINEL = -12345


def _plan(
    rows,
    topk,
    *,
    mode="full",
    per_row=None,
    miss_frac=0.5,
    padding=None,
    bad_src=False,
    offset=0,
    scatter=False,
    seed=11,
):
    """Build a plan the way the HiSparse planner does.

    ``destination`` is -1 for every slot the walk will not copy, unless
    ``scatter`` is set (then every slot gets a destination of its own, which is
    the plan shape the staging path cannot serve).
    """
    rng = np.random.default_rng(seed)
    entries = rows * topk
    keep = np.zeros(entries, dtype=bool)
    counts = np.full((rows,), topk, dtype=np.int32)
    mask = np.ones(entries, dtype=np.uint8)
    state = None
    if mode == "counts":
        # ``per_row`` is a scalar for the uniform cases and a per-row list when the
        # rows must have different compact counts.
        counts[:] = np.broadcast_to(np.asarray(per_row, dtype=np.int32), (rows,))
        keep = (np.arange(topk)[None, :] < counts[:, None]).reshape(-1)
    elif mode == "mask":
        keep = rng.random(entries) < miss_frac
        mask = keep.astype(np.uint8)
        counts = None
    else:
        keep[:] = True
    if padding is not None:
        for row in range(rows):
            if padding[row] < 0:
                keep[row * topk : (row + 1) * topk] = False
        state = padding
    source = rng.integers(0, HOST_ROWS, (entries,), dtype=np.int32)
    if bad_src:
        drop = np.arange(0, entries, 97)
        source[drop] = -1
        keep[drop] = False
        source[np.arange(5, entries, 89)] = HOST_ROWS + 3
    if scatter:
        destination = rng.integers(0, entries, (entries,), dtype=np.int32)
    else:
        destination = np.full((entries,), -1, dtype=np.int32)
        destination[keep] = np.arange(offset, offset + int(keep.sum()), dtype=np.int32)
    return source.reshape(rows, topk), destination.reshape(rows, topk), counts, mask.reshape(rows, topk), state


def _reference(host, source, destination, counts, mask, state, block, attention_block, hot_rows, row_bytes):
    """NumPy reference of the Triton gather_rows_kernel semantics."""
    rows, topk = source.shape
    stride = block * row_bytes
    hot = np.full((hot_rows * row_bytes,), SENTINEL, dtype=np.uint8)
    attention = np.full((rows, topk), ATTENTION_SENTINEL, dtype=np.int32)
    for row in range(rows):
        padding = state is not None and state[row] < 0
        count = topk if counts is None else max(0, min(topk, int(counts[row])))
        if attention is not None and counts is not None:
            # A compact plan does not walk past counts[row]; the staged path resets
            # those columns to -1 instead of leaving a previous call's indices.
            attention[row, count:] = -1
        for col in range(count):
            dst = int(destination[row, col])
            attention[row, col] = (dst // block) * attention_block + dst % block if dst >= 0 else -1
            if padding:
                continue
            if mask is not None and mask[row, col] == 0:
                continue
            src = int(source[row, col])
            if src < 0 or dst < 0 or dst >= hot_rows:
                continue
            offset = (dst // block) * stride + (dst % block) * row_bytes
            if src >= host.shape[0]:
                hot[offset : offset + row_bytes] = 0
            else:
                hot[offset : offset + row_bytes] = host[src]
    return hot, attention


def _hot_bytes(hot_rows, block, row_bytes):
    stride = block * row_bytes
    return ((hot_rows - 1) // block) * stride + ((hot_rows - 1) % block + 1) * row_bytes


def _run(
    name,
    plan,
    *,
    block=HOT_BLOCK,
    attention=False,
    attention_block=None,
    stride_pad=0,
    expect_staged=True,
    chunk_bytes=None,
    offload=False,
):
    source, destination, counts, mask, state = plan
    rows, topk = source.shape
    attention_block = block if attention_block is None else attention_block
    valid = destination[destination >= 0]
    hot_rows = (int(valid.max()) + 1 if valid.size else 0) + block
    need = _hot_bytes(hot_rows, block, ROW_BYTES)
    stride = block * ROW_BYTES + stride_pad

    host_np = np.random.default_rng(seed=rows * 100 + topk).integers(0, 256, (HOST_ROWS, ROW_BYTES), dtype=np.uint8)
    host = torch.from_numpy(host_np)

    def to_device(array):
        return None if array is None else torch.from_numpy(np.ascontiguousarray(array)).npu()

    attention_out = (
        torch.full((rows, topk), ATTENTION_SENTINEL, dtype=torch.int32, device="npu") if attention else None
    )
    hot = torch.full((need,), SENTINEL, dtype=torch.uint8, device="npu")
    side = torch.npu.Stream() if offload else None
    try:
        gather_row_h2d(
            host,
            hot,
            to_device(source),
            to_device(destination),
            counts=to_device(counts),
            mask=to_device(mask),
            state=to_device(state),
            attention=attention_out,
            host_rows=HOST_ROWS,
            hot_rows=hot_rows,
            row_bytes=ROW_BYTES,
            hot_block=block,
            hot_stride_bytes=stride,
            attention_block=attention_block,
            chunk_bytes=chunk_bytes,
            stream=side,
        )
        if side is not None:
            # The transfer is not synchronised inside the call: the consumer has
            # to order itself against the stream the DMA was issued on.
            torch.npu.current_stream().wait_stream(side)
    except GatherNotStaged as exc:
        assert not expect_staged, f"{name}: unexpected fallback ({exc})"
        return
    assert expect_staged, f"{name}: staged a plan that one DMA cannot move"
    torch.npu.synchronize()

    expected_hot, expected_attention = _reference(
        host_np, source, destination, counts, mask, state, block, attention_block, hot_rows, ROW_BYTES
    )
    assert np.array_equal(hot.cpu().numpy(), expected_hot), f"{name}: hot cache bytes differ from the reference"
    if attention:
        assert np.array_equal(attention_out.cpu().numpy(), expected_attention), (
            f"{name}: packed attention indices differ from the reference"
        )


def test_full_copy():
    _run("full copy", _plan(32, 64))


def test_compact_counts():
    _run("counts=8/row", _plan(32, 64, mode="counts", per_row=8))


def test_compact_counts_with_attention():
    # Columns past counts[row] are never walked: they must read -1, not the packed
    # indices of a previous call.
    _run("counts=8/row + attention", _plan(32, 64, mode="counts", per_row=8), attention=True)


def test_compact_counts_mixed_with_attention():
    # Two calls of the same shape reuse the staged attention buffer. The second plan
    # gives the rows different compact counts, so every column a row does not walk must
    # read -1 rather than the packed indices the first call left behind.
    _run("mixed counts + attention (warm)", _plan(4, 64), attention=True)
    _run("mixed counts + attention", _plan(4, 64, mode="counts", per_row=[64, 8, 0, 32]), attention=True)


def test_nothing_to_copy():
    _run("counts=0", _plan(32, 64, mode="counts", per_row=0))


def test_mask_mode():
    _run("mask", _plan(32, 64, mode="mask", miss_frac=0.3))


def test_mask_all_miss_and_attention():
    # No cache bytes move, but the attention indices are still owned by the plan.
    _run("mask all miss", _plan(32, 64, mode="mask", miss_frac=0.0), attention=True)


def test_padding_rows():
    padding = np.array([-1 if index % 3 == 0 else 1 for index in range(32)], dtype=np.int32)
    _run("padding rows", _plan(32, 64, padding=padding), attention=True)


def test_attention_mask_mode():
    _run("attention", _plan(32, 64, mode="mask", miss_frac=0.5), attention=True)


def test_source_out_of_bounds_clears_destination():
    _run("src<0 and src>=host_rows", _plan(32, 64, bad_src=True))


def test_run_at_an_offset():
    _run("run at slot 8", _plan(32, 64, offset=8))


def test_non_power_of_two_block():
    _run("block=3", _plan(8, 8), block=3)


def test_partial_trailing_block():
    _run("copies not a multiple of the block", _plan(5, 8, mode="counts", per_row=3))


def test_large_top_k():
    _run("topk=1024", _plan(4, 1024))


def test_empty_plan_is_a_noop():
    hot = torch.full((HOT_BLOCK * ROW_BYTES,), SENTINEL, dtype=torch.uint8, device="npu")
    gather_row_h2d(
        torch.zeros((HOST_ROWS, ROW_BYTES), dtype=torch.uint8),
        hot,
        torch.zeros((0, 8), dtype=torch.int32, device="npu"),
        torch.zeros((0, 8), dtype=torch.int32, device="npu"),
        counts=torch.zeros((0,), dtype=torch.int32, device="npu"),
        host_rows=HOST_ROWS,
        hot_rows=HOT_BLOCK,
        row_bytes=ROW_BYTES,
        hot_block=HOT_BLOCK,
        hot_stride_bytes=HOT_BLOCK * ROW_BYTES,
    )
    assert torch.all(hot == SENTINEL), "a zero-row gather must not touch the cache"


def test_hole_in_the_run_splits_into_two_runs():
    # A missing slot in the middle of the plan is no longer fatal: the walk stages
    # the two runs on either side and each gets its own DMA.
    plan = list(_plan(32, 64))
    plan[1][5, 3] = -1
    _run("hole splits the plan", tuple(plan))


def test_masked_slot_inside_the_run_splits_into_two_runs():
    # One masked-out column in the middle of a fully addressed plan leaves two
    # runs; both get staged.
    source, destination, _, _, state = _plan(16, 8)
    destination = np.arange(destination.size, dtype=np.int32).reshape(destination.shape)
    mask = np.ones(destination.shape, dtype=np.uint8)
    mask[5, 3] = 0
    _run("masked slot splits the plan", (source, destination, None, mask, state))


def test_many_small_runs_are_staged():
    # 16 runs of 8 slots, each run separated from the next by 8 gap slots: the run
    # list, the chunk split and the per-run DMA all have to line up.
    source, destination, counts, mask, state = _plan(16, 8)
    flat = np.arange(destination.size, dtype=np.int32)
    destination = ((flat // 8) * 16 + (flat % 8)).reshape(destination.shape)
    _run("16 runs", (source, destination, counts, mask, state))


def test_too_many_runs_is_not_staged():
    # Every other slot: one run per copied row, far past the descriptor budget.
    source, destination, counts, mask, state = _plan(32, 64)
    destination = (np.arange(destination.size, dtype=np.int32) * 2).reshape(destination.shape)
    _run("too many runs", (source, destination, counts, mask, state), expect_staged=False)


def test_chunked_transfer_matches_the_reference():
    # 8.4 MB with a 64 KB chunk: the pack and the DMA interleave 128 times.
    _run("chunked", _plan(32, 64), chunk_bytes=64 * 1024)


def test_offload_stream_matches_the_reference():
    # The whole transfer runs on a side stream; the caller orders the consumer
    # against it instead of paying a synchronisation inside the call.
    _run("offload stream", _plan(32, 64), offload=True, attention=True)


def test_padded_block_stride_is_not_staged():
    _run("padded block stride", _plan(32, 64), stride_pad=1024, expect_staged=False)


def test_matches_triton_on_a_dense_plan():
    """Cross-check one dense plan against the production Triton kernel."""
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host
    from vllm_ascend.ops.triton.hisparse import gather_rows_kernel

    rows, topk = 32, 64
    source, destination, counts, _, _ = _plan(rows, topk)
    hot_rows = rows * topk + HOT_BLOCK
    need = _hot_bytes(hot_rows, HOT_BLOCK, ROW_BYTES)
    host = allocate_mapped_host((HOST_ROWS, ROW_BYTES), torch.uint8)
    host.fill_(7)

    source_d = torch.from_numpy(source).npu()
    destination_d = torch.from_numpy(destination).npu()
    counts_d = torch.from_numpy(counts).npu()
    staged = torch.zeros(need, dtype=torch.uint8, device="npu")
    triton = torch.zeros(need, dtype=torch.uint8, device="npu")
    try:
        gather_row_h2d(
            host,
            staged,
            source_d,
            destination_d,
            counts=counts_d,
            host_rows=HOST_ROWS,
            hot_rows=hot_rows,
            row_bytes=ROW_BYTES,
            hot_block=HOT_BLOCK,
            hot_stride_bytes=HOT_BLOCK * ROW_BYTES,
        )
        columns = min(topk, 128)
        gather_rows_kernel[(columns, rows)](
            host._hisparse_registration.address_of(host),
            triton,
            source_d,
            destination_d,
            counts_d,
            source_d,
            source_d,
            source_d,
            HOST_ROWS=HOST_ROWS,
            HOT_ROWS=hot_rows,
            ROW_BYTES=ROW_BYTES,
            HOT_BLOCK=HOT_BLOCK,
            HOT_STRIDE_BYTES=HOT_BLOCK * ROW_BYTES,
            TOP_K=topk,
            ATTENTION_BLOCK=HOT_BLOCK,
            HAS_ATTENTION=False,
            HAS_STATE=False,
            BLOCK=ROW_BYTES,
            PARALLEL_COLUMNS=columns,
            multibuffer=False,
        )
        torch.npu.synchronize()
        assert torch.equal(staged, triton), "the staged DMA and the Triton kernel disagree on a dense plan"
    finally:
        host._hisparse_registration.close()
