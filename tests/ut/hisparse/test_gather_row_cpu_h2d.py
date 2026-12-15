# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the host-to-device path of libgather_row_cpu.so.

``gather_row_stage_work`` decides whether a plan's destinations are one hole-free
run, and ``gather_row_stage`` packs that run into a host buffer in hot-cache byte
order. Together they are the CPU-driven host-to-device path: the run is packed on
the host and moved with a single DMA (``gather_row_h2d`` in gather_row.py, which
needs an NPU and is covered by the nightly E2E test).

The invariants pinned down here:

* for any plan the planner accepts, packing the run and blitting it into the cache
  is byte-identical to the in-place gather;
* for any plan it rejects, the run really does leave a slot unwritten (a DMA there
  would overwrite a live row);
* the attention indices are the same with and without a run, including the
  attention-only pass (``stage_rows == 0``) that a plan with no run still needs.

``gather_row_h2d`` itself is only exercised as far as its argument checks, which
need no NPU.
"""

import ctypes

import numpy as np
import pytest
import torch

from vllm_ascend.hisparse import gather_row as gather_row_module

def _library():
    """The raw C handle: the stage/probe entry points have no Python wrapper."""
    return gather_row_module._native_library()


def _slot_offset(slot, block, stride, row_bytes):
    return (slot // block) * stride + (slot % block) * row_bytes


def _pack(lib, hot, host, source, destination, counts, mask, state, block, row_bytes, hot_rows, attention=None):
    rows, top_k = source.shape
    stride = block * row_bytes
    rc = lib.gather_row_pack(
        hot.ctypes.data,
        host.ctypes.data,
        source.ctypes.data,
        destination.ctypes.data,
        counts.ctypes.data if counts is not None else None,
        mask.ctypes.data if mask is not None else None,
        state.ctypes.data if state is not None else None,
        attention.ctypes.data if attention is not None else None,
        rows,
        top_k,
        host.shape[0],
        hot_rows,
        row_bytes,
        block,
        stride,
        block,
        hot.size,
        int(attention is not None),
        int(state is not None),
        0,
    )
    assert rc == 0, lib.gather_row_last_error().decode()


def _stage_work(lib, source, destination, counts, mask, state, hot_rows, block, max_runs=32, host_rows=64):
    """The planner the host-to-device path actually uses: runs plus work list."""
    rows, top_k = source.shape
    runs = np.zeros(2 * max_runs, dtype=np.int64)
    offsets = np.zeros(hot_rows + 1, dtype=np.int32)
    cursor = np.zeros(hot_rows + 1, dtype=np.int32)
    pairs = np.zeros(rows * top_k, dtype=np.int64)
    run_count = ctypes.c_int64()
    pair_count = ctypes.c_int64()
    rc = lib.gather_row_stage_work(
        source.ctypes.data,
        destination.ctypes.data,
        counts.ctypes.data if counts is not None else None,
        mask.ctypes.data if mask is not None else None,
        state.ctypes.data if state is not None else None,
        rows,
        top_k,
        host_rows,
        hot_rows,
        block,
        runs.ctypes.data,
        max_runs,
        ctypes.byref(run_count),
        pairs.ctypes.data,
        pairs.size,
        ctypes.byref(pair_count),
        offsets.ctypes.data,
        cursor.ctypes.data,
    )
    count = int(run_count.value)
    runs_out = [(int(runs[2 * i]), int(runs[2 * i + 1])) for i in range(min(count, max_runs))]
    return rc, runs_out, count, int(pair_count.value), offsets, pairs, lib.gather_row_last_error().decode()


def _stage(
    lib,
    staging,
    span,
    begin,
    slots,
    host,
    source,
    destination,
    counts,
    mask,
    state,
    block,
    row_bytes,
    hot_rows,
    attention=None,
):
    rows, top_k = source.shape
    rc = lib.gather_row_stage(
        staging.ctypes.data if staging is not None else None,
        span,
        begin,
        slots,
        host.ctypes.data,
        source.ctypes.data,
        destination.ctypes.data,
        counts.ctypes.data if counts is not None else None,
        mask.ctypes.data if mask is not None else None,
        state.ctypes.data if state is not None else None,
        attention.ctypes.data if attention is not None else None,
        rows,
        top_k,
        host.shape[0],
        hot_rows,
        row_bytes,
        block,
        block * row_bytes,
        block,
        int(attention is not None),
        int(state is not None),
        0,
    )
    return rc, lib.gather_row_last_error().decode()


def _compacted_destination(source, counts, mask, state):
    """Assign destination slots the way the planner does: only copied entries."""
    rows, top_k = source.shape
    destination = np.full(source.shape, -1, dtype=np.int32)
    next_slot = 0
    for row in range(rows):
        if state is not None and state[row] < 0:
            continue
        count = top_k if counts is None else max(0, min(top_k, int(counts[row])))
        for col in range(count):
            if mask is not None and not mask[row, col]:
                continue
            if source[row, col] < 0:
                continue
            destination[row, col] = next_slot
            next_slot += 1
    return destination, next_slot


def _run_case(block, row_bytes, counts, mask, state, attention=False):
    lib = _library()
    rows, top_k = 8, 16
    rng = np.random.default_rng(11)
    host = rng.integers(0, 256, size=(64, row_bytes), dtype=np.uint8)
    source = (rng.integers(0, host.shape[0] + 2, size=(rows, top_k)) - 1).astype(np.int32)
    destination, copies = _compacted_destination(source, counts, mask, state)
    hot_rows = copies + block
    stride = block * row_bytes
    hot_bytes = (hot_rows - 1) // block * stride + ((hot_rows - 1) % block + 1) * row_bytes

    rc, runs, run_count, _, _, _, message = _stage_work(lib, source, destination, counts, mask, state, hot_rows, block)
    assert rc == 0, message
    assert run_count == 1
    assert runs == [(0, copies)]
    begin, slots = runs[0]

    expected = np.full(hot_bytes, 0x5A, dtype=np.uint8)
    attention_ref = np.full((rows, top_k), -12345, dtype=np.int32) if attention else None
    _pack(
        lib,
        expected,
        host,
        source,
        destination,
        counts,
        mask,
        state,
        block,
        row_bytes,
        hot_rows,
        attention_ref,
    )

    stage_span = (
        _slot_offset(begin + slots - 1, block, stride, row_bytes)
        + row_bytes
        - _slot_offset(begin, block, stride, row_bytes)
    )
    staging = np.full(stage_span, 0x5A, dtype=np.uint8)
    attention_out = np.full((rows, top_k), -12345, dtype=np.int32) if attention else None
    rc, message = _stage(
        lib,
        staging,
        stage_span,
        begin,
        slots,
        host,
        source,
        destination,
        counts,
        mask,
        state,
        block,
        row_bytes,
        hot_rows,
        attention_out,
    )
    assert rc == 0, message

    blitted = np.full(hot_bytes, 0x5A, dtype=np.uint8)
    base = _slot_offset(begin, block, stride, row_bytes)
    blitted[base : base + stage_span] = staging
    np.testing.assert_array_equal(blitted, expected)
    if attention:
        np.testing.assert_array_equal(attention_out, attention_ref)


@pytest.mark.parametrize("block,row_bytes", [(8, 512), (3, 512), (8, 33), (4, 128)])
def test_stage_matches_inplace_gather(block, row_bytes):
    """Packing a run + blit is byte-identical to the in-place gather."""
    _run_case(block, row_bytes, counts=None, mask=None, state=None)


def test_stage_mask_mode():
    rng = np.random.default_rng(3)
    mask = (rng.random((8, 16)) < 0.5).astype(np.uint8)
    _run_case(8, 512, counts=None, mask=mask, state=None)


def test_stage_mask_mode_with_attention():
    rng = np.random.default_rng(5)
    mask = (rng.random((8, 16)) < 0.5).astype(np.uint8)
    _run_case(8, 512, counts=None, mask=mask, state=None, attention=True)


def test_stage_padding_rows_and_short_counts():
    counts = np.array([0, 3, 16, 1, 16, 2, 7, 16], dtype=np.int32)
    state = np.array([1, -1, 1, 1, 1, -1, 1, 1], dtype=np.int32)
    _run_case(8, 512, counts=counts, mask=None, state=state)


def test_hole_splits_the_run_and_the_budget_rejects_it():
    """A slot the walk never writes must be rejected: one DMA would clobber it."""
    lib = _library()
    rows, top_k, block = 4, 8, 8
    source = np.zeros((rows, top_k), dtype=np.int32)
    destination = np.arange(rows * top_k, dtype=np.int32).reshape(rows, top_k)
    destination[3, 2] = -1  # hole in the middle of the run
    rc, runs, count, _, _, _, message = _stage_work(lib, source, destination, None, None, None, rows * top_k, block)
    assert rc == 0, message
    assert count == 2
    rc, runs, count, _, _, _, message = _stage_work(
        lib, source, destination, None, None, None, rows * top_k, block, max_runs=1
    )
    assert rc == -2
    assert count == 2
    assert "runs than the caller allows" in message


def test_stage_work_reports_each_run():
    """Two covered ranges are reported as two runs, in cache order."""
    lib = _library()
    source = np.zeros((1, 7), dtype=np.int32)
    destination = np.array([[0, 1, 2, -1, -1, 6, 7]], dtype=np.int32)
    rc, runs, count, _, _, _, message = _stage_work(lib, source, destination, None, None, None, 8, 8)
    assert rc == 0, message
    assert count == 2
    assert runs == [(0, 3), (6, 2)]


def test_stage_work_reports_nothing_to_copy():
    lib = _library()
    source = np.zeros((2, 4), dtype=np.int32)
    destination = np.full((2, 4), -1, dtype=np.int32)
    rc, runs, count, _, _, _, _ = _stage_work(lib, source, destination, None, None, None, 8, 8)
    assert rc == 0
    assert count == 0
    assert runs == []


def test_stage_work_gives_up_when_the_budget_is_small():
    """Too many runs for the caller is -2, distinct from a malformed request."""
    lib = _library()
    source = np.zeros((1, 7), dtype=np.int32)
    destination = np.array([[0, 1, 2, -1, -1, 6, 7]], dtype=np.int32)
    rc, runs, count, _, _, _, message = _stage_work(
        lib, source, destination, None, None, None, 8, 8, max_runs=1
    )
    assert rc == -2
    assert count == 2
    assert "runs than the caller allows" in message
    assert runs == [(0, 3)]


def test_attention_only_pass_writes_the_same_indices():
    """A plan with no run still owns the attention indices (stage_rows == 0)."""
    lib = _library()
    rows, top_k, block, row_bytes = 4, 8, 8, 128
    rng = np.random.default_rng(9)
    host = rng.integers(0, 256, size=(16, row_bytes), dtype=np.uint8)
    source = np.zeros((rows, top_k), dtype=np.int32)
    destination = rng.integers(-1, rows * top_k, size=(rows, top_k), dtype=np.int32)
    counts = np.full((rows,), top_k, dtype=np.int32)
    state = np.array([1, -1, 1, 1], dtype=np.int32)

    expected = np.full((rows, top_k), -12345, dtype=np.int32)
    hot = np.zeros(rows * top_k * row_bytes, dtype=np.uint8)
    _pack(lib, hot, host, source, destination, counts, None, state, block, row_bytes, rows * top_k, expected)

    attention = np.full((rows, top_k), -12345, dtype=np.int32)
    rc, message = _stage(
        lib,
        None,
        0,
        0,
        0,
        host,
        source,
        destination,
        counts,
        None,
        state,
        block,
        row_bytes,
        rows * top_k,
        attention,
    )
    assert rc == 0, message
    np.testing.assert_array_equal(attention, expected)


def test_stage_rejects_a_missing_buffer_for_a_run():
    lib = _library()
    host = np.zeros((8, 64), dtype=np.uint8)
    source = np.zeros((2, 4), dtype=np.int32)
    destination = np.arange(8, dtype=np.int32).reshape(2, 4)
    rc, message = _stage(lib, None, 512, 0, 8, host, source, destination, None, None, None, 8, 64, 16)
    assert rc != 0
    assert "staging buffer must not be null" in message


def test_gather_row_h2d_rejects_a_host_hot_cache():
    """The host-to-device entry point must not silently do a host-to-host copy."""
    host = torch.zeros((8, 64), dtype=torch.uint8)
    hot = torch.zeros(8 * 64, dtype=torch.uint8)
    with pytest.raises(ValueError, match="device hot cache"):
        gather_row_module.gather_row_h2d(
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
        )


@pytest.mark.parametrize("block,row_bytes,slots", [(8, 512, 16), (3, 512, 7), (8, 33, 5)])
def test_stage_span_matches_the_slot_offsets(block, row_bytes, slots):
    """The DMA length is the cache span of the run, padding included."""
    stride = block * row_bytes + 1024
    span = gather_row_module._stage_span(row_bytes, block, stride, 0, slots)
    base = _slot_offset(0, block, stride, row_bytes)
    end = _slot_offset(slots - 1, block, stride, row_bytes) + row_bytes
    assert span == end - base


def test_mirror_plan_keeps_a_host_plan():
    """A plan that already lives in host memory is walked in place."""
    plan = torch.arange(16, dtype=torch.int32)
    mirrored = gather_row_module._mirror_plan(plan, plan, None, None, None, plan.device)
    assert mirrored[0] is plan and mirrored[1] is plan


def test_random_plans_are_packed_byte_identically():
    """Randomised check of the two functions the host-to-device path uses.

    For random shapes, modes and padding patterns, packing the pair list of a
    single-run plan with ``gather_row_pack_work`` and blitting it must be
    byte-identical to the in-place gather, and the attention-only pass must own the
    same indices. Plans whose written slots form several runs must be rejected by
    the single-run budget.
    """
    lib = _library()
    rng = np.random.default_rng(2024)
    staged = rejected = 0
    for _ in range(60):
        rows = int(rng.integers(1, 9))
        top_k = int(rng.integers(1, 17))
        block = int(rng.integers(1, 9))
        row_bytes = int(rng.choice([16, 33, 64, 512]))
        host_rows = int(rng.integers(1, 33))
        host = rng.integers(0, 256, (host_rows, row_bytes), dtype=np.uint8)
        source = (rng.integers(0, host_rows + 2, (rows, top_k)) - 1).astype(np.int32)
        mode = int(rng.integers(0, 3))
        counts = rng.integers(0, top_k + 1, rows).astype(np.int32) if mode == 0 else None
        mask = (rng.random((rows, top_k)) < 0.7).astype(np.uint8) if mode == 1 else None
        state = np.where(rng.random(rows) < 0.3, -1, 1).astype(np.int32) if rng.random() < 0.4 else None

        if rng.random() < 0.25:
            # Scattered destinations: several runs, so the single-run budget must
            # reject the plan rather than move the wrong bytes.
            destination = rng.integers(-1, rows * top_k, (rows, top_k)).astype(np.int32)
        else:
            destination, _ = _compacted_destination(source, counts, mask, state)

        hot_rows = rows * top_k + block
        stride = block * row_bytes
        hot_bytes = _slot_offset(hot_rows - 1, block, stride, row_bytes) + row_bytes
        rc, runs, run_count, _, offsets, pairs, message = _stage_work(
            lib, source, destination, counts, mask, state, hot_rows, block, max_runs=1, host_rows=host_rows
        )
        if rc != 0:
            assert rc == -2, message
            assert run_count > 1
            rejected += 1
            continue
        assert run_count <= 1
        if run_count == 0:
            continue

        begin, slots = runs[0]
        expected = np.full(hot_bytes, 0x5A, dtype=np.uint8)
        attention_ref = np.full((rows, top_k), -12345, dtype=np.int32)
        _pack(
            lib, expected, host, source, destination, counts, mask, state, block, row_bytes, hot_rows, attention_ref
        )

        span = _slot_offset(begin + slots - 1, block, stride, row_bytes) + row_bytes
        span -= _slot_offset(begin, block, stride, row_bytes)
        staging = np.full(span, 0x5A, dtype=np.uint8)
        # gather_row_pack_work packs a dense layout: slot s sits at
        # (s - dst_begin) * row_bytes, which is the production cache layout.
        if stride == block * row_bytes:
            rc = lib.gather_row_pack_work(
                staging.ctypes.data,
                span,
                begin,
                host.ctypes.data,
                pairs.ctypes.data,
                int(offsets[begin]),
                int(offsets[begin + slots]),
                host_rows,
                row_bytes,
                0,
            )
            assert rc == 0, lib.gather_row_last_error().decode()
            blitted = np.full(hot_bytes, 0x5A, dtype=np.uint8)
            base = _slot_offset(begin, block, stride, row_bytes)
            blitted[base : base + span] = staging
            np.testing.assert_array_equal(blitted, expected)

        attention_out = np.full((rows, top_k), -12345, dtype=np.int32)
        rc, message = _stage(
            lib,
            None,
            0,
            0,
            0,
            host,
            source,
            destination,
            counts,
            mask,
            state,
            block,
            row_bytes,
            hot_rows,
            attention_out,
        )
        assert rc == 0, message
        np.testing.assert_array_equal(attention_out, attention_ref)
        staged += 1

    assert staged > 10, f"only {staged} plans were staged; the generator stopped covering the path"
    assert rejected > 5, f"only {rejected} plans were rejected; the generator stopped covering the path"


def test_plan_state_is_reused_until_the_plan_changes():
    """The host mirror and run list live as long as the same unmodified plan.

    A prefill chunk hands one plan to every layer, so a hit must skip the mirror
    and the probe; an in-place rewrite of the very same tensors must not.
    """
    lib = _library()
    rows, top_k, block, row_bytes = 8, 4, 8, 64
    host = torch.zeros((32, row_bytes), dtype=torch.uint8)
    source = torch.zeros((rows, top_k), dtype=torch.int32)
    destination = torch.arange(rows * top_k, dtype=torch.int32).reshape(rows, top_k)
    mask = torch.ones((rows, top_k), dtype=torch.uint8)

    def state():
        return gather_row_module._plan_state(
            lib=lib,
            device=host.device,
            source=source,
            destination=destination,
            counts=None,
            mask=mask,
            state=None,
            stream=None,
            rows=rows,
            top_k=top_k,
            host_rows=32,
            hot_rows=rows * top_k,
            hot_block=block,
            row_bytes=row_bytes,
        )

    first = state()
    assert first.staged
    assert state() is first, "the same plan must reuse its mirror and run list"

    mask.copy_(mask.flip(0))  # in place: same identity, new contents
    rebuilt = state()
    assert rebuilt is not first
    assert rebuilt.staged


def test_plan_state_caches_a_rejected_plan():
    """A plan that cannot be staged is not re-probed for every layer."""
    lib = _library()
    rows, top_k, block, row_bytes = 8, 8, 8, 64
    host = torch.zeros((16, row_bytes), dtype=torch.uint8)
    source = torch.zeros((rows, top_k), dtype=torch.int32)
    # Every other slot: one run per row, far past the descriptor budget.
    destination = (torch.arange(rows * top_k, dtype=torch.int32) * 2).reshape(rows, top_k)
    mask = torch.ones((rows, top_k), dtype=torch.uint8)

    def state():
        return gather_row_module._plan_state(
            lib=lib,
            device=host.device,
            source=source,
            destination=destination,
            counts=None,
            mask=mask,
            state=None,
            stream=None,
            rows=rows,
            top_k=top_k,
            host_rows=16,
            hot_rows=rows * top_k * 2,
            hot_block=block,
            row_bytes=row_bytes,
        )

    rejected = state()
    assert not rejected.staged
    assert "destination runs" in rejected.reason
    assert state() is rejected, "a rejected plan must not be probed again"
