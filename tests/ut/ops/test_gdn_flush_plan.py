# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify MRV2 skip decisions without reading any device flags."""

import random
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.ops import gdn_leapquant as ops


def test_mixed_window_and_page_boundaries():
    plan = ops.FlushPlan()
    # The two prefills end at unrelated absolute positions. The first
    # request crosses the page on its third update and the batch reorders.
    assert plan.advance(["a", "b"], [381, 42], [381, 42], {"a", "b"}, 0, 384)
    for t in range(1, 36):
        ids = ["a", "b"] if t % 2 else ["b", "a"]
        lengths = {"a": 381 + t, "b": 42 + t}
        skip = plan.advance(ids, [lengths[i] for i in ids], [1, 1], set(), 2, 384)
        assert skip == (t not in (3, 16, 19, 32, 35))
    assert plan.advance(["a", "c"], [417, 12], [1, 12], {"c"}, 1, 384)
    assert plan.previous == {"a": (417, 1), "c": (12, 0)}


def test_discontinuities_are_conservative():
    plan = ops.FlushPlan()

    def decode(length, new=False):
        return plan.advance(["r"], [length], [1], {"r"} if new else set(), 1, 64)

    assert decode(1, True)
    assert plan.positions is None
    assert decode(2)
    assert plan.positions == [1]
    assert not decode(3, True)
    assert plan.positions is None
    assert not decode(4)
    assert not decode(64)
    assert decode(65)
    assert not decode(67)
    assert plan.advance(["r"], [76], [9], set(), 0, 64)
    assert decode(77)
    assert not plan.advance(["r"], [79], [2], set(), 1, 64)
    assert not decode(80)
    assert not plan.advance([], [], [], set(), 1, 64)
    assert not plan.previous
    assert plan.advance(["r"], [88], [0], set(), 0, 64)
    assert not decode(89)


def test_one_decision_per_forward_and_error_invalidation():
    main, side = Mock(), Mock()
    plan = ops.FlushPlan()
    with patch.object(ops.torch.npu, "current_stream", return_value=main):
        with ops.async_flush(side, plan):
            ops.bind_flush_batch(["r"], [1], [1], [])
            for _ in range(48):
                ops.plan_flush(1, 0, 384)
                ops._flush(None, None, None, None, None, ring=(None, None))
        main.wait_stream.assert_not_called()
        side.wait_stream.assert_not_called()
        assert plan.previous == {"r": (1, 1)}
        with pytest.raises(RuntimeError, match="forward"), ops.async_flush(side, plan):
            ops.bind_flush_batch(["r"], [2], [1], [])
            ops.plan_flush(1, 0, 384)
            raise RuntimeError("forward failed")
        assert not plan.previous
        assert ops._flush_queue.get() is None


@pytest.mark.parametrize("block_size", [1, 19, 384])
def test_random_batch_never_skips_due_rows(block_size):
    rng = random.Random(33)
    plan = ops.FlushPlan()
    live = {}
    for _ in range(500):
        batch = rng.sample(range(12), rng.randint(1, 10))
        decodes = rng.randint(0, len(batch))
        lengths, scheduled, new = [], [], set()
        due_rows = []
        before = []
        for i, req in enumerate(batch):
            if req not in live or rng.random() < 0.05:
                new.add(req)
                # Include both cold starts and unknown restored cursors.
                live[req] = (0, 0) if rng.random() < 0.5 else (rng.randint(16, 512), rng.randrange(16))
            length, pos = live[req]
            tokens = 1 if i < decodes else rng.randint(1, 128)
            length += tokens
            if i < decodes:
                before.append(pos)
                pos += 1
                if pos == 16 or length % block_size == 0:
                    due_rows.append(i)
                    pos = 0
            else:
                pos = 0
            live[req] = (length, pos)
            lengths.append(length)
            scheduled.append(tokens)
        skip = plan.advance(batch, lengths, scheduled, new, decodes, block_size)
        assert not (skip and due_rows)
        if plan.due_rows is not None:
            assert plan.due_rows == due_rows
        if plan.positions is not None and 0 < len(due_rows) < decodes:
            assert plan.due_rows == due_rows
        if plan.positions is not None:
            assert plan.positions == before
            assert all(length > 1 for length in lengths[:decodes])
        assert all(live[req] == state for req, state in plan.previous.items())


@pytest.mark.parametrize("known", [False, True])
def test_native_group_splits_only_forecast_work(known):
    from contextlib import nullcontext

    stream = Mock()
    queue = ops._FlushQueue(stream)
    queue.positions = [15, 15] if known else None
    queue.pending = [(None, None, None, Mock(), Mock()) for _ in range(8)]
    requests = queue.pending
    with (
        patch.object(ops.torch.npu, "current_stream", return_value=Mock()),
        patch.object(ops.torch.npu, "stream", return_value=nullcontext()),
        patch.object(ops.gdn_ascendc, "refit") as refit,
    ):
        queue.submit()
    refit.assert_called_once_with(requests, None, known_due=known)
    assert not queue.pending
    for _, _, _, ids, due in requests:
        ids.record_stream.assert_called_once_with(stream)
        due.record_stream.assert_called_once_with(stream)


def test_graph_replay_invalidates_eager_cursor_predictions():
    plan = ops.FlushPlan()
    assert plan.advance(["r"], [8], [8], {"r"}, 0, 384)
    assert plan.advance(["r"], [9], [1], set(), 1, 384)
    main, side = Mock(), Mock()
    with patch.object(ops.torch.npu, "current_stream", return_value=main):
        with ops.async_flush(side, plan):
            ops.bind_flush_batch(["r"], [10], [1], [])
            # Captured replay bypasses all Python layer calls.
        assert not plan.previous
        with ops.async_flush(side, plan):
            ops.bind_flush_batch(["r"], [10], [1], [])
            ops.plan_flush(1, 0, 384)
            queue = ops._flush_queue.get()
            assert queue.positions is None and not queue.skip
        main.wait_stream.assert_not_called()
        side.wait_stream.assert_not_called()
