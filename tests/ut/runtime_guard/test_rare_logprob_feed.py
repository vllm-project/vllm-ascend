#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# mypy: ignore-errors
"""UT: async rare_chars logprob feed queue + per-step RareLogprobBatch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm_ascend.observability.runtime_guard.hooks import AscendAsyncOutput
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
    RareLogprobBatch,
    get_rare_logprob_feed_queue,
    shutdown_rare_logprob_feed_queue,
)
from vllm_ascend.observability.runtime_guard.state import RequestGuardStore


def test_rare_feed_jobs_block_reap_without_force():
    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.max_deferred_waves = 2
        store.get_or_create("r1")
        store.mark_finished(["r1"], wave=1)
        store.add_rare_feed_jobs(["r1"])
        assert store.list_reapable(current_wave=2) == []  # age < cap
        # Past cap → force clear rare_feed_jobs and reap.
        assert store.list_reapable(current_wave=100) == ["r1"]
        st = store.get_state("r1")
        assert st is not None
        assert st.rare_feed_jobs == 0
        assert st.rare_feed_force_cleared is True
        finishable, incomplete = store.partition_rare_finish_reapable(["r1"])
        assert finishable == []
        assert incomplete == ["r1"]
    finally:
        RequestGuardStore.reset_for_tests()


def test_mark_finished_defers_rare_finish_when_rare_enabled():
    RequestGuardStore.reset_for_tests()
    try:
        p = object.__new__(RuntimeGuardProcessor)
        p.wave_tracker = SimpleNamespace(current_wave=lambda: 3, discard_many=lambda *_: None)
        p.runtime_config = MagicMock()
        p.runtime_config.detector_get.return_value = True
        p.detectors = MagicMock()
        p.detectors.finish_rare_chars.return_value = []
        p.detectors.rare_chars_enabled.return_value = True
        p.detectors.get.return_value = None

        p.mark_finished(["r1"])
        p.detectors.finish_rare_chars.assert_not_called()

        store = RequestGuardStore.get()
        assert store.is_request_finished("r1")
        p._reap_finished_requests()
        p.detectors.finish_rare_chars.assert_called_once_with(["r1"])
    finally:
        RequestGuardStore.reset_for_tests()


def test_force_clear_skips_finish_rare_chars():
    RequestGuardStore.reset_for_tests()
    try:
        store = RequestGuardStore.get()
        store.max_deferred_waves = 2
        store.get_or_create("stuck")
        store.get_or_create("ok")
        store.mark_finished(["stuck", "ok"], wave=1)
        store.add_rare_feed_jobs(["stuck"])
        # Drain ok normally (no pin); stuck past cap → force-clear.
        assert set(store.list_reapable(current_wave=100)) == {"stuck", "ok"}

        p = object.__new__(RuntimeGuardProcessor)
        p.wave_tracker = SimpleNamespace(current_wave=lambda: 100, discard_many=lambda *_: None)
        p.runtime_config = MagicMock()
        p.detectors = MagicMock()
        p.detectors.finish_rare_chars.return_value = []
        p.detectors.rare_chars_enabled.return_value = True
        p.detectors.get.return_value = None
        p._handle_alert = MagicMock()  # type: ignore[method-assign]

        p._reap_finished_requests()
        # Only the drained req should finish; force-cleared stuck is skipped.
        p.detectors.finish_rare_chars.assert_called_once_with(["ok"])
    finally:
        RequestGuardStore.reset_for_tests()


def _make_feed_processor():
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()
    p.detectors = MagicMock()
    p.detectors.get.return_value = None
    p.runtime_config = MagicMock()
    p.runtime_config.detector_get.return_value = True
    p.wave_tracker = SimpleNamespace(current_wave=lambda: 1, discard_many=lambda *_: None)
    fed: list[tuple] = []

    def _pack_and_feed(cpu, sampled, req_ids, n_req, *, host_token_ids=None, slots_per_req=1, cu_num_logits=None):
        fed.append((list(req_ids), n_req, slots_per_req, cu_num_logits))

    p._pack_and_feed_rare = _pack_and_feed  # type: ignore[method-assign]
    p._reap_finished_requests = lambda: None  # type: ignore[method-assign]
    materialized: list[object] = []

    def _copy(batch):
        if batch.ready_event is not None:
            batch.ready_event.synchronize()
        cpu = object()
        materialized.append(cpu)
        return cpu, None

    p._copy_rare_batch_to_host = _copy  # type: ignore[method-assign]
    return p, fed, materialized


def test_feed_rare_logprobs_async_submits_and_releases_pin():
    RequestGuardStore.reset_for_tests()
    shutdown_rare_logprob_feed_queue()
    try:
        p, fed, materialized = _make_feed_processor()
        store = RequestGuardStore.get()
        store.get_or_create("a")
        store.mark_finished(["a"], wave=0)

        ready_event = MagicMock()
        batch = RareLogprobBatch(device_logprobs=object(), ready_event=ready_event)
        output = SimpleNamespace(req_ids=["a"], sampled_token_ids=None)
        p.feed_rare_logprobs(output, batch=batch)

        q = get_rare_logprob_feed_queue()
        q._q.join()
        ready_event.synchronize.assert_called_once()
        assert len(materialized) == 1
        assert fed == [(["a"], 1, 1, None)]
        assert store.get_state("a") is not None
        assert store.get_state("a").rare_feed_jobs == 0
    finally:
        shutdown_rare_logprob_feed_queue()
        RequestGuardStore.reset_for_tests()


def test_per_step_rare_batch_survives_overlapping_sample():
    """Two steps' batches must not share a single processor slot."""
    RequestGuardStore.reset_for_tests()
    try:
        p = object.__new__(RuntimeGuardProcessor)
        p.runner = SimpleNamespace(main_stream=None, runtime_guard=None)
        batch1 = RareLogprobBatch(device_logprobs=object(), ready_event=MagicMock())
        batch2 = RareLogprobBatch(device_logprobs=object(), ready_event=MagicMock())
        p._step_rare_batch = batch2
        got = p.take_step_rare_batch()
        assert got is batch2
        assert p.take_step_rare_batch() is None

        # AscendAsyncOutput owns its batch independently of processor slot.
        consumed: list[object] = []

        def _feed(output, *, batch=None):
            consumed.append(batch)

        p.feed_rare_logprobs = _feed  # type: ignore[method-assign]
        p.runner.runtime_guard = p
        inner = MagicMock()
        inner.get_output.return_value = SimpleNamespace(req_ids=["x"], sampled_token_ids=None)
        out_a = AscendAsyncOutput(inner, p.runner, rare_batch=batch1)
        out_b = AscendAsyncOutput(inner, p.runner, rare_batch=batch2)
        out_a.get_output()
        out_b.get_output()
        assert consumed == [batch1, batch2]
    finally:
        RequestGuardStore.reset_for_tests()


# ---- P11: feed coalescing (detector.rare_chars.feed_interval) ------------


def _coalesce_proc(interval: int):
    """Bare processor with a real coalescing path and recording seams."""
    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()
    detector = MagicMock()
    feed_calls: list[dict] = []

    def _feed(**kw):
        feed_calls.append(kw)
        return []

    detector.feed_precomputed.side_effect = _feed
    p.detectors = MagicMock()
    p.detectors.get.return_value = detector
    p.runtime_config = MagicMock()
    p.runtime_config.detector_get.side_effect = (
        lambda section, key, default=None: interval if key == "feed_interval" else default
    )
    p.wave_tracker = SimpleNamespace(current_wave=lambda: 1, discard_many=lambda *_: None)
    p._handle_alert = MagicMock()
    p._reap_finished_requests = lambda: None  # type: ignore[method-assign]
    copy_calls: list = []

    def _copy_coalesced(entries):
        copy_calls.append(list(entries))
        out = []
        for entry in entries:
            if entry.batch is not None and entry.batch.ready_event is not None:
                entry.batch.ready_event.synchronize()
            entry.batch = None
            out.append((entry, object(), None))
        return out

    p._copy_coalesced_batches_to_host = _copy_coalesced  # type: ignore[method-assign]
    return p, feed_calls, copy_calls


def _patch_build_arrays(monkeypatch, waves: list):
    import numpy as np

    def fake_build(cpu, sampled, n_req, *, host_token_ids=None, slots_per_req=1, req_ids=None, cu_num_logits=None):
        w = len(waves)
        waves.append(w)
        return (
            np.array([10 + w, 11 + w], np.int64),
            np.array([float(w), float(w)]),
            np.array([float(w) + 0.5, float(w) + 0.5]),
            None,  # expanded None → req_ids[:n] fallback
        )

    monkeypatch.setattr(
        "vllm_ascend.observability.runtime_guard.detector.rare_chars.build_rare_feed_arrays",
        fake_build,
    )


def _submit_wave(p, req_ids: list[str]) -> None:
    batch = RareLogprobBatch(device_logprobs=object(), ready_event=MagicMock())
    out = SimpleNamespace(req_ids=list(req_ids), sampled_token_ids=None)
    p.feed_rare_logprobs(out, batch=batch)


def test_feed_interval_reads_and_clamps():
    p, _, _ = _coalesce_proc(4)
    assert p._rare_feed_interval() == 4
    p.runtime_config = MagicMock()
    p.runtime_config.detector_get.side_effect = lambda s, k, d=None: 0
    assert p._rare_feed_interval() == 1  # clamped
    p.runtime_config.detector_get.side_effect = lambda s, k, d=None: "junk"
    assert p._rare_feed_interval() == 1  # parse failure → default
    p.runtime_config.detector_get.side_effect = lambda s, k, d=None: d
    assert p._rare_feed_interval() == 1  # absent → default


def test_feed_interval_batches_four_waves_into_one_feed(monkeypatch):
    """P11: interval=4 → one queue job, one detector feed, pins at flush."""
    RequestGuardStore.reset_for_tests()
    shutdown_rare_logprob_feed_queue()
    try:
        p, feed_calls, copy_calls = _coalesce_proc(4)
        store = RequestGuardStore.get()
        store.get_or_create("a")
        store.get_or_create("b")
        waves: list = []
        _patch_build_arrays(monkeypatch, waves)

        q = get_rare_logprob_feed_queue()
        for _ in range(3):
            _submit_wave(p, ["a", "b"])
            assert q._q.qsize() == 0  # still coalescing
        _submit_wave(p, ["a", "b"])
        assert q._q.qsize() == 1  # one job for all four waves
        q._q.join()

        # P12: one merged-D2H flush call covering all four waves.
        assert len(copy_calls) == 1
        assert len(copy_calls[0]) == 4
        assert len(feed_calls) == 1
        kw = feed_calls[0]
        assert list(kw["token_ids"]) == [10, 11, 11, 12, 12, 13, 13, 14]
        assert list(kw["top1_logprobs"]) == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
        assert kw["req_ids"] == ["a", "b"] * 4  # wave order, repeated req ids
        assert store.get_state("a").rare_feed_jobs == 0
        assert store.get_state("b").rare_feed_jobs == 0
    finally:
        shutdown_rare_logprob_feed_queue()
        RequestGuardStore.reset_for_tests()


def test_mark_finished_flushes_only_buffered_reqs(monkeypatch):
    """P11: a finish flushes the buffer only when that req is coalescing."""
    RequestGuardStore.reset_for_tests()
    shutdown_rare_logprob_feed_queue()
    try:
        p, feed_calls, _ = _coalesce_proc(4)
        store = RequestGuardStore.get()
        store.get_or_create("a")
        store.get_or_create("b")
        store.get_or_create("z")
        waves: list = []
        _patch_build_arrays(monkeypatch, waves)
        q = get_rare_logprob_feed_queue()

        _submit_wave(p, ["a"])  # buffered (a not finished, interval 4)
        assert q._q.qsize() == 0
        p.mark_finished(["a"])  # a is coalescing → flush now
        assert q._q.qsize() == 1
        q._q.join()
        assert len(feed_calls) == 1
        assert store.get_state("a").rare_feed_jobs == 0

        # Unrelated finish must not flush a re-built buffer (b is live).
        waves.clear()
        _submit_wave(p, ["b"])
        assert q._q.qsize() == 0
        store.mark_finished(["z"], wave=1)
        assert q._q.qsize() == 0  # z is not in the buffer → no flush
    finally:
        shutdown_rare_logprob_feed_queue()
        RequestGuardStore.reset_for_tests()


def test_buffered_wave_with_finished_req_flushes_immediately(monkeypatch):
    """P11: async-output tail (submit after mark_finished) skips coalescing."""
    RequestGuardStore.reset_for_tests()
    shutdown_rare_logprob_feed_queue()
    try:
        p, feed_calls, _ = _coalesce_proc(4)
        store = RequestGuardStore.get()
        store.get_or_create("a")
        store.mark_finished(["a"], wave=0)
        waves: list = []
        _patch_build_arrays(monkeypatch, waves)
        q = get_rare_logprob_feed_queue()

        _submit_wave(p, ["a"])  # a already finished → single-entry flush
        assert q._q.qsize() == 1
        q._q.join()
        assert len(feed_calls) == 1
        assert store.get_state("a").rare_feed_jobs == 0
    finally:
        shutdown_rare_logprob_feed_queue()
        RequestGuardStore.reset_for_tests()


def test_coalesced_queue_full_drops_and_refunds(monkeypatch):
    """P11: flush refused by a full queue → drop waves + refund pins + gaps."""
    RequestGuardStore.reset_for_tests()
    try:
        p, feed_calls, _ = _coalesce_proc(2)
        store = RequestGuardStore.get()
        store.get_or_create("a")
        stub = SimpleNamespace(submit=lambda job: False)
        monkeypatch.setattr(
            "vllm_ascend.observability.runtime_guard.rare_logprob_feed.get_rare_logprob_feed_queue",
            lambda: stub,
        )
        gap_notes: list = []
        p._note_rare_stream_gap = lambda ids=None: gap_notes.append(list(ids or []))  # type: ignore[method-assign]

        _submit_wave(p, ["a"])
        _submit_wave(p, ["a"])  # hits interval → flush → queue full → drop
        assert feed_calls == []
        assert store.get_state("a").rare_feed_jobs == 0
        assert gap_notes == [["a"], ["a"]]  # one stream-gap note per dropped wave
        assert p._rare_feed_buf().entries == []
    finally:
        RequestGuardStore.reset_for_tests()


def test_detectors_off_purge_drops_coalescing_buffer(monkeypatch):
    """P11: all-detectors-off purge drops buffered waves synchronously."""
    from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin

    RequestGuardStore.reset_for_tests()
    try:
        p, feed_calls, _ = _coalesce_proc(4)
        store = RequestGuardStore.get()
        store.get_or_create("a")
        gap_notes: list = []
        p._note_rare_stream_gap = lambda ids=None: gap_notes.append(list(ids or []))  # type: ignore[method-assign]
        p._kv_dump_jobs = []
        p._drop_pending_dump_jobs = MagicMock()  # type: ignore[method-assign]

        _submit_wave(p, ["a"])  # buffered
        assert p._rare_feed_buf().entries != []

        RuntimeGuardBusMixin._purge_guard_state_after_detectors_off(p)

        assert p._rare_feed_buf().entries == []
        assert feed_calls == []
        assert store.get_state("a").rare_feed_jobs == 0
        assert gap_notes == [["a"]]
    finally:
        RequestGuardStore.reset_for_tests()


# ---- P12: merged D2H (one pinned buffer + one copy event per flush) ------


def _p12_entries():
    import torch

    from vllm_ascend.observability.runtime_guard.processor_rare import _RareFeedEntry

    entries = []
    events = []
    for w in range(3):
        ev = MagicMock()
        events.append(ev)
        batch = RareLogprobBatch(
            device_logprobs=torch.tensor(
                [[float(w), float(w) + 0.5], [float(w) + 1.0, float(w) + 1.5]],
                dtype=torch.float32,
            ),
            device_token_ids=torch.tensor([10 + w, 11 + w], dtype=torch.int64),
            ready_event=ev,
        )
        entries.append(
            _RareFeedEntry(
                batch=batch,
                req_ids=[f"r{w}"],
                n_req=2,
                sampled=None,
                pinned_ids=(f"r{w}",),
                slots_per_req=1,
                cu_num_logits=None,
            )
        )
    return entries, events


def test_copy_coalesced_batches_single_pinned_buffer():
    """P12: every wave's device tensors land in ONE host buffer, wave-ordered
    slices; batches consumed and collect events synced once each."""
    import torch

    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()  # no copy/main stream → serial branch

    entries, events = _p12_entries()
    out = p._copy_coalesced_batches_to_host(entries)

    assert len(out) == 3
    # All logprob slices alias one contiguous host buffer (single alloc).
    assert len({s[1].untyped_storage().data_ptr() for s in out}) == 1
    assert torch.equal(out[0][1], torch.tensor([[0.0, 0.5], [1.0, 1.5]]))
    assert torch.equal(out[1][1], torch.tensor([[1.0, 1.5], [2.0, 2.5]]))
    assert torch.equal(out[2][1], torch.tensor([[2.0, 2.5], [3.0, 3.5]]))
    # Token slices share their own single buffer, in wave order.
    assert len({s[2].untyped_storage().data_ptr() for s in out}) == 1
    assert torch.equal(out[0][2], torch.tensor([10, 11]))
    assert torch.equal(out[2][2], torch.tensor([12, 13]))
    # Batches consumed; collect events each synced exactly once.
    assert all(e.batch is None for e in entries)
    for ev in events:
        ev.synchronize.assert_called_once()


def test_copy_coalesced_skips_dead_entries():
    """P12: no-data waves are synced + skipped; all-dead flush returns []."""
    from vllm_ascend.observability.runtime_guard.processor_rare import _RareFeedEntry

    p = object.__new__(RuntimeGuardProcessor)
    p.runner = SimpleNamespace()

    dead = RareLogprobBatch(device_logprobs=None, ready_event=MagicMock())
    live = RareLogprobBatch(
        device_logprobs=__import__("torch").tensor([[1.0, 2.0]]),
        device_token_ids=__import__("torch").tensor([5]),
        ready_event=MagicMock(),
    )
    entries = [
        _RareFeedEntry(batch=dead, req_ids=["d"], n_req=1, sampled=None, pinned_ids=("d",), slots_per_req=1, cu_num_logits=None),
        _RareFeedEntry(batch=live, req_ids=["l"], n_req=1, sampled=None, pinned_ids=("l",), slots_per_req=1, cu_num_logits=None),
    ]
    out = p._copy_coalesced_batches_to_host(entries)
    assert len(out) == 1
    assert out[0][0].req_ids == ["l"]
    dead.ready_event.synchronize.assert_called_once()
    assert entries[0].batch is None

    empty = p._copy_coalesced_batches_to_host([])
    assert empty == []
