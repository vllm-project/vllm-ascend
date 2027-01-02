# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Tests for the HistoryReqLens waiting queue (LJF by historical decode lengths)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy, TalliedRequestQueue, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm_ascend.core.history_req_lens_scheduler import (
    HistoryReqLensAsyncScheduler,
    HistoryReqLensDB,
    HistoryReqLensRequestQueue,
    HistoryReqLensScheduler,
    RetractOrderRunningList,
    _install_record_hook,
    _install_step_schedule_tracker,
    install_history_req_lens_waiting_queue,
    prompt_key,
    retraction_key,
)

DB_MAX_SIZE = 16
DB_WINDOW_SIZE = 6
INSTALL_MAX_DB_SIZE = 64


def make_scheduler(policy: SchedulingPolicy = SchedulingPolicy.FCFS, *, tally: QueuedWorkloadTally | None = None):
    return SimpleNamespace(
        policy=policy,
        queued_workload_tally=tally,
        waiting=create_request_queue(policy, tally),
        running=[],
        finished_req_ids=set(),
        requests={},
        schedule=lambda *a, **k: None,
        _free_request=lambda *a, **k: None,
        kv_cache_manager=SimpleNamespace(allocate_slots=lambda *a, **k: None),
    )


class _FakeRequest(SimpleNamespace):
    # Upstream QueuedWorkloadTally keys requests in a dict, so fakes must be hashable.
    __hash__ = object.__hash__  # type: ignore[assignment]


def make_request(
    request_id: str,
    prompt_token_ids: list[int] | None,
    *,
    status: RequestStatus = RequestStatus.WAITING,
    num_computed_tokens: int = 0,
    num_output_tokens: int = 0,
    last_decode_len: float | None = None,
) -> SimpleNamespace:
    num_prompt_tokens = len(prompt_token_ids) if prompt_token_ids is not None else 0
    request = _FakeRequest(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=num_prompt_tokens + num_output_tokens,
        arrival_time=1.0,
        num_computed_tokens=num_computed_tokens,
        num_output_tokens=num_output_tokens,
        status=status,
    )
    if last_decode_len is not None:
        request.last_decode_len = last_decode_len
    return request


def seed_history(db: HistoryReqLensDB, prompt_token_ids: list[int], output_lens: list[int]) -> None:
    for length in output_lens:
        db.record(prompt_key(prompt_token_ids), length)


def make_running_list(db: HistoryReqLensDB, *requests) -> RetractOrderRunningList:
    return RetractOrderRunningList(db, list(requests))


def install_queue(scheduler=None):
    """Install the history queue on a stub scheduler; returns (scheduler, queue, db)."""
    scheduler = scheduler if scheduler is not None else make_scheduler()
    queue = install_history_req_lens_waiting_queue(
        scheduler, max_db_size=INSTALL_MAX_DB_SIZE, window_size=DB_WINDOW_SIZE
    )
    return scheduler, queue, scheduler._history_req_lens_db


@pytest.fixture
def db() -> HistoryReqLensDB:
    return HistoryReqLensDB(max_size=DB_MAX_SIZE, window_size=DB_WINDOW_SIZE)


@pytest.fixture
def installed():
    _, queue, history_db = install_queue()
    return queue, history_db


# ---------------------------------------------------------------------------
# DB behavior
# ---------------------------------------------------------------------------


def test_db_predict_uses_rolling_window():
    db = HistoryReqLensDB(max_size=16, window_size=3)
    key = prompt_key([1, 2, 3])

    db.record(key, 100)
    db.record(key, 200)
    assert db.predict(key) == pytest.approx(150.0)  # underfilled window: divide by 2

    db.record(key, 300)
    db.record(key, 400)  # overflow evicts the oldest sample (100) -> (200, 300, 400)
    assert db.predict(key) == pytest.approx(300.0)


def test_db_lru_eviction():
    db = HistoryReqLensDB(max_size=2, window_size=6)
    key_a = prompt_key([1])
    key_b = prompt_key([2])
    key_c = prompt_key([3])

    db.record(key_a, 10)
    db.record(key_b, 20)
    assert db.predict(key_a) is not None

    db.record(key_a, 11)  # refresh a -> b becomes LRU
    db.record(key_c, 30)  # evicts b

    assert db.predict(key_b) is None
    assert db.predict(key_a) is not None
    assert db.predict(key_c) is not None


def test_db_window_size_one_tracks_latest():
    db = HistoryReqLensDB(max_size=16, window_size=1)
    key = prompt_key([1])

    db.record(key, 100)
    assert db.predict(key) == pytest.approx(100.0)

    db.record(key, 900)
    assert db.predict(key) == pytest.approx(900.0)


def test_record_request_falls_back_to_output_token_ids(db):
    request = SimpleNamespace(
        request_id="r1",
        prompt_token_ids=[7],
        output_token_ids=[1, 2, 3],
    )
    db.record_request("r1", request)

    assert db.predict(prompt_key([7])) == pytest.approx(3.0)


def test_record_request_skips_tokenless_requests(db):
    db.record_request("emb", SimpleNamespace(request_id="emb", prompt_token_ids=None, num_output_tokens=50))

    assert db.record_count == 0
    assert db.predict(None) is None  # tokenless requests are always a miss


def test_recorded_ids_guard_evicts_oldest():
    # limit = max_size * RECORDED_IDS_LIMIT_MULTIPLIER = 2 * 8 = 16
    db = HistoryReqLensDB(max_size=2, window_size=6)

    for i in range(17):
        db.record_request(
            f"r{i}",
            SimpleNamespace(request_id=f"r{i}", prompt_token_ids=[i], num_output_tokens=i),
        )

    # r0 fell out of the 16-entry guard window and records again; the
    # re-record itself evicts r1 (FIFO), so r2 must still be guarded.
    db.record_request("r0", SimpleNamespace(request_id="r0", prompt_token_ids=[0], num_output_tokens=0))
    db.record_request("r2", SimpleNamespace(request_id="r2", prompt_token_ids=[2], num_output_tokens=2))

    assert db.record_count == 18


# ---------------------------------------------------------------------------
# Queue ordering behavior
# ---------------------------------------------------------------------------


def test_pop_orders_by_predicted_decode_length(installed):
    queue, db = installed

    short_prompt = [10, 11]
    long_prompt = [20, 21]
    fresh_prompt = [30, 31]
    seed_history(db, short_prompt, [100])
    seed_history(db, long_prompt, [4000])

    short = make_request("short", short_prompt)
    long = make_request("long", long_prompt)
    fresh = make_request("fresh", fresh_prompt)
    for request in (short, long, fresh):
        queue.add_request(request)

    assert queue.pop_request() is long  # predicted 4000 first
    assert queue.pop_request() is short  # predicted 100 second
    assert queue.pop_request() is fresh  # no history keeps FCFS tail


def test_equal_scores_keep_fcfs_arrival_order(installed):
    queue, db = installed

    # Cold DB: every prediction is a 0.0 miss; strict arrival order.
    cold = [make_request(f"cold-{i}", [100 + i]) for i in range(3)]
    for request in cold:
        queue.add_request(request)

    assert [queue.pop_request() for _ in cold] == cold

    # Equal nonzero predictions tie-break to arrival order as well.
    seed_history(db, [1], [500])
    seed_history(db, [2], [500])
    first = make_request("a", [1])
    second = make_request("b", [2])
    queue.add_request(first)
    queue.add_request(second)

    assert [queue.pop_request(), queue.pop_request()] == [first, second]


def test_embeddings_request_takes_history_miss_path(installed):
    queue, db = installed

    seed_history(db, [20], [4000])
    tokenized = make_request("tokenized", [20])
    embeddings = make_request("embeddings", None)  # pooling request: no token ids
    queue.add_request(tokenized)
    queue.add_request(embeddings)

    # tuple(None) must not break the waiting scan: the tokenless request goes
    # down the history-miss path -- no hash computed, FCFS tail, counted miss.
    assert queue.pop_request() is tokenized
    assert queue.pop_request() is embeddings
    assert db.hit_count == 1 and db.miss_count == 1
    assert not hasattr(embeddings, "history_prompt_key")
    assert not hasattr(embeddings, "last_decode_len")


def test_peek_pin_then_pop_returns_same_request(installed):
    queue, db = installed

    long_prompt = [9]
    seed_history(db, long_prompt, [3000])
    target = make_request("target", long_prompt)
    other = make_request("other", [8])
    queue.add_request(other)
    queue.add_request(target)

    assert queue.peek_request() is target
    assert queue.pop_request() is target
    assert queue.pop_request() is other


def test_recovery_requests_pop_first(installed):
    queue, db = installed

    long_prompt = [7]
    seed_history(db, long_prompt, [5000])
    fresh_long = make_request("fresh-long", long_prompt)
    recovery = make_request("recovery", [6], num_computed_tokens=10)
    queue.add_request(fresh_long)
    queue.add_request(recovery)

    assert queue.pop_request() is recovery
    assert queue.pop_request() is fresh_long


def test_iter_follows_admission_order(installed):
    queue, db = installed

    seed_history(db, [1], [100])
    seed_history(db, [2], [4000])
    seed_history(db, [3], [4000])  # ties with [2]: keeps arrival order

    short = make_request("short", [1])
    long_first = make_request("long-first", [2])
    long_second = make_request("long-second", [3])
    recovery = make_request("recovery", [4], num_computed_tokens=5)
    for request in (short, long_first, long_second, recovery):
        queue.add_request(request)

    expected = [recovery, long_first, long_second, short]
    assert list(queue) == expected

    # Iteration is a pure read: no pin, no admission stats, no mutation.
    assert db.hit_count == 0 and db.miss_count == 0
    assert queue._pinned_request_id is None
    assert len(queue) == 4

    assert [queue.pop_request() for _ in range(4)] == expected


def test_queue_contract_methods(installed):
    queue, _ = installed

    request_a = make_request("a", [1])
    request_b = make_request("b", [2])
    queue.add_request(request_a)
    queue.add_request(request_b)

    assert len(queue) == 2
    assert bool(queue)
    assert request_a in queue
    assert request_b in queue
    assert list(queue) == [request_a, request_b]

    queue.remove_request(request_a)
    assert request_a not in queue
    assert len(queue) == 1

    queue.prepend_request(request_a)  # back at the front of the FCFS list
    assert list(queue) == [request_a, request_b]


def test_add_request_invalidates_peek_pin(installed):
    queue, db = installed

    seed_history(db, [20], [4000])
    target = make_request("target", [20])
    queue.add_request(target)

    assert queue.peek_request() is target  # pins target

    # A higher-scored late arrival must clear the pin: re-selection picks it
    # over the pinned target (a stale pin would pop target first).
    seed_history(db, [30], [9000])
    late = make_request("late", [30])
    queue.add_request(late)

    assert queue.pop_request() is late
    assert queue.pop_request() is target


def test_pop_counts_hit_and_miss_once_each(installed):
    queue, db = installed

    seed_history(db, [1], [100])
    hit = make_request("hit", [1])
    miss = make_request("miss", [2])
    queue.add_request(hit)
    queue.add_request(miss)

    assert db.hit_count == 0 and db.miss_count == 0  # add/peek never count
    assert queue.pop_request() is hit
    assert queue.pop_request() is miss
    assert db.hit_count == 1
    assert db.miss_count == 1
    # Admission records the prediction on the request (SGLang's
    # req.last_decode_len): the retraction path reads it without re-hashing.
    assert hit.last_decode_len == pytest.approx(100.0)
    assert not hasattr(miss, "last_decode_len")


def test_waiting_scan_memoizes_prompt_key_once_per_request(installed):
    queue, db = installed

    seed_history(db, [1], [100])
    hit = make_request("hit", [1])
    miss = make_request("miss", [2])
    queue.add_request(hit)
    queue.add_request(miss)

    # The selection scan hashes each waiting request once and memoizes the
    # key on the request; later scans and admissions reuse it (SGLang
    # pre-computes the equivalent key once at arrival).
    with patch("vllm_ascend.core.history_req_lens_scheduler.prompt_key", side_effect=prompt_key) as hash_mock:
        assert queue.peek_request() is hit  # scan: one hash per waiting request
        assert queue.pop_request() is hit  # pinned pop + admission: no re-hash
        assert queue.pop_request() is miss  # re-scan + admission: no re-hash

    assert hash_mock.call_count == 2
    assert hit.history_prompt_key == prompt_key([1])
    assert miss.history_prompt_key == prompt_key([2])


def test_pop_and_peek_raise_on_empty_queue(installed):
    queue, _ = installed

    with pytest.raises(IndexError):
        queue.peek_request()
    with pytest.raises(IndexError):
        queue.pop_request()


def test_prepend_recovery_request_resumes_first(installed):
    queue, db = installed

    seed_history(db, [20], [4000])
    predicted_long = make_request("predicted-long", [20])
    recovery = make_request("recovery", [30], num_computed_tokens=5)
    queue.add_request(predicted_long)
    queue.prepend_request(recovery)  # preempted request returns to the front lane

    assert queue.pop_request() is recovery
    assert queue.pop_request() is predicted_long


# ---------------------------------------------------------------------------
# Record backfill hook
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "recorded"),
    [
        pytest.param(RequestStatus.FINISHED_STOPPED, True, id="stopped"),
        pytest.param(RequestStatus.FINISHED_LENGTH_CAPPED, True, id="length-capped"),
        pytest.param(RequestStatus.FINISHED_ABORTED, False, id="aborted"),
        pytest.param(RequestStatus.FINISHED_IGNORED, False, id="ignored"),
    ],
)
def test_record_hook_records_only_natural_completions(status, recorded):
    scheduler, _, db = install_queue()

    request = make_request("done", [1, 2, 3], num_output_tokens=3000, status=status)
    # The stub _free_request is a no-op, so the record hook alone is exercised.
    scheduler._free_request(request)

    # Censored (aborted) and ignored decodes are not natural lengths; SGLang
    # does not record them either.
    expected = pytest.approx(3000.0) if recorded else None
    assert db.predict(prompt_key([1, 2, 3])) == expected
    assert db.record_count == (1 if recorded else 0)


def test_record_hook_never_double_records():
    scheduler, _, db = install_queue()

    finished = make_request("done", [4], num_output_tokens=100, status=RequestStatus.FINISHED_STOPPED)
    scheduler._free_request(finished)
    scheduler._free_request(finished)

    assert db.record_count == 1


def test_record_hook_swallows_errors():
    scheduler, _, db = install_queue()

    record_calls: list[str] = []

    def failing_record(request_id, request):
        record_calls.append(request_id)
        raise RuntimeError("record failed")

    db.record_request = failing_record

    original_calls: list[str] = []

    def original_free(request, *args, **kwargs):
        original_calls.append(request.request_id)
        return "freed"

    scheduler._free_request = original_free
    _install_record_hook(scheduler, db)

    finished = make_request("done", [1], num_output_tokens=100, status=RequestStatus.FINISHED_STOPPED)

    # The record attempt fires (natural completion passes the status guard)
    # and its failure must be swallowed: no propagation, and the original
    # _free_request still runs exactly once with its return value preserved.
    assert scheduler._free_request(finished) == "freed"
    assert record_calls == ["done"]
    assert original_calls == ["done"]
    assert db.record_count == 0


def test_hook_propagates_original_method_errors():
    scheduler, _, db = install_queue()

    def failing_original(*args, **kwargs):
        raise RuntimeError("free failed")

    scheduler._free_request = failing_original
    _install_record_hook(scheduler, db)

    finished = make_request("done", [1], status=RequestStatus.FINISHED_STOPPED)

    # The catch-all guards recording only; scheduler errors must surface.
    # Recording itself happens before the original call and still succeeds.
    with pytest.raises(RuntimeError, match="free failed"):
        scheduler._free_request(finished)

    assert db.record_count == 1


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def test_install_is_idempotent():
    scheduler = make_scheduler()

    _, queue, _ = install_queue(scheduler)

    assert install_history_req_lens_waiting_queue(scheduler, max_db_size=128, window_size=3) is queue


def test_install_rejects_non_fcfs_scheduler():
    scheduler = make_scheduler(SchedulingPolicy.PRIORITY)

    with pytest.raises(ValueError, match="requires FCFS"):
        install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)


def test_install_rejects_after_request_admission():
    scheduler = make_scheduler()
    scheduler.waiting.add_request(make_request("waiting", [1]))

    with pytest.raises(RuntimeError, match="before request admission"):
        install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)


def test_install_preserves_queued_workload_tally():
    tally = QueuedWorkloadTally()
    scheduler = make_scheduler(tally=tally)
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    assert isinstance(scheduler.waiting, TalliedRequestQueue)

    long = make_request("long", [1] * 1024)
    short = make_request("short", [2] * 128)
    recovery = make_request("recovery", [3] * 512, status=RequestStatus.PREEMPTED, num_computed_tokens=384)
    scheduler.waiting.add_request(long)
    scheduler.waiting.add_request(short)
    scheduler.waiting.prepend_request(recovery)

    workload = tally.summary()
    assert (workload.num_prefill_requests, workload.sum_prefill_tokens) == (2, 1152)
    assert (workload.num_decode_requests, workload.sum_decode_kv_tokens) == (1, 384)

    assert scheduler.waiting.pop_request() is recovery
    assert tally.summary().num_decode_requests == 0
    assert scheduler.waiting.pop_request() is long
    assert tally.summary().sum_prefill_tokens == 128
    scheduler.waiting.remove_requests([short])
    assert tally.summary().num_prefill_requests == 0


@pytest.mark.parametrize(
    ("scheduler_cls", "base_cls"),
    [(HistoryReqLensScheduler, Scheduler), (HistoryReqLensAsyncScheduler, AsyncScheduler)],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_scheduler_only_installs_queue_when_enabled(enabled, scheduler_cls, base_cls):
    vllm_config = SimpleNamespace()
    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            history_req_lens_config=SimpleNamespace(enabled=enabled, max_db_size=64, window_size=6)
        )
    )

    def initialize_scheduler(scheduler, *args, **kwargs):
        scheduler.__dict__.update(vars(make_scheduler()))
        scheduler.vllm_config = kwargs["vllm_config"]

    with (
        patch.object(base_cls, "__init__", initialize_scheduler),
        patch("vllm_ascend.ascend_config.init_ascend_config", return_value=ascend_config),
    ):
        scheduler = scheduler_cls(vllm_config=vllm_config)

    assert isinstance(scheduler.waiting, HistoryReqLensRequestQueue) is enabled


# ---------------------------------------------------------------------------
# Retraction order (running list)
# ---------------------------------------------------------------------------


def test_retraction_key_uses_max_of_stored_prediction_and_output_len():
    predicted_long = make_request("a", [1], last_decode_len=100)  # recorded at admission (history hit)
    decoded_long = make_request("b", [2], num_output_tokens=3000)  # current length dominates
    no_history = make_request("c", [3])  # admission miss: no attribute at all

    assert retraction_key(predicted_long) == pytest.approx(100.0)
    assert retraction_key(decoded_long) == pytest.approx(3000.0)
    assert retraction_key(no_history) == 0.0


@pytest.mark.parametrize(
    ("keys", "cursor", "scheduled", "expected"),
    [
        # Largest retraction key after the cursor wins.
        pytest.param([100, 5000, 10], 0, (), 1, id="largest-key"),
        # Equal keys keep the stock LIFO victim (rightmost candidate). Two or
        # more eligible candidates after the cursor are required to catch a
        # ``>=`` -> ``>`` regression in _select_victim().
        pytest.param([0, 0, 0], 0, (), 2, id="lifo-tie-cold-db"),
        pytest.param([0, 500, 500, 500], 0, (), 3, id="lifo-tie-equal-keys"),
        # Requests already scheduled into this step's batch are not eligible.
        pytest.param([0, 5000, 10], 0, (1,), 2, id="scheduled-excluded"),
        # Requests before the cursor are never victims (they would shift the
        # list under upstream's unchanged req_index).
        pytest.param([9000, 10, 100], 1, (), 2, id="never-before-cursor"),
        # The failing request at the cursor is not its own victim while
        # candidates remain after the cursor.
        pytest.param([5000, 100], 0, (), 1, id="failing-not-own-victim"),
        # Nothing eligible after the cursor: fall back to the cursor request,
        # so upstream's `preempted_req == request: break` aborts the loop as
        # in stock instead of popping an out-of-position victim.
        pytest.param([100, 5000], 1, (), 1, id="fallback-cursor-at-tail"),
        pytest.param([100, 5000], 0, (1,), 0, id="fallback-all-after-scheduled"),
    ],
)
def test_retraction_victim_selection(db, keys, cursor, scheduled, expected):
    requests = [make_request(f"r{index}", [index + 1], last_decode_len=key) for index, key in enumerate(keys)]
    running = make_running_list(db, *requests)
    for index in scheduled:
        running.note_scheduled(requests[index].request_id)
    running.note_attempted(requests[cursor])

    # [-1] selects the victim and pins it; pop() removes that same victim.
    assert running[-1] is requests[expected]
    assert running.pop() is requests[expected]


def test_decoded_length_dominates_prediction(db):
    predicted = make_request("predicted", [1], last_decode_len=100)
    decoded = make_request("decoded", [2], num_output_tokens=3000)
    running = make_running_list(db, predicted, decoded)
    running.note_attempted(predicted)

    assert running[-1] is decoded  # max(100, 0) vs max(0, 3000)


def test_pop_without_pin_keeps_stock_fifo_drain_order(db):
    old = make_request("old", [1])
    newest = make_request("newest", [2])
    running = make_running_list(db, old, newest)

    # reset_prefix_cache drains with bare pop() calls (no [-1] query) and
    # must keep reverse order so preempted requests are re-admitted FIFO.
    assert running.pop() is newest
    assert running.pop() is old


def test_clear_step_schedule_drops_stale_victim_pin(db):
    small = make_request("small", [1], last_decode_len=10)
    big = make_request("big", [2], last_decode_len=900)
    tail = make_request("tail", [3], last_decode_len=20)
    running = make_running_list(db, small, big, tail)
    running.note_attempted(small)  # cursor at index 0: big and tail are candidates

    # An aborted preemption attempt leaves its victim pinned -- here the
    # mid-list request with the highest retraction key, not the tail.
    assert running[-1] is big

    # The next schedule() starts with clear_step_schedule (see
    # _install_retraction_rewrap_hook): the pin must not outlive its step.
    running.clear_step_schedule()

    # A bare pop (the reset_prefix_cache drain) follows stock order.
    assert [running.pop() for _ in range(3)] == [tail, big, small]


@pytest.mark.parametrize(
    ("mutation", "expected_pop"),
    [
        pytest.param("append", "late", id="append"),
        pytest.param("insert", "other", id="insert"),
        pytest.param("remove", "other", id="remove"),
        pytest.param("delitem", "other", id="delitem"),
        pytest.param("clear", None, id="clear"),
    ],
)
def test_running_list_mutations_clear_the_pin(db, mutation, expected_pop):
    anchor = make_request("anchor", [1])
    victim = make_request("victim", [2], last_decode_len=5000)
    other = make_request("other", [3])
    running = make_running_list(db, anchor, victim, other)
    running.note_attempted(anchor)

    assert running[-1] is victim  # pins the predicted-long request

    if mutation == "append":
        running.append(make_request("late", [4]))
    elif mutation == "insert":
        running.insert(0, make_request("late", [4]))
    elif mutation == "remove":
        running.remove(anchor)
    elif mutation == "delitem":
        del running[0]
    else:
        running.clear()

    if expected_pop is None:
        assert not running
        return
    assert running.pop().request_id == expected_pop  # stock pop, not the stale pin


def test_allocate_tracker_records_scheduled_requests():
    scheduler = make_scheduler()
    scheduled = make_request("scheduled", [1])
    failed = make_request("failed", [2])
    # A successful allocate_slots marks the request as scheduled this step; a
    # None return (allocation failure -> preemption point) does not.
    scheduler.kv_cache_manager = SimpleNamespace(
        allocate_slots=lambda request, *a, **k: None if request is failed else object()
    )
    install_queue(scheduler)
    running = scheduler.running

    scheduler.kv_cache_manager.allocate_slots(scheduled, 0, 1)
    scheduler.kv_cache_manager.allocate_slots(failed, 0, 1)

    assert running._scheduled_this_step == {"scheduled"}
    assert running._attempted_request is failed  # cursor anchors on the failing request


def test_rewrap_hook_clears_step_schedule_each_call():
    scheduler, _, _ = install_queue()

    scheduler.running.note_scheduled("stale")
    scheduler.schedule()

    assert scheduler.running._scheduled_this_step == set()


@pytest.mark.parametrize("raises", [False, True], ids=["normal-return", "exception"])
def test_rewrap_hook_clears_pin_on_exit(raises):
    scheduler = make_scheduler()
    short = make_request("short", [1])
    predicted_long = make_request("predicted-long", [2], last_decode_len=900)
    tail = make_request("tail", [3])
    scheduler.running.extend([short, predicted_long, tail])

    def aborted_preemption_schedule(*args, **kwargs):
        running = scheduler.running
        # The retraction query pins the predicted-long request; the preemption
        # attempt aborts and never pops it. The entry clear_step_schedule()
        # has already run, so only the finally cleanup can drop this pin.
        running.note_attempted(running[0])
        assert running[-1] is predicted_long
        if raises:
            raise RuntimeError("aborted mid-loop")
        return None

    # Assign BEFORE installing: the hook captures this as its original.
    scheduler.schedule = aborted_preemption_schedule
    install_queue(scheduler)

    running = scheduler.running
    if raises:
        with pytest.raises(RuntimeError, match="aborted mid-loop"):
            scheduler.schedule()
    else:
        scheduler.schedule()  # normal return after the aborted preemption attempt

    # The finally clear runs on both exits: no pin (nor cursor anchor)
    # survives the step for the next bare pop() -- e.g. the reset_prefix_cache
    # drain -- to consume in the wrong order.
    assert running._pinned_request is None
    assert running._attempted_request is None
    assert [running.pop() for _ in range(3)] == [tail, predicted_long, short]


def test_install_wraps_running_list():
    scheduler, _, db = install_queue()

    assert isinstance(scheduler.running, RetractOrderRunningList)
    assert scheduler.running.db is db


def test_rewrap_hook_restores_wrapper_after_wholesale_replacement():
    scheduler, _, db = install_queue()

    first = make_request("first", [1])
    second = make_request("second", [2])
    scheduler.running.extend([first, second])

    # update_from_output removing >=2 finished requests goes through
    # self.running = remove_all(...), which returns a NEW plain list and
    # silently discards the wrapper (the LIFO fallback regression).
    scheduler.running = [first, second]
    assert type(scheduler.running) is list

    scheduler.schedule()  # victim selection happens inside schedule()

    assert isinstance(scheduler.running, RetractOrderRunningList)
    assert scheduler.running.db is db
    assert list(scheduler.running) == [first, second]
    # victim selection works again after the restore
    second.last_decode_len = 5000
    scheduler.running.note_attempted(first)
    assert scheduler.running[-1] is second


def test_rewrap_hook_is_noop_while_wrapper_is_intact():
    scheduler, _, db = install_queue()

    wrapped = scheduler.running
    scheduler.schedule()

    assert scheduler.running is wrapped
    assert scheduler.running.db is db


# ---------------------------------------------------------------------------
# Real FCFS Scheduler loop regression (stock upstream schedule(), no stubs)
# ---------------------------------------------------------------------------


def _make_history_fcfs_scheduler(block_size: int = 16, num_blocks: int = 1000):
    """A real ``HistoryReqLensScheduler`` running the stock upstream FCFS loop.

    ``HistoryReqLensScheduler`` is the sync scheduler selected by platform.py
    when ``history_req_lens_config.enabled``; it only installs the history
    queue and hooks and leaves ``schedule()`` untouched, so this exercises the
    exact production path the policy hooks into (waiting, running,
    ``_free_request``, ``allocate_slots``).
    """
    vllm_config = create_vllm_config(
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        block_size=block_size,
    )
    vllm_config.kv_transfer_config = None
    vllm_config.additional_config = {"scheduler_config": {"history_req_lens_config": {"enabled": True}}}

    scheduler = create_scheduler(vllm_config, num_blocks=num_blocks, scheduler_cls=HistoryReqLensScheduler)
    # These fixtures assert legacy V1 scheduler output structures.
    scheduler.use_v2_model_runner = False
    return scheduler


def test_history_retraction_in_real_fcfs_scheduler_loop():
    """Victim selection inside the real upstream running loop.

    running = [A, B, C, D]: A is skipped this step (``num_new_tokens == 0``),
    B fails KV allocation, C carries the highest retraction key, D stays
    schedulable. The victim must be C -- never A (skipped before the cursor
    and absent from the scheduled set) nor the failing request itself -- and
    every request behind the cursor must still be scheduled.
    """
    block_size = 16
    scheduler = _make_history_fcfs_scheduler(block_size=block_size)
    requests = [
        create_request(request_id=i, num_tokens=4 * block_size, max_tokens=8, block_size=block_size)
        for i in range(1, 5)
    ]
    for request in requests:
        scheduler.add_request(request)

    first = scheduler.schedule()
    scheduler.update_from_output(first, create_model_runner_output(requests))
    assert scheduler.running == requests
    skipped, failing, victim, schedulable = requests

    # A is skipped (num_new_tokens == 0): absent from the scheduled set while
    # sitting BEFORE the loop cursor when B fails.
    skipped.num_computed_tokens = skipped.num_tokens_with_spec + skipped.num_output_placeholders
    # C decodes longest: highest retraction key (max(last_decode_len, output)).
    victim.last_decode_len = 5000.0

    # Arm B's allocation failure BENEATH the tracker installed at __init__:
    # re-arming the tracker around the raw mock keeps the cursor anchor
    # (note_attempted) recorded on the failed attempt too, which is exactly
    # the wiring this regression pins.
    real_allocate = type(scheduler.kv_cache_manager).allocate_slots.__get__(scheduler.kv_cache_manager)
    failed = {"done": False}

    def allocate(request, num_new_tokens, **kwargs):
        if not failed["done"] and request.request_id == failing.request_id:
            failed["done"] = True
            return None
        return real_allocate(request, num_new_tokens, **kwargs)

    scheduler.kv_cache_manager.allocate_slots = allocate
    _install_step_schedule_tracker(scheduler)

    output = scheduler.schedule()

    # C is the victim; A is skipped, B (retried after the preemption) and D
    # are scheduled, and the running queue keeps its order minus the victim.
    assert victim.request_id in output.preempted_req_ids
    assert victim.status == RequestStatus.PREEMPTED
    assert skipped.request_id not in output.num_scheduled_tokens
    assert failing.request_id in output.num_scheduled_tokens
    assert schedulable.request_id in output.num_scheduled_tokens
    assert [r.request_id for r in scheduler.running] == [
        skipped.request_id,
        failing.request_id,
        schedulable.request_id,
    ]
