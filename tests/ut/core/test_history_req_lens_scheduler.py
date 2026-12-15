#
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
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from vllm_ascend.core.history_req_lens_scheduler import (
    HistoryReqLensAsyncScheduler,
    HistoryReqLensDB,
    HistoryReqLensRequestQueue,
    RetractOrderRunningList,
    _install_record_hook,
    install_history_req_lens_waiting_queue,
    prompt_key,
    retraction_key,
)


def make_scheduler(policy: SchedulingPolicy = SchedulingPolicy.FCFS):
    return SimpleNamespace(
        policy=policy,
        waiting=create_request_queue(policy),
        running=[],
        finished_req_ids=set(),
        requests={},
        schedule=lambda *a, **k: None,
        _free_request=lambda *a, **k: None,
        kv_cache_manager=SimpleNamespace(allocate_slots=lambda *a, **k: None),
    )


def make_request(
    request_id: str,
    prompt_token_ids: list[int] | None,
    *,
    status: RequestStatus = RequestStatus.WAITING,
    num_computed_tokens: int = 0,
    num_output_tokens: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        num_computed_tokens=num_computed_tokens,
        num_output_tokens=num_output_tokens,
        status=status,
    )


def seed_history(db: HistoryReqLensDB, prompt_token_ids: list[int], output_lens: list[int]) -> None:
    for length in output_lens:
        db.record(prompt_key(prompt_token_ids), length)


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


def test_record_request_falls_back_to_output_token_ids():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    request = SimpleNamespace(
        request_id="r1",
        prompt_token_ids=[7],
        output_token_ids=[1, 2, 3],
    )
    db.record_request("r1", request)

    assert db.predict(prompt_key([7])) == pytest.approx(3.0)


def test_record_request_skips_tokenless_requests():
    db = HistoryReqLensDB(max_size=16, window_size=6)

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


def test_pop_orders_by_predicted_decode_length():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

    short_prompt = [10, 11]
    long_prompt = [20, 21]
    fresh_prompt = [30, 31]
    seed_history(db, short_prompt, [100])
    seed_history(db, long_prompt, [4000])

    requests = [
        make_request("short", short_prompt),
        make_request("long", long_prompt),
        make_request("fresh", fresh_prompt),
    ]
    for request in requests:
        queue.add_request(request)

    assert queue.pop_request() is requests[1]  # predicted 4000 first
    assert queue.pop_request() is requests[0]  # predicted 100 second
    assert queue.pop_request() is requests[2]  # no history keeps FCFS tail


def test_equal_scores_keep_fcfs_arrival_order():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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

    assert queue.pop_request() is first
    assert queue.pop_request() is second


def test_embeddings_request_takes_history_miss_path():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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


def test_peek_pin_then_pop_returns_same_request():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

    long_prompt = [9]
    seed_history(db, long_prompt, [3000])
    target = make_request("target", long_prompt)
    other = make_request("other", [8])
    queue.add_request(other)
    queue.add_request(target)

    assert queue.peek_request() is target
    assert queue.pop_request() is target
    assert queue.pop_request() is other


def test_recovery_requests_pop_first():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

    long_prompt = [7]
    seed_history(db, long_prompt, [5000])
    fresh_long = make_request("fresh-long", long_prompt)
    recovery = make_request("recovery", [6], num_computed_tokens=10)
    queue.add_request(fresh_long)
    queue.add_request(recovery)

    assert queue.pop_request() is recovery
    assert queue.pop_request() is fresh_long


def test_queue_contract_methods():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)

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


def test_add_request_invalidates_peek_pin():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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


def test_pop_counts_hit_and_miss_once_each():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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


def test_waiting_scan_memoizes_prompt_key_once_per_request():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

    seed_history(db, [1], [100])
    hit = make_request("hit", [1])
    miss = make_request("miss", [2])
    queue.add_request(hit)
    queue.add_request(miss)

    # The selection scan hashes each waiting request once and memoizes the
    # key on the request; later scans and admissions reuse it (SGLang
    # pre-computes the equivalent key once at arrival).
    with patch(
        "vllm_ascend.core.history_req_lens_scheduler.prompt_key", side_effect=prompt_key
    ) as hash_mock:
        assert queue.peek_request() is hit  # scan: one hash per waiting request
        assert queue.pop_request() is hit  # pinned pop + admission: no re-hash
        assert queue.pop_request() is miss  # re-scan + admission: no re-hash

    assert hash_mock.call_count == 2
    assert hit.history_prompt_key == prompt_key([1])
    assert miss.history_prompt_key == prompt_key([2])


def test_pop_and_peek_raise_on_empty_queue():
    scheduler = make_scheduler()
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    queue = scheduler.waiting

    with pytest.raises(IndexError):
        queue.peek_request()
    with pytest.raises(IndexError):
        queue.pop_request()


def test_prepend_recovery_request_resumes_first():
    scheduler = make_scheduler()
    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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


def test_record_hook_backfills_finished_requests():
    scheduler = make_scheduler()
    db = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6).db

    finished = make_request("done", [1, 2, 3], num_output_tokens=3000, status=RequestStatus.FINISHED_STOPPED)
    scheduler._free_request(finished)

    assert db.predict(prompt_key([1, 2, 3])) == pytest.approx(3000.0)


def test_record_hook_skips_aborted_and_ignored_requests():
    scheduler = make_scheduler()
    db = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6).db

    scheduler._free_request(make_request("aborted", [1], num_output_tokens=50, status=RequestStatus.FINISHED_ABORTED))
    scheduler._free_request(make_request("ignored", [2], num_output_tokens=50, status=RequestStatus.FINISHED_IGNORED))

    # Censored (aborted) and ignored decodes are not natural lengths; SGLang
    # does not record them either.
    assert db.predict(prompt_key([1])) is None
    assert db.predict(prompt_key([2])) is None
    assert db.record_count == 0


def test_record_hook_never_double_records():
    scheduler = make_scheduler()
    db = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6).db

    finished = make_request("done", [4], num_output_tokens=100, status=RequestStatus.FINISHED_STOPPED)
    scheduler._free_request(finished)
    scheduler._free_request(finished)

    assert db.record_count == 1


def test_record_hook_swallows_errors():
    scheduler = make_scheduler()
    db = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6).db

    # A raising requests access must not break the wrapped call, and the
    # wrapped call must still run (the original method's behavior surfaced).
    broken = SimpleNamespace(request_id="broken")  # no prompt_token_ids/status
    scheduler._free_request(broken)

    assert db.record_count == 0


def test_hook_propagates_original_method_errors():
    scheduler = make_scheduler()
    db = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6).db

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

    queue = install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)

    assert (
        install_history_req_lens_waiting_queue(scheduler, max_db_size=128, window_size=3)
        is queue
    )


def test_install_rejects_non_fcfs_scheduler():
    scheduler = make_scheduler(SchedulingPolicy.PRIORITY)

    with pytest.raises(ValueError, match="requires FCFS"):
        install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)


def test_install_rejects_after_request_admission():
    scheduler = make_scheduler()
    scheduler.waiting.add_request(make_request("waiting", [1]))

    with pytest.raises(RuntimeError, match="before request admission"):
        install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)


@pytest.mark.parametrize("enabled", [False, True])
def test_async_scheduler_only_installs_queue_when_enabled(enabled):
    vllm_config = SimpleNamespace()
    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            history_req_lens_config=SimpleNamespace(
                enabled=enabled,
                max_db_size=64,
                window_size=6,
            )
        )
    )

    def initialize_async_scheduler(scheduler, *args, **kwargs):
        scheduler.vllm_config = kwargs["vllm_config"]
        scheduler.policy = SchedulingPolicy.FCFS
        scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
        scheduler.running = []
        scheduler.finished_req_ids = set()
        scheduler.requests = {}
        scheduler.schedule = lambda *args, **kwargs: None
        scheduler._free_request = lambda *args, **kwargs: None
        scheduler.kv_cache_manager = SimpleNamespace(
            allocate_slots=lambda *args, **kwargs: None
        )

    with (
        patch.object(AsyncScheduler, "__init__", initialize_async_scheduler),
        patch("vllm_ascend.ascend_config.init_ascend_config", return_value=ascend_config),
    ):
        scheduler = HistoryReqLensAsyncScheduler(vllm_config=vllm_config)

    assert isinstance(scheduler.waiting, HistoryReqLensRequestQueue) is enabled


# ---------------------------------------------------------------------------
# Retraction order (running list)
# ---------------------------------------------------------------------------


def make_running_list(db: HistoryReqLensDB, *requests) -> RetractOrderRunningList:
    return RetractOrderRunningList(db, list(requests))


def test_retraction_key_uses_max_of_stored_prediction_and_output_len():
    predicted_long = make_request("a", [1])
    predicted_long.last_decode_len = 100  # recorded at admission (history hit)
    decoded_long = make_request("b", [2], num_output_tokens=3000)  # current length dominates
    no_history = make_request("c", [3])  # admission miss: no attribute at all

    assert retraction_key(predicted_long) == pytest.approx(100.0)
    assert retraction_key(decoded_long) == pytest.approx(3000.0)
    assert retraction_key(no_history) == 0.0


def test_retraction_victim_is_largest_retraction_key():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    # The admission-time prediction picks the victim...
    predicted_100 = make_request("predicted-100", [1])
    predicted_100.last_decode_len = 100
    predicted_5000 = make_request("predicted-5000", [2])
    predicted_5000.last_decode_len = 5000
    running = make_running_list(db, predicted_100, predicted_5000)
    assert running[-1] is predicted_5000

    # ...until the already-decoded length dominates the prediction.
    decoded_3000 = make_request("decoded-3000", [3], num_output_tokens=3000)
    running = make_running_list(db, predicted_100, decoded_3000)
    assert running[-1] is decoded_3000  # max(100, 0) vs max(0, 3000)


def test_retraction_ties_keep_stock_lifo_victim():
    db = HistoryReqLensDB(max_size=16, window_size=6)  # no history at all

    first = make_request("first", [1])
    second = make_request("second", [2])
    running = make_running_list(db, first, second)

    assert running[-1] is second  # upstream baseline choice


def test_victim_excludes_requests_scheduled_this_step():
    db = HistoryReqLensDB(max_size=16, window_size=6)
    scheduled_long = make_request("scheduled-long", [1])
    scheduled_long.last_decode_len = 5000
    eligible = make_request("eligible", [2])
    eligible.last_decode_len = 100
    running = make_running_list(db, scheduled_long, eligible)
    running.note_scheduled("scheduled-long")  # already in this step's batch

    # Picking the scheduled request would leave it inside SchedulerOutput
    # while its blocks are freed -> model runner KeyError on req_id_to_index.
    assert running[-1] is eligible


def test_victim_falls_back_to_lifo_when_all_scheduled():
    db = HistoryReqLensDB(max_size=16, window_size=6)
    first = make_request("first", [1])
    second = make_request("second", [2])
    running = make_running_list(db, first, second)
    running.note_scheduled("first")
    running.note_scheduled("second")

    assert running[-1] is second  # stock LIFO victim: the real last element
    assert running.pop() is second


def test_allocate_tracker_records_scheduled_requests():
    scheduler = make_scheduler()
    scheduled = make_request("scheduled", [1])
    failed = make_request("failed", [2])
    # A successful allocate_slots marks the request as scheduled this step; a
    # None return (allocation failure -> preemption point) does not.
    scheduler.kv_cache_manager = SimpleNamespace(
        allocate_slots=lambda request, *a, **k: None if request is failed else object()
    )
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    running = scheduler.running

    scheduler.kv_cache_manager.allocate_slots(scheduled, 0, 1)
    scheduler.kv_cache_manager.allocate_slots(failed, 0, 1)

    assert running._scheduled_this_step == {"scheduled"}


def test_rewrap_hook_clears_step_schedule_each_call():
    scheduler = make_scheduler()
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)

    scheduler.running.note_scheduled("stale")
    scheduler.schedule()

    assert scheduler.running._scheduled_this_step == set()


def test_pop_removes_the_pinned_victim():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    short = make_request("short", [1])
    long = make_request("long", [2])
    long.last_decode_len = 5000
    running = make_running_list(db, short, long)

    assert running[-1] is long
    assert running.pop() is long  # same victim as the [-1] query
    assert list(running) == [short]


def test_pop_without_pin_keeps_stock_fifo_drain_order():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    old = make_request("old", [1])
    newest = make_request("newest", [2])
    running = make_running_list(db, old, newest)

    # reset_prefix_cache drains with bare pop() calls (no [-1] query) and
    # must keep reverse order so preempted requests are re-admitted FIFO.
    assert running.pop() is newest
    assert running.pop() is old


def test_clear_step_schedule_drops_stale_victim_pin():
    db = HistoryReqLensDB(max_size=16, window_size=6)
    small = make_request("small", [1])
    small.last_decode_len = 10
    big = make_request("big", [2])
    big.last_decode_len = 900
    tail = make_request("tail", [3])
    tail.last_decode_len = 20
    running = make_running_list(db, small, big, tail)

    # An aborted preemption attempt leaves its victim pinned -- here the
    # mid-list request with the highest retraction key, not the tail.
    assert running[-1] is big

    # The next schedule() starts with clear_step_schedule (see
    # _install_retraction_rewrap_hook): the pin must not outlive its step.
    running.clear_step_schedule()

    # A bare pop (the reset_prefix_cache drain) follows stock order.
    assert running.pop() is tail
    assert running.pop() is big
    assert running.pop() is small


def test_append_invalidates_stale_pin():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    predicted_long = make_request("predicted-long", [1])
    predicted_long.last_decode_len = 5000
    running = make_running_list(db, predicted_long)

    assert running[-1] is running[0]  # pins the predicted-long request
    late = make_request("late", [2])
    running.append(late)  # aborted preemption attempt: pin must be dropped

    assert running.pop() is late  # stock semantics, not the stale pin


def test_other_mutations_clear_the_pin():
    db = HistoryReqLensDB(max_size=16, window_size=6)

    victim = make_request("victim", [1])
    victim.last_decode_len = 5000
    other = make_request("other", [2])
    running = make_running_list(db, victim, other)

    assert running[-1] is victim  # pins the predicted-long request
    running.remove(victim)  # mutation clears the pin
    assert running.pop() is other  # stock pop, not the stale pin

    running.insert(0, victim)  # list = [victim]
    assert running[-1] is victim  # still selectable by prediction
    assert running.pop() is victim  # pinned victim popped

    running.insert(0, other)  # list = [other]
    running.append(victim)  # list = [other, victim]
    del running[1]  # delitem clears the pin
    assert running.pop() is other  # stock pop: actual last element

    running.clear()
    assert len(running) == 0


def test_install_wraps_running_list():
    scheduler = make_scheduler()

    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)

    assert isinstance(scheduler.running, RetractOrderRunningList)
    assert scheduler.running.db is scheduler._history_req_lens_db


def test_rewrap_hook_restores_wrapper_after_wholesale_replacement():
    scheduler = make_scheduler()
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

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
    assert scheduler.running[-1] is second


def test_rewrap_hook_is_noop_while_wrapper_is_intact():
    scheduler = make_scheduler()
    install_history_req_lens_waiting_queue(scheduler, max_db_size=64, window_size=6)
    db = scheduler._history_req_lens_db

    wrapped = scheduler.running
    scheduler.schedule()

    assert scheduler.running is wrapped
    assert scheduler.running.db is db
