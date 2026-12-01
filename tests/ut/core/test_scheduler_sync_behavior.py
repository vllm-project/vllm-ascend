# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Behavior tests covering synced Ascend schedulers across vLLM versions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import FinishReason
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_STAGES,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import (
    create_dyntra_lb_scheduler,
    make_dyntra_test_config,
)
from tests.ut.kv_offload.utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.ascend_config import FinegrainedTPConfig, clear_ascend_config
from vllm_ascend.core.dyntra_lb_scheduler import (
    AsyncDyntraLBScheduler,
    DyntraLBScheduler,
    get_dyntra_lb_request_block_num,
)
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeReqInfo,
    RecomputeScheduler,
)
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc
from vllm_ascend.utils import vllm_version_is

_UPSTREAM_SCHEDULER = next(
    cls
    for cls in BalanceScheduler.__mro__
    if cls.__module__ == "vllm.v1.core.sched.scheduler" and cls.__name__ == "Scheduler"
)


def _make_scheduler(
    scheduler_cls: type[Any],
    *,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 512,
    block_size: int = 16,
    num_blocks: int = 1000,
    with_connector: bool = True,
    balance_enabled: bool = False,
    max_async_kv_loads_per_step: int | None = None,
    max_num_inflight_kv_loads: int | None = None,
    async_scheduling: bool = False,
    policy: str = "fcfs",
    additional_config: dict | None = None,
) -> Any:
    cfg = make_dyntra_test_config(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
    )
    if not with_connector:
        cfg.kv_transfer_config = None
    cfg.scheduler_config.async_scheduling = async_scheduling
    cfg.scheduler_config.policy = policy
    cfg.scheduler_config.max_num_inflight_kv_loads = max_num_inflight_kv_loads
    if not vllm_version_is("0.34.0"):
        cfg.scheduler_config.max_async_kv_loads_per_step = max_async_kv_loads_per_step
    if additional_config is not None:
        cfg.additional_config = additional_config
    elif balance_enabled:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    scheduler: Any = create_dyntra_lb_scheduler(cfg, scheduler_cls=scheduler_cls, num_blocks=num_blocks)
    if scheduler_cls is BalanceScheduler:
        scheduler._balance_enabled = balance_enabled
        if balance_enabled:
            scheduler.balance_queue = [torch.tensor(0), torch.tensor(0)]
    return scheduler


def _assert_parked_reservation(scheduler, request) -> None:
    assert request in scheduler._parked_reservations
    assert request not in scheduler._inflight_prefills
    assert scheduler._inflight_prefill_reserved_blocks() == scheduler._request_remaining_blocks(request)


def _assert_no_kv_load_leaks(scheduler) -> None:
    assert_scheduler_empty(scheduler)
    assert len(scheduler.kv_holding_waiting) == 0
    assert len(scheduler.async_kv_waiting) == 0
    assert not getattr(scheduler, "_lb_confirmed_sync_req_ids", set())
    assert len(scheduler._inflight_prefills) == 0
    assert len(scheduler._parked_reservations) == 0
    assert scheduler._inflight_prefill_reserved_blocks() == 0
    assert len(scheduler._aborted_kv_loads) == 0
    assert all(scheduler._kv_fetch_counts[stage] == 0 for stage in KV_FETCH_STAGES)


def _empty_runner_output(
    *,
    finished_recving: set[str] | None = None,
    invalid_block_ids: set[int] | None = None,
) -> ModelRunnerOutput:
    kv_output = KVConnectorOutput(
        finished_recving=finished_recving,
        invalid_block_ids=invalid_block_ids or set(),
    )
    return ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=kv_output,
    )


# ---------------------------------------------------------------------------
# BalanceScheduler delegation & rank-snapshot freeze/resume
# ---------------------------------------------------------------------------


def test_balance_disabled_delegates_to_upstream_and_increments_step_once(monkeypatch):
    """When disabled, BalanceScheduler delegates directly to upstream and increments current_step once."""
    scheduler = _make_scheduler(BalanceScheduler, with_connector=False, balance_enabled=False)
    upstream_calls = 0
    orig_upstream = _UPSTREAM_SCHEDULER.schedule

    def spy_schedule(self, throttle_prefills: bool = False):
        nonlocal upstream_calls
        upstream_calls += 1
        return orig_upstream(self, throttle_prefills)

    monkeypatch.setattr(_UPSTREAM_SCHEDULER, "schedule", spy_schedule)

    req = create_request(1, num_tokens=16, block_size=16)
    scheduler.add_request(req)
    step_before = scheduler.current_step

    output = scheduler.schedule()

    assert upstream_calls == 1
    assert scheduler.current_step == step_before + 1
    assert req in scheduler.running
    assert output.num_scheduled_tokens[req.request_id] == 16


def test_balance_rank_snapshot_freezes_waiting_and_async_loads_then_resumes():
    """2-rank snapshot progression below -> at cap -> below freezes then resumes."""
    block_size = 16
    scheduler = _make_scheduler(
        BalanceScheduler,
        max_num_seqs=2,
        block_size=block_size,
        with_connector=True,
        balance_enabled=True,
        max_num_inflight_kv_loads=2,
    )

    # Phase 1: below cap (max=1 < 2) -> running request admits normally.
    scheduler.balance_queue = [torch.tensor(0), torch.tensor(1)]
    r_run = create_request(1, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    scheduler.add_request(r_run)
    out1 = scheduler.schedule()
    assert scheduler.running == [r_run]
    assert out1.num_scheduled_tokens[r_run.request_id] == block_size

    # Phase 2: at cap (max=2 == max_num_running_reqs) -> running keeps decoding;
    # both plain waiting and capped async KV loads freeze completely.
    scheduler.update_from_output(out1, create_model_runner_output([r_run]))
    r_wait = create_request(2, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    r_remote = create_request(3, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(r_wait)
    scheduler.add_request(r_remote)
    scheduler.balance_queue = [torch.tensor(1), torch.tensor(2)]

    out2 = scheduler.schedule()
    assert scheduler.running == [r_run]
    assert out2.num_scheduled_tokens == {r_run.request_id: 1}
    assert r_wait in scheduler.waiting
    assert r_remote.status == RequestStatus.WAITING
    assert r_remote in scheduler.async_kv_waiting

    # Phase 3: snapshot drops below cap (max=1 < 2) -> waiting & async load resume.
    scheduler.update_from_output(out2, create_model_runner_output([r_run]))
    scheduler.balance_queue = [torch.tensor(1), torch.tensor(1)]

    out3 = scheduler.schedule()
    assert r_run in scheduler.running
    assert r_wait in scheduler.running
    assert out3.num_scheduled_tokens[r_wait.request_id] == block_size
    assert r_remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r_remote in scheduler.kv_holding_waiting


# ---------------------------------------------------------------------------
# Versioned iteration details / encoder input stats output fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scheduler_cls",
    [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler],
)
def test_versioned_iteration_details_and_encoder_stats_across_schedulers(scheduler_cls):
    """All three copied schedulers emit iteration_details on main and encoder stats on v0.34.0."""
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        block_size=16,
        num_blocks=64,
        with_connector=False,
        balance_enabled=(scheduler_cls is BalanceScheduler),
    )
    scheduler.observability_config.enable_logging_iteration_details = True
    req = create_request(1, num_tokens=16, block_size=16)
    scheduler.add_request(req)

    out = scheduler.schedule()
    assert out.total_num_scheduled_tokens == 16
    if vllm_version_is("0.34.0"):
        assert not hasattr(out, "iteration_details")
        assert not hasattr(out, "ec_manager_metadata")
        assert out.scheduled_encoder_input_stats is None
    else:
        assert out.iteration_details is not None
        assert out.iteration_details.num_prefill_requests == 1


# ---------------------------------------------------------------------------
# DyntraLB KV entrypoints & admission behavior
# ---------------------------------------------------------------------------


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="max_async_kv_loads_per_step requires vLLM main")
@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, DyntraLBRecomputeScheduler])
def test_dyntra_lb_capped_async_kv_load_acceptance(monkeypatch, scheduler_cls):
    """Verify DyntraLB async KV load throttling with per-step cap=1 and inflight cap=2."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_async_kv_loads_per_step=1,
        max_num_inflight_kv_loads=2,
    )
    scheduler._lb_kv_prefetch_enabled = True

    external_alloc_req_ids: list[str] = []
    orig_update = scheduler.connector.update_state_after_alloc

    def counting_update(request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            external_alloc_req_ids.append(request.request_id)
        return orig_update(request, blocks, num_external_tokens)

    monkeypatch.setattr(scheduler.connector, "update_state_after_alloc", counting_update)

    r1 = create_request(1, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    r2 = create_request(2, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    local = create_request(3, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    for req in (r1, r2, local):
        scheduler.add_request(req)

    # Consecutive prepare_dyntra_lb_step calls must not allocate or start loads,
    # and unready async_kv_waiting requests are excluded from LB candidates.
    for _ in range(2):
        candidates = scheduler.prepare_dyntra_lb_step()
        assert external_alloc_req_ids == []
        assert r1.status == RequestStatus.WAITING
        assert r2.status == RequestStatus.WAITING
        assert list(scheduler.async_kv_waiting) == [r1, r2]
        assert candidates == [local]

    # Whitelist only the local request (1 block); remote requests have 3 blocks.
    local_blks = get_dyntra_lb_request_block_num(scheduler, local)
    remote_blks = get_dyntra_lb_request_block_num(scheduler, r1)
    assert local_blks != remote_blks
    scheduler.modifications = {"out_blk": [], "in_blk": [local_blks], "freeze": False}

    # Step 1: R1 starts loading (per-step cap=1, 0 forward tokens); R2 waits;
    # local request schedules normally.
    out1 = scheduler.schedule()
    assert external_alloc_req_ids == [r1.request_id]
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r1 in scheduler.kv_holding_waiting
    assert r1.request_id not in out1.num_scheduled_tokens
    _assert_parked_reservation(scheduler, r1)
    assert r2.status == RequestStatus.WAITING
    assert list(scheduler.async_kv_waiting) == [r2]
    assert scheduler.running == [local]
    assert out1.num_scheduled_tokens[local.request_id] == block_size

    # Step 2: R1 finishes transfer, still not whitelisted -> holds inflight slot.
    # R2 starts loading (filling inflight cap=2), so newly arrived R3 must wait.
    r3 = create_request(4, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(r3)
    scheduler.update_from_output(
        out1,
        create_model_runner_output([local], finished_recving={r1.request_id}),
    )
    candidates_step2 = scheduler.prepare_dyntra_lb_step()
    assert candidates_step2 == [r1]
    assert external_alloc_req_ids == [r1.request_id]
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": False}
    out2 = scheduler.schedule()
    assert external_alloc_req_ids == [r1.request_id, r2.request_id]
    assert r1.status == RequestStatus.WAITING
    assert r1 in scheduler.kv_holding_waiting
    assert r1.request_id not in out2.num_scheduled_tokens
    assert scheduler._kv_fetch_counts[KV_FETCH_COMPLETED_WAITING] == 1
    assert scheduler._kv_fetch_counts[KV_FETCH_IN_PROGRESS] == 1
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r3.status == RequestStatus.WAITING
    assert list(scheduler.async_kv_waiting) == [r3]

    # Step 3: Admitting R1 promotes it to running, releases its parked
    # reservation, and frees an inflight slot so R3 can start loading.
    scheduler.update_from_output(
        out2,
        create_model_runner_output([local], finished_recving={r2.request_id}),
    )
    candidates_step3 = scheduler.prepare_dyntra_lb_step()
    assert candidates_step3 == [r1, r2]
    scheduler.modifications = {"out_blk": [], "in_blk": [remote_blks], "freeze": False}
    out3 = scheduler.schedule()
    assert r1 in scheduler.running
    assert r1 not in scheduler._parked_reservations
    assert r1.request_id in out3.num_scheduled_tokens
    assert r3.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert external_alloc_req_ids == [r1.request_id, r2.request_id, r3.request_id]

    # Finish local and R1 normally via EOS; abort R2 (completed) and R3 (loading).
    scheduler.update_from_output(out3, create_model_runner_output([local, r1], use_eos=True))
    scheduler.finish_requests(r2.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.finish_requests(r3.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.modifications = None
    out4 = scheduler.schedule()
    scheduler.update_from_output(
        out4,
        create_model_runner_output([], finished_recving={r3.request_id}),
    )
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)


def test_dyntra_lb_inflight_cap_only_full_batch_and_empty_whitelist():
    """Verify inflight-cap-only full batch throttling and empty whitelist on both v0.34.0 and main."""
    block_size = 16

    # 1. In-flight cap only: prefetch disabled; full batch allows loads up to cap.
    sched_inflight = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=1,
        block_size=block_size,
        max_async_kv_loads_per_step=None,
        max_num_inflight_kv_loads=2,
    )
    sched_inflight._lb_kv_prefetch_enabled = True

    local2 = create_request(10, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    remotes = [
        create_request(11 + i, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
        for i in range(3)
    ]
    sched_inflight.add_request(local2)
    out2 = sched_inflight.schedule()
    for req in remotes:
        sched_inflight.add_request(req)
    assert sched_inflight.prepare_dyntra_lb_step() == []
    assert all(req.status == RequestStatus.WAITING for req in remotes)

    sched_inflight.update_from_output(out2, create_model_runner_output([local2]))
    sched_inflight.modifications = {"out_blk": [], "in_blk": [], "freeze": False}
    sched_inflight.schedule()
    assert [req.status for req in remotes] == [
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING,
    ]

    # 2. Empty whitelist with free slot: pure async load still starts with 0 forward tokens.
    sched_empty = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=2,
        block_size=block_size,
        max_async_kv_loads_per_step=None,
        max_num_inflight_kv_loads=2,
    )
    sched_empty._lb_kv_prefetch_enabled = True

    r_only = create_request(20, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    sched_empty.add_request(r_only)
    assert sched_empty.prepare_dyntra_lb_step() == []
    sched_empty.modifications = {"out_blk": [], "in_blk": [], "freeze": False}
    out_empty = sched_empty.schedule()
    assert out_empty.total_num_scheduled_tokens == 0
    assert r_only.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r_only in sched_empty.kv_holding_waiting


def test_dyntra_lb_load_cap_excludes_async_kv_waiting_from_balance_swap():
    """Unready async_kv_waiting requests must not enter LB candidates or swap out running requests."""
    block_size = 16
    scheduler = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_num_inflight_kv_loads=2,
    )
    scheduler._lb_kv_prefetch_enabled = True

    running_req = create_request(1, num_tokens=block_size * 16, block_size=block_size, do_remote_prefill=False)
    scheduler.add_request(running_req)
    out1 = scheduler.schedule()
    scheduler.update_from_output(out1, create_model_runner_output([running_req]))
    assert scheduler.running == [running_req]

    unready_remote = create_request(2, num_tokens=block_size, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(unready_remote)
    assert list(scheduler.async_kv_waiting) == [unready_remote]

    # Core guard: unready_remote is excluded from candidates. Passing the resulting
    # empty waiting list into _balance_load() illustrates that rank 0 will not swap
    # out running_req while unready_remote starts its async load in schedule().
    candidates = scheduler.prepare_dyntra_lb_step()
    assert candidates == []
    running_blks = get_dyntra_lb_request_block_num(scheduler, running_req)
    peer_blks = get_dyntra_lb_request_block_num(scheduler, unready_remote)
    waiting_blks = [get_dyntra_lb_request_block_num(scheduler, req) for req in candidates]
    safe_mods = DyntraLBDPEngineCoreProc._balance_load(
        [([running_blks, *waiting_blks], 1), ([peer_blks], 1)],
        dev_num=2,
        max_num_seqs=1,
        threshold=5,
    )
    assert safe_mods[0]["out_blk"] == []
    assert safe_mods[0]["in_blk"] == []

    scheduler.modifications = safe_mods[0]
    out2 = scheduler.schedule()
    assert scheduler.running == [running_req]
    assert running_req.request_id in out2.num_scheduled_tokens
    assert unready_remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert unready_remote in scheduler.kv_holding_waiting


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, DyntraLBRecomputeScheduler])
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_tracks_non_async_false_positive_without_queue_move(
    scheduler_cls: type[Any],
    policy: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """A may_load_async false positive stays in async_kv_waiting and enters LB candidates once confirmed sync."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_num_inflight_kv_loads=2,
        policy=policy,
    )
    scheduler._lb_kv_prefetch_enabled = True

    w_early = create_request(1, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    fp_mid = create_request(2, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    w_late = create_request(3, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    if policy == "priority":
        w_early.priority, fp_mid.priority, w_late.priority = 0, 1, 2
        w_early.arrival_time, fp_mid.arrival_time, w_late.arrival_time = 3.0, 2.0, 1.0
    else:
        w_early.arrival_time, fp_mid.arrival_time, w_late.arrival_time = 1.0, 2.0, 3.0

    orig_match = scheduler.connector.get_num_new_matched_tokens

    def match_with_false_positive(request, num_computed_tokens):
        if request.request_id == fp_mid.request_id:
            return 0, False
        return orig_match(request, num_computed_tokens)

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", match_with_false_positive)

    for req in (w_late, fp_mid, w_early) if policy == "priority" else (w_early, fp_mid, w_late):
        scheduler.add_request(req)
    assert list(scheduler.async_kv_waiting) == [fp_mid]
    assert list(scheduler.waiting) == [w_early, w_late]

    # Step 1: fp_mid starts unconfirmed in async_kv_waiting (excluded from candidates).
    # Under freeze=True, schedule() confirms load_kv_async=False via _set_kv_fetch_stage
    # without moving queues, so fp_mid stays in async_kv_waiting and is marked sync-ready.
    assert scheduler.prepare_dyntra_lb_step() == [w_early, w_late]
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
    out1 = scheduler.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert list(scheduler.async_kv_waiting) == [fp_mid]
    assert list(scheduler.waiting) == [w_early, w_late]
    assert fp_mid.request_id in scheduler._lb_confirmed_sync_req_ids
    assert fp_mid in scheduler.deferred_waiting

    # Step 2: fp_mid now enters LB candidates in exact schedule order and admits when whitelisted.
    assert scheduler.prepare_dyntra_lb_step() == [w_early, fp_mid, w_late]
    fp_blks = get_dyntra_lb_request_block_num(scheduler, fp_mid)
    scheduler.modifications = {"out_blk": [], "in_blk": [fp_blks], "freeze": False}
    out2 = scheduler.schedule()
    assert scheduler.running == [fp_mid]
    assert fp_mid.request_id not in scheduler._lb_confirmed_sync_req_ids
    assert fp_mid not in scheduler.deferred_waiting
    assert out2.num_scheduled_tokens[fp_mid.request_id] == block_size * 2


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, DyntraLBRecomputeScheduler])
def test_dyntra_lb_sync_to_async_flip_avoids_waiting_hol_blocking(
    scheduler_cls: type[Any],
    monkeypatch: pytest.MonkeyPatch,
):
    """A sync-confirmed async_kv_waiting request reverting to load_kv_async=True must not HOL-block self.waiting."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_num_inflight_kv_loads=1,
    )
    scheduler._lb_kv_prefetch_enabled = True

    # Occupy the single in-flight async KV load slot.
    inflight_req = create_request(1, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(inflight_req)
    scheduler.schedule()
    assert inflight_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not scheduler._admits_inflight_kv_load()

    flip_req = create_request(2, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    local_req = create_request(3, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    flip_req.arrival_time, local_req.arrival_time = 1.0, 2.0

    flip_is_async = False
    orig_match = scheduler.connector.get_num_new_matched_tokens

    def toggling_match(request, num_computed_tokens):
        if request.request_id == flip_req.request_id:
            if flip_is_async:
                return block_size, True
            return 0, False
        return orig_match(request, num_computed_tokens)

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", toggling_match)

    scheduler.add_request(flip_req)
    scheduler.add_request(local_req)
    assert list(scheduler.async_kv_waiting) == [flip_req]
    assert list(scheduler.waiting) == [local_req]

    # Step 1: flip_req looks non-async under freeze=True -> marked sync-ready in async_kv_waiting.
    assert scheduler.prepare_dyntra_lb_step() == [local_req]
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
    scheduler.schedule()
    assert flip_req.request_id in scheduler._lb_confirmed_sync_req_ids
    assert scheduler.prepare_dyntra_lb_step() == [flip_req, local_req]

    # Step 2: local prefix cache eviction flips flip_req back to load_kv_async=True while
    # the in-flight cap (1) is still full. Because flip_req remained in async_kv_waiting,
    # the cap gate yields (take_async_kv=False) instead of breaking, so local_req still admits
    # and flip_req's sync-ready mark is revoked for subsequent LB steps.
    flip_is_async = True
    local_blks = get_dyntra_lb_request_block_num(scheduler, local_req)
    flip_blks = get_dyntra_lb_request_block_num(scheduler, flip_req)
    scheduler.modifications = {"out_blk": [], "in_blk": [flip_blks, local_blks], "freeze": False}
    out2 = scheduler.schedule()

    assert scheduler.running == [local_req]
    assert out2.num_scheduled_tokens[local_req.request_id] == block_size
    assert list(scheduler.async_kv_waiting) == [flip_req]
    assert flip_req.request_id not in scheduler._lb_confirmed_sync_req_ids
    assert scheduler.prepare_dyntra_lb_step() == []


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, DyntraLBRecomputeScheduler])
def test_dyntra_lb_clears_confirmed_sync_on_ext_tokens_none(
    scheduler_cls: type[Any],
    monkeypatch: pytest.MonkeyPatch,
):
    """A sync-confirmed request turning ext_tokens=None must be cleared from LB candidates and recover cleanly."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_num_inflight_kv_loads=1,
    )
    scheduler._lb_kv_prefetch_enabled = True

    req = create_request(1, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    match_result: tuple[int | None, bool] = (0, False)
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda _request, _computed: match_result,
    )

    scheduler.add_request(req)
    assert list(scheduler.async_kv_waiting) == [req]
    assert scheduler.prepare_dyntra_lb_step() == []

    # Step 1: connector confirms (0, False) under freeze=True -> marked sync-ready.
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
    scheduler.schedule()
    assert req.request_id in scheduler._lb_confirmed_sync_req_ids
    assert scheduler.prepare_dyntra_lb_step() == [req]

    # Step 2: connector flips to (None, False) -> schedule() exits early before
    # _set_kv_fetch_stage(), yet stale confirmation must be cleared so subsequent
    # LB steps exclude req.
    match_result = (None, False)
    req_blks = get_dyntra_lb_request_block_num(scheduler, req)
    scheduler.modifications = {"out_blk": [], "in_blk": [req_blks], "freeze": False}
    out2 = scheduler.schedule()
    assert out2.total_num_scheduled_tokens == 0
    assert list(scheduler.async_kv_waiting) == [req]
    assert req.request_id not in scheduler._lb_confirmed_sync_req_ids
    assert scheduler.prepare_dyntra_lb_step() == []

    # Step 3: once connector returns (0, False) again, req re-confirms and admits.
    match_result = (0, False)
    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
    scheduler.schedule()
    assert req.request_id in scheduler._lb_confirmed_sync_req_ids
    assert scheduler.prepare_dyntra_lb_step() == [req]

    scheduler.modifications = {"out_blk": [], "in_blk": [req_blks], "freeze": False}
    out4 = scheduler.schedule()
    assert out4.num_scheduled_tokens[req.request_id] == block_size * 2
    assert req.request_id not in scheduler._lb_confirmed_sync_req_ids
    scheduler.update_from_output(out4, create_model_runner_output([req], use_eos=True))
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_excludes_confirmed_sync_behind_unready_async_head(
    policy: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """A confirmed-sync request behind an unready async head stays out of LB candidates until reachable."""
    block_size = 16
    scheduler = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        max_num_inflight_kv_loads=1,
        policy=policy,
    )
    scheduler._lb_kv_prefetch_enabled = True

    # Occupy the single in-flight async KV load slot.
    inflight_req = create_request(1, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(inflight_req)
    out0 = scheduler.schedule()
    assert inflight_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert not scheduler._admits_inflight_kv_load()

    fp_req = create_request(2, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    blocker_req = create_request(3, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    if policy == "priority":
        blocker_req.priority, fp_req.priority = 0, 1
        blocker_req.arrival_time, fp_req.arrival_time = 2.0, 1.0
    else:
        blocker_req.arrival_time, fp_req.arrival_time = 1.0, 2.0

    orig_match = scheduler.connector.get_num_new_matched_tokens
    blocker_not_ready = True

    def staged_match(request, num_computed_tokens):
        if request.request_id == fp_req.request_id:
            return 0, False
        if request.request_id == blocker_req.request_id and blocker_not_ready and policy == "fcfs":
            return None, False
        return orig_match(request, num_computed_tokens)

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", staged_match)

    if policy == "priority":
        # Under priority, fp_req is confirmed sync first, then higher-priority blocker_req arrives ahead of it.
        scheduler.add_request(fp_req)
        scheduler.prepare_dyntra_lb_step()
        scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
        scheduler.schedule()
        assert fp_req.request_id in scheduler._lb_confirmed_sync_req_ids
        assert scheduler.prepare_dyntra_lb_step() == [fp_req]
        scheduler.add_request(blocker_req)
    else:
        # Under FCFS, blocker_req returns ext_tokens=None on step 1, letting fp_req confirm sync behind it.
        scheduler.add_request(blocker_req)
        scheduler.add_request(fp_req)
        scheduler.prepare_dyntra_lb_step()
        scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": True}
        scheduler.schedule()
        assert fp_req.request_id in scheduler._lb_confirmed_sync_req_ids
        blocker_not_ready = False

    assert list(scheduler.async_kv_waiting) == [blocker_req, fp_req]
    # blocker_req is unready ahead of fp_req, so fp_req must not enter LB candidates yet.
    assert scheduler.prepare_dyntra_lb_step() == []

    # Free the in-flight slot by finishing inflight_req's transfer and admitting it;
    # blocker_req starts its async load and leaves async_kv_waiting, exposing fp_req as the new head.
    scheduler.update_from_output(out0, create_model_runner_output([], finished_recving={inflight_req.request_id}))
    assert scheduler.prepare_dyntra_lb_step() == [inflight_req]
    inflight_blks = get_dyntra_lb_request_block_num(scheduler, inflight_req)
    scheduler.modifications = {"out_blk": [], "in_blk": [inflight_blks], "freeze": False}
    scheduler.schedule()
    assert blocker_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(scheduler.async_kv_waiting) == [fp_req]
    assert scheduler.prepare_dyntra_lb_step() == [fp_req]


def test_dyntra_lb_prefetch_moves_requests_from_async_kv_waiting_and_tracks_retry():
    """Unit-test uncapped _run_lb_kv_prefetch branches for kv_holding retries and defensive async_kv_waiting."""
    block_size = 16
    scheduler = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
    )
    scheduler._lb_kv_prefetch_enabled = True

    # h_req simulates a kv_holding_waiting request retrying after a failed load cleared num_computed_tokens.
    h_req = create_request(1, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    # a_req exercises the defensive async_kv_waiting migration branch (unreachable under caps due to early return).
    a_req = create_request(2, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    w_req = create_request(3, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    h_req.arrival_time, a_req.arrival_time, w_req.arrival_time = 0.5, 1.0, 2.0
    for req in (h_req, a_req, w_req):
        scheduler.requests[req.request_id] = req
    scheduler.kv_holding_waiting.add_request(h_req)
    scheduler.async_kv_waiting.add_request(a_req)
    scheduler.waiting.add_request(w_req)

    not_ready = scheduler._run_lb_kv_prefetch()
    assert not_ready == set()
    assert [req.status for req in (h_req, a_req, w_req)] == [RequestStatus.WAITING_FOR_REMOTE_KVS] * 3
    assert list(scheduler.async_kv_waiting) == []
    assert list(scheduler.waiting) == []
    assert list(scheduler.kv_holding_waiting) == [h_req, a_req, w_req]
    assert h_req in scheduler.deferred_waiting
    assert a_req in scheduler.deferred_waiting
    assert w_req in scheduler.deferred_waiting


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="max_async_kv_loads_per_step requires vLLM main")
def test_dyntra_lb_per_step_cap_only_blocks_loads_on_full_batch():
    """Per-step cap only disables prefetch and blocks new async loads when running is full."""
    block_size = 16
    sched_step = _make_scheduler(
        DyntraLBScheduler,
        max_num_seqs=1,
        block_size=block_size,
        max_async_kv_loads_per_step=1,
        max_num_inflight_kv_loads=None,
    )
    sched_step._lb_kv_prefetch_enabled = True

    local = create_request(1, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    remote = create_request(2, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
    sched_step.add_request(local)
    out = sched_step.schedule()
    assert sched_step.running == [local]

    sched_step.add_request(remote)
    sched_step.prepare_dyntra_lb_step()
    assert remote.status == RequestStatus.WAITING
    sched_step.update_from_output(out, create_model_runner_output([local]))
    sched_step.schedule()
    assert remote.status == RequestStatus.WAITING


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_waiting_order_merges_with_waiting_tiebreak(policy: str):
    """Merge waiting + async_kv_waiting like _next_waiting_queue without mutation."""
    vllm_config = make_dyntra_test_config()
    vllm_config.scheduler_config.policy = policy
    scheduler = create_dyntra_lb_scheduler(vllm_config, scheduler_cls=DyntraLBScheduler)

    holder = create_request(1)
    w_early = create_request(2)
    a_mid = create_request(3)
    w_tie = create_request(4)
    a_tie = create_request(5)
    a_late = create_request(6)

    holder.priority = 10
    holder.arrival_time = 100.0
    if policy == "fcfs":
        w_early.arrival_time = 1.0
        a_mid.arrival_time = 2.0
        w_tie.arrival_time = 3.0
        a_tie.arrival_time = 3.0
        a_late.arrival_time = 4.0
        scheduler.kv_holding_waiting.add_request(holder)
        scheduler.waiting.add_request(w_early)
        scheduler.waiting.add_request(w_tie)
        scheduler.async_kv_waiting.add_request(a_mid)
        scheduler.async_kv_waiting.add_request(a_tie)
        scheduler.async_kv_waiting.add_request(a_late)
        expected = [holder, w_early, a_mid, w_tie, a_tie, a_late]
    else:
        assert scheduler.policy == SchedulingPolicy.PRIORITY
        w_early.priority, w_early.arrival_time = 0, 5.0
        a_mid.priority, a_mid.arrival_time = 1, 1.0
        a_late.priority, a_late.arrival_time = 3, 1.0

        # Use requests whose __lt__ returns False in both directions for tie check.
        class _EqualPriorityReq:
            def __init__(self, label: str, priority: int, arrival_time: float):
                self.label = label
                self.priority = priority
                self.arrival_time = arrival_time

            def __lt__(self, other) -> bool:
                if self.priority != other.priority:
                    return self.priority < other.priority
                return self.arrival_time < other.arrival_time

        w_tie = _EqualPriorityReq("w_tie", 2, 2.0)
        a_tie = _EqualPriorityReq("a_tie", 2, 2.0)
        scheduler.kv_holding_waiting.add_request(holder)
        scheduler.waiting.add_request(w_tie)
        scheduler.waiting.add_request(w_early)
        scheduler.async_kv_waiting.add_request(a_late)
        scheduler.async_kv_waiting.add_request(a_tie)
        scheduler.async_kv_waiting.add_request(a_mid)
        expected = [holder, w_early, a_mid, w_tie, a_tie, a_late]

    before_holding = list(scheduler.kv_holding_waiting)
    before_waiting = list(scheduler.waiting)
    before_async = list(scheduler.async_kv_waiting)

    ordered = scheduler._waiting_requests_in_schedule_order()

    assert ordered == expected
    assert list(scheduler.kv_holding_waiting) == before_holding
    assert list(scheduler.waiting) == before_waiting
    assert list(scheduler.async_kv_waiting) == before_async


def test_dyntra_lb_uncapped_prefetch_matches_schedule_load(monkeypatch):
    """Without load caps, prefetch and schedule() produce identical load state."""
    block_size = 16

    def _make_pair():
        sched = _make_scheduler(DyntraLBScheduler, max_num_seqs=4, block_size=block_size)
        matched_calls = 0
        alloc_calls = 0
        orig_matched = sched.connector.get_num_new_matched_tokens
        orig_alloc = sched.connector.update_state_after_alloc

        def wrap_matched(*args, **kwargs):
            nonlocal matched_calls
            matched_calls += 1
            return orig_matched(*args, **kwargs)

        def wrap_alloc(*args, **kwargs):
            nonlocal alloc_calls
            alloc_calls += 1
            return orig_alloc(*args, **kwargs)

        monkeypatch.setattr(sched.connector, "get_num_new_matched_tokens", wrap_matched)
        monkeypatch.setattr(sched.connector, "update_state_after_alloc", wrap_alloc)
        req = create_request(1, num_tokens=block_size * 3, block_size=block_size, do_remote_prefill=True)
        sched.add_request(req)
        return sched, req, lambda: (matched_calls, alloc_calls)

    sched_prefetch, req_prefetch, counts_prefetch = _make_pair()
    sched_direct, req_direct, counts_direct = _make_pair()

    sched_prefetch._lb_kv_prefetch_enabled = True
    candidates = sched_prefetch.prepare_dyntra_lb_step()
    assert candidates == []

    sched_direct.schedule()

    assert req_prefetch.status == req_direct.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req_prefetch.num_computed_tokens == req_direct.num_computed_tokens
    assert len(sched_prefetch.kv_cache_manager.get_block_ids(req_prefetch.request_id)[0]) == len(
        sched_direct.kv_cache_manager.get_block_ids(req_direct.request_id)[0]
    )
    assert (
        sched_prefetch.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
        == sched_direct.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
    )
    assert sched_prefetch._inflight_prefill_reserved_blocks() == sched_direct._inflight_prefill_reserved_blocks()
    _assert_parked_reservation(sched_prefetch, req_prefetch)
    _assert_parked_reservation(sched_direct, req_direct)
    assert counts_prefetch() == counts_direct() == (1, 1)
    assert sched_prefetch._kv_fetch_stages is not None
    assert sched_direct._kv_fetch_stages is not None
    assert sched_prefetch._kv_fetch_stages[req_prefetch] == KV_FETCH_IN_PROGRESS
    assert sched_direct._kv_fetch_stages[req_direct] == KV_FETCH_IN_PROGRESS

    # Following schedule() must neither re-allocate nor notify the connector again.
    free_before = sched_prefetch.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
    out = sched_prefetch.schedule()
    assert out.total_num_scheduled_tokens == 0
    assert counts_prefetch() == (1, 1)
    assert sched_prefetch.kv_cache_manager.block_pool.free_block_queue.num_free_blocks == free_before


def test_dyntra_lb_paused_request_retains_blocks_and_resumes_same_blocks():
    """LB-paused requests retain KV blocks and resume with those exact blocks."""
    block_size = 16
    scheduler = _make_scheduler(DyntraLBScheduler, max_num_seqs=2, block_size=block_size, with_connector=False)

    req = create_request(1, num_tokens=block_size - 2, block_size=block_size)
    scheduler.add_request(req)
    out1 = scheduler.schedule()
    scheduler.update_from_output(out1, create_model_runner_output([req]))
    retained_blocks = scheduler.kv_cache_manager.get_block_ids(req.request_id)
    free_before_pause = scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
    blk_num = get_dyntra_lb_request_block_num(scheduler, req)

    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [blk_num], "in_blk": [], "freeze": False}
    out2 = scheduler.schedule()
    assert out2.total_num_scheduled_tokens == 0
    assert req in scheduler.kv_holding_waiting
    assert req.request_id in scheduler._lb_paused_req_ids
    assert scheduler.kv_cache_manager.get_block_ids(req.request_id) == retained_blocks
    assert scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks == free_before_pause

    candidates = scheduler.prepare_dyntra_lb_step()
    assert candidates == [req]
    scheduler.modifications = {"out_blk": [], "in_blk": [blk_num], "freeze": False}
    out3 = scheduler.schedule()
    assert req in scheduler.running
    assert req.request_id not in scheduler._lb_paused_req_ids
    assert len(out3.scheduled_new_reqs) == 1
    assert out3.scheduled_new_reqs[0].req_id == req.request_id
    assert out3.scheduled_new_reqs[0].block_ids == retained_blocks


def test_dyntra_lb_completed_holder_requires_whitelist_to_forward():
    """A request whose async KV load finished still needs whitelist admission."""
    block_size = 16
    scheduler = _make_scheduler(DyntraLBScheduler, max_num_seqs=2, block_size=block_size)

    req = create_request(1, num_tokens=block_size * 2, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(req)
    out1 = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        out1,
        create_model_runner_output([], finished_recving={req.request_id}),
    )

    candidates = scheduler.prepare_dyntra_lb_step()
    assert candidates == [req]
    assert req in scheduler.kv_holding_waiting
    assert req.status == RequestStatus.WAITING

    scheduler.modifications = {"out_blk": [], "in_blk": [], "freeze": False}
    out_blocked = scheduler.schedule()
    assert out_blocked.total_num_scheduled_tokens == 0
    assert req in scheduler.kv_holding_waiting
    assert req not in scheduler.running

    blk_num = get_dyntra_lb_request_block_num(scheduler, req)
    scheduler.prepare_dyntra_lb_step()
    scheduler.modifications = {"out_blk": [], "in_blk": [blk_num], "freeze": False}
    out_admitted = scheduler.schedule()
    assert req in scheduler.running
    assert req.request_id in out_admitted.num_scheduled_tokens


def test_dyntra_lb_post_plan_arrival_is_not_admitted():
    """Requests arriving after prepare_dyntra_lb_step() are not admitted by that plan."""
    block_size = 16
    scheduler = _make_scheduler(DyntraLBScheduler, max_num_seqs=4, block_size=block_size, with_connector=False)

    planned = create_request(1, num_tokens=block_size, block_size=block_size)
    scheduler.add_request(planned)
    candidates = scheduler.prepare_dyntra_lb_step()
    assert candidates == [planned]

    blk_num = get_dyntra_lb_request_block_num(scheduler, planned)
    scheduler.modifications = {"out_blk": [], "in_blk": [blk_num, blk_num], "freeze": False}

    late_arrival = create_request(2, num_tokens=block_size, block_size=block_size)
    scheduler.add_request(late_arrival)

    out = scheduler.schedule()
    assert planned in scheduler.running
    assert planned.request_id in out.num_scheduled_tokens
    assert late_arrival not in scheduler.running
    assert late_arrival in scheduler.waiting
    assert late_arrival.request_id not in out.num_scheduled_tokens


# ---------------------------------------------------------------------------
# RecomputeScheduler end-to-end schedule() + update_from_output()
# ---------------------------------------------------------------------------


def _setup_recompute_preemption_pressure(monkeypatch):
    """Create a RecomputeScheduler where the next decode step forces preemption of req2."""
    block_size = 4
    ftpc = FinegrainedTPConfig(
        oproj_tensor_parallel_size=0,
        mlp_tensor_parallel_size=0,
    )
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=ftpc),
    )
    # 3 blocks total (1 null + 2 usable): req1 & req2 each take 1 full block,
    # leaving 0 free blocks when req1 needs a second block on the next decode step.
    scheduler = _make_scheduler(
        RecomputeScheduler,
        max_num_seqs=3,
        max_num_batched_tokens=64,
        block_size=block_size,
        num_blocks=3,
        with_connector=False,
    )
    req1 = create_request(1, num_tokens=block_size, block_size=block_size)
    req2 = create_request(2, num_tokens=block_size, block_size=block_size)
    req1.client_index = 0
    req2.client_index = 1
    scheduler.add_request(req1)
    scheduler.add_request(req2)
    out1 = scheduler.schedule()
    assert scheduler.running == [req1, req2]
    scheduler.update_from_output(out1, create_model_runner_output([req1, req2]))
    return scheduler, req1, req2


@pytest.mark.parametrize("offload_behavior", [False, RuntimeError("offload boom")])
def test_recompute_schedule_offload_failure_notifies_owning_client_once(monkeypatch, offload_behavior):
    """End-to-end: offload failure/exception finishes for recompute and notifies owning client once."""
    scheduler, req1, req2 = _setup_recompute_preemption_pressure(monkeypatch)
    connector = MagicMock()
    if isinstance(offload_behavior, Exception):
        connector.update_state_before_preempt.side_effect = offload_behavior
    else:
        connector.update_state_before_preempt.return_value = offload_behavior
    connector.has_pending_block_frees.return_value = False
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.build_connector_meta.return_value = None
    connector.request_finished.return_value = (False, None)
    scheduler.connector = connector

    # Add a fresh waiting request to also verify waiting admission is skipped
    # on a step that emitted recomputed_reqs.
    waiter = create_request(3, num_tokens=4, block_size=4)
    scheduler.add_request(waiter)

    out = scheduler.schedule()

    assert req1 in scheduler.running
    assert req2.request_id in out.finished_req_ids
    assert out.recomputed_reqs == [RecomputeReqInfo(req2.request_id, req2.client_index)]
    assert waiter in scheduler.waiting
    assert waiter not in scheduler.running

    outputs = scheduler.update_from_output(out, create_model_runner_output([req1]))
    client1_recomputed = [o for o in outputs[1].outputs if o.request_id == req2.request_id]
    assert len(client1_recomputed) == 1
    assert client1_recomputed[0].stop_reason == "recomputed"
    assert all(o.request_id != req2.request_id for o in outputs[0].outputs)


# ---------------------------------------------------------------------------
# Async KV full lifecycle across all schedulers & cap combinations
# ---------------------------------------------------------------------------


_ALL_LIFECYCLE_SCHEDULERS = [
    pytest.param(BalanceScheduler, False, id="BalanceScheduler"),
    pytest.param(DyntraLBScheduler, False, id="DyntraLBScheduler"),
    pytest.param(RecomputeScheduler, False, id="RecomputeScheduler"),
    pytest.param(DyntraLBRecomputeScheduler, False, id="DyntraLBRecomputeScheduler"),
    pytest.param(AsyncDyntraLBScheduler, True, id="AsyncDyntraLBScheduler"),
    pytest.param(AsyncRecomputeScheduler, True, id="AsyncRecomputeScheduler"),
    pytest.param(AsyncDyntraLBRecomputeScheduler, True, id="AsyncDyntraLBRecomputeScheduler"),
]


@pytest.mark.parametrize(("scheduler_cls", "async_scheduling"), _ALL_LIFECYCLE_SCHEDULERS)
def test_async_kv_lifecycle_normal_abort_and_failure(
    monkeypatch,
    scheduler_cls: type,
    async_scheduling: bool,
):
    """Cover normal load->promote->finish, abort, and load failure across all variants."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=block_size,
        num_blocks=64,
        balance_enabled=(scheduler_cls is BalanceScheduler),
        async_scheduling=async_scheduling,
    )
    matched_calls = 0
    ext_alloc_calls = 0
    orig_matched = scheduler.connector.get_num_new_matched_tokens
    orig_alloc = scheduler.connector.update_state_after_alloc

    def wrap_matched(*args, **kwargs):
        nonlocal matched_calls
        matched_calls += 1
        return orig_matched(*args, **kwargs)

    def wrap_alloc(request, blocks, num_external_tokens):
        nonlocal ext_alloc_calls
        if num_external_tokens > 0:
            ext_alloc_calls += 1
        return orig_alloc(request, blocks, num_external_tokens)

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", wrap_matched)
    monkeypatch.setattr(scheduler.connector, "update_state_after_alloc", wrap_alloc)

    # --- 1. Normal async load -> promote to running -> finish ---
    req_ok = create_request(1, num_tokens=block_size * 2 + 4, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(req_ok)
    out1 = scheduler.schedule()
    assert out1.total_num_scheduled_tokens == 0
    assert req_ok.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req_ok in scheduler.kv_holding_waiting
    assert matched_calls == 1
    assert ext_alloc_calls == 1
    _assert_parked_reservation(scheduler, req_ok)

    scheduler.update_from_output(out1, _empty_runner_output(finished_recving={req_ok.request_id}))
    out2 = scheduler.schedule()
    assert req_ok in scheduler.running
    assert out2.num_scheduled_tokens[req_ok.request_id] > 0
    assert scheduler._inflight_prefill_reserved_blocks() == 0

    scheduler.update_from_output(out2, create_model_runner_output([req_ok], use_eos=True))
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)

    # --- 2. Abort while loading ---
    req_abort = create_request(2, num_tokens=block_size * 2 + 4, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(req_abort)
    out3 = scheduler.schedule()
    assert out3.total_num_scheduled_tokens == 0
    assert req_abort.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert ext_alloc_calls == 2
    _assert_parked_reservation(scheduler, req_abort)

    scheduler.finish_requests(req_abort.request_id, RequestStatus.FINISHED_ABORTED)
    out4 = scheduler.schedule()
    scheduler.update_from_output(out4, _empty_runner_output(finished_recving={req_abort.request_id}))
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)

    # --- 3. Load failure via invalid_block_ids (default failure_policy="fail") ---
    req_fail = create_request(3, num_tokens=block_size * 2 + 4, block_size=block_size, do_remote_prefill=True)
    scheduler.add_request(req_fail)
    out5 = scheduler.schedule()
    assert out5.total_num_scheduled_tokens == 0
    assert req_fail.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert ext_alloc_calls == 3
    loaded_block_ids = set(scheduler.kv_cache_manager.get_block_ids(req_fail.request_id)[0])
    assert loaded_block_ids

    # Report all loaded blocks invalid: under default failure_policy="fail",
    # the scheduler finishes the request with ERROR and releases all blocks.
    fail_outputs = scheduler.update_from_output(
        out5,
        _empty_runner_output(
            finished_recving={req_fail.request_id},
            invalid_block_ids=loaded_block_ids,
        ),
    )
    assert req_fail.status == RequestStatus.FINISHED_ERROR
    err_outputs = [o for o in fail_outputs[0].outputs if o.request_id == req_fail.request_id]
    assert len(err_outputs) == 1
    assert err_outputs[0].finish_reason == FinishReason.ERROR
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)


@pytest.mark.parametrize(
    "scheduler_cls",
    [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler],
)
@pytest.mark.parametrize(
    ("max_per_step", "max_inflight"),
    [
        pytest.param(
            1,
            None,
            marks=pytest.mark.skipif(
                vllm_version_is("0.34.0"),
                reason="max_async_kv_loads_per_step requires vLLM main",
            ),
        ),
        (None, 2),
        pytest.param(
            1,
            2,
            marks=pytest.mark.skipif(
                vllm_version_is("0.34.0"),
                reason="max_async_kv_loads_per_step requires vLLM main",
            ),
        ),
    ],
)
def test_async_kv_load_caps_combinations_across_copied_schedulers(
    monkeypatch,
    scheduler_cls: type,
    max_per_step: int | None,
    max_inflight: int | None,
):
    """Test per-step only, in-flight only, and combined caps across all 3 copied schedulers."""
    block_size = 16
    scheduler = _make_scheduler(
        scheduler_cls,
        max_num_seqs=3,
        max_num_batched_tokens=512,
        block_size=block_size,
        num_blocks=64,
        balance_enabled=(scheduler_cls is BalanceScheduler),
        max_async_kv_loads_per_step=max_per_step,
        max_num_inflight_kv_loads=max_inflight,
    )
    ext_alloc_req_ids: list[str] = []
    orig_alloc = scheduler.connector.update_state_after_alloc

    def wrap_alloc(request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            ext_alloc_req_ids.append(request.request_id)
        return orig_alloc(request, blocks, num_external_tokens)

    monkeypatch.setattr(scheduler.connector, "update_state_after_alloc", wrap_alloc)

    remotes = [
        create_request(i + 1, num_tokens=block_size * 2 + 4, block_size=block_size, do_remote_prefill=True)
        for i in range(3)
    ]
    local = create_request(10, num_tokens=block_size, block_size=block_size, do_remote_prefill=False)
    for req in (*remotes, local):
        scheduler.add_request(req)

    assert list(scheduler.async_kv_waiting) == remotes
    assert list(scheduler.waiting) == [local]

    # Step 1: starts min(per_step or inf, inflight or inf) remote loads and
    # still admits the local request in the same step.
    expected_step1 = 1 if max_per_step == 1 else 2
    out1 = scheduler.schedule()
    assert len(ext_alloc_req_ids) == expected_step1
    assert out1.num_scheduled_tokens == {local.request_id: block_size}
    assert scheduler.running == [local]
    assert list(scheduler.kv_holding_waiting) == remotes[:expected_step1]
    assert list(scheduler.async_kv_waiting) == remotes[expected_step1:]
    expected_reserved = sum(scheduler._request_remaining_blocks(r) for r in remotes[:expected_step1])
    assert scheduler._inflight_prefill_reserved_blocks() == expected_reserved

    # Step 2: while step-1 loads are still in flight:
    # - (1, None): starts 2nd load (total 2)
    # - (None, 2): already at inflight cap 2 -> starts 0 more
    # - (1, 2): starts 2nd load (reaching inflight cap 2)
    scheduler.update_from_output(out1, create_model_runner_output([local]))
    out2 = scheduler.schedule()
    expected_step2_total = 2
    assert len(ext_alloc_req_ids) == expected_step2_total
    assert out2.num_scheduled_tokens == {local.request_id: 1}
    assert list(scheduler.kv_holding_waiting) == remotes[:2]
    assert list(scheduler.async_kv_waiting) == [remotes[2]]

    # Step 3: finish local and mark first two loads completed -> both promote
    # to running, freeing inflight capacity so remotes[2] starts loading.
    scheduler.update_from_output(
        out2,
        create_model_runner_output(
            [local],
            finished_recving={remotes[0].request_id, remotes[1].request_id},
            use_eos=True,
        ),
    )
    out3 = scheduler.schedule()
    assert set(scheduler.running) == {remotes[0], remotes[1]}
    assert remotes[0].request_id in out3.num_scheduled_tokens
    assert remotes[1].request_id in out3.num_scheduled_tokens
    assert remotes[2].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert len(ext_alloc_req_ids) == 3

    # Drain all remaining requests to verify zero leaks.
    scheduler.update_from_output(
        out3,
        create_model_runner_output(
            [remotes[0], remotes[1]],
            finished_recving={remotes[2].request_id},
            use_eos=True,
        ),
    )
    out4 = scheduler.schedule()
    assert scheduler.running == [remotes[2]]
    scheduler.update_from_output(out4, create_model_runner_output([remotes[2]], use_eos=True))
    scheduler.schedule()
    _assert_no_kv_load_leaks(scheduler)


@pytest.mark.parametrize(
    ("scheduler_cls", "balance_enabled"),
    [
        (RecomputeScheduler, False),
        (AsyncRecomputeScheduler, False),
        (DyntraLBRecomputeScheduler, False),
        (AsyncDyntraLBRecomputeScheduler, False),
        (DyntraLBScheduler, False),
        (AsyncDyntraLBScheduler, False),
        (BalanceScheduler, True),
    ],
)
def test_copied_schedulers_preserve_upstream_can_skip_drafts_on_dp_gt_1(
    scheduler_cls: type[Any],
    balance_enabled: bool,
):
    """Copied schedulers keep upstream can_skip_drafts independent of data_parallel_size."""
    clear_ascend_config()
    cfg = create_vllm_config(
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=16,
        speculative_method="mtp",
        num_speculative_tokens=3,
    )
    cfg.kv_transfer_config = None
    cfg.parallel_config.data_parallel_size = 2
    if balance_enabled:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    scheduler = create_dyntra_lb_scheduler(cfg, scheduler_cls=scheduler_cls, num_blocks=64)
    assert scheduler.num_lookahead_tokens > 0
    assert scheduler.can_skip_drafts is True

    # A single-output-token request finishes after this step; scheduler emits skip_drafts=True.
    req = create_request(1, num_tokens=4, max_tokens=1, block_size=16)
    scheduler.add_request(req)
    output = scheduler.schedule()
    assert output.skip_drafts is True


@pytest.mark.parametrize(
    ("scheduler_cls", "balance_enabled"),
    [
        (DyntraLBScheduler, False),
        (RecomputeScheduler, False),
        (BalanceScheduler, True),
    ],
)
def test_copied_schedulers_spec_decode_padding_matches_upstream(
    scheduler_cls: type[Any],
    balance_enabled: bool,
):
    """All copied schedulers require running work or cached tokens before spec-decode padding."""
    clear_ascend_config()
    cfg = create_vllm_config(
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=16,
        speculative_method="mtp",
        num_speculative_tokens=2,
    )
    cfg.kv_transfer_config = None
    if balance_enabled:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    # 1-token fresh prefill without running requests or cached KV must not be padded.
    sched_fresh = create_dyntra_lb_scheduler(cfg, scheduler_cls=scheduler_cls, num_blocks=64)
    fresh_req = create_request(1, num_tokens=1, block_size=16)
    sched_fresh.add_request(fresh_req)
    fresh_out = sched_fresh.schedule()
    assert fresh_out.num_scheduled_tokens[fresh_req.request_id] == 1
    assert fresh_req.request_id not in fresh_out.scheduled_spec_decode_tokens

    # Disaggregated/resumed 1-token-left request (num_computed_tokens > 0) is padded
    # even when scheduled_running_reqs is empty.
    clear_ascend_config()
    sched_resumed = create_dyntra_lb_scheduler(cfg, scheduler_cls=scheduler_cls, num_blocks=64)
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (16, False)
    connector.update_state_after_alloc.return_value = None
    connector.build_connector_meta.return_value = None
    sched_resumed.connector = connector
    resumed_req = create_request(2, num_tokens=17, block_size=16)
    sched_resumed.add_request(resumed_req)
    resumed_out = sched_resumed.schedule()
    assert resumed_out.num_scheduled_tokens[resumed_req.request_id] == 3
    assert resumed_out.scheduled_spec_decode_tokens[resumed_req.request_id] == [-1, -1]


@pytest.mark.skipif(
    not vllm_version_is("0.34.0"),
    reason="Local prefill cadence in Scheduler.schedule() is v0.34.0 only",
)
@pytest.mark.parametrize(
    ("scheduler_cls", "balance_enabled"),
    [
        (DyntraLBScheduler, False),
        (RecomputeScheduler, False),
        (BalanceScheduler, True),
    ],
)
def test_v034_local_prefill_cadence_across_copied_schedulers(
    scheduler_cls: type[Any],
    balance_enabled: bool,
):
    """On v0.34.0, copied schedulers enforce local_prefill_interval via defer_prefills and prefill_admitted."""
    clear_ascend_config()
    cfg = create_vllm_config(max_num_seqs=4, max_num_batched_tokens=512, block_size=16)
    cfg.kv_transfer_config = None
    cfg.parallel_config.data_parallel_size = 1
    cfg.scheduler_config.prefill_schedule_interval = 3
    if balance_enabled:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    scheduler = create_dyntra_lb_scheduler(cfg, scheduler_cls=scheduler_cls, num_blocks=64)
    assert scheduler.local_prefill_interval == 3
    assert scheduler.num_executed_steps == 0

    # Step 1: admit req1 (prefill) -> stamps last_prefill_step = 1.
    req1 = create_request(1, num_tokens=8, max_tokens=16, block_size=16)
    scheduler.add_request(req1)
    out1 = scheduler.schedule()
    assert req1.request_id in out1.num_scheduled_tokens
    assert scheduler.num_executed_steps == 1
    assert scheduler.last_prefill_step == 1
    scheduler.update_from_output(out1, create_model_runner_output([req1]))

    # Step 2: req1 is decoding; req2 prefill is deferred because (1+1) - 1 < 3.
    req2 = create_request(2, num_tokens=8, max_tokens=16, block_size=16)
    scheduler.add_request(req2)
    out2 = scheduler.schedule()
    assert req1.request_id in out2.num_scheduled_tokens
    assert req2.request_id not in out2.num_scheduled_tokens
    assert scheduler.num_executed_steps == 2
    assert scheduler.last_prefill_step == 1
    scheduler.update_from_output(out2, create_model_runner_output([req1]))

    # Step 3: still held ((2+1) - 1 = 2 < 3); a 1-token-left resumed req passes
    # the gate without restarting last_prefill_step.
    req_cached = create_request(3, num_tokens=17, max_tokens=16, block_size=16)
    connector = MagicMock()
    connector.get_num_new_matched_tokens.side_effect = (
        lambda req, _local: (16, False) if req.request_id == req_cached.request_id else (0, False)
    )
    connector.update_state_after_alloc.return_value = None
    connector.build_connector_meta.return_value = None
    scheduler.connector = connector
    scheduler.add_request(req_cached)
    scheduler.waiting.remove_request(req_cached)
    scheduler.waiting.prepend_request(req_cached)
    out3 = scheduler.schedule()
    assert req_cached.request_id in out3.num_scheduled_tokens
    assert req2.request_id not in out3.num_scheduled_tokens
    assert scheduler.num_executed_steps == 3
    assert scheduler.last_prefill_step == 1
    scheduler.update_from_output(out3, create_model_runner_output([req1, req_cached]))

    # Step 4: interval elapsed ((3+1) - 1 = 3 >= 3) -> req2 admitted and stamps last_prefill_step = 4.
    scheduler.connector = None
    out4 = scheduler.schedule()
    assert req2.request_id in out4.num_scheduled_tokens
    assert scheduler.num_executed_steps == 4
    assert scheduler.last_prefill_step == 4
