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
from vllm.v1.metrics.stats import KV_FETCH_COMPLETED_WAITING, KV_FETCH_IN_PROGRESS, KV_FETCH_STAGES
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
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

_BLK = 16
_UPSTREAM_SCHEDULER = next(
    c for c in BalanceScheduler.__mro__ if c.__module__ == "vllm.v1.core.sched.scheduler" and c.__name__ == "Scheduler"
)
_COPIED_SCHEDULERS = [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler]
_DYNTRA_SCHEDULERS = [DyntraLBScheduler, DyntraLBRecomputeScheduler]
_ALL_SCHEDULERS = [
    *_COPIED_SCHEDULERS,
    DyntraLBRecomputeScheduler,
    AsyncDyntraLBScheduler,
    AsyncRecomputeScheduler,
    AsyncDyntraLBRecomputeScheduler,
]
_SKIP_V034_PER_STEP = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="per-step cap requires vLLM main")


def _make_scheduler(
    cls: type[Any],
    *,
    max_seqs: int = 4,
    max_tokens: int = 512,
    block_size: int = _BLK,
    num_blocks: int = 1000,
    with_connector: bool = True,
    balance: bool | None = None,
    per_step: int | None = None,
    inflight: int | None = None,
    policy: str = "fcfs",
    lb_prefetch: bool = False,
    spec_tokens: int | None = None,
    dp_size: int | None = None,
    prefill_interval: int | None = None,
) -> Any:
    clear_ascend_config()
    balance = (cls is BalanceScheduler) if balance is None else balance
    base: dict[str, Any] = {"max_num_seqs": max_seqs, "max_num_batched_tokens": max_tokens, "block_size": block_size}
    if spec_tokens is not None or dp_size is not None or prefill_interval is not None:
        if spec_tokens is not None:
            base.update(speculative_method="mtp", num_speculative_tokens=spec_tokens)
        cfg = create_vllm_config(**base)
    else:
        cfg = make_dyntra_test_config(**base)
    if not with_connector:
        cfg.kv_transfer_config = None
    if dp_size is not None:
        cfg.parallel_config.data_parallel_size = dp_size
    if prefill_interval is not None:
        cfg.scheduler_config.prefill_schedule_interval = prefill_interval
    cfg.scheduler_config.async_scheduling = cls.__name__.startswith("Async")
    cfg.scheduler_config.policy = policy
    cfg.scheduler_config.max_num_inflight_kv_loads = inflight
    if not vllm_version_is("0.34.0"):
        cfg.scheduler_config.max_async_kv_loads_per_step = per_step
    if balance:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    s: Any = create_dyntra_lb_scheduler(cfg, scheduler_cls=cls, num_blocks=num_blocks)
    if lb_prefetch:
        s._lb_kv_prefetch_enabled = True
    if cls is BalanceScheduler:
        s._balance_enabled = balance
        if balance:
            s.balance_queue = [torch.tensor(0), torch.tensor(0)]
    return s


def _req(
    req_id: int,
    blocks: int = 1,
    *,
    extra: int = 0,
    block_size: int = _BLK,
    remote: bool = False,
    priority: int | None = None,
    arrival: float | None = None,
    client: int | None = None,
    **kw: Any,
) -> Any:
    num_tokens = kw.pop("num_tokens", blocks * block_size + extra)
    req = create_request(req_id, num_tokens=num_tokens, block_size=block_size, do_remote_prefill=remote, **kw)
    if priority is not None:
        req.priority = priority
    if arrival is not None:
        req.arrival_time = arrival
    if client is not None:
        req.client_index = client
    return req


def _add(s: Any, *reqs: Any) -> None:
    for r in reqs:
        s.add_request(r)


def _step_out(
    s: Any,
    out: Any,
    running: Any = (),
    *,
    recving: set[str] | None = None,
    invalid: set[int] | None = None,
    eos: bool = False,
) -> Any:
    runner_out = create_model_runner_output(list(running), finished_recving=recving, use_eos=eos)
    if invalid is not None and runner_out.kv_connector_output is not None:
        runner_out.kv_connector_output.invalid_block_ids = invalid
    return s.update_from_output(out, runner_out)


def _lb_step(s: Any, *, admit: Any = (), pause: Any = (), freeze: bool = False) -> Any:
    s.modifications = {
        "out_blk": [get_dyntra_lb_request_block_num(s, r) for r in pause],
        "in_blk": [get_dyntra_lb_request_block_num(s, r) for r in admit],
        "freeze": freeze,
    }
    return s.schedule()


def _spy_connector(monkeypatch: pytest.MonkeyPatch, s: Any) -> tuple[list[str], list[str]]:
    matched, allocs = [], []
    orig_m, orig_a = s.connector.get_num_new_matched_tokens, s.connector.update_state_after_alloc

    def wrap_m(req, n):
        matched.append(req.request_id)
        return orig_m(req, n)

    def wrap_a(req, blocks, n_ext):
        if n_ext > 0:
            allocs.append(req.request_id)
        return orig_a(req, blocks, n_ext)

    monkeypatch.setattr(s.connector, "get_num_new_matched_tokens", wrap_m)
    monkeypatch.setattr(s.connector, "update_state_after_alloc", wrap_a)
    return matched, allocs


def _patch_match(monkeypatch: pytest.MonkeyPatch, s: Any, fn: Any) -> None:
    monkeypatch.setattr(s.connector, "get_num_new_matched_tokens", fn)


def _mock_connector(*, match: Any = (0, False), match_fn: Any = None, preempt: Any = None) -> MagicMock:
    c = MagicMock()
    c.get_num_new_matched_tokens.side_effect = match_fn
    if match_fn is None:
        c.get_num_new_matched_tokens.return_value = match
    if isinstance(preempt, Exception):
        c.update_state_before_preempt.side_effect = preempt
    elif preempt is not None:
        c.update_state_before_preempt.return_value = preempt
    c.update_state_after_alloc.return_value = c.build_connector_meta.return_value = None
    c.has_pending_block_frees.return_value = False
    c.get_loaded_kv_cache_group_ids.return_value = ()
    c.request_finished.return_value = (False, None)
    return c


def _occupy_inflight_slot(s: Any, req_id: int = 1) -> tuple[Any, Any]:
    req = _req(req_id, blocks=3, remote=True)
    s.add_request(req)
    out = s.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS and not s._admits_inflight_kv_load()
    return req, out


def _assert_parked(s: Any, req: Any) -> None:
    assert req in s._parked_reservations and req not in s._inflight_prefills
    assert s._inflight_prefill_reserved_blocks() == s._request_remaining_blocks(req)


def _assert_clean(s: Any, *, step: bool = True) -> None:
    if step:
        s.schedule()
    assert_scheduler_empty(s)
    assert (
        len(s.kv_holding_waiting),
        len(s.async_kv_waiting),
        len(s._inflight_prefills),
        len(s._parked_reservations),
        s._inflight_prefill_reserved_blocks(),
        len(s._aborted_kv_loads),
    ) == (0, 0, 0, 0, 0, 0)
    assert not getattr(s, "_lb_confirmed_sync_req_ids", set())
    assert all(s._kv_fetch_counts[st] == 0 for st in KV_FETCH_STAGES)


def test_balance_disabled_delegates_to_upstream_and_increments_step_once(monkeypatch):
    s = _make_scheduler(BalanceScheduler, with_connector=False, balance=False)
    calls, orig = 0, _UPSTREAM_SCHEDULER.schedule

    def spy(self, throttle_prefills: bool = False):
        nonlocal calls
        calls += 1
        return orig(self, throttle_prefills)

    monkeypatch.setattr(_UPSTREAM_SCHEDULER, "schedule", spy)
    req = _req(1)
    s.add_request(req)
    step0 = s.current_step
    out = s.schedule()
    assert calls == 1 and s.current_step == step0 + 1
    assert s.running == [req] and out.num_scheduled_tokens[req.request_id] == _BLK


def test_balance_rank_snapshot_freezes_waiting_and_async_loads_then_resumes():
    s = _make_scheduler(BalanceScheduler, max_seqs=2, inflight=2)

    # Below cap -> admits running request.
    s.balance_queue = [torch.tensor(0), torch.tensor(1)]
    r_run = _req(1)
    s.add_request(r_run)
    out1 = s.schedule()
    assert s.running == [r_run] and out1.num_scheduled_tokens[r_run.request_id] == _BLK

    # At cap -> running decodes; plain waiting and capped async KV loads freeze.
    _step_out(s, out1, [r_run])
    r_wait, r_remote = _req(2), _req(3, blocks=3, remote=True)
    _add(s, r_wait, r_remote)
    s.balance_queue = [torch.tensor(1), torch.tensor(2)]
    out2 = s.schedule()
    assert s.running == [r_run] and out2.num_scheduled_tokens == {r_run.request_id: 1}
    assert r_wait in s.waiting and r_remote in s.async_kv_waiting and r_remote.status == RequestStatus.WAITING

    # Drops below cap -> waiting and async load resume.
    _step_out(s, out2, [r_run])
    s.balance_queue = [torch.tensor(1), torch.tensor(1)]
    out3 = s.schedule()
    assert s.running == [r_run, r_wait] and out3.num_scheduled_tokens[r_wait.request_id] == _BLK
    assert r_remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS and r_remote in s.kv_holding_waiting


@pytest.mark.parametrize("scheduler_cls", _COPIED_SCHEDULERS)
def test_versioned_iteration_details_and_encoder_stats_across_schedulers(scheduler_cls):
    s = _make_scheduler(scheduler_cls, max_seqs=2, max_tokens=64, num_blocks=64, with_connector=False)
    s.observability_config.enable_logging_iteration_details = True
    s.add_request(_req(1))
    out = s.schedule()
    assert out.total_num_scheduled_tokens == _BLK
    if vllm_version_is("0.34.0"):
        assert not hasattr(out, "iteration_details") and not hasattr(out, "ec_manager_metadata")
        assert out.scheduled_encoder_input_stats is None
    else:
        assert out.iteration_details is not None and out.iteration_details.num_prefill_requests == 1


@_SKIP_V034_PER_STEP
@pytest.mark.parametrize("scheduler_cls", _DYNTRA_SCHEDULERS)
def test_dyntra_lb_capped_async_kv_load_acceptance(monkeypatch, scheduler_cls):
    s = _make_scheduler(scheduler_cls, per_step=1, inflight=2, lb_prefetch=True)
    _, allocs = _spy_connector(monkeypatch, s)
    r1, r2, local = _req(1, blocks=3, remote=True), _req(2, blocks=3, remote=True), _req(3)
    _add(s, r1, r2, local)

    # Consecutive prepare_dyntra_lb_step calls stay side-effect free and exclude unready async_kv_waiting.
    for _ in range(2):
        assert s.prepare_dyntra_lb_step() == [local] and allocs == []
        assert list(s.async_kv_waiting) == [r1, r2] and r1.status == r2.status == RequestStatus.WAITING
    assert get_dyntra_lb_request_block_num(s, local) != get_dyntra_lb_request_block_num(s, r1)

    # Step 1: R1 loads (per-step cap=1, 0 forward tokens); R2 waits; local runs.
    out1 = _lb_step(s, admit=[local])
    assert allocs == [r1.request_id] and r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r1 in s.kv_holding_waiting and r1.request_id not in out1.num_scheduled_tokens
    _assert_parked(s, r1)
    assert list(s.async_kv_waiting) == [r2] and r2.status == RequestStatus.WAITING
    assert s.running == [local] and out1.num_scheduled_tokens[local.request_id] == _BLK

    # Step 2: R1 finishes transfer, held by empty whitelist (keeps inflight slot); R2 loads; R3 waits.
    r3 = _req(4, blocks=3, remote=True)
    s.add_request(r3)
    _step_out(s, out1, [local], recving={r1.request_id})
    assert s.prepare_dyntra_lb_step() == [r1] and allocs == [r1.request_id]
    out2 = _lb_step(s)
    assert allocs == [r1.request_id, r2.request_id] and r1.status == RequestStatus.WAITING
    assert r1 in s.kv_holding_waiting and r1.request_id not in out2.num_scheduled_tokens
    assert (s._kv_fetch_counts[KV_FETCH_COMPLETED_WAITING], s._kv_fetch_counts[KV_FETCH_IN_PROGRESS]) == (1, 1)
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS and list(s.async_kv_waiting) == [r3]

    # Step 3: Admitting R1 frees its parked reservation & inflight slot so R3 starts loading.
    _step_out(s, out2, [local], recving={r2.request_id})
    assert s.prepare_dyntra_lb_step() == [r1, r2]
    out3 = _lb_step(s, admit=[r1])
    assert r1 in s.running and r1 not in s._parked_reservations and r1.request_id in out3.num_scheduled_tokens
    assert r3.status == RequestStatus.WAITING_FOR_REMOTE_KVS and allocs == [r1.request_id, r2.request_id, r3.request_id]

    # Drain: EOS local + R1; abort R2 (completed) and R3 (loading).
    _step_out(s, out3, [local, r1], eos=True)
    for rid in (r2.request_id, r3.request_id):
        s.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
    s.modifications = None
    _step_out(s, s.schedule(), recving={r3.request_id})
    _assert_clean(s)


@pytest.mark.parametrize(
    ("per_step", "inflight", "started"), [(None, 2, 2), pytest.param(1, None, 0, marks=_SKIP_V034_PER_STEP)]
)
def test_dyntra_lb_cap_only_full_batch_and_empty_whitelist(per_step, inflight, started):
    s = _make_scheduler(DyntraLBScheduler, max_seqs=1, per_step=per_step, inflight=inflight, lb_prefetch=True)
    local, remotes = _req(10), [_req(11 + i, blocks=3, remote=True) for i in range(3)]
    s.add_request(local)
    out = s.schedule()
    _add(s, *remotes)
    assert s.prepare_dyntra_lb_step() == [] and all(r.status == RequestStatus.WAITING for r in remotes)

    _step_out(s, out, [local])
    _lb_step(s)
    assert [r.status for r in remotes] == [RequestStatus.WAITING_FOR_REMOTE_KVS] * started + [RequestStatus.WAITING] * (
        3 - started
    )

    if inflight is not None:
        s2 = _make_scheduler(DyntraLBScheduler, max_seqs=2, inflight=2, lb_prefetch=True)
        r_only = _req(20, blocks=3, remote=True)
        s2.add_request(r_only)
        assert s2.prepare_dyntra_lb_step() == [] and _lb_step(s2).total_num_scheduled_tokens == 0
        assert r_only.status == RequestStatus.WAITING_FOR_REMOTE_KVS and r_only in s2.kv_holding_waiting


def test_dyntra_lb_load_cap_excludes_async_kv_waiting_from_balance_swap():
    s = _make_scheduler(DyntraLBScheduler, max_seqs=1, inflight=2, lb_prefetch=True)
    running_req, unready = _req(1, blocks=16), _req(2, remote=True)
    s.add_request(running_req)
    _step_out(s, s.schedule(), [running_req])
    s.add_request(unready)
    assert list(s.async_kv_waiting) == [unready]

    candidates = s.prepare_dyntra_lb_step()
    assert candidates == []
    r_blk, p_blk = (get_dyntra_lb_request_block_num(s, r) for r in (running_req, unready))
    w_blks = [get_dyntra_lb_request_block_num(s, r) for r in candidates]
    safe_mods = DyntraLBDPEngineCoreProc._balance_load(
        [([r_blk, *w_blks], 1), ([p_blk], 1)], dev_num=2, max_num_seqs=1, threshold=5
    )
    assert safe_mods[0]["out_blk"] == safe_mods[0]["in_blk"] == []

    s.modifications = safe_mods[0]
    out2 = s.schedule()
    assert s.running == [running_req] and running_req.request_id in out2.num_scheduled_tokens
    assert unready.status == RequestStatus.WAITING_FOR_REMOTE_KVS and unready in s.kv_holding_waiting


@pytest.mark.parametrize("scheduler_cls", _DYNTRA_SCHEDULERS)
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_tracks_non_async_false_positive_without_queue_move(scheduler_cls, policy, monkeypatch):
    s = _make_scheduler(scheduler_cls, inflight=2, policy=policy, lb_prefetch=True)
    is_prio = policy == "priority"
    w_early = _req(1, priority=0 if is_prio else None, arrival=3.0 if is_prio else 1.0)
    fp_mid = _req(2, blocks=2, remote=True, priority=1 if is_prio else None, arrival=2.0)
    w_late = _req(3, priority=2 if is_prio else None, arrival=1.0 if is_prio else 3.0)

    orig = s.connector.get_num_new_matched_tokens
    _patch_match(monkeypatch, s, lambda r, n: (0, False) if r.request_id == fp_mid.request_id else orig(r, n))
    _add(s, *((w_late, fp_mid, w_early) if is_prio else (w_early, fp_mid, w_late)))
    assert list(s.async_kv_waiting) == [fp_mid] and list(s.waiting) == [w_early, w_late]

    # Step 1: excluded until schedule() confirms load_kv_async=False in place (no queue move).
    assert s.prepare_dyntra_lb_step() == [w_early, w_late] and _lb_step(s, freeze=True).total_num_scheduled_tokens == 0
    assert list(s.async_kv_waiting) == [fp_mid] and list(s.waiting) == [w_early, w_late]
    assert fp_mid.request_id in s._lb_confirmed_sync_req_ids and fp_mid in s.deferred_waiting

    # Step 2: enters LB candidates in schedule order and admits when whitelisted.
    assert s.prepare_dyntra_lb_step() == [w_early, fp_mid, w_late]
    out2 = _lb_step(s, admit=[fp_mid])
    assert s.running == [fp_mid] and out2.num_scheduled_tokens[fp_mid.request_id] == _BLK * 2
    assert fp_mid.request_id not in s._lb_confirmed_sync_req_ids and fp_mid not in s.deferred_waiting


@pytest.mark.parametrize("scheduler_cls", _DYNTRA_SCHEDULERS)
def test_dyntra_lb_sync_to_async_flip_avoids_waiting_hol_blocking(scheduler_cls, monkeypatch):
    s = _make_scheduler(scheduler_cls, inflight=1, lb_prefetch=True)
    _occupy_inflight_slot(s)

    flip_req, local_req = _req(2, blocks=2, remote=True, arrival=1.0), _req(3, arrival=2.0)
    flip_is_async, orig = False, s.connector.get_num_new_matched_tokens
    _patch_match(
        monkeypatch,
        s,
        lambda r, n: ((_BLK, True) if flip_is_async else (0, False))
        if r.request_id == flip_req.request_id
        else orig(r, n),
    )
    _add(s, flip_req, local_req)

    # Confirm sync under freeze=True, then flip back to async under full cap without HOL-blocking self.waiting.
    assert s.prepare_dyntra_lb_step() == [local_req]
    _lb_step(s, freeze=True)
    assert flip_req.request_id in s._lb_confirmed_sync_req_ids and s.prepare_dyntra_lb_step() == [flip_req, local_req]

    flip_is_async = True
    out2 = _lb_step(s, admit=[flip_req, local_req])
    assert s.running == [local_req] and out2.num_scheduled_tokens[local_req.request_id] == _BLK
    assert list(s.async_kv_waiting) == [flip_req] and flip_req.request_id not in s._lb_confirmed_sync_req_ids
    assert s.prepare_dyntra_lb_step() == []


@pytest.mark.parametrize("scheduler_cls", _DYNTRA_SCHEDULERS)
def test_dyntra_lb_clears_confirmed_sync_on_ext_tokens_none(scheduler_cls, monkeypatch):
    s = _make_scheduler(scheduler_cls, inflight=1, lb_prefetch=True)
    req = _req(1, blocks=2, remote=True)
    match_result: tuple[int | None, bool] = (0, False)
    _patch_match(monkeypatch, s, lambda _r, _n: match_result)
    s.add_request(req)
    assert list(s.async_kv_waiting) == [req] and s.prepare_dyntra_lb_step() == []

    # (0, False) confirms sync -> (None, False) early-exits yet clears stale mark -> (0, False) recovers cleanly.
    _lb_step(s, freeze=True)
    assert req.request_id in s._lb_confirmed_sync_req_ids and s.prepare_dyntra_lb_step() == [req]

    match_result = (None, False)
    assert _lb_step(s, admit=[req]).total_num_scheduled_tokens == 0
    assert list(s.async_kv_waiting) == [req] and req.request_id not in s._lb_confirmed_sync_req_ids
    assert s.prepare_dyntra_lb_step() == []

    match_result = (0, False)
    _lb_step(s, freeze=True)
    assert req.request_id in s._lb_confirmed_sync_req_ids and s.prepare_dyntra_lb_step() == [req]

    out4 = _lb_step(s, admit=[req])
    assert out4.num_scheduled_tokens[req.request_id] == _BLK * 2 and req.request_id not in s._lb_confirmed_sync_req_ids
    _step_out(s, out4, [req], eos=True)
    _assert_clean(s)


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_excludes_confirmed_sync_behind_unready_async_head(policy, monkeypatch):
    s = _make_scheduler(DyntraLBScheduler, inflight=1, policy=policy, lb_prefetch=True)
    inflight_req, out0 = _occupy_inflight_slot(s)
    is_prio = policy == "priority"
    fp_req = _req(2, blocks=2, remote=True, priority=1 if is_prio else None, arrival=1.0 if is_prio else 2.0)
    blocker = _req(3, blocks=2, remote=True, priority=0 if is_prio else None, arrival=2.0 if is_prio else 1.0)

    orig, blocker_none = s.connector.get_num_new_matched_tokens, True
    _patch_match(
        monkeypatch,
        s,
        lambda r, n: (0, False)
        if r.request_id == fp_req.request_id
        else ((None, False) if r.request_id == blocker.request_id and blocker_none and not is_prio else orig(r, n)),
    )
    _add(s, *((fp_req,) if is_prio else (blocker, fp_req)))
    s.prepare_dyntra_lb_step()
    _lb_step(s, freeze=True)
    assert fp_req.request_id in s._lb_confirmed_sync_req_ids
    if is_prio:
        assert s.prepare_dyntra_lb_step() == [fp_req]
        s.add_request(blocker)
    else:
        blocker_none = False
    assert list(s.async_kv_waiting) == [blocker, fp_req] and s.prepare_dyntra_lb_step() == []

    # Free inflight slot -> blocker starts loading and exposes fp_req as the new head.
    _step_out(s, out0, recving={inflight_req.request_id})
    assert s.prepare_dyntra_lb_step() == [inflight_req]
    _lb_step(s, admit=[inflight_req])
    assert blocker.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(s.async_kv_waiting) == [fp_req] and s.prepare_dyntra_lb_step() == [fp_req]


def _lb_plan(
    scheduler: Any, *, max_seqs: int = 4, peer: tuple[tuple[int, ...], int] = ((), 0)
) -> tuple[list[Any], dict[str, Any]]:
    cands = scheduler.prepare_dyntra_lb_step()
    blocks = [get_dyntra_lb_request_block_num(scheduler, r) for r in (*scheduler.running, *cands)]
    mods = DyntraLBDPEngineCoreProc._balance_load([(blocks, len(scheduler.running)), peer], 2, max_num_seqs=max_seqs)[0]
    scheduler.modifications = mods
    return cands, mods


@pytest.mark.parametrize("cls", _DYNTRA_SCHEDULERS)
@pytest.mark.parametrize(("num_none_heads", "inflight"), [(1, 2), (2, 1)])
def test_dyntra_lb_admits_confirmed_sync_behind_none_heads_when_idle(cls, num_none_heads, inflight, monkeypatch):
    s = _make_scheduler(cls, max_seqs=4, inflight=inflight, lb_prefetch=True)
    heads = [_req(i, blocks=2, remote=True, arrival=float(i)) for i in range(1, num_none_heads + 1)]
    tail = _req(num_none_heads + 1, blocks=2, remote=True, arrival=float(num_none_heads + 1))
    _add(s, *heads, tail)
    _patch_match(monkeypatch, s, lambda r, n: (0, False) if r is tail else (None, False))

    cands0, mods0 = _lb_plan(s)
    assert cands0 == [] and mods0["out_blk"] == []
    out0 = s.schedule()
    assert out0.total_num_scheduled_tokens == 0 and tail.request_id in s._lb_confirmed_sync_req_ids
    _step_out(s, out0)

    cands1, mods1 = _lb_plan(s)
    assert cands1 == [] and mods1["out_blk"] == []
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {tail.request_id: _BLK * 2}
    assert list(s.async_kv_waiting) == heads and s._admits_inflight_kv_load()
    _step_out(s, out1, [tail], eos=True)
    for head in heads:
        s.finish_requests(head.request_id, RequestStatus.FINISHED_ABORTED)
    _assert_clean(s)


@pytest.mark.parametrize("mode", ["memory", "flip", "reachable"])
def test_dyntra_lb_two_rank_local_retry_preserves_peer_running(mode, monkeypatch):
    cap = 2 if mode == "memory" else 1
    left, right = [
        _make_scheduler(DyntraLBScheduler, max_seqs=16, max_tokens=2048, inflight=cap, lb_prefetch=True, num_blocks=128)
        for _ in range(2)
    ]
    phase = "warm"
    parked = _req(50, blocks=112, num_remote_blocks=112, remote=True, arrival=0.0)
    head1 = _req(1, blocks=32, num_remote_blocks=32, remote=True, arrival=1.0)
    head2 = _req(2, blocks=2, num_remote_blocks=2, remote=True, arrival=2.0)
    tails = [_req(i, blocks=1, remote=True, arrival=float(i)) for i in range(3, 17)]
    heavy = _req(30, blocks=100, arrival=0.0)

    def matches(r: Any, n: int) -> tuple[int | None, bool]:
        if r is parked:
            return r.num_prompt_tokens - n, True
        if r in (head1, head2):
            return (r.num_prompt_tokens - n, True) if phase == "ready" else (None, False)
        return (0, False)

    _patch_match(monkeypatch, left, matches)
    if mode == "memory":
        left.add_request(parked)
        _step_out(left, left.schedule())
        assert parked.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _add(left, head1, *([head2] if mode == "flip" else []), *tails)
    right.add_request(heavy)

    def advance() -> tuple[list[Any], list[dict[str, Any]], Any, Any]:
        participants = (left, right)
        cands_per_rank = [s.prepare_dyntra_lb_step() for s in participants]
        state = [
            ([get_dyntra_lb_request_block_num(s, r) for r in (*s.running, *cands)], len(s.running))
            for s, cands in zip(participants, cands_per_rank)
        ]
        plans = DyntraLBDPEngineCoreProc._balance_load(state, 2, max_num_seqs=16, threshold=5)
        for s, plan in zip(participants, plans):
            s.modifications = plan
        left_out, right_out = left.schedule(), right.schedule()
        for s, out in ((left, left_out), (right, right_out)):
            active = [r for r in s.running if r.request_id in out.num_scheduled_tokens]
            _step_out(s, out, active)
        return cands_per_rank, plans, left_out, right_out

    advance()
    assert heavy in right.running and all(t.request_id in left._lb_confirmed_sync_req_ids for t in tails)

    phase = "ready" if mode != "reachable" else "warm"
    for _ in range(4 if mode == "memory" else 1):
        cands_per_rank, plans, left_out, right_out = advance()
        assert cands_per_rank[0] == [] and plans[1]["out_blk"] == []
        assert heavy in right.running and heavy.request_id not in right._lb_paused_req_ids
        assert right_out.num_scheduled_tokens == {heavy.request_id: 1}
        assert left_out.total_num_scheduled_tokens == (len(tails) * _BLK if mode == "reachable" else 0)


def test_dyntra_lb_local_retry_gates_and_free_slot_edges(monkeypatch):
    # 1) Full-slot running request is never swapped out for a tail behind an unready head.
    s_full = _make_scheduler(DyntraLBScheduler, max_seqs=1, inflight=1, lb_prefetch=True)
    h0, t0, heavy = (
        _req(1, blocks=3, remote=True, arrival=1.0),
        _req(2, blocks=1, remote=True, arrival=2.0),
        _req(3, blocks=16, arrival=3.0),
    )
    _patch_match(monkeypatch, s_full, lambda r, n: (None, False) if r is h0 else (0, False))
    _add(s_full, h0, t0)
    _lb_plan(s_full, max_seqs=1, peer=((1,), 1))
    _step_out(s_full, s_full.schedule())
    assert t0.request_id in s_full._lb_confirmed_sync_req_ids
    s_full.add_request(heavy)
    s_full.prepare_dyntra_lb_step()
    _step_out(s_full, _lb_step(s_full, admit=[heavy]), [heavy])
    cands, mods = _lb_plan(s_full, max_seqs=1, peer=((1,), 1))
    out_full = s_full.schedule()
    assert cands == [] and mods["out_blk"] == [] and out_full.num_scheduled_tokens == {heavy.request_id: 1}
    assert heavy in s_full.running and heavy.request_id not in s_full._lb_paused_req_ids

    # 2) Active running + free slots: out_blk pause suppresses local retry; normal step runs both; abort cleans up.
    s = _make_scheduler(DyntraLBScheduler, max_seqs=4, inflight=1, lb_prefetch=True)
    active = _req(1, blocks=2, arrival=1.0)
    head, tail, tail2 = (
        _req(2, blocks=2, remote=True, arrival=2.0),
        _req(3, blocks=2, remote=True, arrival=3.0),
        _req(4, blocks=2, remote=True, arrival=4.0),
    )
    _patch_match(monkeypatch, s, lambda r, n: (None, False) if r is head else (0, False))
    _add(s, active)
    s.prepare_dyntra_lb_step()
    _step_out(s, _lb_step(s, admit=[active]), [active])
    _add(s, head, tail, tail2)

    assert _lb_plan(s)[1]["out_blk"] == []
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {active.request_id: 1}
    assert {tail.request_id, tail2.request_id}.issubset(s._lb_confirmed_sync_req_ids)
    _step_out(s, out1, [active])

    # Aborting tail2 removes it from _lb_local_retry_req_ids; out_blk drop suppresses tail local retry.
    assert s.prepare_dyntra_lb_step() == [] and {tail.request_id, tail2.request_id} == s._lb_local_retry_req_ids
    s.finish_requests(tail2.request_id, RequestStatus.FINISHED_ABORTED)
    assert s._lb_local_retry_req_ids == {tail.request_id}
    out_drop = _lb_step(s, pause=[active], freeze=True)
    assert out_drop.total_num_scheduled_tokens == 0 and active.request_id in s._lb_paused_req_ids

    # Resume active; next step without out_blk runs both active (decode) and tail (free slot).
    assert s.prepare_dyntra_lb_step() == [active]
    _step_out(s, _lb_step(s, admit=[active]), [active])
    assert _lb_plan(s)[1]["out_blk"] == []
    out2 = s.schedule()
    assert out2.num_scheduled_tokens == {active.request_id: 1, tail.request_id: _BLK * 2}

    # 3) Idle rank with sole inflight slot occupied: tail still runs behind unresolved (None, False) head.
    s2 = _make_scheduler(DyntraLBScheduler, max_seqs=4, inflight=1, lb_prefetch=True)
    _occupy_inflight_slot(s2, req_id=9)
    h2, t2 = _req(10, blocks=2, remote=True, arrival=1.0), _req(11, blocks=2, remote=True, arrival=2.0)
    _patch_match(monkeypatch, s2, lambda r, n: (0, False) if r is t2 else (None, False))
    _add(s2, h2, t2)
    assert _lb_plan(s2)[1]["out_blk"] == []
    _step_out(s2, s2.schedule())
    assert _lb_plan(s2)[1]["out_blk"] == []
    assert s2.schedule().num_scheduled_tokens == {t2.request_id: _BLK * 2} and not s2._admits_inflight_kv_load()


def test_dyntra_lb_prefetch_moves_requests_from_async_kv_waiting_and_tracks_retry():
    s = _make_scheduler(DyntraLBScheduler, lb_prefetch=True)
    h_req, a_req, w_req = [_req(i, blocks=2, remote=True, arrival=t) for i, t in ((1, 0.5), (2, 1.0), (3, 2.0))]
    for r in (h_req, a_req, w_req):
        s.requests[r.request_id] = r
    s.kv_holding_waiting.add_request(h_req)
    s.async_kv_waiting.add_request(a_req)
    s.waiting.add_request(w_req)

    assert s._run_lb_kv_prefetch() == set()
    assert [r.status for r in (h_req, a_req, w_req)] == [RequestStatus.WAITING_FOR_REMOTE_KVS] * 3
    assert list(s.async_kv_waiting) == list(s.waiting) == [] and list(s.kv_holding_waiting) == [h_req, a_req, w_req]
    assert {h_req, a_req, w_req}.issubset(s.deferred_waiting)


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_dyntra_lb_waiting_order_merges_with_waiting_tiebreak(policy):
    s = _make_scheduler(DyntraLBScheduler, policy=policy)
    holder, w_early, a_mid, w_tie, a_tie, a_late = [create_request(i) for i in range(1, 7)]
    holder.priority, holder.arrival_time = 10, 100.0
    if policy == "fcfs":
        for r, ts in ((w_early, 1.0), (a_mid, 2.0), (w_tie, 3.0), (a_tie, 3.0), (a_late, 4.0)):
            r.arrival_time = ts
        wait_in, async_in = (w_early, w_tie), (a_mid, a_tie, a_late)
    else:
        assert s.policy == SchedulingPolicy.PRIORITY
        w_early.priority, w_early.arrival_time = 0, 5.0
        a_mid.priority, a_mid.arrival_time = 1, 1.0
        a_late.priority, a_late.arrival_time = 3, 1.0

        # Requests whose __lt__ is False in both directions verify waiting wins ties.
        class _TieReq:
            def __init__(self, p: int, t: float):
                self.priority, self.arrival_time = p, t

            def __lt__(self, o) -> bool:
                return (self.priority, self.arrival_time) < (o.priority, o.arrival_time)

        w_tie, a_tie = _TieReq(2, 2.0), _TieReq(2, 2.0)
        wait_in, async_in = (w_tie, w_early), (a_late, a_tie, a_mid)

    s.kv_holding_waiting.add_request(holder)
    for r in wait_in:
        s.waiting.add_request(r)
    for r in async_in:
        s.async_kv_waiting.add_request(r)
    before = (list(s.kv_holding_waiting), list(s.waiting), list(s.async_kv_waiting))
    assert s._waiting_requests_in_schedule_order() == [holder, w_early, a_mid, w_tie, a_tie, a_late]
    assert (list(s.kv_holding_waiting), list(s.waiting), list(s.async_kv_waiting)) == before


def test_dyntra_lb_uncapped_prefetch_matches_schedule_load(monkeypatch):
    s_pre, s_dir = _make_scheduler(DyntraLBScheduler, lb_prefetch=True), _make_scheduler(DyntraLBScheduler)
    pre_m, pre_a = _spy_connector(monkeypatch, s_pre)
    dir_m, dir_a = _spy_connector(monkeypatch, s_dir)
    r_pre, r_dir = _req(1, blocks=3, remote=True), _req(1, blocks=3, remote=True)
    s_pre.add_request(r_pre)
    s_dir.add_request(r_dir)

    assert s_pre.prepare_dyntra_lb_step() == []
    s_dir.schedule()

    def _snap(s, r):
        return (
            r.status,
            r.num_computed_tokens,
            len(s.kv_cache_manager.get_block_ids(r.request_id)[0]),
            s.kv_cache_manager.block_pool.free_block_queue.num_free_blocks,
            s._inflight_prefill_reserved_blocks(),
            s._kv_fetch_stages[r],
        )

    assert _snap(s_pre, r_pre) == _snap(s_dir, r_dir)
    assert (
        r_pre.status == RequestStatus.WAITING_FOR_REMOTE_KVS and s_pre._kv_fetch_stages[r_pre] == KV_FETCH_IN_PROGRESS
    )
    _assert_parked(s_pre, r_pre)
    _assert_parked(s_dir, r_dir)
    assert (len(pre_m), len(pre_a)) == (len(dir_m), len(dir_a)) == (1, 1)

    # Following schedule() must neither re-allocate nor notify the connector again.
    free0 = s_pre.kv_cache_manager.block_pool.free_block_queue.num_free_blocks
    assert s_pre.schedule().total_num_scheduled_tokens == 0 and (len(pre_m), len(pre_a)) == (1, 1)
    assert s_pre.kv_cache_manager.block_pool.free_block_queue.num_free_blocks == free0


def test_dyntra_lb_completed_holder_requires_whitelist_to_forward():
    s = _make_scheduler(DyntraLBScheduler, max_seqs=2)
    req = _req(1, blocks=2, remote=True)
    s.add_request(req)
    out1 = s.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _step_out(s, out1, recving={req.request_id})
    assert s.prepare_dyntra_lb_step() == [req] and req in s.kv_holding_waiting and req.status == RequestStatus.WAITING
    assert _lb_step(s).total_num_scheduled_tokens == 0 and req in s.kv_holding_waiting and req not in s.running
    s.prepare_dyntra_lb_step()
    out_admitted = _lb_step(s, admit=[req])
    assert req in s.running and req.request_id in out_admitted.num_scheduled_tokens


def test_dyntra_lb_post_plan_arrival_is_not_admitted():
    s = _make_scheduler(DyntraLBScheduler, with_connector=False)
    planned, late = _req(1), _req(2)
    s.add_request(planned)
    assert s.prepare_dyntra_lb_step() == [planned]
    s.add_request(late)
    out = _lb_step(s, admit=[planned, planned])
    assert s.running == [planned] and planned.request_id in out.num_scheduled_tokens
    assert list(s.waiting) == [late] and late.request_id not in out.num_scheduled_tokens


@pytest.mark.parametrize("offload_behavior", [False, RuntimeError("offload boom")])
def test_recompute_schedule_offload_failure_notifies_owning_client_once(monkeypatch, offload_behavior):
    ftpc = FinegrainedTPConfig(oproj_tensor_parallel_size=0, mlp_tensor_parallel_size=0)
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config", lambda: SimpleNamespace(finegrained_tp_config=ftpc)
    )
    # 3 blocks total (1 null + 2 usable): req1 & req2 fill the pool so next decode forces preemption of req2.
    s = _make_scheduler(RecomputeScheduler, max_seqs=3, max_tokens=64, block_size=4, num_blocks=3, with_connector=False)
    req1, req2 = _req(1, block_size=4, client=0), _req(2, block_size=4, client=1)
    _add(s, req1, req2)
    out1 = s.schedule()
    assert s.running == [req1, req2]
    _step_out(s, out1, [req1, req2])

    s.connector = _mock_connector(preempt=offload_behavior)
    waiter = _req(3, block_size=4)
    s.add_request(waiter)
    out = s.schedule()
    assert req1 in s.running and req2.request_id in out.finished_req_ids
    assert out.recomputed_reqs == [RecomputeReqInfo(req2.request_id, req2.client_index)]
    assert waiter in s.waiting and waiter not in s.running

    outputs = _step_out(s, out, [req1])
    recomputed = [o for o in outputs[1].outputs if o.request_id == req2.request_id]
    assert len(recomputed) == 1 and recomputed[0].stop_reason == "recomputed"
    assert all(o.request_id != req2.request_id for o in outputs[0].outputs)


@pytest.mark.parametrize("scheduler_cls", _ALL_SCHEDULERS)
def test_async_kv_lifecycle_normal_abort_and_failure(monkeypatch, scheduler_cls):
    s = _make_scheduler(scheduler_cls, num_blocks=64)
    matched, allocs = _spy_connector(monkeypatch, s)

    def _start(req_id: int, n_alloc: int):
        req = _req(req_id, blocks=2, extra=4, remote=True)
        s.add_request(req)
        out = s.schedule()
        assert out.total_num_scheduled_tokens == 0 and req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req in s.kv_holding_waiting and len(allocs) == n_alloc
        _assert_parked(s, req)
        return req, out

    # 1. Normal load -> promote -> finish.
    req_ok, out1 = _start(1, 1)
    assert len(matched) == 1
    _step_out(s, out1, recving={req_ok.request_id})
    out2 = s.schedule()
    assert req_ok in s.running and out2.num_scheduled_tokens[req_ok.request_id] > 0
    assert s._inflight_prefill_reserved_blocks() == 0
    _step_out(s, out2, [req_ok], eos=True)
    _assert_clean(s)

    # 2. Abort while loading.
    req_abort, _ = _start(2, 2)
    s.finish_requests(req_abort.request_id, RequestStatus.FINISHED_ABORTED)
    _step_out(s, s.schedule(), recving={req_abort.request_id})
    _assert_clean(s)

    # 3. Load failure via invalid_block_ids (default failure_policy="fail").
    req_fail, out5 = _start(3, 3)
    loaded = set(s.kv_cache_manager.get_block_ids(req_fail.request_id)[0])
    assert loaded
    fail_out = _step_out(s, out5, recving={req_fail.request_id}, invalid=loaded)
    errs = [o for o in fail_out[0].outputs if o.request_id == req_fail.request_id]
    assert (
        req_fail.status == RequestStatus.FINISHED_ERROR
        and len(errs) == 1
        and errs[0].finish_reason == FinishReason.ERROR
    )
    _assert_clean(s)


@pytest.mark.parametrize("scheduler_cls", _COPIED_SCHEDULERS)
@pytest.mark.parametrize(
    ("per_step", "inflight"),
    [pytest.param(1, None, marks=_SKIP_V034_PER_STEP), (None, 2), pytest.param(1, 2, marks=_SKIP_V034_PER_STEP)],
)
def test_async_kv_load_caps_combinations_across_copied_schedulers(monkeypatch, scheduler_cls, per_step, inflight):
    s = _make_scheduler(scheduler_cls, max_seqs=3, num_blocks=64, per_step=per_step, inflight=inflight)
    _, allocs = _spy_connector(monkeypatch, s)
    remotes, local = [_req(i + 1, blocks=2, extra=4, remote=True) for i in range(3)], _req(10)
    _add(s, *remotes, local)
    assert list(s.async_kv_waiting) == remotes and list(s.waiting) == [local]

    # Step 1: starts min(per_step, inflight) remote loads while admitting local.
    n1 = 1 if per_step == 1 else 2
    out1 = s.schedule()
    assert len(allocs) == n1 and out1.num_scheduled_tokens == {local.request_id: _BLK} and s.running == [local]
    assert list(s.kv_holding_waiting) == remotes[:n1] and list(s.async_kv_waiting) == remotes[n1:]
    assert s._inflight_prefill_reserved_blocks() == sum(s._request_remaining_blocks(r) for r in remotes[:n1])

    # Step 2: reaches 2 total inflight loads across all 3 cap combinations.
    _step_out(s, out1, [local])
    out2 = s.schedule()
    assert len(allocs) == 2 and out2.num_scheduled_tokens == {local.request_id: 1}
    assert list(s.kv_holding_waiting) == remotes[:2] and list(s.async_kv_waiting) == [remotes[2]]

    # Step 3: finish local + first two loads -> promote both, freeing slot for remotes[2]; then drain.
    _step_out(s, out2, [local], recving={remotes[0].request_id, remotes[1].request_id}, eos=True)
    out3 = s.schedule()
    assert set(s.running) == {remotes[0], remotes[1]}
    assert remotes[0].request_id in out3.num_scheduled_tokens and remotes[1].request_id in out3.num_scheduled_tokens
    assert remotes[2].status == RequestStatus.WAITING_FOR_REMOTE_KVS and len(allocs) == 3

    _step_out(s, out3, remotes[:2], recving={remotes[2].request_id}, eos=True)
    out4 = s.schedule()
    assert s.running == [remotes[2]]
    _step_out(s, out4, [remotes[2]], eos=True)
    _assert_clean(s)


@pytest.mark.parametrize("scheduler_cls", _ALL_SCHEDULERS)
def test_copied_schedulers_preserve_upstream_can_skip_drafts_on_dp_gt_1(scheduler_cls):
    s = _make_scheduler(scheduler_cls, num_blocks=64, with_connector=False, spec_tokens=3, dp_size=2)
    assert s.num_lookahead_tokens > 0 and s.can_skip_drafts is True
    s.add_request(_req(1, num_tokens=4, max_tokens=1))
    assert s.schedule().skip_drafts is True


@pytest.mark.parametrize("scheduler_cls", _COPIED_SCHEDULERS)
def test_copied_schedulers_spec_decode_padding_matches_upstream(scheduler_cls):
    # 1-token fresh prefill without running work or cached KV must not be padded.
    s_fresh = _make_scheduler(scheduler_cls, num_blocks=64, with_connector=False, spec_tokens=2)
    fresh = _req(1, num_tokens=1)
    s_fresh.add_request(fresh)
    out_fresh = s_fresh.schedule()
    assert out_fresh.num_scheduled_tokens[fresh.request_id] == 1
    assert fresh.request_id not in out_fresh.scheduled_spec_decode_tokens

    # Resumed/disaggregated 1-token-left request (num_computed_tokens > 0) is padded even with empty running.
    s_res = _make_scheduler(scheduler_cls, num_blocks=64, with_connector=False, spec_tokens=2)
    s_res.connector = _mock_connector(match=(_BLK, False))
    resumed = _req(2, blocks=1, extra=1)
    s_res.add_request(resumed)
    out_res = s_res.schedule()
    assert out_res.num_scheduled_tokens[resumed.request_id] == 3
    assert out_res.scheduled_spec_decode_tokens[resumed.request_id] == [-1, -1]


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Local prefill cadence in schedule() is v0.34.0 only")
@pytest.mark.parametrize("scheduler_cls", _COPIED_SCHEDULERS)
def test_v034_local_prefill_cadence_across_copied_schedulers(scheduler_cls):
    s = _make_scheduler(scheduler_cls, num_blocks=64, with_connector=False, dp_size=1, prefill_interval=3)
    assert s.local_prefill_interval == 3 and s.num_executed_steps == 0

    def _step(admitted: list[Any], blocked: list[Any], steps: tuple[int, int], running: list[Any]):
        out = s.schedule()
        assert all(r.request_id in out.num_scheduled_tokens for r in admitted)
        assert all(r.request_id not in out.num_scheduled_tokens for r in blocked)
        assert (s.num_executed_steps, s.last_prefill_step) == steps
        if running:
            _step_out(s, out, running)

    req1, req2 = _req(1, num_tokens=8, max_tokens=16), _req(2, num_tokens=8, max_tokens=16)
    s.add_request(req1)
    _step([req1], [], (1, 1), [req1])

    s.add_request(req2)
    _step([req1], [req2], (2, 1), [req1])

    # Prepended 1-token-left resumed req passes throttle without restarting last_prefill_step.
    req_cached = _req(3, blocks=1, extra=1, max_tokens=16)
    s.connector = _mock_connector(
        match_fn=lambda r, _n: (_BLK, False) if r.request_id == req_cached.request_id else (0, False)
    )
    s.add_request(req_cached)
    s.waiting.remove_request(req_cached)
    s.waiting.prepend_request(req_cached)
    _step([req_cached], [req2], (3, 1), [req1, req_cached])

    s.connector = None
    _step([req2], [], (4, 4), [])
