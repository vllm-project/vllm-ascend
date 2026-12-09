# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Behavior tests covering synced Ascend schedulers across vLLM versions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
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
    num_blocks: int = 1000,
    with_connector: bool = True,
    per_step: int | None = None,
    inflight: int | None = None,
    policy: str = "fcfs",
    lb_prefetch: bool = False,
    spec_tokens: int | None = None,
    dp_size: int | None = None,
    prefill_interval: int | None = None,
) -> Any:
    clear_ascend_config()
    base: dict[str, Any] = {"max_num_seqs": max_seqs, "max_num_batched_tokens": max_tokens, "block_size": _BLK}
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
    if cls is BalanceScheduler:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}

    s: Any = create_dyntra_lb_scheduler(cfg, scheduler_cls=cls, num_blocks=num_blocks)
    if lb_prefetch:
        s._lb_kv_prefetch_enabled = True
    if cls is BalanceScheduler:
        s._balance_enabled = True
        s.balance_queue = [torch.tensor(0), torch.tensor(0)]
    return s


def _req(
    req_id: int,
    blocks: int = 1,
    *,
    extra: int = 0,
    remote: bool = False,
    priority: int | None = None,
    arrival: float | None = None,
    **kw: Any,
) -> Any:
    num_tokens = kw.pop("num_tokens", blocks * _BLK + extra)
    req = create_request(req_id, num_tokens=num_tokens, block_size=_BLK, do_remote_prefill=remote, **kw)
    if priority is not None:
        req.priority = priority
    if arrival is not None:
        req.arrival_time = arrival
    return req


def _add(s: Any, *reqs: Any) -> None:
    for r in reqs:
        s.add_request(r)


def _step_out(s: Any, out: Any, running: Any = (), *, recving: set[str] | None = None, eos: bool = False) -> Any:
    runner_out = create_model_runner_output(list(running), finished_recving=recving, use_eos=eos)
    return s.update_from_output(out, runner_out)


def _lb_step(s: Any, *, admit: Any = (), pause: Any = (), freeze: bool = False) -> Any:
    s.modifications = {
        "out_blk": [get_dyntra_lb_request_block_num(s, r) for r in pause],
        "in_blk": [get_dyntra_lb_request_block_num(s, r) for r in admit],
        "freeze": freeze,
    }
    return s.schedule()


def _spy_allocs(monkeypatch: pytest.MonkeyPatch, s: Any) -> list[str]:
    allocs, orig = [], s.connector.update_state_after_alloc

    def wrap(req, blocks, n_ext):
        if n_ext > 0:
            allocs.append(req.request_id)
        return orig(req, blocks, n_ext)

    monkeypatch.setattr(s.connector, "update_state_after_alloc", wrap)
    return allocs


def _patch_match(monkeypatch: pytest.MonkeyPatch, s: Any, fn: Any) -> None:
    monkeypatch.setattr(s.connector, "get_num_new_matched_tokens", fn)


def _mock_connector(*, match: Any = (0, False), match_fn: Any = None) -> MagicMock:
    c = MagicMock()
    c.get_num_new_matched_tokens.side_effect = match_fn
    if match_fn is None:
        c.get_num_new_matched_tokens.return_value = match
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


def _lb_plan(
    scheduler: Any, *, max_seqs: int = 4, peer: tuple[tuple[int, ...], int] = ((), 0)
) -> tuple[list[Any], dict[str, Any]]:
    cands = scheduler.prepare_dyntra_lb_step()
    blocks = [get_dyntra_lb_request_block_num(scheduler, r) for r in (*scheduler.running, *cands)]
    mods = DyntraLBDPEngineCoreProc._balance_load([(blocks, len(scheduler.running)), peer], 2, max_num_seqs=max_seqs)[0]
    scheduler.modifications = mods
    return cands, mods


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


@_SKIP_V034_PER_STEP
@pytest.mark.parametrize("scheduler_cls", _DYNTRA_SCHEDULERS)
def test_dyntra_lb_capped_async_kv_load_acceptance(monkeypatch, scheduler_cls):
    s = _make_scheduler(scheduler_cls, per_step=1, inflight=2, lb_prefetch=True)
    allocs = _spy_allocs(monkeypatch, s)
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
    assert r1 in s._parked_reservations and r1 not in s._inflight_prefills
    assert s._inflight_prefill_reserved_blocks() == s._request_remaining_blocks(r1)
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


@pytest.mark.parametrize("cls", _DYNTRA_SCHEDULERS)
@pytest.mark.parametrize(("num_none_heads", "inflight", "occupy_slot"), [(1, 2, False), (2, 1, False), (1, 1, True)])
def test_dyntra_lb_admits_confirmed_sync_behind_none_heads_when_idle(
    cls, num_none_heads, inflight, occupy_slot, monkeypatch
):
    s = _make_scheduler(cls, max_seqs=4, inflight=inflight, lb_prefetch=True)
    if occupy_slot:
        _occupy_inflight_slot(s, req_id=9)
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
    assert list(s.async_kv_waiting) == heads and s._admits_inflight_kv_load() is (not occupy_slot)
    if not occupy_slot:
        _step_out(s, out1, [tail], eos=True)
        for head in heads:
            s.finish_requests(head.request_id, RequestStatus.FINISHED_ABORTED)
        _assert_clean(s)


@pytest.mark.parametrize("mode", ["memory", "flip", "reachable"])
def test_dyntra_lb_two_rank_local_retry_preserves_peer_running(mode, monkeypatch):
    left, right = [
        _make_scheduler(
            DyntraLBScheduler,
            max_seqs=16,
            max_tokens=2048,
            inflight=2 if mode == "memory" else 1,
            lb_prefetch=True,
            num_blocks=128,
        )
        for _ in range(2)
    ]
    phase = "warm"
    parked = _req(50, blocks=112, num_remote_blocks=112, remote=True, arrival=0.0)
    head1, head2 = (
        _req(1, blocks=32, num_remote_blocks=32, remote=True, arrival=1.0),
        _req(2, blocks=2, num_remote_blocks=2, remote=True, arrival=2.0),
    )
    tails, heavy = [_req(i, blocks=1, remote=True, arrival=float(i)) for i in range(3, 17)], _req(30, blocks=100)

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
        cands = [s.prepare_dyntra_lb_step() for s in (left, right)]
        state = [
            ([get_dyntra_lb_request_block_num(s, r) for r in (*s.running, *c)], len(s.running))
            for s, c in zip((left, right), cands)
        ]
        plans = DyntraLBDPEngineCoreProc._balance_load(state, 2, max_num_seqs=16, threshold=5)
        left.modifications, right.modifications = plans
        outs = (left.schedule(), right.schedule())
        for s, out in zip((left, right), outs):
            _step_out(s, out, [r for r in s.running if r.request_id in out.num_scheduled_tokens])
        return cands, plans, outs[0], outs[1]

    advance()
    assert heavy in right.running and all(t.request_id in left._lb_confirmed_sync_req_ids for t in tails)

    phase = "ready" if mode != "reachable" else "warm"
    for _ in range(4 if mode == "memory" else 1):
        cands, plans, left_out, right_out = advance()
        assert cands[0] == [] and plans[1]["out_blk"] == []
        assert heavy in right.running and heavy.request_id not in right._lb_paused_req_ids
        assert right_out.num_scheduled_tokens == {heavy.request_id: 1}
        assert left_out.total_num_scheduled_tokens == (len(tails) * _BLK if mode == "reachable" else 0)


def test_dyntra_lb_local_retry_gates_and_free_slot_edges(monkeypatch):
    # Active running + free slots: abort cleans up retry set; out_blk pause suppresses retry; normal step runs both.
    s = _make_scheduler(DyntraLBScheduler, max_seqs=4, inflight=1, lb_prefetch=True)
    active = _req(1, blocks=2, arrival=1.0)
    head, tail, tail2 = (
        _req(2, blocks=2, remote=True, arrival=2.0),
        _req(3, blocks=2, remote=True, arrival=3.0),
        _req(4, blocks=2, remote=True, arrival=4.0),
    )
    _patch_match(monkeypatch, s, lambda r, n: (None, False) if r is head else (0, False))
    s.add_request(active)
    s.prepare_dyntra_lb_step()
    _step_out(s, _lb_step(s, admit=[active]), [active])
    _add(s, head, tail, tail2)

    assert _lb_plan(s)[1]["out_blk"] == []
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {active.request_id: 1}
    assert {tail.request_id, tail2.request_id}.issubset(s._lb_confirmed_sync_req_ids)
    _step_out(s, out1, [active])

    assert s.prepare_dyntra_lb_step() == [] and s._lb_local_retry_req_ids == {tail.request_id, tail2.request_id}
    s.finish_requests(tail2.request_id, RequestStatus.FINISHED_ABORTED)
    assert s._lb_local_retry_req_ids == {tail.request_id}
    out_drop = _lb_step(s, pause=[active], freeze=True)
    assert out_drop.total_num_scheduled_tokens == 0 and active.request_id in s._lb_paused_req_ids

    # Resume active (candidates non-empty -> suppresses local retry); next step without out_blk runs both.
    assert s.prepare_dyntra_lb_step() == [active]
    _step_out(s, _lb_step(s, admit=[active]), [active])
    assert _lb_plan(s)[1]["out_blk"] == []
    assert s.schedule().num_scheduled_tokens == {active.request_id: 1, tail.request_id: _BLK * 2}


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


def test_recompute_schedule_offload_failure_notifies_owning_client_once(monkeypatch):
    ftpc = FinegrainedTPConfig(oproj_tensor_parallel_size=0, mlp_tensor_parallel_size=0)
    monkeypatch.setattr(
        "vllm_ascend.core.recompute_scheduler.get_ascend_config", lambda: SimpleNamespace(finegrained_tp_config=ftpc)
    )
    # 3 blocks total (1 null + 2 usable): req1 & req2 fill the pool so next decode forces preemption of req2.
    s = _make_scheduler(RecomputeScheduler, max_seqs=3, max_tokens=64, num_blocks=3, with_connector=False)
    req1, req2, waiter = _req(1), _req(2), _req(3)
    req1.client_index, req2.client_index = 0, 1
    _add(s, req1, req2)
    out1 = s.schedule()
    assert s.running == [req1, req2]
    _step_out(s, out1, [req1, req2])

    s.connector = _mock_connector()
    s.connector.update_state_before_preempt.return_value = False
    s.add_request(waiter)
    out = s.schedule()
    assert req1 in s.running and req2.request_id in out.finished_req_ids
    assert out.recomputed_reqs == [RecomputeReqInfo(req2.request_id, req2.client_index)]
    assert waiter in s.waiting and waiter not in s.running

    outputs = _step_out(s, out, [req1])
    recomputed = [o for o in outputs[1].outputs if o.request_id == req2.request_id]
    assert len(recomputed) == 1 and recomputed[0].stop_reason == "recomputed"
    assert all(o.request_id != req2.request_id for o in outputs[0].outputs)


@pytest.mark.parametrize("scheduler_cls", _COPIED_SCHEDULERS)
@pytest.mark.parametrize(
    ("per_step", "inflight"),
    [pytest.param(1, None, marks=_SKIP_V034_PER_STEP), (None, 2), pytest.param(1, 2, marks=_SKIP_V034_PER_STEP)],
)
def test_async_kv_load_caps_combinations_across_copied_schedulers(monkeypatch, scheduler_cls, per_step, inflight):
    s = _make_scheduler(scheduler_cls, max_seqs=3, num_blocks=64, per_step=per_step, inflight=inflight)
    allocs = _spy_allocs(monkeypatch, s)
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
