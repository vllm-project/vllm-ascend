# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any
from unittest.mock import MagicMock

import pytest
from vllm.v1.metrics.stats import KV_FETCH_STAGES
from vllm.v1.request import Request, RequestStatus

import vllm_ascend.core.recompute_scheduler as recompute_scheduler_module
from tests.ut.core.test_dyntra_lb_scheduler import (
    create_dyntra_lb_scheduler,
    make_dyntra_test_config,
)
from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
)
from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBPolicyMixin, get_dyntra_lb_request_block_num
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeScheduler,
)
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc


def _create_dyntra_lb_recompute_scheduler():
    vllm_config = make_dyntra_test_config()
    vllm_config.kv_transfer_config = None
    vllm_config.additional_config = {
        "scheduler_config": {
            "dyntra_lb_config": {
                "enabled": True,
            }
        }
    }
    return create_dyntra_lb_scheduler(
        vllm_config,
        scheduler_cls=DyntraLBRecomputeScheduler,
    )


def test_dyntra_lb_recompute_schedulers_use_policy_mixin():
    assert issubclass(DyntraLBRecomputeScheduler, DyntraLBPolicyMixin)
    assert issubclass(AsyncDyntraLBRecomputeScheduler, DyntraLBPolicyMixin)
    assert DyntraLBRecomputeScheduler.schedule is RecomputeScheduler.schedule
    assert (
        DyntraLBRecomputeScheduler._apply_load_balance_modifications
        is DyntraLBPolicyMixin._apply_load_balance_modifications
    )
    assert AsyncDyntraLBRecomputeScheduler._can_admit_waiting_request is DyntraLBPolicyMixin._can_admit_waiting_request


def test_dyntra_lb_recompute_invokes_policy_hooks():
    scheduler = _create_dyntra_lb_recompute_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler._apply_load_balance_modifications = MagicMock()
    scheduler._can_admit_waiting_request = MagicMock(return_value=False)

    scheduler_output = scheduler.schedule()

    scheduler._apply_load_balance_modifications.assert_called_once_with()
    scheduler._can_admit_waiting_request.assert_called_once_with(request)
    assert request in scheduler.waiting
    assert request in scheduler.deferred_waiting
    assert request not in scheduler.running
    assert request.request_id not in scheduler_output.num_scheduled_tokens


def test_dyntra_lb_recompute_emits_scheduler_diagnostics(monkeypatch):
    scheduler = _create_dyntra_lb_recompute_scheduler()
    scheduler._enable_diagnostics = True
    summaries = []
    monkeypatch.setattr(
        recompute_scheduler_module,
        "print_scheduler_summary",
        lambda *args: summaries.append(args),
    )

    scheduler.schedule()

    assert len(summaries) == 1


def test_dyntra_lb_recompute_prefetch_waits_for_offload_store():
    scheduler = _create_dyntra_lb_recompute_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    request.status = RequestStatus.PREEMPTED

    scheduler.connector = MagicMock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (None, False)
    scheduler._lb_kv_prefetch_enabled = True

    candidates = scheduler.prepare_dyntra_lb_step()

    assert candidates == []
    assert request.status == RequestStatus.PREEMPTED
    assert request in scheduler.waiting
    assert request not in scheduler.kv_holding_waiting
    scheduler.connector.update_state_after_alloc.assert_not_called()


def test_dyntra_lb_recompute_prefetch_restores_ready_cpu_kv():
    scheduler = _create_dyntra_lb_recompute_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    request.status = RequestStatus.PREEMPTED

    scheduler.connector = MagicMock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (8, True)
    scheduler._lb_kv_prefetch_enabled = True

    candidates = scheduler.prepare_dyntra_lb_step()

    assert candidates == []
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == 8
    assert request in scheduler.kv_holding_waiting
    assert request not in scheduler.waiting
    assert scheduler._parked_reservations[request] == scheduler._request_remaining_blocks(request)
    assert request not in scheduler._inflight_prefills
    assert scheduler._inflight_prefill_reserved_blocks() == scheduler._request_remaining_blocks(request)
    scheduler.connector.update_state_after_alloc.assert_called_once()
    update_request, allocated_blocks, external_tokens = scheduler.connector.update_state_after_alloc.call_args.args
    assert update_request is request
    assert allocated_blocks.get_block_ids()
    assert external_tokens == 8


def test_dyntra_lb_pause_with_retained_kv_skips_prefetch():
    scheduler = _create_dyntra_lb_recompute_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([request]),
    )
    retained_block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)

    scheduler.running.remove(request)
    scheduler._lb_pause_request(request, 0.0)
    scheduler.connector = MagicMock()
    scheduler._lb_kv_prefetch_enabled = True

    candidates = scheduler.prepare_dyntra_lb_step()

    assert candidates == [request]
    assert request.status == RequestStatus.PREEMPTED
    assert request.num_computed_tokens > 0
    assert scheduler.kv_cache_manager.get_block_ids(request.request_id) == (retained_block_ids)
    scheduler.connector.get_num_new_matched_tokens.assert_not_called()


@pytest.mark.parametrize("case", ["prefix_off", "prefix_on", "continuous_arrivals", "dual_slot_tight_kv"])
def test_dyntra_lb_recompute_offloaded_preemption_drains_under_inflight_cap(case):
    """Verify offloaded PREEMPTED requests do not livelock ready kv_holding_waiting work under inflight caps."""
    max_seqs, max_tokens_b = (2, 5) if case == "dual_slot_tight_kv" else (1, 2)
    cfg = make_dyntra_test_config(max_num_seqs=max_seqs, max_num_batched_tokens=512, block_size=16)
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    s = create_dyntra_lb_scheduler(cfg, scheduler_cls=DyntraLBRecomputeScheduler, num_blocks=18)
    if case != "prefix_on":
        s.kv_cache_manager.enable_caching = False

    offloaded: dict[str, int] = {}
    loaded: set[str] = set()

    def get_matched(req: Request, num_local: int) -> tuple[int, bool]:
        if req.request_id in offloaded:
            hit = max(0, min(offloaded[req.request_id], req.num_tokens) - num_local)
            return (hit, True) if hit > 0 else (0, False)
        if req.kv_transfer_params and req.kv_transfer_params.get("do_remote_prefill") and req.request_id not in loaded:
            hit = max(0, req.num_prompt_tokens - 1 - num_local)
            return (hit, True) if hit > 0 else (0, False)
        return 0, False

    def before_preempt(r: Request, _blocks: Any, num_computed: int) -> bool:
        offloaded[r.request_id] = num_computed
        return True

    conn = MagicMock()
    conn.get_num_new_matched_tokens.side_effect = get_matched
    conn.update_state_before_preempt.side_effect = before_preempt
    conn.may_load_async.side_effect = lambda r: bool(
        r.kv_transfer_params and r.kv_transfer_params.get("do_remote_prefill")
    )
    conn.update_state_after_alloc.return_value = conn.build_connector_meta.return_value = None
    conn.has_pending_block_frees.return_value = False
    conn.get_loaded_kv_cache_group_ids.return_value = ()
    conn.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()
    conn.request_finished.return_value = conn.request_finished_all_groups.return_value = (False, None)
    s.connector = conn

    def plan_lb() -> list[Any]:
        cands = s.prepare_dyntra_lb_step()
        blks = [get_dyntra_lb_request_block_num(s, r) for r in (*s.running, *cands)]
        s.modifications = DyntraLBDPEngineCoreProc._balance_load(
            [(blks, len(s.running)), ((), 0)], 2, max_num_seqs=max_seqs
        )[0]
        return cands

    def complete(out: Any, recving: set[str]) -> None:
        sched_reqs = [s.requests[rid] for rid in out.num_scheduled_tokens]
        for rid in recving:
            loaded.add(rid)
            offloaded.pop(rid, None)
        s.update_from_output(out, create_model_runner_output(sched_reqs, finished_recving=recving or None))

    req_a = create_request(1, num_tokens=16, max_tokens=3, block_size=16, do_remote_prefill=True)
    req_b = create_request(2, num_tokens=247, max_tokens=max_tokens_b, block_size=16, do_remote_prefill=True)
    req_a.arrival_time, req_b.arrival_time = 1.0, 2.0

    s.add_request(req_a)
    plan_lb()
    complete(s.schedule(), {req_a.request_id})
    s.add_request(req_b)
    plan_lb()
    out2 = s.schedule()
    assert req_a in s.running and req_b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    complete(out2, {req_b.request_id})
    assert req_b in s.kv_holding_waiting

    plan_lb()
    out3 = s.schedule()
    assert req_a.status == RequestStatus.PREEMPTED and req_a in s.waiting
    complete(out3, set())

    zero_progress, a_done, b_done = 0, None, None
    extras: list[Request] = []
    for step in range(4, 40):
        if case == "continuous_arrivals" and b_done is not None and len(extras) < 6:
            extra = create_request(3 + len(extras), num_tokens=16, max_tokens=1, block_size=16)
            extra.arrival_time = float(step)
            s.add_request(extra)
            extras.append(extra)
        cands = plan_lb()
        if case == "dual_slot_tight_kv" and step == 5:
            assert req_b in s.running and req_a in s.waiting and req_a not in cands
        out = s.schedule()
        in_remote = {r.request_id for r in s.requests.values() if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS}
        if not out.num_scheduled_tokens and not in_remote:
            zero_progress += 1
        complete(out, in_remote)
        a_done = step if req_a.is_finished() and a_done is None else a_done
        b_done = step if req_b.is_finished() and b_done is None else b_done
        if not s.has_unfinished_requests():
            break

    assert req_b.is_finished() and req_a.is_finished() and zero_progress == 0
    if case == "continuous_arrivals":
        assert (
            a_done is not None and b_done is not None and a_done <= b_done + 4 and all(r.is_finished() for r in extras)
        )
    s.schedule()
    assert_scheduler_empty(s)
    assert all(s._kv_fetch_counts[st] == 0 for st in KV_FETCH_STAGES)
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() == 17
