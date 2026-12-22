# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression contracts for DP-local prefix reset before the recovery vote."""

import runpy
from collections import deque
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel import WorkerRecoveryResult


def sentinel_for(manager, hits, events):
    # Load the patch without platform bootstrap, which requires NPU libraries.
    path = Path(__file__).parents[4] / "vllm_ascend/patch/platform/patch_engine_core_sentinel.py"
    AscendEngineCoreSentinel = runpy.run_path(str(path))["AscendEngineCoreSentinel"]

    workers = [NS(worker_sentinel=NS(_pending_prefix_reset=hit)) for hit in hits]

    def rpc(method, **kwargs):
        assert method == "handle_ft_command"  # No follow-up worker cleanup RPC.
        events.append("workers")
        results = [
            WorkerRecoveryResult(
                reset_prefix_cache=worker.worker_sentinel._pending_prefix_reset, kv_transfer_recovered=True
            )
            for worker in workers
        ]
        for worker in workers:
            worker.worker_sentinel._pending_prefix_reset = False
        return results

    with patch.object(AscendEngineCoreSentinel.__bases__[0], "__init__", return_value=None):
        sentinel = AscendEngineCoreSentinel(None, None)
    assert not sentinel._prefix_reset_failed
    manager.connector = getattr(manager, "connector", None)
    sentinel.engine = NS(model_executor=NS(collective_rpc=rpc), batch_queue=None, scheduler=manager)
    sentinel.engine._set_kv_connector_handshake_metadata = Mock()
    sentinel._initial_dp_size = 1
    sentinel._reinit_groups = Mock()
    return sentinel


def request(instruction="retry", abort=True):
    return NS(instruction=instruction, request_id="round", params={"abort": abort})


@pytest.mark.parametrize("failure", ["missing", "invalid", "in_use"])
def test_prefix_reset_failure_prevents_resume(failure):
    hits: list[bool | None] = [] if failure == "missing" else [None] if failure == "invalid" else [True]
    scheduler = NS(reset_prefix_cache=Mock(return_value=failure != "in_use"))
    sentinel = sentinel_for(scheduler, hits, [])
    with pytest.raises(RuntimeError):
        sentinel._recover_and_vote(request(), False)
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request("scale_down"), False)


@pytest.fixture
def prompt_cache():
    # Keep native dependencies isolated from the lightweight RPC contract tests.
    torch = pytest.importorskip("torch")
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1 import kv_cache_interface as kvi
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    block_size = 16
    tokens = list(range(2 * block_size + 1))
    init_none_hash(sha256)

    def prompt(request_id):
        return Request(
            request_id=request_id,
            prompt_token_ids=tokens.copy(),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256),
        )

    layout = dict(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    if hasattr(kvi, "KVCacheGroup"):
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        group = kvi.KVCacheGroup({"layer": kvi.AttentionSpec(**layout)}, FullAttentionManager.config(), block_size)
    else:
        group = kvi.KVCacheGroupSpec(["layer"], kvi.FullAttentionSpec(**layout))
    manager = KVCacheManager(
        kvi.KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[group]),
        max_model_len=64,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    return manager, prompt, tokens, block_size


@pytest.mark.parametrize("pool_recovered,hbm", [(None, True), (True, True), (False, True), (True, False)])
def test_warmed_prompt_recomputed_after_recovery(pool_recovered, hbm, prompt_cache):
    manager, prompt, tokens, block_size = prompt_cache
    warm = prompt("warm")
    assert manager.allocate_slots(warm, num_new_tokens=len(tokens)) is not None
    manager.cache_blocks(warm, len(tokens))
    tracker = None
    if pool_recovered is not None:
        from .test_hbm_recovery_contract import load_method

        complete = load_method(
            "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/in_flight_save_blocks.py",
            "InFlightSaveBlockTracker",
            "complete",
        )
        pinned = [block for block in manager.block_pool.blocks if not block.is_null and block.ref_cnt > 0]
        manager.block_pool.touch(pinned)
        tracker = NS(expected_worker_count=2, sending_events={7: 1}, sending_blocks={7: [b.block_id for b in pinned]})
        tracker.complete = lambda events, pool: complete(tracker, events, pool)
        manager.connector = NS(connector_scheduler=NS(_in_flight_save_blocks=tracker, _block_pool=manager.block_pool))
        manager.requests = {} if hbm else {warm.request_id: warm}
        manager._aborted_kv_loads = set()
        manager.finished_recving_kv_req_ids = set()
        manager.failed_recving_kv_req_ids = set()
    if hbm:
        manager.free(warm)
    cached, num_cached, *_ = manager.get_computed_blocks(prompt("before"))
    assert num_cached == 2 * block_size
    sentinel = sentinel_for(manager, [False, hbm], [])
    if tracker is not None:
        original_rpc = sentinel.engine.model_executor.collective_rpc

        def rpc(method, **kwargs):
            result = original_rpc(method, **kwargs)
            return [replace(item, kv_transfer_recovered=pool_recovered) for item in result]

        sentinel.engine.model_executor.collective_rpc = rpc
        assert not manager.reset_prefix_cache()  # The save owns pins beyond the request.
        if not pool_recovered:
            with pytest.raises(RuntimeError, match="Failed to reset"):
                sentinel._recover_and_vote(request(), False)
            assert all(block.ref_cnt == 1 for block in pinned)
            return
    sentinel._recover_and_vote(request(abort=hbm), False)
    if tracker is not None:
        assert not tracker.sending_events and not tracker.sending_blocks
        tracker.complete({7: 1}, manager.block_pool)  # A late completion cannot free twice.
        assert all(block.ref_cnt == (0 if hbm else 1) for block in pinned)

    assert manager.get_computed_blocks(prompt("after"))[1] == (0 if hbm else 2 * block_size)


@pytest.mark.parametrize("mode", ["hbm", "other_dp", "ordinary", "scale_down"])
def test_cancelled_batch_blocks_released_only_before_hbm_reset(mode):
    from vllm.v1.core.sched.scheduler import Scheduler

    events = []
    freed: list[object] = []
    blocks = [object(), object()]
    scheduler = NS(
        defer_block_free=True,
        sched_step_seq=4,
        processed_step_seq=2,
        # CoW can retain a block beyond the last scheduled step.
        deferred_frees=deque([(4, blocks[:1]), (5, blocks[1:])]),
        kv_cache_manager=NS(block_pool=NS(free_blocks=freed.extend))
        if vllm_version_is("0.35.0")
        else NS(free_blocks=freed.extend),
    )
    scheduler._drain_deferred_frees = lambda: Scheduler._drain_deferred_frees(scheduler)

    def reset():
        events.append("reset")
        return not scheduler.deferred_frees

    scheduler.reset_prefix_cache = Mock(side_effect=reset)
    sentinel = sentinel_for(scheduler, [mode == "hbm"], events)
    failed: Future[None] = Future()
    failed.set_exception(RuntimeError("failed device batch"))
    sentinel.engine.batch_queue = deque([(failed, None, None)])
    sentinel._recover_and_vote(
        request("scale_down" if mode == "scale_down" else "retry", abort=mode != "ordinary"), False
    )
    assert sentinel.engine._set_kv_connector_handshake_metadata.call_count == int(mode != "scale_down")
    assert scheduler.reset_prefix_cache.call_count == int(mode == "hbm")
    assert not sentinel.engine.batch_queue
    if mode != "scale_down":
        assert freed == blocks and not scheduler.deferred_frees
        assert scheduler.processed_step_seq == scheduler.sched_step_seq == 5
        assert events == (["workers", "reset"] if mode == "hbm" else ["workers"])
        # A new in-flight step must not reuse the cancelled step's completed fence.
        scheduler.sched_step_seq += 1
        assert not Scheduler._request_blocks_can_be_freed(scheduler, NS(last_sched_seq=6))
    else:
        assert not freed and len(scheduler.deferred_frees) == 2
        assert (scheduler.processed_step_seq, scheduler.sched_step_seq) == (2, 4)
        scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("failure", ["batch_drain", "metadata"])
def test_non_hbm_failure_before_status_collection_allows_another_retry(failure):
    scheduler = NS(reset_prefix_cache=Mock(return_value=True))
    sentinel = sentinel_for(scheduler, [False], [])
    target = (
        patch.object(type(sentinel).__bases__[0], "_drain_batch_queue", side_effect=RuntimeError("transient"))
        if failure == "batch_drain"
        else patch.object(
            sentinel.engine, "_set_kv_connector_handshake_metadata", side_effect=RuntimeError("transient")
        )
    )
    with target, pytest.raises(RuntimeError, match="transient"):
        sentinel._recover_and_vote(request(), False)
    assert not sentinel._prefix_reset_failed
    sentinel._recover_and_vote(request(), False)
    scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("failure", ["metadata", "cleanup"])
def test_returned_reset_survives_post_worker_failure(failure):
    sentinel = sentinel_for(NS(reset_prefix_cache=Mock()), [True, False], [])
    target = sentinel.engine if failure == "metadata" else sentinel
    method = "_set_kv_connector_handshake_metadata" if failure == "metadata" else "_release_cancelled_transfer_requests"
    with (
        patch.object(target, method, side_effect=RuntimeError("post-worker failure")),
        pytest.raises(RuntimeError, match="post-worker failure"),
    ):
        sentinel._recover_and_vote(request(), False)
    assert sentinel._prefix_reset_failed
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request(), False)
    sentinel.engine.scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("params", [{}, {"abort": True}, {"abort": False}])
def test_worker_rpc_failure_guards_pending_reset(params):
    sentinel = sentinel_for(NS(reset_prefix_cache=Mock(return_value=True)), [True], [])
    retry = request()
    retry.params = params
    with (
        patch.object(sentinel.engine.model_executor, "collective_rpc", side_effect=RuntimeError("peer failed")),
        pytest.raises(RuntimeError, match="peer failed"),
    ):
        sentinel._recover_and_vote(retry, False)
    assert sentinel._prefix_reset_failed
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request(), False)


@pytest.mark.parametrize("terminal", [False, True])
def test_peer_vote_failure_does_not_report_recovery_success(terminal):
    sentinel = sentinel_for(NS(reset_prefix_cache=Mock()), [False], [])
    sentinel._initial_dp_size = 2
    sentinel.engine.dp_group = object()
    sentinel._push_status = Mock()
    with (
        patch("torch.distributed.all_reduce", side_effect=lambda success, **kwargs: success.zero_()),
        pytest.raises(RuntimeError, match="vote failed"),
    ):
        sentinel._recover_and_vote(request(), terminal)
    assert sentinel._push_status.call_count == int(terminal)


@pytest.mark.parametrize("running,reason", [([], "KV transfers"), (["active"], "running")])
def test_worker_requested_reset_rejects_unsafe_retry(running, reason):
    sentinel = sentinel_for(NS(running=running, connector=NS(), reset_prefix_cache=Mock()), [True], [])
    sentinel._prefix_reset_failed = True
    with pytest.raises(RuntimeError, match=reason):
        sentinel._finalize_retry_kv_state(request(abort=False), transfers_recovered=False)
    assert sentinel._prefix_reset_failed
    sentinel.engine.scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("hbm", [False, True])
def test_abort_recovery_releases_pd_requests_before_prefix_reset(hbm):
    """Aborted receives and finished producers bypass finish_requests' free path."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    events: list[str] = []
    requests = {
        "decode": NS(request_id="decode", status=RequestStatus.WAITING_FOR_REMOTE_KVS, last_sched_seq=4),
        "prefill": NS(request_id="prefill", status=RequestStatus.FINISHED_LENGTH_CAPPED, last_sched_seq=3),
    }
    for req in requests.values():
        req.is_finished = lambda req=req: RequestStatus.is_finished(req.status)
    owned = {key: [object()] for key in requests}
    freed: list[object] = []
    scheduler = NS(
        requests=requests,
        connector=NS(connector_scheduler=NS(_reqs_in_batch=set(), _reqs_need_recv={}, _reqs_need_send={})),
        ec_connector=None,
        running=[],
        waiting=NS(remove_requests=Mock()),
        kv_holding_waiting=NS(remove_requests=Mock()),
        async_kv_waiting=NS(remove_requests=Mock()),
        deferred_waiting=NS(difference_update=Mock()),
        deferred_loads={},
        _aborted_kv_loads=set(),
        _kv_transfer_req_ids={"decode", "prefill"},
        finished_recving_kv_req_ids=set(),
        failed_recving_kv_req_ids=set(),
        defer_block_free=True,
        sched_step_seq=4,
        processed_step_seq=2,
        deferred_frees=deque(),
        kv_cache_manager=NS(
            pop_blocks_for_free=lambda req: owned.pop(req.request_id),
        ),
    )
    if vllm_version_is("0.35.0"):
        scheduler.kv_cache_manager.block_pool = NS(free_blocks=freed.extend)
    else:
        scheduler.kv_cache_manager.free_blocks = freed.extend
    # Isolate the finish hook; exercise the real abort and block-release paths.
    scheduler._free_request = Mock()
    Scheduler.finish_requests(scheduler, None, RequestStatus.FINISHED_ABORTED)
    assert scheduler._aborted_kv_loads == {"decode"}
    scheduler._free_request.assert_called_once_with(requests["decode"], delay_free_blocks=True)
    assert requests["prefill"].status == RequestStatus.FINISHED_LENGTH_CAPPED
    scheduler._request_blocks_can_be_freed = lambda req: Scheduler._request_blocks_can_be_freed(scheduler, req)
    scheduler._free_request_blocks = lambda req: Scheduler._free_request_blocks(scheduler, req)
    scheduler._free_blocks = lambda req: Scheduler._free_blocks(scheduler, req)
    scheduler._drain_deferred_frees = lambda: Scheduler._drain_deferred_frees(scheduler)
    scheduler.reset_prefix_cache = Mock(side_effect=lambda: not owned and len(freed) == 2)
    sentinel = sentinel_for(scheduler, [hbm], events)
    aggregator = NS(
        _recv_remaining_count={"decode": 1},
        _send_remaining_count={"prefill": 1},
        _failed_recving_pending={"decode"},
        _salvaged_outputs=[object()],
    )
    sentinel.engine.model_executor.kv_output_aggregator = aggregator
    sentinel._recover_and_vote(request(), False)
    assert not requests and not owned and len(freed) == 2
    assert not scheduler._aborted_kv_loads and not scheduler._kv_transfer_req_ids
    assert not scheduler.deferred_frees
    assert all(not value for value in vars(aggregator).values())
    assert scheduler.reset_prefix_cache.call_count == int(hbm)
    # No second free or resurrected completion on a subsequent abort retry.
    scheduler.connector = None
    sentinel._recover_and_vote(request(), False)
    assert len(freed) == 2


def test_pull_abort_cleanup_retires_leases_heartbeats_and_late_ack():
    import queue
    import threading

    from .test_hbm_recovery_contract import load_method

    path = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py"
    complete = load_method(path, "MooncakeSchedulerSendingThread", "_handle_finished_request")
    mark = load_method(path, "MooncakeSchedulerSendingThread", "_mark_finished_locked")
    sender = NS(
        state_lock=threading.Lock(),
        delayed_free_requests={"old": 1},
        renewed_requests={"renewed": 1},
        finished_requests=queue.SimpleQueue(),
        _log_lease_finish=Mock(),
    )
    sender.finished_requests.put("already_done")
    sender._mark_finished_locked = lambda req_id: mark(sender, req_id)
    state = NS(
        _reqs_in_batch={"old"},
        _reqs_need_recv={"old": 1},
        _reqs_need_send={"old": 1},
        _reqs_recv_info={"old": ("host", 123, "remote_request")},
        _heartbeat_thread=NS(remove_request=Mock()),
        _recving_thread=NS(add_request=Mock()),
        _sending_thread=sender,
    )
    scheduler = NS(
        connector=NS(connector_scheduler=state),
        requests={},
        _aborted_kv_loads=set(),
        finished_recving_kv_req_ids=set(),
        failed_recving_kv_req_ids=set(),
    )
    sentinel = sentinel_for(scheduler, [], [])
    sentinel.engine.model_executor.collective_rpc = Mock(return_value=[True])
    sentinel._release_cancelled_transfer_requests()
    complete(sender, "old")
    assert sender.finished_requests.empty()
    assert not sender.delayed_free_requests and not sender.renewed_requests
    sender._log_lease_finish.assert_not_called()
    state._heartbeat_thread.remove_request.assert_called_once_with("old")
    state._recving_thread.add_request.assert_called_once_with("host", 123, "remote_request")
    assert not state._reqs_in_batch and not state._reqs_recv_info


@pytest.mark.parametrize("hbm", [False, True])
@pytest.mark.parametrize("params", [{}, {"abort": False}])
def test_recompute_retry_preserves_request_and_retires_interrupted_load(hbm, params, prompt_cache):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    manager, prompt, tokens, _ = prompt_cache
    waiting = prompt("load")
    assert manager.allocate_slots(waiting, num_new_tokens=len(tokens), delay_cache_blocks=True) is not None
    waiting.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    waiting.num_computed_tokens = len(tokens)
    preempted = NS(request_id="compute", status=RequestStatus.PREEMPTED, is_finished=lambda: False)
    scheduler = NS(
        running=[],
        requests={"load": waiting, "compute": preempted},
        kv_cache_manager=manager,
        prefix_replay_tokens=0,
        _reserve_parked=Mock(),
        _refresh_queued_workload=Mock(),
        connector=NS(),
        _free_blocks=Mock(),
        _aborted_kv_loads=set(),
        finished_recving_kv_req_ids=set(),
        failed_recving_kv_req_ids=set(),
        reset_prefix_cache=Mock(wraps=manager.reset_prefix_cache),
    )
    scheduler._handle_blocked_waiting_request = Scheduler._handle_blocked_waiting_request.__get__(scheduler)
    scheduler._update_waiting_for_remote_kv = Scheduler._update_waiting_for_remote_kv.__get__(scheduler)
    scheduler._mark_prefix_replay = Scheduler._mark_prefix_replay.__get__(scheduler)
    sentinel = sentinel_for(scheduler, [hbm], [])
    retry = request()
    retry.params = params
    sentinel._recover_and_vote(retry, False)
    scheduler._free_blocks.assert_not_called()
    assert scheduler.reset_prefix_cache.call_count == int(hbm)
    assert scheduler.requests == {"load": waiting, "compute": preempted}
    assert waiting.num_computed_tokens == 0
    pending = set() if hbm else {"load"}
    assert scheduler.finished_recving_kv_req_ids == scheduler.failed_recving_kv_req_ids == pending
    assert scheduler._handle_blocked_waiting_request(waiting)
    assert waiting.status == RequestStatus.WAITING
    assert manager.allocate_slots(waiting, num_new_tokens=len(tokens)) is not None


@pytest.mark.parametrize("local_kv_uce", [False, True])
def test_reported_peer_failure_allows_only_unaffected_dp_to_scale_down(local_kv_uce):
    scheduler = NS(reset_prefix_cache=Mock())
    sentinel = sentinel_for(scheduler, [False], [])
    result = WorkerRecoveryResult(local_kv_uce, False, "Peer DP has non-KV UCE")
    with (
        patch.object(sentinel.engine.model_executor, "collective_rpc", return_value=[result]),
        pytest.raises(RuntimeError, match="Peer DP"),
    ):
        sentinel._recover_and_vote(request(abort=True), False)
    assert sentinel._prefix_reset_failed == local_kv_uce
    if local_kv_uce:
        with pytest.raises(RuntimeError, match="engine restart required"):
            sentinel._recover_and_vote(request("scale_down"), False)
    else:
        sentinel._recover_and_vote(request("scale_down"), False)
    scheduler.reset_prefix_cache.assert_not_called()
    sentinel.engine._set_kv_connector_handshake_metadata.assert_not_called()
