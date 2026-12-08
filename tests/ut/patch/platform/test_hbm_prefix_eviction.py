# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression contracts for DP-local prefix reset before the recovery vote."""

import runpy
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest


def sentinel_for(manager, hits, events):
    # Load the patch without platform bootstrap, which requires NPU libraries.
    path = Path(__file__).parents[4] / "vllm_ascend/patch/platform/patch_engine_core_sentinel.py"
    AscendEngineCoreSentinel = runpy.run_path(str(path))["AscendEngineCoreSentinel"]

    workers = [NS(worker_sentinel=NS(prefix_reset_required=hit)) for hit in hits]

    def rpc(method, **kwargs):
        if method == "handle_ft_command":
            events.append("workers")
        else:
            events.append("hits")
            return [method(worker) for worker in workers]

    with patch.object(AscendEngineCoreSentinel.__bases__[0], "__init__", return_value=None):
        sentinel = AscendEngineCoreSentinel(None, None)
    assert not sentinel._check_prefix_cache and not sentinel._prefix_reset_failed
    sentinel.engine = NS(model_executor=NS(collective_rpc=rpc), batch_queue=None, scheduler=manager)
    sentinel.engine._set_kv_connector_handshake_metadata = Mock()
    sentinel._initial_dp_size = 1
    sentinel._reinit_groups = Mock()
    return sentinel


def request(instruction="retry", abort=True):
    return NS(instruction=instruction, request_id="round", params={"abort": abort})


@pytest.mark.parametrize("mode", ["hbm", "other_dp", "ordinary", "scale_down"])
def test_prefix_reset_precedes_vote(mode):
    events = []
    hits = [False, mode == "hbm"]
    scheduler = NS(reset_prefix_cache=Mock(return_value=True))
    sentinel = sentinel_for(scheduler, hits, events)
    sentinel._recover_and_vote(
        request("scale_down" if mode == "scale_down" else "retry", abort=mode != "ordinary"), False
    )
    assert events == (["workers"] if mode in ("scale_down", "ordinary") else ["workers", "hits"])
    assert scheduler.reset_prefix_cache.call_count == int(mode == "hbm")
    if mode == "scale_down":
        sentinel.engine._set_kv_connector_handshake_metadata.assert_not_called()
    else:
        sentinel.engine._set_kv_connector_handshake_metadata.assert_called_once_with()


@pytest.mark.parametrize("failure", ["missing", "invalid", "in_use"])
def test_prefix_reset_failure_prevents_resume(failure):
    hits = [] if failure == "missing" else [None] if failure == "invalid" else [True]
    scheduler = NS(reset_prefix_cache=Mock(return_value=failure != "in_use"))
    sentinel = sentinel_for(scheduler, hits, [])
    with pytest.raises(RuntimeError):
        sentinel._recover_and_vote(request(), False)
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request("scale_down"), False)


def test_warmed_prompt_recomputed_after_recovery():
    """Repeat a warmed prompt after resetting all cached prefixes."""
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
    warm = prompt("warm")
    assert manager.allocate_slots(warm, num_new_tokens=len(tokens)) is not None
    manager.cache_blocks(warm, len(tokens))
    manager.free(warm)
    cached, num_cached, *_ = manager.get_computed_blocks(prompt("before"))
    assert num_cached == 2 * block_size
    sentinel_for(manager, [False, True], [])._recover_and_vote(request(), False)

    assert manager.get_computed_blocks(prompt("after"))[1] == 0


@pytest.mark.parametrize("mode", ["hbm", "other_dp", "ordinary", "scale_down"])
def test_cancelled_batch_blocks_released_only_before_hbm_reset(mode):
    from vllm.v1.core.sched.scheduler import Scheduler

    events = []
    freed = []
    blocks = [object(), object()]
    scheduler = NS(
        defer_block_free=True,
        sched_step_seq=4,
        processed_step_seq=2,
        # CoW can retain a block beyond the last scheduled step.
        deferred_frees=deque([(4, blocks[:1]), (5, blocks[1:])]),
        kv_cache_manager=NS(block_pool=NS(free_blocks=lambda values: freed.extend(values))),
    )
    scheduler._drain_deferred_frees = lambda: Scheduler._drain_deferred_frees(scheduler)

    def reset():
        events.append("reset")
        return not scheduler.deferred_frees

    scheduler.reset_prefix_cache = Mock(side_effect=reset)
    sentinel = sentinel_for(scheduler, [mode == "hbm"], events)
    failed = Future()
    failed.set_exception(RuntimeError("failed device batch"))
    sentinel.engine.batch_queue = deque([(failed, None, None)])
    sentinel._recover_and_vote(
        request("scale_down" if mode == "scale_down" else "retry", abort=mode != "ordinary"), False
    )
    assert not sentinel.engine.batch_queue
    if mode == "hbm":
        assert freed == blocks and not scheduler.deferred_frees
        assert scheduler.processed_step_seq == scheduler.sched_step_seq == 5
        assert events == ["workers", "hits", "reset"]
        # A new in-flight step must not reuse the cancelled step's completed fence.
        scheduler.sched_step_seq += 1
        assert not Scheduler._request_blocks_can_be_freed(scheduler, NS(last_sched_seq=6))
    else:
        assert not freed and len(scheduler.deferred_frees) == 2
        assert (scheduler.processed_step_seq, scheduler.sched_step_seq) == (2, 4)
        scheduler.reset_prefix_cache.assert_not_called()


@pytest.mark.parametrize("failure", ["worker", "drain", "remaining"])
def test_failed_recovery_does_not_reset_prefix_or_resume(failure):
    scheduler = NS(
        defer_block_free=True,
        sched_step_seq=4,
        processed_step_seq=2,
        deferred_frees=deque([(5, [object()])]),
        _drain_deferred_frees=Mock(),
        reset_prefix_cache=Mock(),
    )
    sentinel = sentinel_for(scheduler, [True], [])
    if failure == "worker":
        sentinel.engine.model_executor.collective_rpc = Mock(side_effect=RuntimeError("worker recovery failed"))
    elif failure == "drain":
        scheduler._drain_deferred_frees.side_effect = RuntimeError("block drain failed")
    with pytest.raises(RuntimeError):
        sentinel._recover_and_vote(request(), False)
    scheduler.reset_prefix_cache.assert_not_called()
    assert scheduler.deferred_frees
    if failure == "worker":
        scheduler._drain_deferred_frees.assert_not_called()
        assert scheduler.processed_step_seq == 2
    else:
        with pytest.raises(RuntimeError, match="engine restart required"):
            sentinel._recover_and_vote(request(), False)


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


def test_partial_status_rpc_keeps_failure_latched():
    sentinel = sentinel_for(NS(reset_prefix_cache=Mock()), [True, False], [])
    worker = NS(worker_sentinel=NS(prefix_reset_required=True))

    def partial_rpc(method, **kwargs):
        if callable(method):
            assert method(worker)
            raise RuntimeError("peer status unavailable")

    sentinel.engine.model_executor.collective_rpc = partial_rpc
    with pytest.raises(RuntimeError, match="peer status unavailable"):
        sentinel._recover_and_vote(request(), False)
    assert not worker.worker_sentinel.prefix_reset_required
    assert sentinel._prefix_reset_failed
    sentinel.engine.scheduler.reset_prefix_cache.assert_not_called()
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request(), False)
