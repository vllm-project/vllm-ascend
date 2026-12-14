# SPDX-License-Identifier: Apache-2.0
"""Layerwise metaserver registration must never outlive a rejected submit."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from unittest.mock import MagicMock, patch

import httpx
import pytest
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from tests.ut.distributed.kv_transfer.kv_p2p.test_mooncake_layerwise_metaserver_failures import (
    deliver_metadata,
    make_scheduler_worker,
    upstream_consume,
)


@pytest.mark.parametrize("failure", ["shutdown", "first_thread", "pool_growth"])
def test_rejected_submit_never_posts_after_release(failure):
    service = MagicMock(side_effect=lambda request: httpx.Response(200, request=request))
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    release = threading.Event()
    # Keep the client open until the real pool has drained all queued work.
    with closing(client), ThreadPoolExecutor(max_workers=2) as pool:
        scheduler.executor = pool
        if failure == "shutdown":
            pool.shutdown()
        elif failure == "pool_growth":
            # Occupy one worker until the scheduler has released the blocks.
            pool.submit(release.wait, 10)
        try:
            with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")) as start:
                scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
            assert start.call_count == (0 if failure == "shutdown" else 1)
            scheduler.request_finished_all_groups(request, ([7],))
            metadata = deliver_metadata(scheduler, worker)
            assert metadata.metaserver_errors == {request.request_id: True}
            results = worker.get_transfer_results()
            assert results.finished_recving == results.failed_recving == {request.request_id}
            upstream_consume(scheduler, request, results, aborted=True)
        finally:
            release.set()
        if failure == "first_thread":
            # The next successful submit starts the first worker and makes
            # any registration left in the queue runnable again.
            pool.submit(lambda: None).result(timeout=5)
    service.assert_not_called()


def test_accepted_submit_registers_once():
    service = MagicMock(side_effect=lambda request: httpx.Response(200, request=request))
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    with closing(client), ThreadPoolExecutor(max_workers=1) as pool:
        scheduler.executor = pool
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
        scheduler._metaserver_futures[request.request_id].result(timeout=5)
        assert not deliver_metadata(scheduler, worker).metaserver_errors
        assert not scheduler._metaserver_futures
        assert not worker.get_transfer_results().finished_recving
    service.assert_called_once()


@pytest.mark.parametrize("outcome", ["success", "http_error", "rejected"])
def test_inline_executor_defers_post_until_submit_returns(outcome):
    status = 503 if outcome == "http_error" else 200
    service = MagicMock(side_effect=lambda request: httpx.Response(status, request=request))
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    executor = scheduler.executor
    submit = executor.submit

    def run_inline(function, **kwargs):
        future = submit(function, **kwargs)
        executor.run()
        service.assert_not_called()
        if outcome == "rejected":
            raise RuntimeError("submission rejected")
        return future

    with closing(client), patch.object(executor, "submit", side_effect=run_inline):
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
        metadata = deliver_metadata(scheduler, worker)
        expected = {} if outcome == "success" else {request.request_id: outcome == "rejected"}
        assert metadata.metaserver_errors == expected
        assert service.call_count == (0 if outcome == "rejected" else 1)


def test_claim_abandon_survives_transient_pool_growth_failure(monkeypatch):
    service = MagicMock(side_effect=lambda req: httpx.Response(200, json={}))
    scheduler, _, _, request, client = make_scheduler_worker(service, allocate=False)
    release = threading.Event()
    with closing(client), ThreadPoolExecutor(max_workers=2) as pool:
        scheduler.executor = pool
        message = {"prefill_claim": "ticket", "claim_id": "one"}
        claim = pool.submit(lambda: None)
        claim.result(timeout=5)
        scheduler._prefill_claims[request.request_id] = ("http://proxy", message, claim)
        pool.submit(release.wait, 5)
        start = threading.Thread.start

        def fail_once(thread):
            monkeypatch.setattr(threading.Thread, "start", start)
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", fail_once)
        try:
            scheduler.request_finished(request, [])
        finally:
            release.set()
    service.assert_called_once()
    assert json.loads(service.call_args.args[0].content) == dict(message, abandon=True)
