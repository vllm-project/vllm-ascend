# SPDX-License-Identifier: Apache-2.0
"""Metaserver failures travel through scheduler metadata and worker results."""

import json
import threading
from concurrent.futures import Future
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import httpx
import pytest
from vllm.config.kv_transfer import KVTransferConfig
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer.kv_p2p.test_mooncake_layerwise_transfer_results import make_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    MetaserverClient,
    MetaserverError,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import MooncakeLayerwiseConnectorMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.scheduler import (
    MooncakeLayerwiseConnectorScheduler,
)


class ControlledExecutor:
    """Run the real submitted callable at a deterministic point in the test."""

    def submit(self, function, **kwargs):
        self.future: Future[None] = Future()
        self.function = function
        self.kwargs = kwargs
        return self.future

    def run(self):
        if not self.future.set_running_or_notify_cancel():
            return
        try:
            self.future.set_result(self.function(**self.kwargs))
        except Exception as error:
            self.future.set_exception(error)


def make_scheduler_worker(service, *, url="http://metaserver/v1/metaserver", allocate=True):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler.vllm_config = config
    scheduler.block_size = [128]
    scheduler.need_truncate = False
    scheduler.engine_id = "decoder"
    scheduler.side_channel_host = "127.0.0.1"
    scheduler.side_channel_port = 30000
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_send_layerwise = {}
    scheduler._cancelled_sends = []
    scheduler._metaserver_futures = {}
    scheduler.executor = cast(Any, ControlledExecutor())
    if service is None:
        client = MetaserverClient(SimpleNamespace(kv_transfer_config=KVTransferConfig()))
    else:
        client = MetaserverClient.__new__(MetaserverClient)
        client._closed = False
        client._client = httpx.Client(transport=httpx.MockTransport(service))
    scheduler.metaserver_client = client
    worker, receiver = make_worker()
    worker.vllm_config = config
    worker.total_layers = 1
    request = SimpleNamespace(
        request_id="cmpl-user-aaaaaaaa",
        prompt_token_ids=[0] * 128,
        num_computed_tokens=0,
        kv_transfer_params={"do_remote_prefill": True, "metaserver": url},
    )
    if allocate:
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
    return scheduler, worker, receiver, request, client


def deliver_metadata(scheduler, worker):
    metadata = scheduler.build_connector_meta(SimpleNamespace())
    worker.prepare_layerwise_step(metadata)
    worker.start_load_kv(metadata)
    return metadata


def _update_upstream(scheduler, request, results):
    facade = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    facade.connector_scheduler = scheduler
    upstream = Scheduler.__new__(Scheduler)
    upstream.connector = facade
    upstream.requests = {request.request_id: request}
    upstream._kv_transfer_req_ids = {request.request_id}
    upstream.finished_recving_kv_req_ids = set()
    upstream._aborted_kv_loads = {request.request_id} if request.status == RequestStatus.FINISHED_ABORTED else set()
    upstream._set_kv_fetch_stage = MagicMock()
    upstream._free_blocks = MagicMock()
    output = KVConnectorOutput(finished_recving=results.finished_recving, failed_recving=results.failed_recving)
    upstream._update_from_kv_xfer_finished(output)
    return upstream


def upstream_consume(scheduler, request, results, *, aborted):
    request.status = RequestStatus.FINISHED_ABORTED if aborted else RequestStatus.WAITING_FOR_REMOTE_KVS
    upstream = _update_upstream(scheduler, request, results)
    if aborted:
        upstream._free_blocks.assert_called_once_with(request)
        assert not upstream._aborted_kv_loads
    else:
        assert upstream.finished_recving_kv_req_ids == {request.request_id}
    assert not scheduler._metaserver_futures


@pytest.mark.parametrize(
    "url,error_type,attempts",
    [
        (None, None, 0),
        ("http://metaserver", httpx.ConnectError, 3),
        ("http://metaserver", httpx.ConnectTimeout, 3),
        ("http://metaserver", httpx.PoolTimeout, 3),
    ],
)
@pytest.mark.parametrize("aborted", [False, True])
def test_definite_no_dispatch_failure_finishes_wait_and_releases_aborted_load(url, error_type, attempts, aborted):
    calls = []

    def service(request):
        calls.append(request)
        raise error_type("not dispatched")

    scheduler, worker, _, request, client = make_scheduler_worker(service, url=url)
    with closing(client):
        scheduler.executor.run()
        if aborted:
            scheduler.request_finished_all_groups(request, ([7],))
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.metaserver_errors == {request.request_id: True}
        assert len(calls) == attempts
        results = worker.get_transfer_results()
        assert results.finished_recving == results.failed_recving == {request.request_id}
        assert not worker._recving_metadata
        assert not worker.get_transfer_results().finished_recving
        upstream_consume(scheduler, request, results, aborted=aborted)


@pytest.mark.parametrize("failure", [404, 410, 503, "read", "write"])
@pytest.mark.parametrize("aborted", [False, True])
@pytest.mark.parametrize("sender_failed", [False, True])
def test_uncertain_dispatch_waits_for_every_sender_and_uses_transfer_outcome(failure, aborted, sender_failed):
    calls = []

    def service(request):
        calls.append(request)
        if isinstance(failure, int):
            return httpx.Response(failure, request=request)
        raise (httpx.ReadTimeout if failure == "read" else httpx.WriteTimeout)("reply lost")

    scheduler, worker, receiver, request, client = make_scheduler_worker(service)
    with closing(client):
        scheduler.executor.run()
        if aborted:
            scheduler.request_finished_all_groups(request, ([7],))
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.metaserver_errors == {request.request_id: False}
        assert len(calls) == 1
        pending = worker.get_transfer_results()
        assert not pending.finished_recving and not pending.failed_recving
        assert request.request_id in worker._recving_metadata
        wire_id = ("cmpl-user", request.request_id)
        first_sender = receiver.update_failed_task if sender_failed else receiver.update_done_task
        first_sender(wire_id, 2, "producer:30000")
        pending = worker.get_transfer_results()
        assert not pending.finished_recving and not pending.failed_recving
        assert request.request_id in worker._recving_metadata
        receiver.update_done_task(wire_id, 2, "producer:30001")
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        assert results.failed_recving == ({request.request_id} if sender_failed else set())
        assert not worker._recving_metadata and not worker.request_map
        assert not worker.get_transfer_results().finished_recving
        upstream_consume(scheduler, request, results, aborted=aborted)


def test_slow_prefill_succeeds_after_real_metaserver_read_timeout(monkeypatch):
    """The proxy holds its HTTP response until the producer finishes prefill."""
    monkeypatch.setattr(metaserver, "METASERVER_READ_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    registered = threading.Event()
    prefill_done = threading.Event()
    registrations = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            registrations.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            registered.set()
            prefill_done.wait(timeout=5)
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1/metaserver"
        scheduler, worker, receiver, request, client = make_scheduler_worker(None, url=url)
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            deliver_metadata(scheduler, worker)
            scheduler.executor.run()
            error = scheduler.executor.future.exception()
            assert isinstance(error, MetaserverError) and isinstance(error.__cause__, httpx.ReadTimeout)
            assert registered.wait(timeout=5)
            assert deliver_metadata(scheduler, worker).metaserver_errors == {request.request_id: False}
            assert not worker.get_transfer_results().finished_recving
            assert request.request_id in worker._recving_metadata

            (payload,) = registrations
            receiver.update_done_task((payload["request_id"], payload["remote_request_id"]), 1, "producer:30000")
            prefill_done.set()
            results = worker.get_transfer_results()
            assert results.finished_recving == {request.request_id}
            assert not results.failed_recving
            upstream_consume(scheduler, request, results, aborted=False)
        finally:
            prefill_done.set()
            server.shutdown()
            listener.join(timeout=5)
            client.close()


@pytest.mark.parametrize("sender_failed", [False, True])
def test_terminal_before_initial_metadata_survives_read_timeout(sender_failed):
    service = MagicMock(side_effect=httpx.ReadTimeout("slow"))
    scheduler, worker, receiver, request, client = make_scheduler_worker(service)
    with closing(client):
        scheduler.executor.run()
        notify = receiver.update_failed_task if sender_failed else receiver.update_done_task
        notify(("cmpl-user", request.request_id), 1, "producer:30000")
        early = worker.get_transfer_results()
        assert not early.finished_recving and not early.failed_recving

        assert deliver_metadata(scheduler, worker).metaserver_errors == {request.request_id: False}
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        assert results.failed_recving == ({request.request_id} if sender_failed else set())
        assert not worker._pending_generation_results and not worker._recving_metadata
        assert not worker.get_transfer_results().finished_recving


@pytest.mark.parametrize("undispatched", [True, False])
def test_failed_batch_member_skips_only_before_dispatch(undispatched):
    scheduler, worker, _, request, client = make_scheduler_worker(MagicMock(), allocate=False)
    with closing(client):
        request.kv_transfer_params["notify_local_prefill"] = True
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
        error = MetaserverError("registration failed", definitely_not_dispatched=undispatched)
        scheduler.executor.future.set_exception(error)
        assert deliver_metadata(scheduler, worker).metaserver_errors == {request.request_id: undispatched}
        msg = scheduler.executor.kwargs["message"]
        assert bool(msg.get("skip_prefill")) == undispatched
        assert ("remote_block_ids" in msg) != undispatched


@pytest.mark.parametrize("batch,deferred", [(False, False), (True, False), (True, True)])
def test_cancel_before_executor_dispatch_retires_registration(batch, deferred):
    service = MagicMock(side_effect=lambda post: httpx.Response(200, request=post))
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    with closing(client):
        request.kv_transfer_params["notify_local_prefill"] = batch
        if not deferred:
            scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 128)
        scheduler.request_finished_all_groups(request, ([7],))
        if not deferred:
            assert scheduler._metaserver_futures[request.request_id].cancelled()
        notification = scheduler.executor.future
        scheduler.request_finished(request, [])
        assert scheduler.executor.future is notification
        scheduler.executor.run()
        if batch:
            service.assert_called_once()
            assert json.loads(service.call_args.args[0].content) == {
                "request_id": "cmpl-user",
                "remote_request_id": request.request_id,
                "skip_prefill": True,
            }
        else:
            service.assert_not_called()
        metadata = deliver_metadata(scheduler, worker)
        if deferred:
            assert not metadata.requests and not metadata.metaserver_errors
            return
        assert request.request_id in metadata.requests
        assert metadata.metaserver_errors == {request.request_id: True}
        results = worker.get_transfer_results()
        assert results.finished_recving == results.failed_recving == {request.request_id}
        upstream_consume(scheduler, request, results, aborted=True)


@pytest.mark.parametrize("safe_to_release", [False, True])
def test_late_http_error_cannot_reopen_completed_receive(safe_to_release):
    scheduler, worker, receiver, request, client = make_scheduler_worker(MagicMock())
    with closing(client):
        future = scheduler.executor.future
        assert future.set_running_or_notify_cancel()
        request.kv_transfer_params["notify_local_prefill"] = True
        scheduler.request_finished(request, [])
        assert scheduler.executor.future is future
        deliver_metadata(scheduler, worker)
        receiver.update_done_task(("cmpl-user", request.request_id), 1, "producer:30000")
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        upstream_consume(scheduler, request, results, aborted=False)
        future.set_exception(MetaserverError("late read failure", definitely_not_dispatched=False))
        assert not deliver_metadata(scheduler, worker).metaserver_errors
        assert not worker.get_transfer_results().finished_recving
        # Also tolerate error metadata built before scheduler observed completion.
        stale = MooncakeLayerwiseConnectorMetadata()
        stale.metaserver_errors[request.request_id] = safe_to_release
        worker.prepare_layerwise_step(stale)
        worker.start_load_kv(stale)
        assert not worker.get_transfer_results().finished_recving
        assert not worker._recving_metadata


@pytest.mark.parametrize("safe_to_release", [False, True])
def test_registration_error_in_later_metadata_uses_the_existing_receive(safe_to_release):
    def service(request):
        raise (httpx.ConnectError if safe_to_release else httpx.ReadTimeout)("registration failed")

    scheduler, worker, receiver, request, client = make_scheduler_worker(service)
    with closing(client):
        initial = deliver_metadata(scheduler, worker)
        assert request.request_id in initial.requests
        assert not initial.metaserver_errors
        assert not worker.get_transfer_results().finished_recving
        scheduler.executor.run()
        update = deliver_metadata(scheduler, worker)
        assert not update.requests
        assert update.metaserver_errors == {request.request_id: safe_to_release}
        if not safe_to_release:
            assert not worker.get_transfer_results().finished_recving
            receiver.update_done_task(("cmpl-user", request.request_id), 1, "producer:30000")
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        assert results.failed_recving == ({request.request_id} if safe_to_release else set())
        assert not worker._recving_metadata


def test_successful_registration_retires_future_without_completing_receive():
    scheduler, worker, receiver, request, client = make_scheduler_worker(
        lambda request: httpx.Response(200, request=request)
    )
    with closing(client):
        scheduler.executor.run()
        assert not deliver_metadata(scheduler, worker).metaserver_errors
        assert not scheduler._metaserver_futures
        assert not worker.get_transfer_results().finished_recving
        receiver.update_done_task(("cmpl-user", request.request_id), 1, "producer:30000")
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        assert not results.failed_recving


@pytest.mark.parametrize("hybrid,prompt_tokens,cached_tokens", [(False, 128, 128), (True, 129, 128)])
@pytest.mark.parametrize("virtual", [False, True])
def test_zero_external_tokens_do_not_complete_a_running_request(hybrid, prompt_tokens, cached_tokens, virtual):
    service = MagicMock(side_effect=httpx.ConnectError("metaserver unavailable"))
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    with closing(client):
        scheduler.need_truncate = hybrid
        request.prompt_token_ids = [0] * prompt_tokens
        request.num_computed_tokens = cached_tokens
        request.kv_transfer_params["do_virtual"] = virtual
        count, load_async = scheduler.get_num_new_matched_tokens(request, cached_tokens)
        assert (count, load_async) == (0, False)
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7), KVCacheBlock(8)],)), count)
        if hasattr(scheduler.executor, "future"):
            scheduler.executor.run()
        metadata = deliver_metadata(scheduler, worker)
        results = worker.get_transfer_results()

        request.status = RequestStatus.RUNNING
        upstream = _update_upstream(scheduler, request, results)
        assert not metadata.requests and not metadata.metaserver_errors
        assert not results.finished_recving and not results.failed_recving
        assert not scheduler._metaserver_futures and not worker._recving_metadata
        assert not request.kv_transfer_params["do_remote_prefill"]
        service.assert_not_called()
        upstream._free_blocks.assert_not_called()
        assert not upstream.finished_recving_kv_req_ids


def test_virtual_request_with_external_tokens_still_finishes_async_receive():
    service = MagicMock()
    scheduler, worker, _, request, client = make_scheduler_worker(service, allocate=False)
    with closing(client):
        request.kv_transfer_params["do_virtual"] = True
        count, load_async = scheduler.get_num_new_matched_tokens(request, 0)
        assert (count, load_async) == (128, True)
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), count)
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.requests[request.request_id].do_virtual
        results = worker.get_transfer_results()
        assert results.finished_recving == {request.request_id}
        assert not results.failed_recving
        upstream_consume(scheduler, request, results, aborted=False)
        service.assert_not_called()


def test_zero_external_tokens_preserve_independent_producer_bookkeeping():
    service = MagicMock()
    scheduler, _, _, request, client = make_scheduler_worker(service, allocate=False)
    with closing(client):
        request.kv_transfer_params.update(do_remote_decode=True, remote_cached_tokens=0)
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7)],)), 0)
        assert not request.kv_transfer_params["do_remote_prefill"]
        assert request.kv_transfer_params["do_remote_decode"]
        assert scheduler._reqs_need_send_layerwise[request.request_id].local_block_ids == [[7]]
        assert not scheduler._reqs_need_recv and not scheduler._metaserver_futures
        assert not hasattr(scheduler.executor, "future")
        service.assert_not_called()
