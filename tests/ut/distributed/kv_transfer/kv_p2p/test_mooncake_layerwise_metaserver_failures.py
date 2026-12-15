# SPDX-License-Identifier: Apache-2.0
"""Metaserver failures travel through scheduler metadata and worker results."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import httpx
import pytest
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import (
    assert_receive_result,
    deliver_metadata,
    make_blocks,
    scheduler_worker,
    update_upstream,
    upstream_consume,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    MetaserverError,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import MooncakeLayerwiseConnectorMetadata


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
    service = MagicMock(side_effect=error_type("not dispatched") if error_type else None)

    with scheduler_worker(service, url=url) as (scheduler, worker, _, request):
        scheduler.executor.run()
        if aborted:
            scheduler.request_finished_all_groups(request, ([7],))
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.metaserver_errors == {request.request_id: True}
        assert service.call_count == attempts
        results = assert_receive_result(worker, request.request_id, failed=True)
        assert not worker._recving_metadata
        assert not worker.get_transfer_results().finished_recving
        upstream_consume(scheduler, request, results, aborted=aborted)


@pytest.mark.parametrize("failure", [404, 410, 503, "read", "write"])
@pytest.mark.parametrize("aborted", [False, True])
@pytest.mark.parametrize("sender_failed", [False, True])
def test_uncertain_dispatch_waits_for_every_sender_and_uses_transfer_outcome(failure, aborted, sender_failed):
    if isinstance(failure, int):
        service = MagicMock(return_value=httpx.Response(failure))
    else:
        service = MagicMock(side_effect=(httpx.ReadTimeout if failure == "read" else httpx.WriteTimeout)("reply lost"))

    with scheduler_worker(service) as (scheduler, worker, receiver, request):
        scheduler.executor.run()
        if aborted:
            scheduler.request_finished_all_groups(request, ([7],))
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.metaserver_errors == {request.request_id: False}
        service.assert_called_once()
        assert_receive_result(worker, None)
        assert request.request_id in worker._recving_metadata
        wire_id = ("cmpl-user", request.request_id)
        first_sender = receiver.update_failed_task if sender_failed else receiver.update_done_task
        first_sender(wire_id, 2, "producer:30000")
        assert_receive_result(worker, None)
        assert request.request_id in worker._recving_metadata
        receiver.update_done_task(wire_id, 2, "producer:30001")
        results = assert_receive_result(worker, request.request_id, failed=sender_failed)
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
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            with scheduler_worker(None, url=url) as (scheduler, worker, receiver, request):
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
                results = assert_receive_result(worker, request.request_id)
                upstream_consume(scheduler, request, results, aborted=False)
        finally:
            prefill_done.set()
            server.shutdown()
            listener.join(timeout=5)


@pytest.mark.parametrize("sender_failed", [False, True])
def test_terminal_before_initial_metadata_survives_read_timeout(sender_failed):
    service = MagicMock(side_effect=httpx.ReadTimeout("slow"))
    with scheduler_worker(service) as (scheduler, worker, receiver, request):
        scheduler.executor.run()
        notify = receiver.update_failed_task if sender_failed else receiver.update_done_task
        notify(("cmpl-user", request.request_id), 1, "producer:30000")
        assert_receive_result(worker, None)

        assert deliver_metadata(scheduler, worker).metaserver_errors == {request.request_id: False}
        assert_receive_result(worker, request.request_id, failed=sender_failed)
        assert not worker._pending_generation_results and not worker._recving_metadata
        assert not worker.get_transfer_results().finished_recving


@pytest.mark.parametrize("undispatched", [True, False])
def test_failed_batch_member_skips_only_before_dispatch(undispatched):
    with scheduler_worker(MagicMock(), allocate=False) as (scheduler, worker, _, request):
        request.kv_transfer_params["notify_local_prefill"] = True
        scheduler.update_state_after_alloc(request, make_blocks([7]), 128)
        error = MetaserverError("registration failed", definitely_not_dispatched=undispatched)
        scheduler.executor.future.set_exception(error)
        assert deliver_metadata(scheduler, worker).metaserver_errors == {request.request_id: undispatched}
        msg = scheduler.executor.kwargs["message"]
        assert bool(msg.get("skip_prefill")) == undispatched
        assert ("remote_block_ids" in msg) != undispatched


@pytest.mark.parametrize("batch,deferred", [(False, False), (True, False), (True, True)])
def test_cancel_before_executor_dispatch_retires_registration(batch, deferred):
    service = MagicMock(return_value=httpx.Response(200))
    with scheduler_worker(service, allocate=False) as (scheduler, worker, _, request):
        request.kv_transfer_params["notify_local_prefill"] = batch
        if not deferred:
            scheduler.update_state_after_alloc(request, make_blocks([7]), 128)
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
        results = assert_receive_result(worker, request.request_id, failed=True)
        upstream_consume(scheduler, request, results, aborted=True)


@pytest.mark.parametrize("safe_to_release", [False, True])
def test_late_http_error_cannot_reopen_completed_receive(safe_to_release):
    with scheduler_worker(MagicMock()) as (scheduler, worker, receiver, request):
        future = scheduler.executor.future
        assert future.set_running_or_notify_cancel()
        request.kv_transfer_params["notify_local_prefill"] = True
        scheduler.request_finished(request, [])
        assert scheduler.executor.future is future
        deliver_metadata(scheduler, worker)
        receiver.update_done_task(("cmpl-user", request.request_id), 1, "producer:30000")
        results = assert_receive_result(worker, request.request_id)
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
    error = httpx.ConnectError if safe_to_release else httpx.ReadTimeout
    service = MagicMock(side_effect=error("registration failed"))
    with scheduler_worker(service) as (scheduler, worker, receiver, request):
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
        assert_receive_result(worker, request.request_id, failed=safe_to_release)
        assert not worker._recving_metadata


def test_successful_registration_retires_future_without_completing_receive():
    with scheduler_worker(lambda request: httpx.Response(200)) as (scheduler, worker, receiver, request):
        scheduler.executor.run()
        assert not deliver_metadata(scheduler, worker).metaserver_errors
        assert not scheduler._metaserver_futures
        assert not worker.get_transfer_results().finished_recving
        receiver.update_done_task(("cmpl-user", request.request_id), 1, "producer:30000")
        assert_receive_result(worker, request.request_id)


@pytest.mark.parametrize("hybrid,prompt_tokens,cached_tokens", [(False, 128, 128), (True, 129, 128)])
@pytest.mark.parametrize("virtual", [False, True])
def test_zero_external_tokens_do_not_complete_a_running_request(hybrid, prompt_tokens, cached_tokens, virtual):
    service = MagicMock(side_effect=httpx.ConnectError("metaserver unavailable"))
    with scheduler_worker(service, allocate=False) as (scheduler, worker, _, request):
        scheduler.need_truncate = hybrid
        request.prompt_token_ids = [0] * prompt_tokens
        request.num_computed_tokens = cached_tokens
        request.kv_transfer_params["do_virtual"] = virtual
        count, load_async = scheduler.get_num_new_matched_tokens(request, cached_tokens)
        assert (count, load_async) == (0, False)
        scheduler.update_state_after_alloc(request, make_blocks([7, 8]), count)
        if hasattr(scheduler.executor, "future"):
            scheduler.executor.run()
        metadata = deliver_metadata(scheduler, worker)
        results = worker.get_transfer_results()

        request.status = RequestStatus.RUNNING
        upstream = update_upstream(scheduler, request, results)
        assert not metadata.requests and not metadata.metaserver_errors
        assert not results.finished_recving and not results.failed_recving
        assert not scheduler._metaserver_futures and not worker._recving_metadata
        assert not request.kv_transfer_params["do_remote_prefill"]
        service.assert_not_called()
        upstream._free_blocks.assert_not_called()
        assert not upstream.finished_recving_kv_req_ids


def test_virtual_request_with_external_tokens_still_finishes_async_receive():
    service = MagicMock()
    with scheduler_worker(service, allocate=False) as (scheduler, worker, _, request):
        request.kv_transfer_params["do_virtual"] = True
        count, load_async = scheduler.get_num_new_matched_tokens(request, 0)
        assert (count, load_async) == (128, True)
        scheduler.update_state_after_alloc(request, make_blocks([7]), count)
        metadata = deliver_metadata(scheduler, worker)
        assert metadata.requests[request.request_id].do_virtual
        results = assert_receive_result(worker, request.request_id)
        upstream_consume(scheduler, request, results, aborted=False)
        service.assert_not_called()


def test_zero_external_tokens_preserve_independent_producer_bookkeeping():
    service = MagicMock()
    with scheduler_worker(service, allocate=False) as (scheduler, _, _, request):
        request.kv_transfer_params.update(do_remote_decode=True, remote_cached_tokens=0)
        scheduler.update_state_after_alloc(request, make_blocks([7]), 0)
        assert not request.kv_transfer_params["do_remote_prefill"]
        assert request.kv_transfer_params["do_remote_decode"]
        assert scheduler._reqs_need_send_layerwise[request.request_id].local_block_ids == [[7]]
        assert not scheduler._reqs_need_recv and not scheduler._metaserver_futures
        assert not hasattr(scheduler.executor, "future")
        service.assert_not_called()
