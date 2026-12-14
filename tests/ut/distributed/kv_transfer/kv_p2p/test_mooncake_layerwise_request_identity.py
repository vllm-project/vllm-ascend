# SPDX-License-Identifier: Apache-2.0
"""Generation-safe layerwise completion and legacy wire compatibility."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import pytest

from tests.ut.distributed.kv_transfer.kv_p2p.test_mooncake_layerwise_transfer_results import make_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as thread_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    SendReqInfo,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.scheduler import (
    MooncakeLayerwiseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheRecvingLayerThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


def start_receive(worker, request_id, block_id):
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(request_id, [[block_id]], {})
    worker.start_load_kv(metadata)


def notify(receiver, generation=None, *, external_id="cmpl-user", failed=False, sender="prefill:30000", count=1):
    message: tuple[object, ...] = (FAILED_SENDING_MSG if failed else DONE_SENDING_MSG, external_id, count, sender)
    if generation is not None:
        message += (generation,)
    # Match the real ROUTER decode/parse path, including tuple wire encoding.
    message = msgspec.msgpack.decode(msgspec.msgpack.encode(message), type=tuple)
    wire_id = receiver._notification_request_id(message)
    callback = receiver.update_failed_task if failed else receiver.update_done_task
    callback(wire_id, count, sender)


@pytest.mark.parametrize("failed", [False, True])
def test_overlapping_generations_complete_only_the_notified_receive(failed):
    worker, receiver = make_worker()
    old_id, new_id = "cmpl-user-aaaaaaaa", "cmpl-user-bbbbbbbb"
    start_receive(worker, old_id, 7)
    start_receive(worker, new_id, 8)

    notify(receiver, old_id, failed=failed)
    results = worker.get_transfer_results()

    assert results.finished_recving == {old_id}
    assert results.failed_recving == ({old_id} if failed else set())
    assert worker.request_map == {"cmpl-user": new_id}
    assert set(worker._recving_metadata) == {new_id}
    notify(receiver, new_id)
    assert worker.get_transfer_results().finished_recving == {new_id}
    assert worker.request_map == {}
    assert worker._recving_metadata == {}


@pytest.mark.parametrize("failed", [False, True])
def test_late_ack_retry_cannot_finish_or_fail_a_later_generation(failed):
    worker, receiver = make_worker()
    old_id, new_id = "cmpl-user-aaaaaaaa", "cmpl-user-bbbbbbbb"
    start_receive(worker, old_id, 7)
    notify(receiver, old_id, failed=failed)
    assert worker.get_transfer_results().finished_recving == {old_id}

    notify(receiver, old_id, failed=failed)
    start_receive(worker, new_id, 8)
    results = worker.get_transfer_results()
    assert results.finished_recving == set()
    assert results.failed_recving == set()
    assert worker.request_map == {"cmpl-user": new_id}
    notify(receiver, new_id)
    assert worker.get_transfer_results().finished_recving == {new_id}


@pytest.mark.parametrize("failed", [False, True])
def test_completion_before_start_load_is_preserved(failed):
    worker, receiver = make_worker()
    request_id = "cmpl-user-aaaaaaaa"
    notify(receiver, request_id, failed=failed)
    # The worker can still be finalizing its previous step after the scheduler
    # dispatched this request to P. Polling must retain the early result.
    early = worker.get_transfer_results()
    assert early.finished_recving == early.failed_recving == set()
    assert worker._pending_generation_results == {request_id: failed}
    start_receive(worker, request_id, 7)
    results = worker.get_transfer_results()
    assert results.finished_recving == {request_id}
    assert results.failed_recving == ({request_id} if failed else set())
    assert worker._pending_generation_results == {}


def test_early_failure_is_not_overwritten_by_retried_success():
    worker, receiver = make_worker()
    request_id = "cmpl-user-aaaaaaaa"
    notify(receiver, request_id, failed=True)
    worker.get_transfer_results()
    notify(receiver, request_id)
    worker.get_transfer_results()
    start_receive(worker, request_id, 7)
    assert worker.get_transfer_results().failed_recving == {request_id}


def test_completed_generation_retries_do_not_accumulate_pending_results():
    worker, receiver = make_worker()
    request_id = "cmpl-user-aaaaaaaa"
    start_receive(worker, request_id, 7)
    notify(receiver, request_id)
    worker.get_transfer_results()
    for failed in (False, True, False):
        notify(receiver, request_id, failed=failed)
        results = worker.get_transfer_results()
        assert results.finished_recving == results.failed_recving == set()
        assert worker._pending_generation_results == {}


@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize("early", [True, False])
def test_one_sender_retry_cannot_reopen_a_completed_generation(failed, early):
    worker, receiver = make_worker()
    generation = "cmpl-user-aaaaaaaa"
    if not early:
        start_receive(worker, generation, 7)
    notify(receiver, generation, sender="rank0", count=2, failed=failed)
    notify(receiver, generation, sender="rank1", count=2)
    if early:
        assert not worker.get_transfer_results().finished_recving
        start_receive(worker, generation, 7)
    results = worker.get_transfer_results()
    assert results.finished_recving == {generation}
    assert results.failed_recving == ({generation} if failed else set())

    # Only rank0 lost its ACK. A second quorum would never be complete.
    notify(receiver, generation, sender="rank0", count=2, failed=failed)
    assert not receiver.task_tracker
    assert not receiver._expected_transfer_counts
    assert not receiver._pending_failed_requests
    assert not worker.get_transfer_results().finished_recving


def test_unknown_generation_limit_fails_explicitly_without_evicting(monkeypatch):
    monkeypatch.setattr(worker_module, "MAX_PENDING_GENERATION_RESULTS", 2)
    worker, receiver = make_worker()
    for generation in ("generation-1", "generation-2"):
        notify(receiver, generation, external_id="external")
        worker.get_transfer_results()
    notify(receiver, "generation-3", external_id="external")
    with pytest.raises(RuntimeError, match="refusing to discard"):
        worker.get_transfer_results()
    assert set(worker._pending_generation_results) == {"generation-1", "generation-2"}


def test_completed_generation_history_is_bounded_without_external_tombstones(monkeypatch):
    monkeypatch.setattr(thread_module, "MAX_COMPLETED_GENERATION_IDS", 2)
    worker, receiver = make_worker()
    request_ids = [f"cmpl-user-{index:08d}" for index in range(3)]
    for request_id in request_ids:
        start_receive(worker, request_id, 7)
        notify(receiver, request_id)
        assert worker.get_transfer_results().finished_recving == {request_id}
    assert list(receiver._completed_generation_ids) == request_ids[-2:]
    assert "cmpl-user" not in receiver._completed_generation_ids
    assert worker._pending_generation_results == {}


def test_unknown_generation_does_not_fall_back_to_external_id():
    worker, receiver = make_worker()
    # A generation string can itself equal a different request's external ID.
    start_receive(worker, "cmpl-user-aaaaaaaa-bbbbbbbb", 7)
    notify(receiver, "cmpl-user-aaaaaaaa")
    assert worker.get_transfer_results().finished_recving == set()
    assert set(worker._recving_metadata) == {"cmpl-user-aaaaaaaa-bbbbbbbb"}


def test_legacy_four_field_notification_keeps_normal_completion():
    worker, receiver = make_worker()
    request_id = "cmpl-user-aaaaaaaa"
    start_receive(worker, request_id, 7)
    notify(receiver, external_id="cmpl-user")
    assert worker.get_transfer_results().finished_recving == {request_id}


def test_sender_quorums_are_independent_for_same_external_id():
    worker, receiver = make_worker()
    old_id, new_id = "cmpl-user-aaaaaaaa", "cmpl-user-bbbbbbbb"
    start_receive(worker, old_id, 7)
    start_receive(worker, new_id, 8)
    notify(receiver, old_id, sender="rank0", count=2, failed=True)
    notify(receiver, new_id, sender="rank1", count=2)
    assert worker.get_transfer_results().finished_recving == set()
    notify(receiver, old_id, sender="rank1", count=2)
    results = worker.get_transfer_results()
    assert results.finished_recving == results.failed_recving == {old_id}
    notify(receiver, new_id, sender="rank0", count=2)
    results = worker.get_transfer_results()
    assert results.finished_recving == {new_id}
    assert results.failed_recving == set()


@pytest.mark.parametrize("generation", [None, "", 123])
def test_invalid_explicit_generation_cannot_fall_back_to_legacy(generation):
    message = (DONE_SENDING_MSG, "cmpl-user", 1, "prefill:30000", generation)
    with pytest.raises(ValueError, match="Invalid decoder request generation"):
        KVCacheRecvingLayerThread._notification_request_id(message)


@pytest.mark.parametrize("generation", [None, "cmpl-user-aaaaaaaa"])
def test_sender_adds_generation_only_when_decoder_advertised_it(generation):
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.side_channel_host = "prefill"
    worker.handshake_port = 30000
    worker.timeout = 0.01
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "cmpl-user-cccccccc",
        [[7]],
        {"remote_host": "decoder", "remote_port": 32000, "remote_request_id": generation},
    )
    request = metadata.requests["cmpl-user-cccccccc"]
    request.trans_count = [1]
    with patch.object(worker_module, "zmq_ctx") as context, patch.object(worker_module, "ensure_zmq_send") as send:
        sock = context.return_value.__enter__.return_value
        sock.poll.return_value = True
        sock.recv.return_value = b"ACK"
        worker.send_done_send_signal("cmpl-user-cccccccc", request, 0)
    message = msgspec.msgpack.decode(send.call_args.args[1], type=tuple)
    legacy_message = (DONE_SENDING_MSG, "cmpl-user", 1, "prefill:30000")
    assert message == (legacy_message + (generation,) if generation is not None else legacy_message)
    # Legacy receivers read the first four fields by index and ignore extras.
    assert message[:4] == legacy_message


def make_decoder_scheduler():
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler.need_truncate = False
    scheduler.block_size = [16]
    scheduler.engine_id = "decoder"
    scheduler.side_channel_host = "decoder"
    scheduler.side_channel_port = 32000
    scheduler._reqs_need_recv = {}
    scheduler._metaserver_futures = {}
    scheduler.executor = MagicMock()
    scheduler.executor.submit.return_value.done.return_value = False
    scheduler.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    return scheduler


def register_receive(scheduler, request_id, block_id):
    request = SimpleNamespace(
        request_id=request_id,
        kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://proxy/v1/metaserver"},
        prompt_token_ids=list(range(16)),
        num_computed_tokens=0,
    )
    blocks = SimpleNamespace(get_block_ids=lambda: ([block_id],))
    scheduler.update_state_after_alloc(request, blocks, 16)
    message = scheduler.executor.submit.call_args.kwargs["message"]
    return message, scheduler.build_connector_meta(SimpleNamespace())


def test_decoder_advertises_its_internal_generation_to_prefill():
    request_id = "cmpl-user-aaaaaaaa"
    message, _ = register_receive(make_decoder_scheduler(), request_id, 7)
    assert message["request_id"] == "cmpl-user"
    assert message["remote_request_id"] == request_id
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req("prefill-internal-id", [[8]], message)
    assert metadata.requests["prefill-internal-id"].remote_request_id == request_id


@pytest.mark.parametrize("early, failed", [(False, False), (True, True)])
def test_reused_unrandomized_id_ignores_old_retries_and_completes_again(monkeypatch, early, failed):
    monkeypatch.setenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "1")
    scheduler = make_decoder_scheduler()
    worker, receiver = make_worker()
    request_id = "cmpl-user-aaaaaaaa"
    first, metadata = register_receive(scheduler, request_id, 7)
    worker.start_load_kv(metadata)
    notify(receiver, first["remote_request_id"], external_id=request_id)
    result = worker.get_transfer_results()
    assert result.finished_recving == {request_id}
    scheduler.update_connector_output(result)

    second, metadata = register_receive(scheduler, request_id, 8)
    assert first["request_id"] == second["request_id"] == request_id
    if not early:
        worker.start_load_kv(metadata)
    notify(receiver, first["remote_request_id"], external_id=request_id)
    assert not worker.get_transfer_results().finished_recving
    notify(receiver, second["remote_request_id"], external_id=request_id, failed=failed)
    if early:
        assert not worker.get_transfer_results().finished_recving
        worker.start_load_kv(metadata)
    result = worker.get_transfer_results()
    assert result.finished_recving == {request_id}
    assert result.failed_recving == ({request_id} if failed else set())
    assert not worker._pending_generation_results and not worker._recving_metadata and not worker._request_by_generation


def test_user_id_matching_an_early_generation_still_needs_its_own_notification(monkeypatch):
    monkeypatch.setenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "1")
    scheduler = make_decoder_scheduler()
    worker, receiver = make_worker()
    first, first_meta = register_receive(scheduler, "cmpl-user", 7)
    other_id = first["remote_request_id"]
    _, other_meta = register_receive(scheduler, other_id, 8)
    worker.start_load_kv(other_meta)
    notify(receiver, first["remote_request_id"])
    assert not worker.get_transfer_results().finished_recving
    worker.start_load_kv(first_meta)
    assert worker.get_transfer_results().finished_recving == {"cmpl-user"}
    notify(receiver, external_id=other_id)
    assert worker.get_transfer_results().finished_recving == {other_id}
    assert not worker._request_by_generation


@pytest.mark.parametrize("all_groups", [False, True])
def test_cancelled_chunk_releases_only_producer_bookkeeping(all_groups):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    request = SimpleNamespace(request_id="cmpl-user-aaaaaaaa")
    scheduler._reqs_need_send_layerwise = {request.request_id: SendReqInfo([[7]], 0, 16, request)}
    pending_receive: tuple[SimpleNamespace, list[int], list[list[int]]] = (request, [], [[7]])
    scheduler._reqs_need_recv = {request.request_id: pending_receive}
    if all_groups:
        assert scheduler.request_finished_all_groups(request, ([7],)) == (False, None)
    else:
        assert scheduler.request_finished(request, [7]) == (False, None)
    assert scheduler._reqs_need_send_layerwise == {}
    # Receive metadata can still be needed to terminate an aborted async load.
    assert scheduler._reqs_need_recv[request.request_id] is pending_receive
