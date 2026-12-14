# SPDX-License-Identifier: Apache-2.0
"""Request-level layerwise receive results and the upstream scheduler contract."""

import itertools
import queue
import threading
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import msgspec
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
    LayerMetadata,
    LayerwiseAgentMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    ReqMeta,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import (
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


def make_worker(request_blocks=None, *, consumer=True):
    request_blocks = request_blocks or {}
    with patch.object(layerwise_threads, "get_ip", return_value="127.0.0.1"):
        receiver = KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=30000,
            tp_size=1,
            pd_head_ratio=1,
            local_engine_id="decoder",
            metadata=LayerwiseAgentMetadata(te_rpc_port=30001, layer_metadata={}),
            ready_event=threading.Event(),
        )

    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=consumer, is_kv_producer=not consumer)
    )
    worker.kv_send_layer_thread = None
    worker.num_kv_cache_groups = len(next(iter(request_blocks.values()))) if request_blocks else 1
    worker.kv_recv_layer_thread = receiver
    worker.request_map = {request_id: request_id + "-12345678" for request_id in request_blocks}
    worker._recving_metadata = {
        worker.request_map[request_id]: cast(ReqMeta, SimpleNamespace(local_block_ids=blocks))
        for request_id, blocks in request_blocks.items()
    }
    worker.virtual_request = set()
    worker._invalid_block_ids = set()
    return worker, receiver


def make_facade(worker):
    connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    connector.connector_worker = worker
    connector.connector_scheduler = None
    return connector


def make_scheduler(request_ids, *, aborted=False):
    scheduler: Any = Scheduler.__new__(Scheduler)
    scheduler.requests = {
        request_id: SimpleNamespace(
            request_id=request_id,
            status=RequestStatus.FINISHED_ABORTED if aborted else RequestStatus.WAITING_FOR_REMOTE_KVS,
            num_computed_tokens=16,
            num_tokens=32,
            num_preemptions=0,
        )
        for request_id in request_ids
    }
    scheduler.connector = MagicMock()
    scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])
    scheduler.kv_cache_manager = MagicMock()
    scheduler.recompute_kv_load_failures = True
    scheduler._kv_transfer_req_ids = set(scheduler.requests)
    scheduler.queued_workload_tally = None
    scheduler.failed_recving_kv_req_ids = set()
    scheduler.finished_recving_kv_req_ids = set()
    scheduler._aborted_kv_loads = set(scheduler.requests) if aborted else set()
    scheduler.prefix_replay_tokens = 0
    scheduler._set_kv_fetch_stage = MagicMock()
    scheduler._reserve_parked = MagicMock()
    scheduler._load_restores_replay_window = MagicMock(return_value=True)
    scheduler._free_blocks = MagicMock()
    return scheduler


def deliver_notifications(receiver, messages, after_ack):
    """Exercise the real msgpack/ROUTER handler without opening a socket."""
    with patch.object(layerwise_threads, "zmq_ctx") as context:
        sock = context.return_value.__enter__.return_value

        def poll(_timeout):
            if sock.recv_multipart.call_count < len(messages):
                return 1
            receiver.stop()
            return 0

        sock.poll.side_effect = poll
        sock.recv_multipart.side_effect = ([b"peer", b"", msgspec.msgpack.encode(message)] for message in messages)
        sock.send_multipart.side_effect = after_ack
        receiver.run()
    assert receiver.fatal_error is None


class TestLayerwiseTransferResults(unittest.TestCase):
    def test_success_and_virtual_receive_are_reported_once(self):
        worker, receiver = make_worker({"success": [[3], [4]]})
        receiver.update_done_task("success", 1, "source")
        worker.virtual_request.add("virtual-12345678")

        results = worker.get_transfer_results()

        self.assertEqual(results.finished_sending, set())
        self.assertEqual(results.finished_recving, {"success-12345678", "virtual-12345678"})
        self.assertEqual(results.failed_recving, set())
        self.assertEqual(worker.request_map, {})
        self.assertEqual(worker._recving_metadata, {})
        self.assertEqual(worker.virtual_request, set())
        self.assertEqual(worker.get_transfer_results().finished_recving, set())

    def test_failed_receive_uses_request_ids_for_single_and_multiple_groups(self):
        for blocks in ([[7]], [[7], [7]]):
            with self.subTest(blocks=blocks):
                worker, receiver = make_worker({"failure": blocks})
                receiver.update_failed_task("failure", 1, "source")

                results = make_facade(worker).get_transfer_results(set())

                self.assertEqual(results.finished_recving, {"failure-12345678"})
                self.assertEqual(results.failed_recving, {"failure-12345678"})
                self.assertEqual(worker.get_block_ids_with_load_errors(), set())
                self.assertEqual(worker.request_map, {})
                self.assertEqual(worker._recving_metadata, {})
                repeated = worker.get_transfer_results()
                self.assertEqual(repeated.finished_recving, set())
                self.assertEqual(repeated.failed_recving, set())

    def test_colliding_group_block_ids_do_not_fail_another_request(self):
        worker, receiver = make_worker({"failure": [[7], [8]], "success": [[8], [7]]})
        receiver.update_failed_task("failure", 1, "source")
        receiver.update_done_task("success", 1, "source")

        results = make_facade(worker).get_transfer_results(set())

        self.assertEqual(results.finished_recving, {"failure-12345678", "success-12345678"})
        self.assertEqual(results.failed_recving, {"failure-12345678"})
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    def test_failure_wins_when_the_same_request_is_also_done(self):
        worker, receiver = make_worker({"request": [[1], [2]]})
        receiver.update_done_task("request", 2, "source1")
        receiver.update_failed_task("request", 2, "source2")

        results = worker.get_transfer_results()

        self.assertEqual(results.finished_recving, {"request-12345678"})
        self.assertEqual(results.failed_recving, {"request-12345678"})
        receiver.update_done_task("request", 2, "source1")
        receiver.update_failed_task("request", 2, "source2")
        repeated = worker.get_transfer_results()
        self.assertEqual(repeated.finished_recving, set())
        self.assertEqual(repeated.failed_recving, set())

    def test_unknown_notifications_are_ignored(self):
        worker, receiver = make_worker()
        receiver.update_done_task("unknown", 1, "source")
        receiver.update_failed_task("unknown", 1, "source")

        results = worker.get_transfer_results()

        self.assertEqual(results.finished_recving, set())
        self.assertEqual(results.failed_recving, set())

    def test_producer_does_not_poll_receive_thread(self):
        worker, _ = make_worker(consumer=False)
        worker.kv_recv_layer_thread = MagicMock()

        results = worker.get_transfer_results()

        self.assertEqual(results.finished_sending, set())
        self.assertEqual(results.finished_recving, set())
        self.assertEqual(results.failed_recving, set())
        worker.kv_recv_layer_thread.get_and_clear_done_requests.assert_not_called()
        worker.kv_recv_layer_thread.get_and_clear_failed_requests.assert_not_called()
        worker.kv_recv_layer_thread.get_and_clear_transfer_results.assert_not_called()

    def test_legacy_get_finished_keeps_the_completion_tuple(self):
        worker, receiver = make_worker({"success": [[3]], "failure": [[4]]})
        receiver.update_done_task("success", 1, "source")
        receiver.update_failed_task("failure", 1, "source")

        finished_sending, finished_recving = make_facade(worker).get_finished(set())

        self.assertEqual(finished_sending, set())
        self.assertEqual(finished_recving, {"success-12345678", "failure-12345678"})
        self.assertEqual(worker.get_block_ids_with_load_errors(), {4})
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        self.assertEqual(worker.get_finished(), (set(), set()))
        self.assertEqual(worker.get_transfer_results().failed_recving, set())

    def test_legacy_get_finished_does_not_flatten_multiple_groups(self):
        worker, receiver = make_worker({"failure": [[7], [7]]})
        receiver.update_failed_task("failure", 1, "source")

        self.assertEqual(worker.get_finished(), (set(), {"failure-12345678"}))
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        repeated = worker.get_transfer_results()
        self.assertEqual(repeated.finished_recving, set())
        self.assertEqual(repeated.failed_recving, set())

    def test_facade_results_allow_scheduler_recompute_without_invalid_blocks(self):
        worker, receiver = make_worker({"failure": [[7], [8]], "success": [[8], [7]]})
        receiver.update_failed_task("failure", 1, "source")
        receiver.update_done_task("success", 1, "source")
        connector = make_facade(worker)
        results = connector.get_transfer_results(set())
        output = KVConnectorOutput(
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            failed_recving=results.failed_recving,
            invalid_block_ids=connector.get_block_ids_with_load_errors(),
        )
        scheduler = make_scheduler(results.finished_recving)
        requests = scheduler.requests

        self.assertEqual(scheduler._handle_failed_recving(output.failed_recving), set())
        self.assertFalse(output.invalid_block_ids)
        scheduler._update_from_kv_xfer_finished(output)
        self.assertEqual(scheduler.failed_recving_kv_req_ids, {"failure-12345678"})
        for request in requests.values():
            self.assertTrue(scheduler._handle_blocked_waiting_request(request))
            self.assertEqual(request.status, RequestStatus.WAITING)

        failed_request = requests["failure-12345678"]
        successful_request = requests["success-12345678"]
        self.assertEqual(failed_request.num_computed_tokens, 0)
        self.assertEqual(successful_request.num_computed_tokens, 16)
        scheduler.kv_cache_manager.free.assert_called_once_with(failed_request)
        scheduler.kv_cache_manager.cache_blocks.assert_called_once_with(successful_request, 16)
        self.assertEqual(scheduler.finished_recving_kv_req_ids, set())
        self.assertEqual(scheduler.failed_recving_kv_req_ids, set())

    def test_aborted_request_completion_releases_blocks(self):
        worker, receiver = make_worker({"aborted": [[5], [6]]})
        receiver.update_failed_task("aborted", 1, "source")
        results = make_facade(worker).get_transfer_results(set())
        scheduler = make_scheduler({"aborted-12345678"}, aborted=True)
        request = scheduler.requests["aborted-12345678"]
        output = KVConnectorOutput(finished_recving=results.finished_recving, failed_recving=results.failed_recving)

        scheduler._update_from_kv_xfer_finished(output)

        scheduler._free_blocks.assert_called_once_with(request)
        self.assertEqual(scheduler._aborted_kv_loads, set())

    def test_failed_source_waits_for_all_unique_senders_before_scheduler_releases(self):
        for aborted in (False, True):
            with self.subTest(aborted=aborted):
                self._check_sender_quorum(aborted)

    def _check_sender_quorum(self, aborted):
        worker, receiver = make_worker({"request": [[7], [7]]})
        connector = make_facade(worker)
        scheduler = make_scheduler({"request-12345678"}, aborted=aborted)
        request = scheduler.requests["request-12345678"]
        ack_count = 0

        def after_ack(frames):
            nonlocal ack_count
            self.assertEqual(frames[-1], b"ACK")
            results = connector.get_transfer_results(set())
            ack_count += 1
            self.assertEqual(connector.get_block_ids_with_load_errors(), set())
            scheduler._handle_failed_recving(results.failed_recving)
            scheduler._update_from_kv_xfer_finished(
                KVConnectorOutput(
                    finished_recving=results.finished_recving,
                    failed_recving=results.failed_recving,
                )
            )
            if ack_count < 6:
                self.assertEqual(results.finished_recving, set())
                self.assertEqual(results.failed_recving, set())
                self.assertIn(request.request_id, worker._recving_metadata)
                scheduler.kv_cache_manager.free.assert_not_called()
                scheduler._free_blocks.assert_not_called()
                self.assertEqual(request.num_computed_tokens, 16)
                if not aborted:
                    self.assertFalse(scheduler._handle_blocked_waiting_request(request))
            elif ack_count == 6:
                self.assertEqual(results.finished_recving, {request.request_id})
                self.assertEqual(results.failed_recving, {request.request_id})
                if not aborted:
                    self.assertTrue(scheduler._handle_blocked_waiting_request(request))
                    self.assertEqual(request.status, RequestStatus.WAITING)
                    self.assertEqual(request.num_computed_tokens, 0)

        # Three P/CP sources write into this D worker. Repeated terminal
        # messages from one source cannot substitute for another source.
        deliver_notifications(
            receiver,
            [
                (FAILED_SENDING_MSG, "request", 3, "source0"),
                (FAILED_SENDING_MSG, "request", 3, "source0"),
                (DONE_SENDING_MSG, "request", 3, "source0"),
                (DONE_SENDING_MSG, "request", 3, "source1"),
                (DONE_SENDING_MSG, "request", 3, "source1"),
                (DONE_SENDING_MSG, "request", 3, "source2"),
            ],
            after_ack,
        )

        self.assertEqual(ack_count, 6)
        self.assertEqual(worker.get_transfer_results().finished_recving, set())
        if aborted:
            scheduler._free_blocks.assert_called_once_with(request)
        else:
            scheduler.kv_cache_manager.free.assert_called_once_with(request)
        self.assertEqual(receiver.task_tracker, {})
        self.assertEqual(receiver._pending_failed_requests, set())

    def test_success_failure_arrival_order_does_not_change_completion(self):
        for order in itertools.permutations(("failed", "done1", "done2")):
            with self.subTest(order=order):
                worker, receiver = make_worker({"request": [[1], [2]]})
                for index, sender in enumerate(order):
                    if sender == "failed":
                        receiver.update_failed_task("request", 3, sender)
                    else:
                        receiver.update_done_task("request", 3, sender)
                    results = worker.get_transfer_results()
                    expected = {"request-12345678"} if index == 2 else set()
                    self.assertEqual(results.finished_recving, expected)
                    self.assertEqual(results.failed_recving, expected)

    def test_conflicting_sender_counts_never_finish_the_request(self):
        worker, receiver = make_worker({"request": [[1], [2]]})
        receiver.update_failed_task("request", 3, "source0")
        with self.assertRaises(ValueError):
            receiver.update_done_task("request", 2, "source1")
        for sender in ("source1", "source2"):
            with self.assertRaises(ValueError):
                receiver.update_done_task("request", 3, sender)
        results = worker.get_transfer_results()
        self.assertEqual(results.finished_recving, set())
        self.assertEqual(results.failed_recving, set())
        self.assertIn("request-12345678", worker._recving_metadata)

    def test_receive_result_snapshot_consumes_done_and_failure_together(self):
        _, receiver = make_worker({"request": [[1], [2]]})
        receiver.update_failed_task("request", 2, "source0")
        self.assertEqual(receiver.get_and_clear_transfer_results(), (set(), set()))
        receiver.update_done_task("request", 2, "source1")
        # Duplicates cannot reopen a completion that has not been consumed yet.
        receiver.update_done_task("request", 2, "source1")
        receiver.update_failed_task("request", 2, "source0")
        self.assertEqual(receiver.get_and_clear_transfer_results(), ({"request"}, {"request"}))
        self.assertEqual(receiver.get_and_clear_transfer_results(), (set(), set()))

    def test_reused_external_id_accepts_new_generation_notifications_before_start_load(self):
        for early_count in (1, 2):
            with self.subTest(early_count=early_count):
                worker, receiver = make_worker({"request": [[1], [2]]})
                receiver.update_done_task("request", 1, "source0")
                self.assertEqual(worker.get_transfer_results().finished_recving, {"request-12345678"})

                # The scheduler can trigger P before D binds this generation's
                # worker metadata. Both partial and complete early arrivals
                # must survive reusing the external ID from the previous load.
                receiver.update_failed_task("request", 2, "source0")
                if early_count == 2:
                    receiver.update_done_task("request", 2, "source1")
                next_metadata = MooncakeLayerwiseConnectorMetadata()
                next_metadata.requests["request-87654321"] = cast(
                    ReqMeta, SimpleNamespace(local_block_ids=[[3], [4]], do_virtual=False)
                )
                worker.start_load_kv(next_metadata)
                if early_count == 1:
                    partial = worker.get_transfer_results()
                    self.assertEqual(partial.finished_recving, set())
                    self.assertEqual(partial.failed_recving, set())
                    receiver.update_done_task("request", 2, "source1")

                results = make_facade(worker).get_transfer_results(set())
                self.assertEqual(results.finished_recving, {"request-87654321"})
                self.assertEqual(results.failed_recving, {"request-87654321"})
                self.assertEqual(worker.request_map, {})
                self.assertEqual(worker._recving_metadata, {})

    def test_sender_reports_failure_after_sync_writes_return(self):
        sender = KVCacheSendingLayerThread.__new__(KVCacheSendingLayerThread)
        sender.pd_head_ratio = 1
        sender.total_layers = 1
        sender.layer_metadata = {
            "layer": LayerMetadata(tensor_group_idx=[0], kv_caches_base_addr=[0], block_len=[1], block_size_scale=[1])
        }
        sender.failed_reqs = set()
        sender.send_queue = queue.Queue()
        sender.reuse_completion_callback = None
        events = []

        def sync_write(session, *_args):
            events.append(("write_return", session))
            return -1

        sender.engine = MagicMock()
        sender.engine.batch_transfer_sync_write.side_effect = sync_write

        def notify(request_id, _metadata, _group_idx, trans_flag):
            self.assertEqual(
                [event for event in events if event[0] == "write_return"],
                [("write_return", "host1:123"), ("write_return", "host2:123")],
            )
            self.assertFalse(trans_flag)
            events.append(("notify", request_id))

        sender.callback_func = notify
        requests = {
            host: cast(ReqMeta, SimpleNamespace(remote_host=host, remote_te_rpc_port=123, chunk_finish=True))
            for host in ("host1", "host2")
        }
        task = SendTask(send_request=requests, wait_event=MagicMock(), layer_idx=0, layer_name="layer")
        sender.send_queue.put(task)
        with patch.object(sender, "get_transfer_meta", return_value=([10], [20], [1])):
            sender._handle_request(task)
        self.assertEqual(events[-2:], [("notify", "host1"), ("notify", "host2")])
        self.assertEqual(sender.send_queue.unfinished_tasks, 0)
