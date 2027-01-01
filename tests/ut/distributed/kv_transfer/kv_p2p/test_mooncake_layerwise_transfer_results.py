# SPDX-License-Identifier: Apache-2.0
"""Request-level layerwise receive results and the upstream scheduler contract."""

import itertools
import unittest

import msgspec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import (
    assert_receive_result,
    make_facade,
    make_scheduler,
    make_worker,
    run_receiver,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
)


class TestLayerwiseTransferResults(unittest.TestCase):
    def test_receive_status_is_reported_once_even_when_block_ids_overlap(self):
        for blocks in ([[7]], [[7], [7]]):
            with self.subTest(blocks=blocks):
                worker, receiver = make_worker({"success": blocks, "failure": blocks})
                receiver.update_done_task("success", 1, "source")
                receiver.update_failed_task("failure", 1, "source")
                worker.virtual_request.add("virtual-12345678")

                results = make_facade(worker).get_transfer_results(set())

                self.assertEqual(results.finished_sending, set())
                self.assertEqual(results.finished_recving, {"success-12345678", "failure-12345678", "virtual-12345678"})
                self.assertEqual(results.failed_recving, {"failure-12345678"})
                self.assertFalse(worker.get_block_ids_with_load_errors())
                self.assertFalse(worker.request_map or worker._recving_metadata or worker.virtual_request)
                assert_receive_result(worker, None)

    def test_failure_wins_when_the_same_request_is_also_done(self):
        worker, receiver = make_worker({"request": [[1], [2]]})
        for expected in ({"request-12345678"}, set()):
            receiver.update_done_task("request", 2, "source1")
            receiver.update_failed_task("request", 2, "source2")
            results = worker.get_transfer_results()
            self.assertEqual(results.finished_recving, expected)
            self.assertEqual(results.failed_recving, expected)

    def test_unknown_notifications_are_ignored(self):
        worker, receiver = make_worker()
        receiver.update_done_task("unknown", 1, "source")
        receiver.update_failed_task("unknown", 1, "source")

        assert_receive_result(worker, None)

    def test_producer_does_not_poll_receive_thread(self):
        worker, receiver = make_worker(consumer=False)
        receiver.update_failed_task("untouched", 1, "source")
        results = assert_receive_result(worker, None)
        self.assertEqual(results.finished_sending, set())
        self.assertEqual(receiver.get_and_clear_transfer_results(), ({"untouched"}, {"untouched"}))

    def test_legacy_get_finished_reports_invalid_blocks_only_for_one_group(self):
        for blocks, invalid in (([[4]], {4}), ([[7], [7]], set())):
            with self.subTest(blocks=blocks):
                worker, receiver = make_worker({"failure": blocks, "success": [[3]] * len(blocks)})
                receiver.update_done_task("success", 1, "source")
                receiver.update_failed_task("failure", 1, "source")
                self.assertEqual(
                    make_facade(worker).get_finished(set()), (set(), {"success-12345678", "failure-12345678"})
                )
                self.assertEqual(worker.get_block_ids_with_load_errors(), invalid)
                self.assertFalse(worker.get_block_ids_with_load_errors())
                self.assertEqual(worker.get_finished(), (set(), set()))
                assert_receive_result(worker, None)

    def test_facade_results_allow_scheduler_recompute_without_invalid_blocks(self):
        worker, receiver = make_worker({"failure": [[7], [8]], "success": [[8], [7]]})
        receiver.update_failed_task("failure", 1, "source")
        receiver.update_done_task("success", 1, "source")
        connector = make_facade(worker)
        results = connector.get_transfer_results(set())
        # The two requests use the same block IDs in different cache groups.
        self.assertEqual(results.finished_recving, {"failure-12345678", "success-12345678"})
        self.assertEqual(results.failed_recving, {"failure-12345678"})
        output = KVConnectorOutput(
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            failed_recving=results.failed_recving,
            invalid_block_ids=connector.get_block_ids_with_load_errors(),
        )
        scheduler = make_scheduler(results.finished_recving)
        requests = scheduler.requests

        self.assertEqual(scheduler._handle_failed_recving(output.failed_recving), set())
        self.assertEqual(output.invalid_block_ids, set())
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

    def test_failed_source_waits_for_all_unique_senders_before_scheduler_releases(self):
        for aborted in (False, True):
            with self.subTest(aborted=aborted):
                self._check_sender_quorum(aborted)

    def _check_sender_quorum(self, aborted):
        worker, receiver = make_worker({"request": [[7], [7]]})
        connector = make_facade(worker)
        scheduler = make_scheduler({"request-12345678"}, aborted=aborted)
        request = scheduler.requests["request-12345678"]
        # Repeated terminal messages cannot substitute for another sender.
        messages = [
            (FAILED_SENDING_MSG, "request", 3, "source0"),
            (FAILED_SENDING_MSG, "request", 3, "source0"),
            (DONE_SENDING_MSG, "request", 3, "source0"),
            (DONE_SENDING_MSG, "request", 3, "source1"),
            (DONE_SENDING_MSG, "request", 3, "source1"),
            (DONE_SENDING_MSG, "request", 3, "source2"),
        ]
        ack_count = 0

        def after_ack(frames):
            nonlocal ack_count
            self.assertEqual(frames[-1], b"ACK")
            results = connector.get_transfer_results(set())
            ack_count += 1
            self.assertEqual(connector.get_block_ids_with_load_errors(), set())
            scheduler._handle_failed_recving(results.failed_recving)
            output = KVConnectorOutput(finished_recving=results.finished_recving, failed_recving=results.failed_recving)
            scheduler._update_from_kv_xfer_finished(output)
            complete = ack_count == len(messages)
            expected = {request.request_id} if complete else set()
            self.assertEqual(results.finished_recving, expected)
            self.assertEqual(results.failed_recving, expected)
            if not complete:
                self.assertIn(request.request_id, worker._recving_metadata)
                scheduler.kv_cache_manager.free.assert_not_called()
                scheduler._free_blocks.assert_not_called()
                self.assertEqual(request.num_computed_tokens, 16)
                if not aborted:
                    self.assertFalse(scheduler._handle_blocked_waiting_request(request))
            elif not aborted:
                self.assertTrue(scheduler._handle_blocked_waiting_request(request))
                self.assertEqual(request.status, RequestStatus.WAITING)
                self.assertEqual(request.num_computed_tokens, 0)

        frames = [[b"peer", b"", msgspec.msgpack.encode(message)] for message in messages]
        run_receiver(receiver, frames, after_ack)
        self.assertEqual(ack_count, len(messages))
        self.assertEqual(worker.get_transfer_results().finished_recving, set())
        if aborted:
            scheduler._free_blocks.assert_called_once_with(request)
            self.assertFalse(scheduler._aborted_kv_loads)
        else:
            scheduler.kv_cache_manager.free.assert_called_once_with(request)
        self.assertEqual(receiver.task_tracker, {})
        self.assertEqual(receiver._pending_failed_requests, set())

    def test_success_failure_arrival_order_does_not_change_completion(self):
        for order in itertools.permutations(("failed", "done1", "done2")):
            with self.subTest(order=order):
                worker, receiver = make_worker({"request": [[1], [2]]})
                for index, sender in enumerate(order):
                    update = receiver.update_failed_task if sender == "failed" else receiver.update_done_task
                    update("request", 3, sender)
                    complete = index == 2
                    assert_receive_result(worker, "request-12345678" if complete else None, failed=complete)

    def test_conflicting_sender_counts_never_finish_the_request(self):
        worker, receiver = make_worker({"request": [[1], [2]]})
        receiver.update_failed_task("request", 3, "source0")
        for count, sender in ((2, "source1"), (3, "source1"), (3, "source2")):
            with self.assertRaises(ValueError):
                receiver.update_done_task("request", count, sender)
        assert_receive_result(worker, None)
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
                next_metadata.add_new_req("request-87654321", [[3], [4]], {})
                worker.start_load_kv(next_metadata)
                if early_count == 1:
                    assert_receive_result(worker, None)
                    receiver.update_done_task("request", 2, "source1")

                results = make_facade(worker).get_transfer_results(set())
                self.assertEqual(results.finished_recving, {"request-87654321"})
                self.assertEqual(results.failed_recving, {"request-87654321"})
                self.assertEqual(worker.request_map, {})
                self.assertEqual(worker._recving_metadata, {})
