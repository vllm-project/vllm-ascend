# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.patch.platform import patch_layerwise_load  # noqa: F401


class TestLayerwiseRecovery(TestCase):
    def setUp(self):
        self.tables = {"running": ([2, 3, 6], [7, 8]), "shared": ([2, 4, 5], [7, 8]), "healthy": ([8], [9])}
        scheduler = self.scheduler = Scheduler.__new__(Scheduler)
        scheduler.recompute_kv_load_failures = True
        scheduler.requests = {
            rid: Mock(
                request_id=rid,
                status=RequestStatus.RUNNING,
                has_failed_kv_load=False,
                num_in_flight_tokens=1,
                num_stale_output_tokens=0,
                drop_stale_output=False,
            )
            for rid in self.tables
        }
        scheduler.running = list(scheduler.requests.values())
        scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[None, None])
        cache = scheduler.kv_cache_manager = KVCacheManager.__new__(KVCacheManager)
        self.groups = [SimpleNamespace(block_size=size, block_pool=Mock()) for size in (16, 32)]
        cache.coordinator = SimpleNamespace(single_type_managers=self.groups)
        cache.get_blocks = lambda rid: SimpleNamespace(
            blocks=[[SimpleNamespace(block_id=i, is_null=False) for i in group] for group in self.tables[rid]],
            get_block_ids=lambda: self.tables[rid],
        )
        cache.take_events = Mock(return_value=None)
        scheduler._preempt_request = Mock()
        scheduler.finish_requests = Mock(return_value=[])
        scheduler.make_stats = Mock(return_value=None)
        scheduler.connector = scheduler.kv_checksum = scheduler.ec_connector = None
        scheduler.aux_output_connector = scheduler.prefill_hold = scheduler.perf_metrics = None
        scheduler.defer_block_free = False
        scheduler.dropped_streaming_updates = []
        scheduler.grammar_compile_error_reqs = {}
        scheduler.encoder_cache_mismatch_reqs = set()
        scheduler.finished_req_ids_dict = {}
        scheduler._encoder_cache_epoch = 0
        self.step = SchedulerOutput.make_empty()
        self.step.num_scheduled_tokens = {"running": 1}
        self.step.total_num_scheduled_tokens = 1
        self.output = KVConnectorOutput(
            kv_connector_worker_meta=SimpleNamespace(invalid_block_ids_by_group=(set(), {8}))
        )

    def update(self):
        # The failed output has no usable token row. Native output processing
        # must skip it while still accounting for the in-flight tokens.
        result = self.scheduler.update_from_output(
            self.step, ModelRunnerOutput(req_ids=[], kv_connector_output=self.output)
        )
        self.assertEqual(result, {})
        self.assertEqual(self.scheduler.requests["running"].num_in_flight_tokens, 0)
        self.assertFalse(self.output.invalid_block_ids)

    def test_running_without_new_hit(self):
        self.step.mamba_prefill_checkpoints = {1: {"running": (1, 10), "healthy": (1, 11)}}
        self.update()
        self.groups[0].block_pool.evict_blocks.assert_called_once_with({5, 6})
        self.groups[1].block_pool.evict_blocks.assert_called_once_with({8, 10})
        self.assertEqual([r.request_id for r in self.scheduler.running], ["healthy"])
        calls = self.scheduler._preempt_request.call_args_list
        self.assertEqual([c.args[0].request_id for c in calls], ["shared", "running"])
        self.assertTrue(all(c.kwargs["drop_stale_output"] and c.args[0].has_failed_kv_load for c in calls))

    def test_fail_across_child_connectors(self):
        self.scheduler.recompute_kv_load_failures = False
        self.output.kv_connector_worker_meta = SimpleNamespace(
            metadata=(
                self.output.kv_connector_worker_meta,
                None,
                SimpleNamespace(invalid_block_ids_by_group=({3}, set())),
            )
        )
        self.update()
        self.groups[0].block_pool.evict_blocks.assert_called_once_with({3, 5, 6})
        self.scheduler.finish_requests.assert_called_once_with({"running", "shared"}, RequestStatus.FINISHED_ERROR)
        self.scheduler._preempt_request.assert_not_called()

    def test_preempted_owner_does_not_rewind_new_table(self):
        request = self.scheduler.requests["running"]
        request.num_stale_output_tokens = 1
        old_table = self.tables["running"]
        self.tables["running"] = ([13], [18])
        self.step.kv_connector_metadata = SimpleNamespace(
            requests=[SimpleNamespace(req_id="running", block_ids_by_group=old_table)]
        )
        self.update()
        self.assertTrue(request.drop_stale_output)
        self.groups[0].block_pool.evict_blocks.assert_called_once_with({5, 6})
        self.assertEqual([r.request_id for r in self.scheduler.running], ["running", "healthy"])

    def test_retired_owner_still_evicts_exported_checkpoint(self):
        del self.scheduler.requests["running"]
        self.scheduler.running = list(self.scheduler.requests.values())
        self.step.kv_connector_metadata = SimpleNamespace(
            requests=[SimpleNamespace(req_id="running", block_ids_by_group=self.tables["running"])]
        )
        self.step.mamba_prefill_checkpoints = {1: {"running": (1, 12)}}
        self.scheduler.update_from_output(self.step, ModelRunnerOutput(req_ids=[], kv_connector_output=self.output))
        self.groups[0].block_pool.evict_blocks.assert_called_once_with({5, 6})
        self.groups[1].block_pool.evict_blocks.assert_called_once_with({8, 12})
        self.assertEqual([r.request_id for r in self.scheduler.running], ["healthy"])

    def test_single_group_uses_existing_lookup(self):
        self.scheduler.kv_cache_config.kv_cache_groups = [None]
        self.scheduler.kv_holding_waiting = []
        self.scheduler.failed_recving_kv_req_ids = set()
        self.scheduler.block_size = 16
        self.scheduler.kv_cache_manager.block_pool = self.groups[0].block_pool
        for rid, request in self.scheduler.requests.items():
            self.tables[rid] = self.tables[rid][:1]
            request.num_computed_tokens = 33
        self.output.kv_connector_worker_meta = SimpleNamespace(invalid_block_ids_by_group=({3},))
        self.update()
        self.groups[0].block_pool.evict_blocks.assert_called_once_with({3, 6})
        self.assertEqual([r.request_id for r in self.scheduler.running], ["shared", "healthy"])
