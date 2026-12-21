# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_ascend.patch.platform.patch_layerwise_load import _record_failed_loads


class TestLayerwiseRecovery(TestCase):
    def test_running_without_new_hit(self):
        tables = {"running": ([2, 3], [7, 8]), "shared": ([2, 4], [7, 8]), "healthy": ([8, 9], [2, 5])}
        for recompute in (True, False):
            with self.subTest(recompute=recompute):
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.recompute_kv_load_failures = recompute
                scheduler._sync_kv_load_blocks = {}
                scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[None, None])
                scheduler.requests = {
                    rid: SimpleNamespace(
                        request_id=rid,
                        status=RequestStatus.RUNNING,
                        is_finished=lambda: False,
                        has_failed_kv_load=False,
                        num_stale_output_tokens=0,
                    )
                    for rid in tables
                }
                scheduler._restart_after_failed_sync_load = Mock()
                manager = KVCacheManager.__new__(KVCacheManager)
                scheduler.kv_cache_manager = manager
                manager.coordinator = SimpleNamespace(single_type_managers=[SimpleNamespace(block_size=16)] * 2)
                manager.get_blocks = lambda rid: SimpleNamespace(
                    blocks=[[SimpleNamespace(block_id=i, is_null=False) for i in group] for group in tables[rid]]
                )
                manager.evict_blocks_by_group = Mock()
                output = SimpleNamespace(failed_sync_recving=set())
                meta = SimpleNamespace(invalid_block_ids_by_group=(set(), {8}))
                _record_failed_loads(scheduler, {"running": 1, "healthy": 1}, output, meta)
                self.assertEqual(scheduler._sync_kv_load_blocks, {"running": ([3], [8])})
                affected = scheduler._handle_failed_sync_recving(output.failed_sync_recving)
                self.assertEqual(affected, {"running", "shared"})
                manager.evict_blocks_by_group.assert_called_once_with([{3, 4}, {8}])
                if recompute:
                    scheduler._restart_after_failed_sync_load.assert_called_once_with(affected)
                else:
                    scheduler._restart_after_failed_sync_load.assert_not_called()
