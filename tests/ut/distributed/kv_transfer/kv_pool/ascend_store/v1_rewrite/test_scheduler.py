# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from vllm import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.metadata import WorkerReport
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.scheduler import KVPoolScheduler

from .fixtures import engine_config, make_cache


def scheduler_for(
    cache, *, load_async=False, discard_partial_chunks=True, layerwise=False, backend="mooncake", decode=False
):
    config = engine_config(tp=2)
    config.cache_config.prefix_match_unit = cache.hash_block_size
    config.cache_config.enable_prefix_caching = True
    return KVPoolScheduler(
        config,
        cache,
        dict(
            enable_lookup=True,
            load_async=load_async,
            can_store=True,
            backend=backend,
            discard_partial_chunks=discard_partial_chunks,
            use_layerwise=layerwise,
            kv_role="kv_consumer" if decode else "kv_both",
            save_decode_cache=decode,
        ),
    )


def request_with_hashes(tokens, hash_size):
    hashes = [bytes([end]) for end in range(hash_size, tokens + 1, hash_size)]
    return Request("r", list(range(tokens)), SamplingParams(max_tokens=1), None, block_hashes=hashes)


class TestScheduler(TestCase):
    def test_dense_lookup_replays_last_token_and_failed_async_load_falls_back(self):
        scheduler = scheduler_for(make_cache(), load_async=True)
        request = request_with_hashes(16, 8)
        lookup = Mock(return_value=[True])
        scheduler.bind_lookup({0: (("full/", ""),)}, lookup)
        self.assertEqual(scheduler.get_num_new_matched_tokens(request_with_hashes(17, 8), 16), (0, False))
        lookup.assert_not_called()
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 8), (7, True))
        lookup.assert_called_once_with(["full/10"])

        pool = BlockPool(16, True, 8)
        table = pool.get_new_blocks(2)
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[Mock(req_to_blocks={"r": table})])))
        scheduler.update_state_after_alloc(request, KVCacheBlocks((table,)), 7)
        (plan,) = scheduler.build_connector_meta(SchedulerOutput.make_empty()).requests
        self.assertEqual(plan.loads, {0: ((request.block_hashes[1], table[1].block_id),)})
        self.assertTrue(scheduler.has_pending_push_work())
        scheduler.update_connector_output(
            KVConnectorOutput(finished_recving={"r"}, invalid_block_ids={table[1].block_id})
        )
        self.assertFalse(scheduler.has_pending_push_work())
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 8), (0, False))
        lookup.assert_called_once()

    def test_private_group_retry_checks_all_shards_without_reissuing_observed_keys(self):
        scheduler = scheduler_for(make_cache(hybrid=True, private=True))
        request = request_with_hashes(25, 4)
        wanted = [
            p + h.hex() + s
            for h in request.block_hashes[2:]
            for p, s in (("full/", ""), ("state/", "/a"), ("state/", "/b"))
        ]
        for missing, recoverable in (({"state/18/b"}, 8), ({"state/18/b", "state/10/b"}, 0)):
            with self.subTest(missing=missing):
                lookup = Mock(side_effect=lambda keys, missing=missing: [key not in missing for key in keys])
                scheduler.bind_lookup({0: (("full/", ""),), 2: (("state/", "/a"), ("state/", "/b"))}, lookup)
                self.assertEqual(scheduler.get_num_new_matched_tokens(request, 8), (recoverable, False))
                self.assertCountEqual([key for call in lookup.call_args_list for key in call.args[0]], wanted)

    def test_late_checkpoint_pins_its_snapshot_and_companion_page_until_workers_finish(self):
        scheduler = scheduler_for(make_cache(hybrid=True))
        request = request_with_hashes(25, 4)
        pool = BlockPool(16, True, 4)
        pages = pool.get_new_blocks(7)
        ids = [page.block_id for page in pages]
        tables = (ids[:3], ids[3:6])
        manager = Mock(block_pool=pool)
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[manager, manager])))
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages[:3], pages[3:6])), 0)

        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = {"r": 24}
        output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: tables, {})
        (full,) = scheduler.build_connector_meta(output).requests
        self.assertEqual(full.stores, {0: tuple(zip(request.block_hashes[1::2], ids[:3]))})
        request.num_computed_tokens = 24
        output.num_scheduled_tokens.clear()
        output.kv_connector_block_state.boundary_state_offloads["r"] = [(1, ids[6], 20)]
        (late,) = scheduler.build_connector_meta(output).requests
        self.assertTrue(late.store_source_ready)
        self.assertEqual(late.stores, {0: ((bytes([20]), ids[2]), (bytes([24]), ids[2])), 1: ((bytes([20]), ids[6]),)})

        scheduler.request_finished(request)
        pool.free_blocks(pages)
        first, second = full.store_event_id, late.store_event_id
        scheduler.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=WorkerReport({first: 1})))
        self.assertEqual([page.ref_cnt for page in pages], [1, 1, 2, 0, 0, 0, 1])
        self.assertTrue(scheduler.has_pending_block_frees())
        reports = WorkerReport({first: 1, second: 1}).aggregate(WorkerReport({second: 1}))
        scheduler.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=reports))
        self.assertFalse(scheduler.has_pending_push_work())
        self.assertEqual([page.ref_cnt for page in pages], [0] * len(pages))

    def test_whole_store_replans_unconfirmed_pages_until_every_shard_succeeds(self):
        scheduler = scheduler_for(make_cache())
        request = request_with_hashes(32, 8)
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(5)
        blocks = [b.block_id for b in pages[:4]]
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[Mock(block_pool=pool)])))
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 0)
        output = SchedulerOutput.make_empty()
        output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: (blocks,), {})
        output.num_scheduled_tokens = {"r": 8}

        def next_chunk():
            (plan,) = scheduler.build_connector_meta(output).requests
            request.num_computed_tokens += 8
            return plan

        def report(plan, workers=2, *, failed=False):
            event = plan.store_event_id
            meta = WorkerReport({event: workers}, {event} if failed else set())
            scheduler.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=meta))

        first = next_chunk()
        blocks[0] = pages[-1].block_id
        second = next_chunk()
        self.assertEqual(second.stores[0], tuple(zip(request.block_hashes, blocks[:2])))
        report(first, failed=True)
        report(second, 1, failed=True)
        report(second, 1)
        third = next_chunk()
        self.assertEqual(third.stores[0], tuple(zip(request.block_hashes, blocks[:3])))
        report(third)
        last = next_chunk()
        self.assertEqual(last.stores[0], ((request.block_hashes[3], blocks[3]),))
        report(last)
        self.assertEqual([b.ref_cnt for b in pages], [1] * 5)

    def test_chunked_prefill_discard_controls_hashed_tail_and_next_full_page(self):
        cache = make_cache()
        for discard in (True, False):
            with self.subTest(discard=discard):
                scheduler = scheduler_for(cache, discard_partial_chunks=discard)
                request = request_with_hashes(19, 8)
                pool = BlockPool(16, True, 8)
                pages = pool.get_new_blocks(3)
                ids = [b.block_id for b in pages]
                manager = Mock(block_pool=pool)
                scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[manager])))
                scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 0)
                output = SchedulerOutput.make_empty()
                output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _, ids=ids: (ids,), {})
                output.num_scheduled_tokens = {"r": 11}
                (first,) = scheduler.build_connector_meta(output).requests
                pairs = tuple(zip(request.block_hashes, ids))
                self.assertEqual(first.stores[0], pairs[:1] if discard else pairs)
                self.assertEqual(first.store_tails, None if discard else {0: (request.block_hashes[1], 3, 8)})
                self.assertFalse(scheduler.build_connector_meta(output).requests)
                scheduler.update_connector_output(
                    KVConnectorOutput(kv_connector_worker_meta=WorkerReport({first.store_event_id: 2}))
                )
                request.num_computed_tokens = 11
                output.num_scheduled_tokens = {"r": 8}
                (last,) = scheduler.build_connector_meta(output).requests
                self.assertEqual(last.stores[0], pairs[1:])
                self.assertIsNone(last.store_tails)
                self.assertEqual(scheduler._states["r"].store_end, 16 if discard else 19)

    def test_sync_memcache_load_carries_request_block_ids_and_skips_store_that_step(self):
        scheduler = scheduler_for(make_cache(), backend="memcache")
        request = request_with_hashes(24, 8)
        lookup = Mock(return_value=(True, True, False))
        scheduler.bind_lookup({0: (("full/", ""),)}, lookup)
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (16, False))
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(3)
        ids = tuple(page.block_id for page in pages)
        manager = Mock(block_pool=pool, req_to_blocks={"r": pages})
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[manager])))
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 16)
        output = SchedulerOutput.make_empty()
        output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: (ids,), {})
        output.num_scheduled_tokens = {"r": 24}
        (load,) = scheduler.build_connector_meta(output).requests
        self.assertEqual(load.invalidate_on_load, ids)
        self.assertFalse(load.stores)
        self.assertFalse(scheduler.has_pending_push_work())

    def test_lookup_discard_skips_complete_small_pages_in_an_unfinished_transfer_chunk(self):
        cache = make_cache()
        spec = cache.kv_cache_groups[0].distinct_specs[0]
        large = KVCacheGroup.from_layers({"layer.1": FullAttentionManager.layer_config(replace(spec, block_size=16))})
        cache = replace(cache, kv_cache_groups=[*cache.kv_cache_groups, large], cache_hit_alignment_tokens=16)
        for discard in (True, False):
            with self.subTest(discard=discard):
                scheduler = scheduler_for(cache, discard_partial_chunks=discard)
                lookup = Mock(side_effect=lambda keys: [True] * len(keys))
                scheduler.bind_lookup({0: (("small/", ""),), 1: (("large/", ""),)}, lookup)
                self.assertEqual(scheduler.get_num_new_matched_tokens(request_with_hashes(12, 8), 0), (0, False))
                lookup.assert_not_called()
                self.assertEqual(scheduler.get_num_new_matched_tokens(request_with_hashes(25, 8), 0), (16, False))
                small_keys = lookup.call_args_list[0].args[0]
                self.assertEqual(small_keys, ["small/08", "small/10"] + ([] if discard else ["small/18"]))

    def test_first_decode_store_backfills_the_prefill_ancestors(self):
        scheduler = scheduler_for(make_cache(), decode=True)
        request = request_with_hashes(8, 8)
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(2)
        ids = [b.block_id for b in pages]
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[Mock(block_pool=pool)])))
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 0)
        output = SchedulerOutput.make_empty()
        output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: (ids,), {})
        output.num_scheduled_tokens = {"r": 8}
        self.assertFalse(scheduler.build_connector_meta(output).requests)
        request.num_computed_tokens = 8
        request.append_output_token_ids(list(range(8, 16)))
        request.block_hashes.append(bytes([16]))
        (plan,) = scheduler.build_connector_meta(output).requests
        self.assertEqual(plan.stores[0], tuple(zip(request.block_hashes, ids)))
