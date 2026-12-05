# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite import connector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend.mooncake import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.metadata import (
    RequestPlan,
    StepPlan,
    WorkerReport,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer import partitions

from .fixtures import engine_config, make_cache


class TestPoolConnector(TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        rank = Mock(return_value=SimpleNamespace(rank_in_group=0, world_size=1))
        for module in (connector, partitions):
            self.patches.enter_context(patch.multiple(module, get_tp_group=rank, get_pp_group=rank, get_pcp_group=rank))

    def test_worker_store_and_scheduler_lookup_share_handshake_keys(self):
        config, cache = engine_config(), make_cache()
        writer, reader = Mock(spec=MooncakeBackend), Mock(spec=MooncakeBackend)
        factory = self.patches.enter_context(patch.object(connector, "open_backend", side_effect=[writer, reader]))
        worker = connector.AscendStoreRewriteConnector(config, KVConnectorRole.WORKER, cache)
        scheduler = connector.AscendStoreRewriteConnector(config, KVConnectorRole.SCHEDULER, cache)
        self.addCleanup(worker.shutdown)
        self.addCleanup(scheduler.shutdown)
        (name,) = cache.kv_cache_groups[0].layer_names
        view = torch.empty((cache.num_blocks, 2, 8, 1, 16), dtype=torch.float16)
        worker.register_kv_caches({name: view})
        report = worker.get_handshake_metadata()
        scheduler.set_xfer_handshake_metadata_pp_aware({(0, 0): report})
        self.assertEqual(factory.call_args.kwargs, {"metadata_only": True})

        writer.lookup.return_value = (False,)
        writer.store.return_value = (True,)
        plan = StepPlan((RequestPlan("r", {}, {0: ((b"a", 1),)}, 7),))
        worker.bind_connector_metadata(plan)
        worker.wait_for_save()
        worker.drain_queued_saves()
        self.assertEqual(worker.build_connector_worker_meta().completed_store_events, {7: 1})
        (stored,) = writer.store.call_args.args[0]
        self.assertEqual(stored[1:], (512, ((view[1].data_ptr(), 512, 0),)))
        reader.lookup.side_effect = lambda keys: [key == stored[0] for key in keys]
        request = SimpleNamespace(request_id="next", num_tokens=9, block_hashes=[b"a"], skip_reading_external_kv=False)
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (8, False))
        reader.lookup.assert_called_once_with([stored[0]])

        worker.bind_connector_metadata(StepPlan((RequestPlan("interrupted", {}, {0: ((b"b", 2),)}, 8),)))
        try:
            raise RuntimeError("forward interrupted")
        except RuntimeError:
            worker.wait_for_save()
        self.assertFalse(worker.has_connector_metadata())
        self.assertEqual(worker.build_connector_worker_meta().completed_store_events, {8: 1})
        writer.store.assert_called_once()

    def test_recoverssm_registration_excludes_the_speculative_verification_buffer(self):
        config, cache = engine_config(), make_cache(hybrid=True)
        config.cache_config.use_kda_recoverssm = True
        attention, state_group = cache.kv_cache_groups
        (name,) = state_group.layer_names
        attn = torch.empty((cache.num_blocks, 2, 8, 1, 16), dtype=torch.float16)
        state, verification = (torch.empty((cache.num_blocks, 8), dtype=torch.float16) for _ in range(2))
        backend = Mock(spec=MooncakeBackend)
        model = Mock()
        model.get_mamba_state_copy_funcs.return_value = {state_group.kv_cache_specs[name].mamba_type: (Mock(),)}
        worker = connector.AscendStoreRewriteConnector(config, KVConnectorRole.WORKER, cache)
        self.addCleanup(worker.shutdown)
        with (
            patch("vllm.model_executor.model_loader.utils.get_model_cls", return_value=model),
            patch.object(connector, "open_backend", return_value=backend),
        ):
            worker.register_kv_caches({attention.layer_names[0]: attn, name: (state, verification)})
        self.assertCountEqual(
            [call.args for call in backend.register_buffer.call_args_list],
            [(attn.data_ptr(), attn.nbytes), (state.data_ptr(), state.nbytes)],
        )

    def test_reset_whole_mooncake_waits_for_all_writers_even_when_lookup_is_disabled(self):
        cache = make_cache()
        scheduler = connector.AscendStoreRewriteConnector(
            engine_config(tp=2, enable_lookup=False), KVConnectorRole.SCHEDULER, cache
        )
        self.addCleanup(scheduler.shutdown)
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(1)
        scheduler.bind_kv_cache_manager(
            Mock(block_pool=pool, coordinator=Mock(single_type_managers=[Mock(block_pool=pool)]))
        )
        request = SimpleNamespace(
            request_id="r",
            num_tokens=8,
            num_prompt_tokens=8,
            num_computed_tokens=0,
            shared_prefix_boundary=0,
            block_hashes=[b"a"],
        )
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 0)
        step = SchedulerOutput.make_empty()
        step.num_scheduled_tokens = {"r": 8}
        step.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: ([pages[0].block_id],), {})
        (plan,) = scheduler.build_connector_meta(step).requests
        done = KVConnectorOutput(kv_connector_worker_meta=WorkerReport({plan.store_event_id: 1}))
        sdk = Mock()
        sdk.remove_all.side_effect = [3, -1]
        with patch.object(connector, "open_backend", return_value=MooncakeBackend(sdk)) as factory:
            scheduler.update_connector_output(done)
            self.assertFalse(scheduler.reset_cache())
            factory.assert_not_called()
            scheduler.update_connector_output(done)
            self.assertTrue(scheduler.reset_cache())
            self.assertFalse(scheduler.reset_cache())
            self.assertEqual(factory.call_args.kwargs, {"metadata_only": True})
            sdk.remove_all.assert_called_with(force=True)

    def test_reset_after_abandoned_async_receive_requires_free_blocks(self):
        config, cache = engine_config(load_async=True), make_cache()
        scheduler = connector.AscendStoreRewriteConnector(config, KVConnectorRole.SCHEDULER, cache)
        self.addCleanup(scheduler.shutdown)
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(1)
        scheduler.bind_kv_cache_manager(Mock(block_pool=pool, coordinator=Mock(single_type_managers=[Mock()])))
        sdk = Mock()
        sdk.batch_is_exist.return_value = [1]
        sdk.remove_all.return_value = 1
        request = SimpleNamespace(request_id="r", num_tokens=9, skip_reading_external_kv=False, block_hashes=[b"a"])
        with patch.object(connector, "open_backend", return_value=MooncakeBackend(sdk)):
            scheduler.set_xfer_handshake_metadata_pp_aware({(0, 0): connector.LookupTemplates({0: (("k", ""),)})})
            self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (8, True))
            scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 8)
            self.assertFalse(scheduler.reset_cache())
            sdk.remove_all.assert_not_called()
            pool.free_blocks(pages)
            self.assertTrue(scheduler.reset_cache())
            self.assertFalse(scheduler.has_pending_push_work())

    def test_reset_is_only_available_on_whole_mooncake_scheduler(self):
        cases: tuple[tuple[KVConnectorRole, dict[str, str | bool], bool | None], ...] = (
            (KVConnectorRole.WORKER, {}, None),
            (KVConnectorRole.SCHEDULER, {"backend": "memcache"}, None),
            (KVConnectorRole.SCHEDULER, {"use_layerwise": True}, False),
        )
        with patch.object(connector, "open_backend") as factory:
            for role, extra, result in cases:
                with self.subTest(role=role, extra=extra):
                    pool = connector.AscendStoreRewriteConnector(engine_config(**extra), role, make_cache())
                    self.assertIs(pool.reset_cache(), result)
            factory.assert_not_called()

    def test_short_store_uses_full_hash_and_the_computed_bytes_of_both_views(self):
        config, cache = engine_config(discard_partial_chunks=False), make_cache()
        sdk = Mock()
        sdk.batch_is_exist.return_value = [0, 0]
        sdk.batch_put_from_multi_buffers.return_value = [0, 0]
        backend = MooncakeBackend(sdk)
        writer = connector.AscendStoreRewriteConnector(config, KVConnectorRole.WORKER, cache)
        scheduler = connector.AscendStoreRewriteConnector(config, KVConnectorRole.SCHEDULER, cache)
        self.addCleanup(writer.shutdown)
        self.addCleanup(scheduler.shutdown)
        name = cache.kv_cache_groups[0].layer_names[0]
        views = tuple(torch.empty((cache.num_blocks, 8, 1, 16), dtype=torch.float16) for _ in range(2))
        with patch.object(connector, "open_backend", return_value=backend), patch.object(backend, "register_buffer"):
            writer.register_kv_caches({name: views})
        self.patches.enter_context(patch.object(backend, "unregister_buffer"))
        prefix, suffix = writer.get_handshake_metadata().groups[0][0]
        pool = BlockPool(16, True, 8)
        pages = pool.get_new_blocks(2)
        scheduler.bind_kv_cache_manager(Mock(coordinator=Mock(single_type_managers=[Mock(block_pool=pool)])))
        request = SimpleNamespace(
            request_id="r",
            num_tokens=19,
            num_prompt_tokens=19,
            num_computed_tokens=0,
            shared_prefix_boundary=0,
            block_hashes=[b"a", b"b"],
        )
        scheduler.update_state_after_alloc(request, KVCacheBlocks((pages,)), 0)
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = {"r": 11}
        output.kv_connector_block_state = KVConnectorBlockState({"r"}, lambda _: ([p.block_id for p in pages],), {})
        writer.bind_connector_metadata(scheduler.build_connector_meta(output))
        writer.wait_for_save()
        writer.drain_queued_saves()
        keys = [prefix + h.hex() + suffix for h in request.block_hashes]
        addresses = [[v[p.block_id].data_ptr() for v in views] for p in pages]
        sdk.batch_put_from_multi_buffers.assert_called_once_with(keys, addresses, [[256, 256], [96, 96]])
