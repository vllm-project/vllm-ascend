# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash pool lifecycle with real cache specs and CPU payloads."""

import ctypes
import queue
import threading
import unittest
from copy import copy
from dataclasses import replace
from itertools import product
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from tests.ut.distributed.ascend_store.test_mooncake_hybrid import MemoryRangeStore
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker, start_patch
from tests.ut.models.test_glm5next_cache_config import make_config, make_specs
from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_dcp_pool_storage_formats,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec, AscendIndexerKPoolTailSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import create_kv_pool_scheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import _cp_layout_namespace
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    StoreLookupResult,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.models.glm5next.cache_config import (
    get_glm5_next_kv_cache_config,
    get_glm5_next_kv_cache_groups,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers


def make_glm53_plan(layer_offset=0, *, use_recoverssm=False, dcp_size=1):
    register_all_kvcache_specs(None)
    specs = {}
    for name, spec in make_specs(pool=4).items():
        parts = name.split(".")
        parts[2] = str(int(parts[2]) + layer_offset)
        if name.endswith(".indexer.k_cache"):
            spec = AscendIndexerKPoolSpec(
                block_size=spec.block_size,
                num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size,
                dtype=spec.dtype,
                model_version=spec.model_version,
                tokens_per_state=4,
                indexes_kv_by_block_stride=True,
            )
        if isinstance(spec, MambaSpec):
            spec = replace(spec, mamba_cache_mode="align", mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
            if use_recoverssm:
                spec = replace(
                    spec,
                    shapes=(*spec.shapes, (1, 6, 16), (1, 6, 32)),
                    dtypes=(*spec.dtypes, torch.float32, torch.bfloat16),
                )
        specs[".".join(parts)] = spec
    config = make_config()
    config.parallel_config.decode_context_parallel_size = dcp_size
    # Round-trip fixtures persist every recurrent checkpoint, not sparse tails.
    config.cache_config.prefix_cache_retention_interval = None
    groups = get_glm5_next_kv_cache_groups(config, specs)
    return get_glm5_next_kv_cache_config(config, groups, num_blocks=32)


def make_glm53_caches(plan):
    # Match the unified runner's single 2 MiB-aligned backing and shared-slot offsets.
    storage = {}
    alignment = 2 * 1024 * 1024
    backing_size = plan.kv_cache_tensors[0].size
    buffer = np.zeros(backing_size + alignment, dtype=np.uint8)
    aligned_offset = -buffer.ctypes.data % alignment
    backing = torch.from_numpy(buffer[aligned_offset : aligned_offset + backing_size])
    for tensor in plan.kv_cache_tensors:
        slot_bytes = plan.num_blocks * tensor.block_stride
        for layer_idx, name in enumerate(get_kv_cache_tensor_layers(tensor)):
            start = tensor.offset + layer_idx * tensor.layer_stride
            storage[name] = backing[start : start + slot_bytes]
    caches = {}
    for group in plan.kv_cache_groups:
        specs = group.kv_cache_spec
        specs = (
            specs.kv_cache_specs
            if isinstance(specs, UniformTypeKVCacheSpecs)
            else dict.fromkeys(group.layer_names, specs)
        )
        for name, spec in specs.items():
            raw = storage[name]
            if isinstance(spec, MambaSpec):
                views = []
                offset = 0
                for shape, dtype in zip(spec.shapes, spec.dtypes):
                    view = raw[offset:].view(dtype)
                    strides = torch.empty(shape).stride()
                    views.append(
                        view.as_strided(
                            (plan.num_blocks, *shape), (spec.page_size_bytes // view.element_size(), *strides)
                        )
                    )
                    offset += views[-1][0].numel() * view.element_size()
                caches[name] = tuple(views)
            else:
                if isinstance(spec, AscendIndexerKPoolTailSpec):
                    shape = (2, 4, 128)
                elif "k_cache" in name:
                    shape = (spec.num_states, 1, 128)
                else:
                    shape = (512, 1, 512)
                view = raw.view(spec.dtype)
                strides = torch.empty(shape).stride()
                view = view.as_strided(
                    (plan.num_blocks, *shape), (spec.page_size_bytes // view.element_size(), *strides)
                )
                caches[name] = (view,)
    return caches


class TestGLM53Store(unittest.TestCase):
    def test_sharded_kpool_exposes_full_page_checkpoints_to_scheduler(self):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

        config = make_config()
        config.parallel_config.decode_context_parallel_size = 4
        groups = make_glm53_plan(dcp_size=4).kv_cache_groups
        native = [KVCacheGroup(g.kv_cache_specs, g.manager_config, g.block_size, g.dcp_sharded) for g in groups]
        builder = AscendKVCacheConfigBuilder()
        for view in (groups, native):
            worker = builder.get_kv_cache_config_from_groups(config, view, num_blocks=32)
            self.assertIn("requires_full_dcp_page_checkpoints", worker.scheduler_metadata_fields)
            self.assertTrue(worker.requires_full_dcp_page_checkpoints)

        # A regular MLA indexer with the same DCP size does not impose this constraint.
        ordinary = get_glm5_next_kv_cache_groups(config, make_specs(pool=4))
        worker = builder.get_kv_cache_config_from_groups(config, ordinary, num_blocks=32)
        self.assertNotIn("requires_full_dcp_page_checkpoints", worker.scheduler_metadata_fields)

    def test_native_cache_groups_preserve_memcache_checkpoint_namespace(self):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        plan = make_glm53_plan(dcp_size=4)
        worker = make_worker(
            self,
            kv_cache_config=plan,
            use_layerwise=True,
            use_mla=True,
            num_layers=4,
            pcp_size=4,
            dcp_size=4,
            extra_config={"backend": "memcache"},
        )
        native = copy(plan)
        native.kv_cache_groups = [
            KVCacheGroup(group.kv_cache_specs, group.manager_config, group.block_size, group.dcp_sharded)
            for group in plan.kv_cache_groups
        ]
        from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

        config = SimpleNamespace(
            kv_transfer_config=worker.vllm_config.kv_transfer_config,
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, decode_context_parallel_size=4),
        )
        layers = {
            name: SimpleNamespace(spec=spec)
            for group in native.kv_cache_groups
            for name, spec in group.kv_cache_specs.items()
        }
        builder = AscendKVCacheConfigBuilder()
        with patch.object(builder, "_get_native_groups", return_value=native.kv_cache_groups):
            groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
        projected = copy(native)
        projected.kv_cache_groups = [replace(group, kv_cache_specs={}) for group in groups]
        expected = _cp_layout_namespace(worker.vllm_config, plan, worker.grouped_block_size)
        for view in (plan, native, projected):
            self.assertEqual(get_dcp_pool_storage_formats(view), ("glm-kpool-dcp-sharded",))
            self.assertEqual(_cp_layout_namespace(worker.vllm_config, view, worker.grouped_block_size), expected)

    @staticmethod
    def make_metadata(blocks, hashes, *, load=False, req_id=None):
        tokens = 512 * len(hashes)
        metadata = AscendConnectorMetadata(set())
        metadata.add_request(
            ReqMeta(
                req_id or ("load" if load else "save"),
                token_len_chunk=tokens,
                block_ids_by_group=blocks,
                block_ids_by_group_np=[np.asarray(ids) for ids in blocks],
                block_hashes=hashes,
                kv_cache_group_ids=list(range(5)),
                can_save=not load,
                load_spec=LoadSpec(0, tokens, True) if load else None,
            )
        )
        return metadata

    @staticmethod
    def fill_caches(plan, caches, source, target, rank):
        for group_id, group in enumerate(plan.kv_cache_groups):
            for name in group.layer_names:
                for cache in caches[name]:
                    cache[source[group_id]] = 10 + group_id + (rank if group_id >= 2 else 0)
                    cache[target[group_id]] = -1

    def assert_restored(self, worker, caches, source, target, masks=None):
        for group_id, group in enumerate(worker.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                for component, cache in enumerate(caches[name]):
                    if worker.use_recoverssm and group_id >= 2 and component >= 2:
                        self.assertTrue(torch.all(cache[target[group_id]] == -1))
                        continue
                    if group_id == 1:
                        self.assertTrue(torch.all(cache[target[group_id]] == -1))
                    else:
                        for index, (src, dst) in enumerate(zip(source[group_id], target[group_id])):
                            if masks is None or masks[group_id][index]:
                                torch.testing.assert_close(cache[dst], cache[src])

    @staticmethod
    def finish_layerwise_step(worker, metadata, *, load=False):
        for _ in range(4):
            worker.wait_for_layer_load()
            # Model attention opens the prefetch gate and drains its window.
            # The CPU fixture must drive that same hook, not bypass the fence.
            with attention_transfer_window():
                pass
            worker.save_kv_layer(metadata)
        thread = worker.kv_recv_thread if load else worker.kv_send_thread
        thread.request_queue.join()
        thread.raise_if_failed()

    def test_hash_geometry_and_safe_full_hit(self):
        plan = make_glm53_plan()
        for prefix_unit in (None, 128, 512):
            with self.subTest(prefix_unit=prefix_unit):
                worker = make_worker(
                    self, kv_cache_config=plan, prefix_match_unit=prefix_unit, use_mla=True, num_layers=4
                )
                start_patch(
                    self,
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
                    "MooncakeBackend.create_scheduler_client",
                )
                scheduler = KVPoolScheduler(
                    worker.vllm_config, False, make_resolved_cache_config(worker.vllm_config, plan)
                )
                self.assertEqual(worker.hash_block_size, prefix_unit or 512)
                self.assertEqual(scheduler.hash_block_size, worker.hash_block_size)
                self.assertEqual(worker.cacheable_group_ids, [0, 2, 3, 4])
                self.assertEqual(scheduler.kv_cache_group_ids, [0, 1, 2, 3, 4])
                self.assertEqual(worker.cache_transfer_granularity, 512)
                for prompt_len, expected in ((512, 0), (1024, 512), (1025, 1024)):
                    scheduler.client = MagicMock()
                    scheduler.client.closed = False
                    scheduler.client.lookup.return_value = StoreLookupResult(expected)
                    request = SimpleNamespace(
                        request_id="hit", prompt_token_ids=[1] * prompt_len, num_tokens=prompt_len, block_hashes=[]
                    )
                    self.assertEqual(
                        scheduler.get_num_new_matched_tokens(request, 0),
                        (expected, scheduler.load_async if expected else False),
                    )
                self.doCleanups()

    def test_nonlayerwise_round_trip_keeps_each_tp_state_and_private_tail(self):
        self.check_nonlayerwise_round_trip(use_recoverssm=False)

    def test_recoverssm_round_trip_restores_checkpoint_without_verification_records(self):
        self.check_nonlayerwise_round_trip(use_recoverssm=True)

    def check_nonlayerwise_round_trip(self, *, use_recoverssm):
        plan = make_glm53_plan(use_recoverssm=use_recoverssm)
        hashes = [bytes([i]) * 32 for i in (1, 2)]
        source = [[1, 2], [3], [4, 5], [6, 7], [8, 9]]
        target = [[10, 11], [12], [13, 14], [15, 16], [17, 18]]
        transfer_modes = [(1, 1, False), (1, 1, True), (2, 1, False), (2, 1, True), (1, 2, False)]
        for tp_size, pcp_size, load_async in transfer_modes:
            if use_recoverssm and load_async:
                continue
            with self.subTest(tp_size=tp_size, pcp_size=pcp_size, load_async=load_async):
                stored: dict[str, list[bytes]] = {}
                workers = []

                def put(keys, addresses, sizes, session_ids=None, *, stored=stored):
                    for key, row, lengths in zip(keys, addresses, sizes):
                        stored[key] = [ctypes.string_at(address, length) for address, length in zip(row, lengths)]
                    return [True] * len(keys)

                def get(keys, addresses, sizes, stored=stored):
                    for key, row, lengths in zip(keys, addresses, sizes):
                        for address, length, payload in zip(row, lengths, stored[key]):
                            self.assertEqual(length, len(payload))
                            ctypes.memmove(address, payload, length)
                    return [0] * len(keys)

                for worker_rank in range(tp_size * pcp_size):
                    tp_rank, pcp_rank = divmod(worker_rank, pcp_size)

                    worker = make_worker(
                        self,
                        kv_cache_config=plan,
                        use_mla=True,
                        num_layers=4,
                        tp_size=tp_size,
                        tp_rank=tp_rank,
                        pcp_size=pcp_size,
                        pcp_rank=pcp_rank,
                        extra_config={"load_async": load_async},
                        use_recoverssm=use_recoverssm,
                    )
                    caches = make_glm53_caches(plan)
                    worker.m_store.requires_exists_before_put = False
                    worker.m_store.put.side_effect = put
                    worker.m_store.get.side_effect = get
                    worker.m_store.exists.side_effect = lambda keys, stored=stored: [int(key in stored) for key in keys]
                    worker.register_kv_caches(caches)
                    if use_recoverssm:
                        for group in plan.kv_cache_groups[2:]:
                            for name in group.layer_names:
                                self.assertEqual(len(caches[name]), 4)
                                self.assertEqual(len(worker.kv_caches[name]), 2)
                    self.assertEqual(worker.kv_send_thread.block_size, [512, 4, 512, 512, 512])
                    self.assertTrue(
                        all(address > 0 for row in worker.group_kv_caches_base_addr.values() for address in row)
                    )
                    self.assertEqual(worker.group_block_len[0], [512 * 512 * 2, 128 * 128 * 2])
                    self.fill_caches(plan, caches, source, target, worker_rank)
                    metadata = self.make_metadata(source, hashes)
                    worker.wait_for_save(metadata)
                    worker.wait_for_previous_save()
                    workers.append((worker, caches))
                    self.doCleanups()

                self.assertTrue(stored)
                self.assertFalse(any("@group:1@" in key for key in stored))
                mla_keys = [key for key in stored if "@group:0@" in key]
                self.assertEqual(len(mla_keys), len(hashes))
                self.assertTrue(all("@head_or_tp_rank:0@" in key for key in mla_keys))
                for worker, caches in workers:
                    self.assertEqual(worker.lookup_scheduler(1024, hashes, list(range(5))).hit_length, 1024)
                    metadata = self.make_metadata(target, hashes, load=True)
                    worker.start_load_kv(metadata)
                    if load_async:
                        worker.kv_recv_thread.request_queue.join()
                    self.assertTrue(worker.m_store.get.called)
                    masks = worker.token_database.load_mask(hashes, 1024)
                    self.assert_restored(worker, caches, source, target, masks)
                for rank in range(workers[0][0].get_group_tp_size(4)):
                    missing = next(
                        key
                        for key in stored
                        if "@group:4@" in key and f"@head_or_tp_rank:{rank}@" in key and key.endswith(hashes[-1].hex())
                    )
                    payload = stored.pop(missing)
                    self.assertLess(workers[0][0].lookup_scheduler(1024, hashes, list(range(5))).hit_length, 1024)
                    stored[missing] = payload

    def test_recoverssm_registration_exports_each_backend_copyable_state_prefix(self):
        plan = make_glm53_plan(use_recoverssm=True)
        short_conv = MambaAttentionBackendEnum.SHORT_CONV
        gdn = MambaAttentionBackendEnum.GDN_ATTN
        copy_funcs = {
            short_conv: MambaStateCopyFuncCalculator.short_conv_state_copy_func(),
            gdn: MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func(),
        }
        # One persistent state, two states with extra records, and two states
        # whose verification records live outside the KV cache.
        for group, backend, components in zip(plan.kv_cache_groups[2:], (short_conv, gdn, gdn), (1, 5, 2)):
            spec = group.kv_cache_spec
            spec = replace(
                spec,
                mamba_type=backend,
                shapes=(*spec.shapes, (1, 6))[:components],
                dtypes=(*spec.dtypes, torch.float32)[:components],
            )
            group.kv_cache_spec = UniformTypeKVCacheSpecs(
                block_size=spec.block_size, kv_cache_specs=dict.fromkeys(group.layer_names, spec)
            )
        caches = make_glm53_caches(plan)
        worker = make_worker(
            self, kv_cache_config=plan, use_mla=True, num_layers=4, use_recoverssm=True, mamba_copy_funcs=copy_funcs
        )
        worker.register_kv_caches(caches)
        for group_id, expected_count in enumerate((1, 2, 2), start=2):
            self.assertEqual(len(worker.group_block_len[group_id]), expected_count)
            for name in plan.kv_cache_groups[group_id].layer_names:
                self.assertEqual(len(worker.kv_caches[name]), expected_count)
                for exported, original in zip(worker.kv_caches[name], caches[name]):
                    self.assertIs(exported, original)

    def test_memcache_layerwise_round_trip_keeps_each_tp_state(self):
        self.check_layerwise_round_trip()

    def test_memcache_layerwise_round_trip_keeps_pcp_dcp_attention_shards(self):
        for tp_size, pcp_size in ((1, 4), (2, 2)):
            with self.subTest(tp_size=tp_size, pcp_size=pcp_size):
                self.check_layerwise_round_trip(tp_size=tp_size, pcp_size=pcp_size, pp_size=1, dcp_size=pcp_size)

    def test_layerwise_recoverssm_restores_model_state_shards(self):
        for backend, tp_size, pcp_size in (("memcache", 2, 1), ("memcache", 1, 2), ("mooncake", 1, 2)):
            with self.subTest(backend=backend, tp_size=tp_size, pcp_size=pcp_size):
                self.check_layerwise_round_trip(
                    backend=backend,
                    tp_size=tp_size,
                    pcp_size=pcp_size,
                    pp_size=1,
                    use_recoverssm=True,
                )

    def check_layerwise_round_trip(
        self,
        *,
        backend="memcache",
        tp_size=2,
        pcp_size=1,
        pp_size=2,
        dcp_size=1,
        use_recoverssm=False,
    ):
        hashes = [bytes([i + 1]) * 32 for i in range(dcp_size)]
        block_hash = hashes[-1]
        tokens = len(hashes) * 512
        buffers: dict[str, Any] = {}
        range_store = MemoryRangeStore()
        readable = range_store.complete if backend == "mooncake" else set()

        def alloc(keys, sizes, ttl, session_ids=None):
            for key, size in zip(keys, sizes):
                self.assertNotIn(key, buffers)
                buffers[key] = ctypes.create_string_buffer(size)
            return [ctypes.addressof(buffers[key]) for key in keys]

        def infos(keys, **kwargs):
            return [
                SimpleNamespace(
                    size=lambda key=key: int(key in readable),
                    gva_list=lambda key=key: [ctypes.addressof(buffers[key])],
                )
                for key in keys
            ]

        def finish(keys, results):
            self.assertEqual(results, [0] * len(keys))
            readable.update(keys)
            return results

        def copy(gvas, addresses, sizes, direction):
            for gva, address, size in zip(gvas, addresses, sizes):
                self.assertTrue(
                    any(
                        ctypes.addressof(buf) <= gva and gva + size <= ctypes.addressof(buf) + len(buf)
                        for buf in buffers.values()
                    )
                )
                dst, src = (gva, address) if direction == 0 else (address, gva)
                ctypes.memmove(int(dst), int(src), int(size))
            return 0

        block_ids = iter(range(1, 32))
        block_counts = (1, 1, dcp_size, dcp_size, dcp_size)
        source = [[next(block_ids) for _ in range(count)] for count in block_counts]
        target = [[next(block_ids) for _ in range(count)] for count in block_counts]
        workers = []
        for pp_rank, pcp_rank, rank in product(range(pp_size), range(pcp_size), range(tp_size)):
            plan = make_glm53_plan(layer_offset=4 * pp_rank, use_recoverssm=use_recoverssm, dcp_size=dcp_size)
            worker = make_worker(
                self,
                kv_cache_config=plan,
                use_layerwise=True,
                use_mla=True,
                num_layers=4,
                tp_size=tp_size,
                pcp_size=pcp_size,
                pcp_rank=pcp_rank,
                tp_rank=rank,
                dcp_size=dcp_size,
                dcp_rank=(rank * pcp_size + pcp_rank) % dcp_size,
                pp_size=pp_size,
                pp_rank=pp_rank,
                layer_offset=4 * pp_rank,
                extra_config={"backend": backend},
                use_recoverssm=use_recoverssm,
            )
            if backend == "mooncake":
                worker.m_store = range_store
            else:
                worker.m_store.batch_alloc.side_effect = alloc
                worker.m_store.batch_is_exist.side_effect = lambda keys: [int(key in readable) for key in keys]
                worker.m_store.batch_get_key_info.side_effect = infos
                worker.m_store.batch_write_finish.side_effect = finish
                worker.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)
                worker.m_store.store.batch_copy.side_effect = copy
            caches = make_glm53_caches(plan)
            worker.register_kv_caches(caches)
            self.assertEqual(worker.grouped_block_size, [tokens, 4, 512, 512, 512])
            state_rank = rank * pcp_size + pcp_rank
            self.fill_caches(plan, caches, source, target, state_rank)
            if dcp_size > 1:
                for name in plan.kv_cache_groups[0].layer_names:
                    if name.endswith(".attn"):
                        caches[name][0][source[0]] = 40 + worker.dcp_rank
            metadata = self.make_metadata(source, hashes)
            metadata.requests[0].is_last_chunk = True
            # Layerwise state is prepared when metadata is bound (#17487);
            # start_load_kv is a no-op for layerwise workers.
            worker.prepare_layerwise_step(metadata)
            self.finish_layerwise_step(worker, metadata)
            workers.append((worker, caches))
            self.doCleanups()

        state_shards = tp_size * pcp_size
        attention_shards = state_shards if dcp_size > 1 else 1
        self.assertEqual(len(readable), pp_size * (attention_shards + 3 * state_shards * len(hashes)))
        backend_class = worker.layerwise_backend
        start_patch(self, f"{backend_class.__module__}.{backend_class.__name__}.create_scheduler_client")
        # The scheduler builds its coordinator from vllm_config, which
        # make_worker pins to retention 0 (semantic checkpoints only); this
        # round-trip persists every block, so look it up densely.
        workers[0][0].vllm_config.cache_config.prefix_cache_retention_interval = None
        scheduler = create_kv_pool_scheduler(
            workers[0][0].vllm_config,
            True,
            make_resolved_cache_config(workers[0][0].vllm_config, workers[0][0].kv_cache_config),
        )
        scheduler.store_scheduler.batch_is_readable.side_effect = lambda keys: [key in readable for key in keys]
        hit_request = SimpleNamespace(
            request_id="hit", prompt_token_ids=[1] * (tokens + 1), num_tokens=tokens + 1, block_hashes=hashes
        )
        for group_id in (0, 2, 3, 4):
            expected = set(scheduler._make_layerwise_hit_check_keys(group_id, block_hash.hex()))
            self.assertFalse(expected - readable, (group_id, sorted(expected - readable)))
        self.assertEqual(scheduler.get_num_new_matched_tokens(hit_request, 0), (tokens, False))
        self.assertEqual(len(scheduler._make_layerwise_hit_check_keys(2, block_hash.hex())), pp_size * state_shards)

        for worker, caches in workers:
            metadata = self.make_metadata(target, hashes, load=True)
            metadata.requests[0].is_last_chunk = True
            worker.prepare_layerwise_step(metadata)
            self.finish_layerwise_step(worker, metadata, load=True)
            # Replay needs each attention page and the last KDA checkpoint.
            # Earlier state pages belong to shorter prefix boundaries.
            checkpoint_mask = [False] * (dcp_size - 1) + [True]
            masks = [[True], [False], checkpoint_mask, checkpoint_mask, checkpoint_mask]
            self.assert_restored(worker, caches, source, target, masks=masks)
            for group_id, group in enumerate(worker.kv_cache_config.kv_cache_groups[2:], start=2):
                for name in group.layer_names:
                    for cache in caches[name]:
                        self.assertTrue(torch.all(cache[target[group_id][:-1]] == -1))
        for group in (0, 4):
            for key in scheduler._make_layerwise_hit_check_keys(group, block_hash.hex()):
                readable.remove(key)
                hit_request.request_id = "missing"
                self.assertEqual(scheduler.get_num_new_matched_tokens(hit_request, 0), (0, False))
                readable.add(key)
        self.doCleanups()

    def test_mooncake_layerwise_excludes_private_tail(self):
        plan = make_glm53_plan()
        worker = make_worker(self, kv_cache_config=plan, use_layerwise=True, use_mla=True, num_layers=4)
        start_patch(
            self,
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
            "MooncakeBackend.create_scheduler_client",
        )
        scheduler = create_kv_pool_scheduler(
            worker.vllm_config, True, make_resolved_cache_config(worker.vllm_config, plan)
        )
        self.assertTrue(worker.use_block_key_layerwise)
        self.assertTrue(scheduler.use_block_key_layerwise)
        self.assertEqual(worker.cacheable_group_ids, [0, 2, 3, 4])
        self.assertEqual(scheduler.cacheable_group_ids, worker.cacheable_group_ids)
        worker.register_kv_caches(make_glm53_caches(plan))
        for layer in range(worker.num_layers):
            for group_id, _ in worker._groups_for_layerwise_transfer(layer):
                self.assertIn(group_id, worker.cacheable_group_ids)

    def test_empty_final_layer_waits_for_pending_save_before_reusing_events(self):
        pending: queue.Queue[str] = queue.Queue()
        pending.put("earlier-layer-save")
        entered = threading.Event()
        finished = threading.Event()
        errors = []
        events = [threading.Event(), threading.Event()]
        worker = SimpleNamespace(
            use_block_key_layerwise=False,
            block_key_hybrid=False,
            _attention_saved_layers=set(),
            num_layers=2,
            pp_size=1,
            current_layer=1,
            sync_save_events=[MagicMock(), MagicMock()],
            layer_save_finished_events=events,
            layer_save_tasks=[[], []],
            prefetch_layer_map={},
            kv_send_thread=SimpleNamespace(request_queue=pending, raise_if_failed=MagicMock()),
        )
        worker.layerwise_backend = MagicMock()
        worker._get_num_local_layers = MethodType(LayerwiseKVPoolWorker._get_num_local_layers, worker)
        worker._drain_attention_transfers = MethodType(LayerwiseKVPoolWorker._drain_attention_transfers, worker)
        worker._submit_layer_save = MethodType(LayerwiseKVPoolWorker._submit_layer_save, worker)
        worker._wait_for_final_layer_save = MethodType(LayerwiseKVPoolWorker._wait_for_final_layer_save, worker)
        LayerwiseKVPoolWorker.save_kv_layer(worker, AscendConnectorMetadata(set()))
        self.assertEqual(worker._attention_saved_layers, {1})
        self.assertTrue(events[1].is_set())
        worker.kv_send_thread.raise_if_failed.side_effect = entered.set

        def save():
            try:
                LayerwiseKVPoolWorker.wait_for_previous_save(worker)
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        caller = threading.Thread(target=save, daemon=True)
        caller.start()
        try:
            self.assertTrue(entered.wait(timeout=2))
            self.assertFalse(finished.wait(timeout=0.1))
        finally:
            events[0].set()
            pending.task_done()
            caller.join(timeout=2)
        self.assertFalse(caller.is_alive())
        self.assertEqual(errors, [])
        self.assertFalse(any(event.is_set() for event in events))
        self.assertFalse(worker._attention_saved_layers)
        self.assertEqual(worker.current_layer, 2)

    def test_empty_final_layer_propagates_pending_transfer_failure(self):
        pending: queue.Queue[str] = queue.Queue()
        pending.put("failed-save")
        worker = SimpleNamespace(
            use_block_key_layerwise=False,
            block_key_hybrid=False,
            _attention_saved_layers=set(),
            num_layers=1,
            pp_size=1,
            current_layer=0,
            sync_save_events=[MagicMock()],
            layer_save_finished_events=[threading.Event()],
            layer_save_tasks=[[]],
            prefetch_layer_map={},
            kv_send_thread=SimpleNamespace(
                request_queue=pending,
                raise_if_failed=MagicMock(side_effect=[None, RuntimeError("save failed")]),
            ),
        )
        worker.layerwise_backend = MagicMock()
        worker._get_num_local_layers = MethodType(LayerwiseKVPoolWorker._get_num_local_layers, worker)
        worker._drain_attention_transfers = MethodType(LayerwiseKVPoolWorker._drain_attention_transfers, worker)
        worker._submit_layer_save = MethodType(LayerwiseKVPoolWorker._submit_layer_save, worker)
        worker._wait_for_final_layer_save = MethodType(LayerwiseKVPoolWorker._wait_for_final_layer_save, worker)
        LayerwiseKVPoolWorker.save_kv_layer(worker, AscendConnectorMetadata(set()))
        with self.assertRaisesRegex(RuntimeError, "save failed"):
            LayerwiseKVPoolWorker.wait_for_previous_save(worker)
        self.assertEqual(worker._attention_saved_layers, {0})

    def test_null_kda_slots_never_publish_readable_keys(self):
        plan = make_glm53_plan()
        hashes = [bytes([i]) * 32 for i in (1, 2, 3)]
        blocks = [[1, 2, 3], [4], [0, 5, 0], [6, 0, 0], [0, 0, 7]]
        # The attention group keeps all three hashes. Each KDA group has one live slot.
        expected_indices = {0: [0, 1, 2], 2: [1], 3: [0], 4: [2]}
        for backend, layerwise in product(("memcache", "mooncake"), (True, False)):
            with self.subTest(backend=backend, layerwise=layerwise):
                worker = make_worker(
                    self,
                    kv_cache_config=plan,
                    use_layerwise=layerwise,
                    use_mla=True,
                    num_layers=4,
                    extra_config={"backend": backend},
                )
                if layerwise and backend == "mooncake":
                    worker.m_store = MemoryRangeStore()
                elif layerwise:
                    worker.m_store.batch_alloc.side_effect = lambda keys, sizes, ttl, session_ids=None: [
                        100000 + i * 4096 for i in range(len(keys))
                    ]
                    worker.m_store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
                else:
                    worker.m_store.exists.side_effect = lambda keys: [0] * len(keys)
                    worker.m_store.put.return_value = True
                worker.register_kv_caches(make_glm53_caches(plan))
                metadata = self.make_metadata(blocks, hashes, req_id="null-kda-slots")
                if layerwise:
                    worker.prepare_layerwise_step(metadata)
                    keys = worker.m_store.objects if backend == "mooncake" else metadata.requests[0].transfer.save_keys
                    transfer_blocks = {
                        task.group_id: task.shared_block_data.block_ids_arr.tolist()
                        for tasks in worker.layer_save_tasks
                        for task in tasks
                        if task.shared_block_data is not None
                    }
                    self.assertEqual(transfer_blocks, {0: [1, 2, 3], 2: [5], 3: [6], 4: [7]})
                else:
                    worker.wait_for_save(metadata)
                    worker.wait_for_previous_save()
                    keys = [key for call in worker.m_store.put.call_args_list for key in call.args[0]]

                expected_keys = [
                    worker._make_layerwise_full_key(group, hashes[index].hex())
                    if layerwise
                    else worker.token_database._make_key_by_hash(hashes[index].hex(), group).to_string()
                    for group, indices in expected_indices.items()
                    for index in indices
                ]
                self.assertCountEqual(keys, expected_keys)
                self.doCleanups()
