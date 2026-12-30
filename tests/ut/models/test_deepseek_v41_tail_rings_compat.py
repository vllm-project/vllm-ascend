# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU compatibility checks for tail-ring compact_circular_kv layouts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import tests.ut.conftest  # noqa: F401
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.deepseek_v41_utils import allocate_cache_views
from tests.ut.kvpp_utils import make_layer_cache_configs
from tests.ut.models.test_deepseek_v41_tail_rings import A5_PACKED, build_specs, make_runtime
from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.core.kv_cache_interface import get_shared_backing_layers, is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import infer_cacheable_group_ids
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import ChunkedTokenDatabase
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import (
    PreemptOffloadScheduler,
)
from vllm_ascend.models.deepseek_v41 import cache_config as v41_cache

NUM_BLOCKS = 6
BLOCK_ID = 2
GUARD_BYTE = 0xFF


def make_pool_layout(compact):
    runtime = make_runtime({"compact_circular_kv": compact})
    specs = build_specs()
    groups = v41_cache.group_layer_configs(make_layer_cache_configs(specs), vllm_config=runtime)
    config = v41_cache.get_deepseek_v41_kv_cache_config(runtime, groups, NUM_BLOCKS)
    raw, caches = allocate_cache_views(config)
    backing = raw[0].view(torch.uint8)
    backing.fill_(GUARD_BYTE)
    return runtime, groups, config, caches, backing


def fill_group_payload(backing, caches, group):
    """Write deterministic logical data for one group's layers only.

    Distinct groups use distinct block IDs in a real pool, so filling every
    layer at once would make slot aliases overwrite each other artificially.
    """
    backing.fill_(GUARD_BYTE)
    all_names = sorted(caches)
    for name in group.layer_names:
        cache = caches[name]
        tensors = cache if isinstance(cache, tuple) else (cache,)
        index = all_names.index(name)
        for tensor in tensors:
            if tensor.numel() == 0:
                continue
            pattern = ((torch.arange(tensor.numel(), dtype=torch.int64) + 17 * (index + 1)) % 251).to(tensor.dtype)
            tensor.copy_(pattern.reshape(tensor.shape))


def make_database(config, caches):
    worker = object.__new__(KVPoolWorker)
    worker.kv_cache_config = config
    worker.kv_caches = caches
    worker.num_blocks = NUM_BLOCKS
    worker.num_kv_cache_groups = len(config.kv_cache_groups)
    worker.use_kvpp = False
    worker.use_layerwise = False
    worker.use_hybrid = True
    worker.physical_layer_to_group_layers = {}
    worker._global_to_local_layer = {}
    worker._transfer_layout = None
    worker._extra_config = {"discard_partial_chunks": False}
    worker.tp_mismatch = False
    worker.dcp_size = 1
    worker.grouped_block_size = [group.block_size for group in config.kv_cache_groups]
    worker.cache_transfer_granularity = 128
    worker.group_uses_align_state = [False] * worker.num_kv_cache_groups
    worker.hf_config = SimpleNamespace(num_hidden_layers=40)
    worker.num_layers = 43
    worker.group_kv_caches_base_addr = {}
    worker.group_block_len = {}
    worker.group_block_stride = {}
    worker.group_layer_cache_entry_offsets = {}
    worker.group_cache_entry_segments = {}
    worker.group_num_layers = {}
    for group_id, group in enumerate(config.kv_cache_groups):
        worker._infer_cache_group_metadata(group_id, list(group.layer_names))
    metadata = [
        KeyMetadata("org/v41", 0, 0, 0, group_id, "kv", "default") for group_id in range(worker.num_kv_cache_groups)
    ]
    database = ChunkedTokenDatabase(metadata, worker.grouped_block_size, None, hash_block_size=128)
    database.set_group_buffers(
        worker.group_kv_caches_base_addr,
        worker.group_block_len,
        worker.group_block_stride,
        cache_role="kv",
        group_cache_families={i: "default" for i in range(worker.num_kv_cache_groups)},
        group_num_layers=worker.group_num_layers,
        group_layer_cache_entry_offsets=worker.group_layer_cache_entry_offsets,
        group_cache_entry_segments=worker.group_cache_entry_segments,
    )
    return worker, database


def group_payload(database, group, group_id, backing, caches):
    fill_group_payload(backing, caches, group)
    addresses, sizes, _ = database.prepare_value(0, group.block_size, [BLOCK_ID], kv_cache_group_id=group_id)
    data = memoryview(backing.numpy()).cast("B")
    chunks = []
    for address, size in zip(addresses, sizes, strict=True):
        start = address - backing.data_ptr()
        if start < 0 or size <= 0 or start + size > len(data):
            raise AssertionError("KV transfer range exceeds the backing buffer")
        chunks.append(data[start : start + size])
    payload = b"".join(chunks)
    return payload, addresses, sizes


def make_backend_runtime(runtime, extra_config):
    runtime.additional_config = dict(extra_config)
    runtime.model_config.model = "org/v41"
    runtime.model_config.revision = None
    runtime.model_config.code_revision = None
    runtime.model_config.use_mla = True
    runtime.model_config.get_total_num_kv_heads = lambda: 1
    runtime.model_config.get_total_num_hidden_layers = lambda: 40
    runtime.model_config.get_layers_start_end_indices = lambda p: (0, 40)
    runtime.cache_config.enable_prefix_caching = False
    runtime.cache_config.cache_dtype = "auto"
    runtime.cache_config.prefix_match_unit = None
    runtime.cache_config.mamba_block_size = None
    runtime.load_config = None
    runtime.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={})
    runtime.parallel_config.rank = 0
    runtime.parallel_config.cp_kv_cache_interleave_size = 128
    return runtime


class TestDeepseekV41TailRingsCompatibility(unittest.TestCase):
    @patch(A5_PACKED, lambda: True)
    def test_pool_keys_and_unpadded_payload_bytes(self):
        base_runtime, base_groups, base_config, base_caches, base_backing = make_pool_layout(False)
        comp_runtime, comp_groups, comp_config, comp_caches, comp_backing = make_pool_layout(True)
        self.assertEqual(base_config.kv_cache_tensors[0].size // NUM_BLOCKS, 460800)
        self.assertEqual(comp_config.kv_cache_tensors[0].size // NUM_BLOCKS, 333824)

        base_worker, base_db = make_database(base_config, base_caches)
        comp_worker, comp_db = make_database(comp_config, comp_caches)
        cacheable_ids = infer_cacheable_group_ids(comp_groups)
        self.assertEqual(cacheable_ids, [0, *range(2, 13)])
        self.assertEqual(infer_cacheable_group_ids(base_groups), cacheable_ids)
        self.assertTrue({1, 13, 14}.isdisjoint(comp_config.prefix_cacheable_group_ids))
        base_keys = [base_db._make_key_by_hash("hash", group_id) for group_id in cacheable_ids]
        comp_keys = [comp_db._make_key_by_hash("hash", group_id) for group_id in cacheable_ids]
        self.assertEqual(comp_keys, base_keys)
        self.assertEqual([key.key_metadata.kv_cache_group_id for key in comp_keys], cacheable_ids)

        base_payloads = {}
        for group_id, group in enumerate(base_groups):
            payload, _, sizes = group_payload(base_db, group, group_id, base_backing, base_caches)
            base_payloads[group_id] = payload
            self.assertNotIn(bytes([GUARD_BYTE]), payload)
            self.assertEqual(sum(sizes), len(payload))
        self.assertEqual(len(base_payloads[1]), 3 * 131072)

        comp_payloads = {}
        for group_id, group in enumerate(comp_groups):
            payload, _, sizes = group_payload(comp_db, group, group_id, comp_backing, comp_caches)
            comp_payloads[group_id] = payload
            self.assertNotIn(bytes([GUARD_BYTE]), payload)
            self.assertEqual(sum(sizes), len(payload))

        # Unchanged groups keep both the same key and exact logical payload,
        # even where slot1/2 block strides change from 131072 to 67584 bytes.
        for group_id in (0, *range(2, 13)):
            with self.subTest(group_id=group_id):
                self.assertEqual(comp_payloads[group_id], base_payloads[group_id])
        self.assertIn(67584, comp_worker.group_block_stride[2])
        self.assertIn(131072, base_worker.group_block_stride[2])

        # Rings are non-cacheable and skipped by store paths. Their physical
        # partition moves from group 1 to tail groups 13/14 without changing
        # the bytes of any cacheable group.
        self.assertEqual(len(comp_payloads[1]), 131072)
        self.assertEqual(comp_payloads[1], base_payloads[1][:131072])
        self.assertEqual(comp_payloads[13], base_payloads[1][131072 : 2 * 131072])
        self.assertEqual(comp_payloads[14], base_payloads[1][2 * 131072 :])
        self.assertEqual(comp_worker.group_block_len[1], [131072])
        self.assertEqual(comp_worker.group_block_len[13], [131072])
        self.assertEqual(comp_worker.group_block_len[14], [131072])

    @patch(A5_PACKED, lambda: True)
    def test_layerwise_backend_key_namespaces(self):
        base_runtime, base_groups, base_config, _, _ = make_pool_layout(False)
        comp_runtime, comp_groups, comp_config, _, _ = make_pool_layout(True)
        base_runtime = make_backend_runtime(base_runtime, {})
        comp_runtime = make_backend_runtime(comp_runtime, {"compact_circular_kv": True})
        common = dict(model_name="org/v41", use_hybrid=True)

        mem_base = MemcacheBackend.bind_layerwise_keys(
            vllm_config=base_runtime,
            kv_cache_config=base_config,
            grouped_block_size=[group.block_size for group in base_groups],
            **common,
        )
        mem_comp = MemcacheBackend.bind_layerwise_keys(
            vllm_config=comp_runtime,
            kv_cache_config=comp_config,
            grouped_block_size=[group.block_size for group in comp_groups],
            **common,
        )
        cacheable_ids = infer_cacheable_group_ids(comp_groups)
        self.assertEqual(infer_cacheable_group_ids(base_groups), cacheable_ids)
        base_mem_keys = [mem_base.make_full_key(group_id, "hash", 0, 0) for group_id in cacheable_ids]
        comp_mem_keys = [mem_comp.make_full_key(group_id, "hash", 0, 0) for group_id in cacheable_ids]
        self.assertEqual(comp_mem_keys, base_mem_keys)

        moon_base = MooncakeBackend.bind_layerwise_keys(
            vllm_config=base_runtime,
            kv_cache_config=base_config,
            grouped_block_size=[group.block_size for group in base_groups],
            **common,
        )
        moon_comp = MooncakeBackend.bind_layerwise_keys(
            vllm_config=comp_runtime,
            kv_cache_config=comp_config,
            grouped_block_size=[group.block_size for group in comp_groups],
            **common,
        )
        base_moon_keys = [moon_base.make_full_key(group_id, "hash", 0, 0) for group_id in range(len(base_groups))]
        comp_moon_keys = [moon_comp.make_full_key(group_id, "hash", 0, 0) for group_id in range(len(comp_groups))]
        self.assertTrue(all("mooncake_hybrid_v1:" in key for key in base_moon_keys))
        self.assertEqual(len(set(base_moon_keys)), len(base_moon_keys))
        self.assertEqual(len(set(comp_moon_keys)), len(comp_moon_keys))
        self.assertTrue(set(base_moon_keys).isdisjoint(comp_moon_keys))

    @patch(A5_PACKED, lambda: True)
    def test_tail_rings_keep_core_group_metadata_roles(self):
        from vllm_ascend.core.kv_cache_config_builder import (
            AscendKVCacheConfigBuilder,
            _attach_transfer_and_speculation_metadata,
        )

        runtime = make_runtime({"compact_circular_kv": True})
        runtime.speculative_config = SimpleNamespace(method="dspark")
        specs = build_specs()
        draft_names = [name for name in specs if name.startswith("mtp.")]
        groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(
            runtime, make_layer_cache_configs(specs, draft_names=draft_names)
        )
        self.assertEqual(len(groups), 15)
        self.assertEqual(groups[-1].layer_names, ["model.layers.14.self_attn.compressor.state_cache"])
        self.assertEqual(dict(get_shared_backing_layers(groups)), {})

        config = v41_cache.get_deepseek_v41_kv_cache_config(runtime, groups, NUM_BLOCKS)
        config.kv_cache_groups = groups
        config = _attach_transfer_and_speculation_metadata(runtime, config)
        self.assertEqual(config.dspark_context_group_ids, (0,))
        self.assertEqual(config.dspark_draft_only_group_ids, (12,))

    @patch(A5_PACKED, lambda: True)
    def test_preempt_offload_compact_cpu_config_preserves_disjoint_slot_views(self):
        _, groups, config, caches, _ = make_pool_layout(True)
        cpu_config = PreemptOffloadScheduler._derive_cpu_config(config, None, 1)
        self.assertEqual(cpu_config.num_blocks, NUM_BLOCKS)
        self.assertEqual(cpu_config.kv_cache_groups, groups)
        self.assertEqual(
            [(t.offset, t.block_stride, t.layer_stride, t.size) for t in cpu_config.kv_cache_tensors],
            [(t.offset, t.block_stride, t.layer_stride, t.size) for t in config.kv_cache_tensors],
        )
        self.assertEqual({t.size for t in cpu_config.kv_cache_tensors}, {NUM_BLOCKS * 333824})
        # The CPU views built from these descriptors remain valid at the same
        # stride/offset geometry instead of overlapping slot 0 with slots 1-3.
        _, cpu_caches = allocate_cache_views(cpu_config)
        self.assertEqual(set(cpu_caches), set(caches))
        for name, cache in caches.items():
            expected = cache if isinstance(cache, tuple) else (cache,)
            actual = cpu_caches[name] if isinstance(cpu_caches[name], tuple) else (cpu_caches[name],)
            self.assertEqual(
                [(tuple(t.shape), tuple(t.stride()), t.dtype) for t in actual],
                [(tuple(t.shape), tuple(t.stride()), t.dtype) for t in expected],
            )

        ring_ids = [
            group_id for group_id, group in enumerate(groups) if is_circular_kv_cache_spec(get_group_layout(group))
        ]
        self.assertEqual(ring_ids, [1, 13, 14])
        self.assertEqual(
            [gid for gid in ring_ids if PreemptOffloadScheduler._get_group_is_sliding_window(config)[gid]],
            [],
        )
        self.assertFalse(any(PreemptOffloadScheduler._get_group_is_mamba(config)))


if __name__ == "__main__":
    unittest.main()
