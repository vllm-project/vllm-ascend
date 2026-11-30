# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU regressions for PCP=DCP Memcache objects, without initializing an NPU.

Compile the production key, scheduler and address builders with only their
external cache-spec types replaced. Copies below use real CPU buffers and the
production transfer descriptors; they do not emulate a device kernel or SDK.
"""

import ast
import ctypes
import logging
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
_STORE = _ROOT / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"


class _MambaSpec:
    tp_replicated = False


class _UniformSpecs:
    pass


def _load_production():
    namespace = {
        "__name__": __name__,
        "np": np,
        "logger": logging.getLogger(__name__),
        "MambaSpec": _MambaSpec,
        "UniformTypeKVCacheSpecs": _UniformSpecs,
    }
    key_source = (_STORE / "backend/layerwise_keys.py").read_text(encoding="utf-8")
    exec(compile(key_source, "layerwise_keys.py", "exec"), namespace)

    def load(path, names, class_name=None):
        tree = ast.parse((_STORE / path).read_text(encoding="utf-8"))
        body = tree.body
        if class_name is not None:
            body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
        nodes = [node for node in body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        if class_name == "MemcacheBackend":
            nodes = [ast.ClassDef(name=class_name, bases=[], keywords=[], body=nodes, decorator_list=[])]
        code = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(code, str(_STORE / path), "exec"), namespace)

    load("metadata.py", {"get_sharded_mamba_group_ids"})
    load("backend/memcache_backend.py", {"make_full_key"})
    tree = ast.parse((_STORE / "backend/memcache_backend.py").read_text(encoding="utf-8"))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_PCP_DCP_KEY_NAMESPACE" for target in node.targets)
    ]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "memcache_constants", "exec"), namespace)
    load("backend/memcache_backend.py", {"bind_layerwise_keys"}, "MemcacheBackend")
    load("pool_worker.py", {"_global_group_alloc_size"}, "BaseKVPoolWorker")
    load("layerwise/kv_transfer.py", {"LayerBatchBuilder"})
    load(
        "layerwise/pool_worker.py",
        {"_build_group_layer_builders", "_make_layerwise_partial_key"},
        "LayerwiseKVPoolWorker",
    )
    load(
        "layerwise/pool_scheduler.py",
        {"_make_layerwise_hit_check_keys", "_query_layerwise_block_hits"},
        "LayerwiseKVPoolScheduler",
    )
    return namespace


class TestMemcachePCPDCP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.production = _load_production()

    def bind(self, *, pcp=8, dcp=8, tp=1, pp=4, mamba=True):
        specs = [SimpleNamespace(layer_names=["attention"], kv_cache_spec=SimpleNamespace())]
        if mamba:
            specs.append(SimpleNamespace(layer_names=["state"], kv_cache_spec=_MambaSpec()))
        return self.production["MemcacheBackend"].bind_layerwise_keys(
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=tp,
                    prefill_context_parallel_size=pcp,
                    decode_context_parallel_size=dcp,
                    pipeline_parallel_size=pp,
                )
            ),
            kv_cache_config=SimpleNamespace(kv_cache_groups=specs),
            model_name="model",
            use_hybrid=mamba,
            grouped_block_size=[16, 32] if mamba else [16],
        )

    def test_all_eight_shards_survive_real_byte_round_trip(self):
        keys = self.bind(mamba=False)
        guard = 16
        shard_bytes = 40
        pool = {}
        sources = []
        for stage in range(4):
            for rank in range(8):
                source = np.arange(shard_bytes, dtype=np.uint8) + stage * 8 + rank
                database = SimpleNamespace(
                    group_block_len={0: [32, 8]},
                    group_kv_caches_base_addr={0: [source.ctypes.data, source.ctypes.data + 32]},
                    group_block_stride={0: [32, 8]},
                    group_layer_cache_entry_offsets={0: [0, 2]},
                )
                worker = SimpleNamespace(
                    use_block_key_layerwise=False,
                    use_layerwise_transfer=True,
                    num_kv_cache_groups=1,
                    pp_size=4,
                    tp_size=1,
                    put_step=1,
                    dcp_size=8,
                    dcp_rank=rank,
                    total_layers=1,
                    num_layers=1,
                    group_block_len=database.group_block_len,
                    group_num_layers={0: 1},
                    token_database=database,
                )
                worker._global_group_alloc_size = partial(self.production["_global_group_alloc_size"], worker)
                builder = self.production["_build_group_layer_builders"](worker)[0]
                self.assertEqual(builder.page_size_bytes, shard_bytes)
                key = keys.make_full_key(0, "hash", 0, stage, rank, rank)
                if key not in pool:
                    pool[key] = np.full(shard_bytes + 2 * guard, 255, dtype=np.uint8)
                address = pool[key].ctypes.data + guard
                src, size, dst = builder._build_transfer_arrays(np.array([0]), np.array([address]), 0)
                for start, count, end in zip(src, size, dst):
                    ctypes.memmove(int(end), int(start), int(count))
                sources.append((key, source))

        # Read only after every rank has written: a shared key exposes overwrite.
        for key, expected in sources:
            restored = np.frombuffer(ctypes.string_at(pool[key].ctypes.data + guard, shard_bytes), dtype=np.uint8)
            np.testing.assert_array_equal(restored, expected)
            np.testing.assert_array_equal(pool[key][:guard], 255)
            np.testing.assert_array_equal(pool[key][-guard:], 255)
        self.assertEqual(len(pool), 32)

    def test_scheduler_requires_every_shard_without_cartesian_state_keys(self):
        builder = self.bind()
        available = set()
        scheduler = SimpleNamespace(
            layerwise_keys=builder,
            dspark_prefix_keys=None,
            dspark_draft_only_group_ids=set(),
            sharded_mamba_group_ids={1},
            num_mamba_speculative_blocks_by_group={},
            tp_size=1,
            put_step=1,
            layerwise_max_transfer_blocks=1,
            store_scheduler=SimpleNamespace(batch_is_readable=lambda keys: [key in available for key in keys]),
        )
        for group in (0, 1):
            expected = self.production["_make_layerwise_hit_check_keys"](scheduler, group, "hash")
            written = {
                builder.make_full_key(group, "hash", 0, stage, rank, rank) for stage in range(4) for rank in range(8)
            }
            self.assertEqual(len(expected), 32)
            self.assertEqual(set(expected), written)
            available.update(written)
            self.assertEqual(self.production["_query_layerwise_block_hits"](scheduler, [expected]), [True])
            for missing in written:
                available.remove(missing)
                self.assertEqual(self.production["_query_layerwise_block_hits"](scheduler, [expected]), [False])
                available.add(missing)

    def test_worker_partial_objects_keep_their_shard_coordinates(self):
        builder = self.bind()
        for group in (0, 1):
            keys = set()
            for rank in range(8):
                worker = SimpleNamespace(
                    layerwise_keys=builder,
                    model_name="model",
                    metadata=[SimpleNamespace(head_or_tp_rank=0)] * 2,
                    pp_rank=0,
                    pcp_rank=rank,
                    dcp_rank=rank,
                )
                keys.add(
                    self.production["_make_layerwise_partial_key"](
                        worker, SimpleNamespace(req_id="same-request"), group, 1, 20
                    )
                )
            self.assertEqual(len(keys), 8)

    def test_new_namespace_excludes_old_attention_and_state_objects(self):
        new = self.bind()
        old = self.bind(dcp=1)
        for group in (0, 1):
            old_keys = set(old.make_hit_check_keys(group, "hash", 1))
            new_keys = set(new.make_hit_check_keys(group, "hash", 1))
            self.assertFalse(old_keys & new_keys)
            for rank in range(8):
                self.assertNotEqual(
                    old.make_partial_key("model", "request", group, 1, 20, 0, 0, rank, rank),
                    new.make_partial_key("model", "request", group, 1, 20, 0, 0, rank, rank),
                )

    def test_legacy_tp_and_standalone_dcp_wire_formats_are_unchanged(self):
        for dcp in (1, 8):
            builder = self.bind(tp=8, pcp=1, dcp=dcp)
            self.assertEqual(builder.make_full_key(0, "hash", 0, 0), "model@0@pp0@hash@0")
            self.assertEqual(builder.make_hit_check_keys(0, "hash", 1), [f"model@0@pp{s}@hash@0" for s in range(4)])
            self.assertEqual(builder.make_partial_key("model", "r", 0, 1, 20, 0), "model@partial@r@0@1@20@pp0@0")

    def test_pcp_only_attention_replicas_still_share_objects(self):
        builder = self.bind(dcp=1)
        self.assertEqual(len({builder.make_full_key(0, "hash", 0, 0, rank) for rank in range(8)}), 1)
        self.assertEqual(len(builder.make_hit_check_keys(1, "hash", 1)), 32)

    def test_matching_cp_sizes_and_single_group_cover_all_writers(self):
        for size in (2, 4, 8):
            for pp in (1, 4):
                for mamba in (False, True):
                    with self.subTest(cp=size, pp=pp, mamba=mamba):
                        builder = self.bind(pcp=size, dcp=size, pp=pp, mamba=mamba)
                        for group in range(2 if mamba else 1):
                            writers = {
                                builder.make_full_key(group, "hash", 0, stage, rank, rank)
                                for stage in range(pp)
                                for rank in range(size)
                            }
                            lookup = builder.make_hit_check_keys(group, "hash", 1)
                            self.assertEqual(len(lookup), pp * size)
                            self.assertEqual(set(lookup), writers)
                            self.assertEqual(builder.make_hit_check_keys(group, "hash", 0), [])

    def test_token_shards_require_dcp_rank_but_state_shards_do_not(self):
        builder = self.bind()
        with self.assertRaisesRegex(ValueError, "dcp_rank is required"):
            builder.make_full_key(0, "hash", 0, 0)
        with self.assertRaisesRegex(ValueError, "dcp_rank is required"):
            builder.make_partial_key("model", "r", 0, 1, 20, 0)
        self.assertNotIn("@dcp_rank:", builder.make_full_key(1, "hash", 0, 0, 3))


if __name__ == "__main__":
    unittest.main()
