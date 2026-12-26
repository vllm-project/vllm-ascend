# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU regressions for PCP=DCP Memcache objects, without initializing an NPU.

Compile the production key, scheduler and address builders with only their
external cache-spec types replaced. Copies below use real CPU buffers and the
production transfer descriptors; they do not emulate a device kernel or SDK.
"""

import ast
import ctypes
import hashlib
import json
import logging
import unittest
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
_STORE = _ROOT / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"


class _MambaSpec:
    tp_replicated = False
    block_size = 32
    dcp_sharded = False


@dataclass
class _NativeKVCacheGroup:
    """Native group metadata retained when a PP stage has no local layers."""

    kv_cache_specs: Mapping[str, object]
    block_size: int
    dcp_sharded: bool

    @property
    def distinct_specs(self) -> tuple[object, ...]:
        return tuple(self.kv_cache_specs.values())


def _config_hash(config):
    # Stand in for vLLM's config hash, excluding the test's bound method.
    values = {key: value for key, value in vars(config).items() if not callable(value)}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _load_production():
    namespace = {
        "__name__": __name__,
        "np": np,
        "logger": logging.getLogger(__name__),
        "Mapping": Mapping,
        "MambaSpec": _MambaSpec,
        "KVCacheGroup": _NativeKVCacheGroup,
        "KVPPConfig": SimpleNamespace(from_vllm_config=lambda _cfg: SimpleNamespace(size=1)),
        "resolve_dcp_kv_block_size": lambda group, dcp_world_size: (
            group.block_size * (dcp_world_size if group.dcp_sharded else 1)
        ),
        "vllm_version_is": lambda version: version == "0.35.0",
        "hashlib": hashlib,
        "json": json,
        "copy": copy,
        "dataclass": dataclass,
        "field": field,
        "hash_config": _config_hash,
        "get_pp_indices": lambda total, rank, size: (rank * total // size, (rank + 1) * total // size),
    }

    def load(path, names, class_name=None):
        tree = ast.parse((_STORE / path).read_text(encoding="utf-8"))
        body = tree.body
        if class_name is not None:
            body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
        nodes: list[ast.stmt] = [
            node for node in body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ]
        if class_name in {"MemcacheBackend", "GvaDataPlane"}:
            wrapper = ast.parse(f"class {class_name}: pass").body[0]
            assert isinstance(wrapper, ast.ClassDef)
            wrapper.body = nodes
            nodes = [wrapper]
        code = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(code, str(_STORE / path), "exec"), namespace)

    load("cache_config.py", {"get_sharded_mamba_group_ids", "infer_group_block_sizes"})
    load("backend/memcache_backend.py", {"make_full_key"})
    tree = ast.parse((_STORE / "backend/memcache_backend.py").read_text(encoding="utf-8"))
    constants: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_PCP_DCP_KEY_NAMESPACE" for target in node.targets)
    ]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "memcache_constants", "exec"), namespace)
    tree = ast.parse((_STORE / "backend/layerwise_keys.py").read_text(encoding="utf-8"))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_SPEC_QUANT_FLAGS" for target in node.targets)
    ]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "layerwise_keys_constants", "exec"), namespace)
    load(
        "backend/layerwise_keys.py",
        {
            "LayerwiseKeyBuilder",
            "_is_dtype_value",
            "_iter_group_specs",
            "_normalize_dtype_name",
            "_spec_dtype_signature",
            "group_dtype_signature",
            "layerwise_cp_layout_digest",
            "resolved_kv_cache_dtype_signatures",
        },
    )
    load(
        "backend/mooncake_layerwise.py",
        {"group_block_size_signature", "hybrid_layout_id", "layerwise_topology_namespace"},
    )
    load("backend/memcache_backend.py", {"_cp_layout_namespace"})
    load("backend/memcache_backend.py", {"bind_layerwise_keys"}, "MemcacheBackend")
    load("layerwise/kv_transfer.py", {"LayerBatchBuilder"})
    load("layerwise/planes/gva.py", {"__init__", "group_object_layout"}, "GvaDataPlane")
    load(
        "layerwise/pool_worker.py",
        {
            "_build_group_layer_builders",
            "_make_layerwise_partial_key",
            "_compute_reachable_store_masks",
            "_compute_reachable_load_masks",
        },
        "LayerwiseKVPoolWorker",
    )
    load(
        "layerwise/pool_scheduler.py",
        {"_make_layerwise_hit_check_keys", "_query_layerwise_block_hits"},
        "LayerwiseKVPoolScheduler",
    )
    load("hisparse/layout.py", {"build_pool_key_namespace"})
    tree = ast.parse((_STORE / "hisparse/layout.py").read_text(encoding="utf-8"))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_CP_SPAN_POOL_KEY_NAMESPACE" for target in node.targets)
    ]
    exec(compile(ast.Module(body=constants, type_ignores=[]), "span_constants", "exec"), namespace)
    namespace["has_hisparse_cache_layout"] = lambda config: False
    return namespace


class TestMemcachePCPDCP(unittest.TestCase):
    production: ClassVar[dict[str, Any]]

    @classmethod
    def setUpClass(cls):
        cls.production = _load_production()

    def config(self, *, pcp=8, dcp=8, tp=1, pp=4, interleave=16, dtype="fp8"):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=dcp,
                pipeline_parallel_size=pp,
                cp_kv_cache_interleave_size=interleave,
            ),
            model_config=SimpleNamespace(
                model="/weights/model",
                revision="revision",
                code_revision=None,
                dtype="bfloat16",
                get_total_num_hidden_layers=lambda: 16,
            ),
            cache_config=SimpleNamespace(block_size=16, cache_dtype=dtype),
            speculative_config=None,
        )

    def groups(self, *, mamba=True):
        specs = [
            _NativeKVCacheGroup(
                kv_cache_specs={"attention": SimpleNamespace(block_size=16, dcp_sharded=True)},
                block_size=16,
                dcp_sharded=True,
            )
        ]
        if mamba:
            specs.append(_NativeKVCacheGroup(kv_cache_specs={"state": _MambaSpec()}, block_size=32, dcp_sharded=False))
        return specs

    def bind(self, *, pcp=8, dcp=8, tp=1, pp=4, mamba=True, **kwargs):
        config = self.config(pcp=pcp, dcp=dcp, tp=tp, pp=pp, **kwargs)
        specs = self.groups(mamba=mamba)
        return self.production["MemcacheBackend"].bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=SimpleNamespace(kv_cache_groups=specs),
            model_name="model",
            use_hybrid=mamba,
            grouped_block_size=self.production["infer_group_block_sizes"](16, specs, dcp_size=dcp),
        )

    def test_all_eight_shards_survive_real_byte_round_trip(self):
        keys = self.bind(mamba=False)
        guard = 16
        shard_bytes = 40
        pool: dict[str, np.ndarray] = {}
        sources = []
        for stage in range(4):
            for rank in range(8):
                source: np.ndarray = np.arange(shard_bytes, dtype=np.uint8) + stage * 8 + rank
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
                worker._data_plane = self.production["GvaDataPlane"](worker)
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
            store_scheduler=SimpleNamespace(exists=lambda keys: [int(key in available) for key in keys]),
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
            builder = self.bind(tp=8, pcp=1, dcp=dcp, mamba=False)
            self.assertEqual(builder.make_full_key(0, "hash", 0, 0), "model@pp0@hash@0")
            self.assertEqual(builder.make_hit_check_keys(0, "hash", 1), [f"model@pp{s}@hash@0" for s in range(4)])
            self.assertEqual(builder.make_partial_key("model", "r", 0, 1, 20, 0), "model@partial@r@0@1@20@pp0@0")

    def test_dcp_scales_only_sharded_groups_for_plain_and_uniform_layouts(self):
        groups = self.groups()
        groups.append(
            _NativeKVCacheGroup(
                kv_cache_specs={"unsharded": SimpleNamespace(block_size=16, dcp_sharded=False)},
                block_size=16,
                dcp_sharded=False,
            )
        )
        groups.append(
            _NativeKVCacheGroup(
                kv_cache_specs={"layer.0": _MambaSpec(), "layer.1": _MambaSpec()},
                block_size=32,
                dcp_sharded=False,
            )
        )
        infer = self.production["infer_group_block_sizes"]
        for dcp in (1, 2, 4, 8):
            with self.subTest(dcp=dcp):
                self.assertEqual(infer(16, groups, dcp_size=dcp), [16 * dcp, 32, 16, 32])
        self.assertEqual(infer(16, [], dcp_size=8), [128])
        self.assertEqual(infer(16, groups), [16, 32, 16, 32])

    def test_state_round_trip_restores_the_core_checkpoint_column(self):
        state = _MambaSpec()
        state.block_size = 1536
        group = _NativeKVCacheGroup(kv_cache_specs={"state": state}, block_size=1536, dcp_sharded=False)
        for dcp in (1, 2, 4, 8):
            with self.subTest(dcp=dcp):
                tokens = 1536 * dcp
                span = self.production["infer_group_block_sizes"](1536, [group], dcp_size=dcp)[0]
                column = tokens // span - 1
                source: np.ndarray = np.arange(1, 9, dtype=np.int32) * 1536
                target: np.ndarray = np.full(8, -1, dtype=np.int32)
                wire: np.ndarray = np.zeros(1, dtype=np.int32)
                for array, direction in ((source, 0), (target, 1)):
                    database = SimpleNamespace(
                        group_block_len={0: [4]},
                        group_kv_caches_base_addr={0: [array.ctypes.data]},
                        group_block_stride={0: [4]},
                        group_layer_cache_entry_offsets={0: [0, 1]},
                    )
                    builder = self.production["LayerBatchBuilder"](database, 4, 1)
                    local, size, remote = builder._build_transfer_arrays(
                        np.array([column]), np.array([wire.ctypes.data]), 0
                    )
                    src, dst = (local, remote) if direction == 0 else (remote, local)
                    ctypes.memmove(int(dst[0]), int(src[0]), int(size[0]))
                self.assertEqual(column, tokens // 1536 - 1)
                self.assertEqual(target[tokens // 1536 - 1], tokens)
                np.testing.assert_array_equal(target[:column], -1)

    def test_layout_identity_excludes_incompatible_objects(self):
        original = self.bind()
        for other in (self.bind(interleave=8), self.bind(dtype="bfloat16")):
            self.assertTrue(
                set(original.make_hit_check_keys(0, "hash", 1)).isdisjoint(other.make_hit_check_keys(0, "hash", 1))
            )
        with patch.dict(
            self.production, get_pp_indices=lambda total, stage, size: [(0, 3), (3, 7), (7, 11), (11, 16)][stage]
        ):
            different_partition = self.bind()
        self.assertNotEqual(original.namespace, different_partition.namespace)
        self.assertTrue(original.namespace.startswith("memcache-cp-v2:"))

    def test_single_group_without_projected_specs_requires_both_shards(self):
        config = self.config(pcp=2, dcp=2, pp=1)
        keys = self.production["MemcacheBackend"].bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
            model_name="model",
            use_hybrid=False,
            grouped_block_size=[32],
        )
        expected = [keys.make_full_key(0, "hash", 0, 0, rank, rank) for rank in range(2)]
        self.assertNotEqual(*expected)
        self.assertEqual(keys.make_hit_check_keys(0, "hash", 1), expected)

    def test_projected_groups_and_normalized_cache_config_share_identity(self):
        config = self.config()
        groups = self.groups()
        worker_groups = [
            _NativeKVCacheGroup(
                kv_cache_specs={"stage.layer": next(iter(group.kv_cache_specs.values()))},
                block_size=group.block_size,
                dcp_sharded=group.dcp_sharded,
            )
            for group in groups
        ]
        sizes = self.production["infer_group_block_sizes"](16, groups, dcp_size=8)
        namespace = self.production["_cp_layout_namespace"]
        expected = namespace(config, SimpleNamespace(kv_cache_groups=groups), sizes)
        config.cache_config.block_size = 1024
        self.assertEqual(namespace(config, SimpleNamespace(kv_cache_groups=worker_groups), sizes), expected)
        self.assertEqual(config.cache_config.block_size, 1024)
        config.model_config.revision = "different-revision"
        self.assertNotEqual(namespace(config, SimpleNamespace(kv_cache_groups=groups), sizes), expected)

    def test_attention_only_layout_ignores_stale_mamba_block_size(self):
        scheduler, worker = self.config(), self.config()
        scheduler.cache_config.mamba_block_size = None
        worker.cache_config.mamba_block_size = 32
        groups = self.groups(mamba=False)
        attention = SimpleNamespace(kv_cache_specs=groups[0].kv_cache_specs)
        sizes = self.production["infer_group_block_sizes"](16, groups, dcp_size=8)
        namespace = self.production["_cp_layout_namespace"]
        for global_groups in ((attention,), ()):
            with self.subTest(global_groups=global_groups):
                kv = SimpleNamespace(kv_cache_groups=groups, global_kv_cache_groups=global_groups)
                self.assertEqual(namespace(scheduler, kv, sizes), namespace(worker, kv, sizes))
        self.assertIsNone(scheduler.cache_config.mamba_block_size)
        self.assertEqual(worker.cache_config.mamba_block_size, 32)

    def test_projected_mamba_groups_ignore_process_local_block_size(self):
        scheduler, worker = self.config(), self.config()
        scheduler.cache_config.mamba_block_size = 143360
        worker.cache_config.mamba_block_size = 32
        namespace = self.production["_cp_layout_namespace"]
        infer_sizes = self.production["infer_group_block_sizes"]

        def make_namespace(config, state_sizes, *, projected=False):
            groups = self.groups(mamba=False)
            global_groups = []
            for i, size in enumerate(state_sizes):
                spec = _MambaSpec()
                spec.block_size = size
                global_groups.append(SimpleNamespace(kv_cache_specs={f"state.{i}": spec}))
                local_specs = {f"stage.state.{i}": spec} if projected else {f"state.{i}": spec}
                groups.append(_NativeKVCacheGroup(kv_cache_specs=local_specs, block_size=size, dcp_sharded=False))
            sizes = infer_sizes(16, groups, dcp_size=8)
            kv = SimpleNamespace(kv_cache_groups=groups, global_kv_cache_groups=tuple(global_groups))
            return namespace(config, kv, sizes)

        keys = []
        for state_sizes in ((32,), (32, 32), (32, 64), (64, 32)):
            key = make_namespace(scheduler, state_sizes)
            keys.append(key)
            with self.subTest(state_sizes=state_sizes):
                self.assertEqual(key, make_namespace(worker, state_sizes, projected=True))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(scheduler.cache_config.mamba_block_size, 143360)
        self.assertEqual(worker.cache_config.mamba_block_size, 32)

    def test_global_mamba_span_survives_empty_pp_projection_and_preserves_warm_keys(self):
        scheduler, worker = self.config(), self.config()
        scheduler.cache_config.mamba_block_size = 64
        worker.cache_config.mamba_block_size = 32
        groups = self.groups()
        global_groups = (SimpleNamespace(kv_cache_specs={"state": _MambaSpec()}),)
        sizes = self.production["infer_group_block_sizes"](16, groups, dcp_size=8)
        namespace = self.production["_cp_layout_namespace"]
        kv = SimpleNamespace(kv_cache_groups=groups, global_kv_cache_groups=global_groups)
        empty = _NativeKVCacheGroup(kv_cache_specs={}, block_size=32, dcp_sharded=False)
        stage = SimpleNamespace(kv_cache_groups=[groups[0], empty], global_kv_cache_groups=global_groups)
        self.assertEqual(self.production["infer_group_block_sizes"](16, stage.kv_cache_groups, dcp_size=8), sizes)
        # Captured on 42858fd61 with this fixture's writer span of 32 and group sizes [128, 32].
        expected = "memcache-cp-v2:1f1da5ea77463b5c1a7a2210b7ad77b5fc3e770f6585d7780fd8296470bf4b1f"
        self.assertEqual(namespace(worker, kv, sizes), expected)
        self.assertEqual(namespace(scheduler, kv, sizes), expected)
        self.assertEqual(namespace(worker, stage, sizes), expected)
        stage.global_kv_cache_groups = ()
        fallback = namespace(worker, stage, sizes)
        self.assertNotEqual(fallback, expected)
        self.assertEqual(fallback, namespace(scheduler, stage, sizes))
        self.assertEqual(scheduler.cache_config.mamba_block_size, 64)
        self.assertEqual(worker.cache_config.mamba_block_size, 32)

    def test_state_span_upgrade_also_invalidates_standalone_dcp_objects(self):
        builder = self.bind(tp=8, pcp=1, dcp=8)
        self.assertTrue(builder.namespace.startswith("memcache-cp-v2:"))
        self.assertNotIn("@dcp_rank:", builder.make_full_key(1, "hash", 0, 0))

    def test_bulk_state_objects_also_get_a_fresh_namespace(self):
        namespace = self.production["build_pool_key_namespace"]
        config = self.config(pcp=1, tp=8)
        groups = SimpleNamespace(kv_cache_groups=self.groups())
        self.assertEqual(namespace(config, groups, 8, 128), "model@cp-span-v2")
        self.assertEqual(namespace(config, groups, 1, 32), "model")
        attention = SimpleNamespace(kv_cache_groups=self.groups(mamba=False))
        self.assertEqual(namespace(config, attention, 8, 128), "model")

    def test_masks_fail_before_invalid_state_can_be_transferred(self):
        worker = SimpleNamespace(
            block_key_hybrid=False,
            cache_coordinator=object(),
            cache_transfer_granularity=12288,
            token_database=SimpleNamespace(
                store_mask=Mock(side_effect=AssertionError("invalid boundary")),
                load_mask=Mock(side_effect=AssertionError("invalid boundary")),
            ),
        )
        request = SimpleNamespace(
            req_id="request", can_save=True, save_end_token=12288, num_prompt_tokens=20000, block_hashes=[]
        )
        with self.assertRaisesRegex(RuntimeError, "store mask.*request.*12288"):
            self.production["_compute_reachable_store_masks"](worker, request)
        with self.assertRaisesRegex(RuntimeError, "load mask.*request.*12288"):
            self.production["_compute_reachable_load_masks"](worker, request, 12288)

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

    def test_layout_digests_isolate_resolved_indexer_dtypes_and_scales(self):
        cp_digest = self.production["layerwise_cp_layout_digest"]
        pp_namespace = self.production["layerwise_topology_namespace"]
        hybrid_id = self.production["hybrid_layout_id"]

        def make_pp_config(indexer_kv_dtype: str = "auto"):
            cfg = self.config(pp=2, tp=2, pcp=2, dcp=4)
            cfg.parallel_config.rank = 0
            cfg.model_config.get_layers_start_end_indices = lambda p: ((0, 8), (8, 16))[
                p.rank // (p.tensor_parallel_size * p.prefill_context_parallel_size)
            ]
            cfg.attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
            return cfg

        def make_kv(indexer_spec, *, empty_stage_indexer=False, with_global=True, owner_stages=None):
            attn_spec = SimpleNamespace(dtype="torch.bfloat16", block_size=16, dcp_sharded=True)
            attn_group = _NativeKVCacheGroup(
                kv_cache_specs={"layers.0.attn": attn_spec}, block_size=16, dcp_sharded=True
            )
            global_indexer = _NativeKVCacheGroup(
                kv_cache_specs={"layers.0.indexer": indexer_spec}, block_size=16, dcp_sharded=True
            )
            local_indexer = (
                _NativeKVCacheGroup(kv_cache_specs={}, block_size=16, dcp_sharded=True)
                if empty_stage_indexer
                else global_indexer
            )
            kv = SimpleNamespace(
                kv_cache_groups=[attn_group, local_indexer],
                global_kv_cache_groups=(attn_group, global_indexer) if with_global else (),
            )
            if owner_stages is not None:
                kv.pp_group_owner_stages = owner_stages
            return kv

        fp8_spec = SimpleNamespace(
            dtype="torch.float8_e4m3fn", scale_dim=1, scale_dtype="torch.float32", block_size=16, dcp_sharded=True
        )
        int8_spec = SimpleNamespace(
            dtype="torch.int8", scale_dim=1, scale_dtype="torch.float16", block_size=16, dcp_sharded=True
        )
        bf16_spec = SimpleNamespace(dtype="torch.bfloat16", scale_dim=0, block_size=16, dcp_sharded=True)
        c8_fp8_spec = SimpleNamespace(
            dtype="torch.float8_e4m3fn",
            scale_dim=1,
            scale_dtype="torch.float32",
            cache_sparse_li_c8=True,
            block_size=16,
            dcp_sharded=True,
        )

        # Same-width fp8 vs int8, bf16, and quant-flag variants must all produce distinct digests.
        cfg_auto = make_pp_config("auto")
        cfg_fp8 = make_pp_config("fp8")
        cfg_int8 = make_pp_config("int8")
        kv_fp8 = make_kv(fp8_spec)
        kv_int8 = make_kv(int8_spec)
        kv_bf16 = make_kv(bf16_spec)
        kv_c8_fp8 = make_kv(c8_fp8_spec)

        cp_digests = [cp_digest(cfg_auto, kv, [128, 128]) for kv in (kv_fp8, kv_int8, kv_bf16, kv_c8_fp8)]
        self.assertEqual(len(set(cp_digests)), 4)

        pp_namespaces = [pp_namespace(cfg_auto, kv) for kv in (kv_fp8, kv_int8, kv_bf16, kv_c8_fp8)]
        self.assertEqual(len(set(pp_namespaces)), 4)

        for kv in (kv_fp8, kv_int8, kv_bf16, kv_c8_fp8):
            for idx, group in enumerate(kv.kv_cache_groups):
                group.layer_names = list(group.kv_cache_specs)
        hybrid_ids = [hybrid_id(kv, tp_size=2) for kv in (kv_fp8, kv_int8, kv_bf16, kv_c8_fp8)]
        self.assertEqual(len(set(hybrid_ids)), 4)

        # "auto" resolved to fp8 on A5 must match explicit "fp8" (no spurious cache miss),
        # while "auto" resolved to int8 on A3 must never collide with A5 "auto".
        self.assertEqual(cp_digest(cfg_auto, kv_fp8, [128, 128]), cp_digest(cfg_fp8, kv_fp8, [128, 128]))
        self.assertEqual(pp_namespace(cfg_auto, kv_fp8), pp_namespace(cfg_fp8, kv_fp8))
        self.assertEqual(cp_digest(cfg_auto, kv_int8, [128, 128]), cp_digest(cfg_int8, kv_int8, [128, 128]))
        self.assertNotEqual(cp_digest(cfg_auto, kv_fp8, [128, 128]), cp_digest(cfg_auto, kv_int8, [128, 128]))
        self.assertNotEqual(pp_namespace(cfg_auto, kv_fp8), pp_namespace(cfg_auto, kv_int8))

        # Empty PP-projected stage agrees with scheduler when global_kv_cache_groups is present.
        kv_fp8_empty_stage = make_kv(fp8_spec, empty_stage_indexer=True, with_global=True)
        for group in kv_fp8_empty_stage.kv_cache_groups:
            group.layer_names = list(group.kv_cache_specs)
        self.assertEqual(cp_digest(cfg_auto, kv_fp8_empty_stage, [128, 128]), cp_digest(cfg_auto, kv_fp8, [128, 128]))
        self.assertEqual(pp_namespace(cfg_auto, kv_fp8_empty_stage), pp_namespace(cfg_auto, kv_fp8))
        self.assertEqual(
            hybrid_id(kv_fp8_empty_stage, tp_size=2, namespace=pp_namespaces[0]),
            hybrid_id(kv_fp8, tp_size=2, namespace=pp_namespaces[0]),
        )

        # Legacy v0.35.0 PP owner map without global_kv_cache_groups stays stage-consistent,
        # including when every group is owned by a single disjoint stage (e.g. {0: (0,), 1: (1,)}).
        owners = {0: (0, 1), 1: (1,)}
        kv_legacy_stage0 = make_kv(fp8_spec, empty_stage_indexer=True, with_global=False, owner_stages=owners)
        kv_legacy_stage1 = make_kv(fp8_spec, empty_stage_indexer=False, with_global=False, owner_stages=owners)
        for kv in (kv_legacy_stage0, kv_legacy_stage1):
            for group in kv.kv_cache_groups:
                group.layer_names = list(group.kv_cache_specs)
        self.assertEqual(
            cp_digest(cfg_auto, kv_legacy_stage0, [128, 128]), cp_digest(cfg_auto, kv_legacy_stage1, [128, 128])
        )
        self.assertEqual(pp_namespace(cfg_auto, kv_legacy_stage0), pp_namespace(cfg_auto, kv_legacy_stage1))
        self.assertEqual(
            hybrid_id(kv_legacy_stage0, tp_size=2, namespace="pp"),
            hybrid_id(kv_legacy_stage1, tp_size=2, namespace="pp"),
        )
        disjoint_owners = {0: (0,), 1: (1,)}
        disjoint_stage0 = SimpleNamespace(
            kv_cache_groups=[
                _NativeKVCacheGroup(
                    kv_cache_specs={"layers.0.attn": SimpleNamespace(dtype="torch.bfloat16")},
                    block_size=16,
                    dcp_sharded=True,
                ),
                _NativeKVCacheGroup(kv_cache_specs={}, block_size=16, dcp_sharded=True),
            ],
            pp_group_owner_stages=disjoint_owners,
        )
        disjoint_stage1 = SimpleNamespace(
            kv_cache_groups=[
                _NativeKVCacheGroup(kv_cache_specs={}, block_size=16, dcp_sharded=True),
                _NativeKVCacheGroup(kv_cache_specs={"layers.1.indexer": fp8_spec}, block_size=16, dcp_sharded=True),
            ],
            pp_group_owner_stages=disjoint_owners,
        )
        for kv in (disjoint_stage0, disjoint_stage1):
            for group in kv.kv_cache_groups:
                group.layer_names = list(group.kv_cache_specs)
        self.assertEqual(
            hybrid_id(disjoint_stage0, tp_size=2, namespace="pp"),
            hybrid_id(disjoint_stage1, tp_size=2, namespace="pp"),
        )

        # Fallback to explicit attention_config.indexer_kv_dtype when kv_cache_config is None.
        self.assertNotEqual(cp_digest(cfg_fp8, None, [128]), cp_digest(cfg_int8, None, [128]))
        self.assertNotEqual(cp_digest(cfg_fp8, None, [128]), cp_digest(cfg_auto, None, [128]))
        self.assertNotEqual(pp_namespace(cfg_fp8, None), pp_namespace(cfg_int8, None))
        self.assertNotEqual(pp_namespace(cfg_fp8, None), pp_namespace(cfg_auto, None))

        # MambaSpec multi-dtype tuples and UniformType wrappers are handled canonically.
        mamba_fp32 = SimpleNamespace(dtypes=("torch.float32", "torch.bfloat16"), block_size=32, dcp_sharded=False)
        mamba_fp16 = SimpleNamespace(dtypes=("torch.float16", "torch.bfloat16"), block_size=32, dcp_sharded=False)
        self.assertNotEqual(
            cp_digest(cfg_auto, make_kv(mamba_fp32), [128, 32]),
            cp_digest(cfg_auto, make_kv(mamba_fp16), [128, 32]),
        )
        wrapped = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["layers.0.attn"],
                    kv_cache_spec=SimpleNamespace(kv_cache_specs={"layers.0.attn": SimpleNamespace(dtype="bfloat16")}),
                    block_size=16,
                ),
                SimpleNamespace(
                    layer_names=["layers.0.indexer"],
                    kv_cache_spec=SimpleNamespace(kv_cache_specs={"layers.0.indexer": fp8_spec}),
                    block_size=16,
                ),
            ]
        )
        self.assertEqual(hybrid_id(wrapped, tp_size=2), hybrid_id(kv_fp8, tp_size=2))


if __name__ == "__main__":
    unittest.main()
