# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Mooncake whole-block group semantics (issue #10568, kvcache-ai/Mooncake#2180).

Pins: strict enable_group_semantics config, cached SDK probe, group-id
computation/degradation, put() injection on the mooncake and MemFabric paths
(including every assignment fault), and the real _handle_request -> put ->
Store send chain.
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from types import ModuleType
from unittest.mock import MagicMock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import buffer as buf
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend as mooncake_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_memfabric as memfabric_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ChunkedTokenDatabase,
    KeyMetadata,
    PoolKey,
    ReqMeta,
)

_MODULE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend"
_MF = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_memfabric"
_UNPARSED = "Skipped Mooncake group ids"
_PROBE = "has no group_ids"
_ASSIGN = "rejected group_ids"


def _start(case, *patchers):
    mocks = [p.start() for p in patchers]
    for p in patchers:
        case.addCleanup(p.stop)
    return mocks


def _whole_block_key(model: str = "llama", chunk_hash: str = "hash1", **meta) -> str:
    return PoolKey(replace(KeyMetadata(model, 1, 3, 0), **meta), chunk_hash).to_string()


def _group_id(model: str, chunk_hash: str) -> str:
    return f"{mooncake_module.WHOLE_BLOCK_GROUP_ID_PREFIX}{model}@{chunk_hash}"


def _json_path(case, **payload) -> str:
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f)
    case.addCleanup(os.remove, path)
    return path


def _store():
    """Store stand-in: setup/register/puts succeed, every key misses (all saved)."""
    store = MagicMock()
    store.setup.return_value = store.register_buffer.return_value = 0
    store.unregister_buffer.return_value = store.close.return_value = 0
    store.batch_put_from_multi_buffers.side_effect = lambda keys, addrs, sizes, config: [0] * len(keys)
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    return store


def _bare_backend(case, *, enabled: bool | None) -> mooncake_module.MooncakeBackend:
    """Instance without ``__init__``; ``enabled=None`` keeps the class default."""
    backend = mooncake_module.MooncakeBackend.__new__(mooncake_module.MooncakeBackend)
    backend.store, backend._store_initialized, backend._lazy_init = _store(), True, False
    backend._store_init_lock = threading.Lock()
    backend._prefetch_conf = mooncake_module.SsdPrefetchConf.disabled()
    backend.config = mooncake_module.MooncakeStoreConfig.from_file(_json_path(case))
    if enabled is not None:
        backend._group_semantics_enabled = enabled
    backend._group_ids_unparsed_warned = backend._group_ids_assign_warned = False
    return backend


def _warnings(mock_logger, needle: str) -> list[str]:
    """Warnings matching ``needle``, rendered as the logging call would format them."""
    return [
        c.args[0] % tuple(c.args[1:]) if len(c.args) > 1 else c.args[0]
        for c in mock_logger.warning.call_args_list
        if needle in str(c) and c.args
    ]


class _GroupAwareReplicateConfig:
    # Strict stand-ins, not MagicMock: a bare mock auto-creates every attribute
    # and would hide both the injection and an old SDK's rejection.
    __slots__ = ("group_ids", "prefer_alloc_in_same_node", "preferred_segment")


def _rejecting_replicate_config(exc: Exception):
    """ReplicateConfig whose ``group_ids`` set raises ``exc`` and stays unobservable."""

    class Rejecting:
        __slots__ = ("prefer_alloc_in_same_node", "preferred_segment")

        @property
        def group_ids(self):
            raise AttributeError("group_ids")

        @group_ids.setter
        def group_ids(self, value):
            raise exc

    return Rejecting


# (1) F1 strict boolean config
class TestGroupSemanticsConfig(unittest.TestCase):
    def test_from_file_accepts_only_json_booleans(self):
        for payload, expected in (
            ({"enable_group_semantics": True}, True),
            ({"enable_group_semantics": False}, False),
            ({}, False),  # missing key defaults off
        ):
            with self.subTest(payload=payload):
                cfg = mooncake_module.MooncakeStoreConfig.from_file(_json_path(self, **payload))
                self.assertIs(cfg.enable_group_semantics, expected)
        # Lenient legacy coercions ("true", 1) are rejected at startup.
        for value in ("true", "false", 1, 0, None, [True], {"k": 1}, 1.0):
            path = _json_path(self, enable_group_semantics=value)
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "enable_group_semantics"):
                mooncake_module.MooncakeStoreConfig.from_file(path)


# (2) F2 SDK capability probe: class attr OR instance attr, never raises
class TestGroupSemanticsProbe(unittest.TestCase):
    def _probe(self, rc_class) -> bool:
        # lru_cache(maxsize=1) must not leak across cases (C3).
        mooncake_module._mooncake_supports_group_semantics.cache_clear()
        with patch.object(mooncake_module, "ReplicateConfig", rc_class):
            result = mooncake_module._mooncake_supports_group_semantics()
        mooncake_module._mooncake_supports_group_semantics.cache_clear()
        return result

    def test_probe_matrix(self):
        boom = lambda self: (_ for _ in ()).throw(AssertionError("must not construct: class attr hit"))  # noqa: E731
        sets_gid = lambda self: setattr(self, "group_ids", None)  # noqa: E731
        raises = lambda self: (_ for _ in ()).throw(RuntimeError("no live master"))  # noqa: E731
        for name, rc, expected in (
            ("class_attr", type("RC", (), {"group_ids": None, "__init__": boom}), True),
            ("instance_only", type("RC", (), {"__init__": sets_gid}), True),
            ("no_attr", type("RC", (), {"__init__": lambda self: setattr(self, "replica_num", 1)}), False),
            ("ctor_needs_args", type("RC", (), {"__init__": lambda self, required: None}), False),
            ("ctor_raises", type("RC", (), {"__init__": raises}), False),
        ):
            with self.subTest(rc=name):
                self.assertIs(self._probe(rc), expected)

        # The outer except still guards any class-level explosion (hasattr only
        # absorbs AttributeError): a metaclass __getattr__ raising RuntimeError
        # must degrade to False, never propagate out of the cached probe.
        class BoomMeta(type):
            def __getattr__(cls, name: str) -> None:
                raise RuntimeError("class-level attribute lookup exploded")

        with self.subTest(case="class_lookup_raises"):
            self.assertFalse(self._probe(BoomMeta("RC", (), {})))


# (3)(5)(6)(7) F3/F4/F5/B4/C1/C4: computation, put paths, init, faults, send chain
class TestWholeBlockPut(unittest.TestCase):
    def _path_backend(self, kind: str, rc_class, *, enabled: bool | None = True):
        """One whole-block put path: mooncake backend or MemFabric + its store."""
        store = _store()
        _start(self, patch.object(mooncake_module, "ReplicateConfig", rc_class))
        if kind == "mooncake":
            backend = _bare_backend(self, enabled=enabled)
            backend.store = store
            return backend, store
        cfg = mooncake_module.MooncakeStoreConfig.from_file(_json_path(self, enable_group_semantics=True))
        module = ModuleType("mooncake.store")
        setattr(module, "ReplicateConfig", rc_class)  # noqa: B010 - mypy: ModuleType has no static attr
        setattr(module, "MooncakeDistributedStore", lambda: store)  # noqa: B010
        _start(
            self,
            patch.object(mooncake_module.MooncakeStoreConfig, "load_from_env", return_value=cfg),
            patch.object(mooncake_module, "_mooncake_supports_group_semantics", return_value=True),
            patch.dict(sys.modules, {"mooncake.store": module}),
        )
        backend = memfabric_module.MooncakeMemFabricBackend(MagicMock())
        page = buf.DEVICE_BUFFER_ALIGNMENT
        BD, ML = buf.BufferDescriptor, buf.MemoryLocation  # noqa: N806
        backend.register_buffer(
            [
                BD(address=page, size_bytes=page, memory_location=ML.HOST, alignment_bytes=page),
                BD(address=4 * page, size_bytes=page, memory_location=ML.DEVICE, alignment_bytes=page),
            ]
        )
        return backend, store

    def test_compute_shares_isolates_and_degrades(self):
        backend = _bare_backend(self, enabled=True)
        # One chunk's TP/PP/DCP/KV-group/role shards share one group id (issue core).
        q = ("Qwen3-32B", "a" * 64)
        shards = [_whole_block_key(*q), _whole_block_key(*q, head_or_tp_rank=2), _whole_block_key(*q, dcp_rank=5)]
        shards += [_whole_block_key(*q, pp_rank=2), _whole_block_key(*q, cache_role="state")]
        shards += [_whole_block_key(*q, cache_family="swa", kv_cache_group_id=1)]
        ids = backend._compute_group_ids(shards)
        self.assertEqual(ids, [_group_id(*q)] * len(shards))  # all shards share one id, aligned
        distinct = [
            _whole_block_key("llama", "hash1"),
            _whole_block_key("llama", "hash2"),
            _whole_block_key("qwen", "hash1"),
        ]
        self.assertEqual(
            backend._compute_group_ids(distinct),
            [_group_id("llama", "hash1"), _group_id("llama", "hash2"), _group_id("qwen", "hash1")],
        )
        # Malformed keys map to "" (ungrouped) keeping order/length and warn once
        # across batches; empty input stays ungrouped (None); disabled short-circuits.
        mixed = [_whole_block_key("llama", "hash1"), "junk-key", _whole_block_key("llama", "hash2")]
        with patch(f"{_MODULE}.logger") as mock_logger:
            first = backend._compute_group_ids(mixed)
            second = backend._compute_group_ids(mixed)
        self.assertEqual(first, [_group_id("llama", "hash1"), "", _group_id("llama", "hash2")])
        self.assertEqual(second, first)
        self.assertEqual(len(_warnings(mock_logger, _UNPARSED)), 1)
        self.assertIsNone(backend._compute_group_ids([]))

    def test_enabled_put_injects_aligned_group_ids(self):
        # The final config the Store receives is aligned with the keys while the
        # physical keys/addrs/sizes stay untouched (issue acceptance), on both
        # whole-block paths; a malformed key still reaches the Store as "".
        keys = [_whole_block_key("llama", "hash1"), _whole_block_key("llama", "hash1", head_or_tp_rank=2), "junk-key"]
        addrs, sizes = [[1000], [2000], [3000]], [[16], [16], [16]]
        for kind in ("mooncake", "memfabric"):
            with self.subTest(kind=kind):
                backend, store = self._path_backend(kind, _GroupAwareReplicateConfig)
                with patch(f"{_MODULE}.logger") as mock_logger, patch(f"{_MF}.os._exit") as exit_spy:
                    result = backend.put(keys, addrs, sizes)
                exit_spy.assert_not_called()
                called_keys, called_addrs, called_sizes, config = store.batch_put_from_multi_buffers.call_args.args
                self.assertEqual((called_keys, called_addrs, called_sizes), (keys, addrs, sizes))
                self.assertEqual(list(config.group_ids), [_group_id("llama", "hash1"), _group_id("llama", "hash1"), ""])
                self.assertEqual(list(result), [True, True, True])
                self.assertEqual(len(_warnings(mock_logger, _UNPARSED)), 1)

    def test_default_off_put_never_touches_group_ids(self):
        # Class default (instance never ran __init__): no parse work, no inject.
        backend = _bare_backend(self, enabled=None)
        _start(self, patch.object(mooncake_module, "ReplicateConfig", _GroupAwareReplicateConfig))
        with patch.object(mooncake_module, "parse_model_name_and_hash_from_whole_block_key") as spy:
            result = backend.put([_whole_block_key(), "junk"], [[1000], [2000]], [[16], [16]])
        spy.assert_not_called()
        assert backend.store is not None
        self.assertIsNone(getattr(backend.store.batch_put_from_multi_buffers.call_args.args[3], "group_ids", None))
        self.assertEqual(result, [True, True])

    def test_init_resolves_probe_once(self):
        # Opt-in with an unsupported SDK degrades at __init__: warn once, stay
        # off, keep every later put ungrouped and parse-free; with support the
        # puts are tagged and no probe warning is logged.
        cfg = mooncake_module.MooncakeStoreConfig.from_file(_json_path(self, enable_group_semantics=True))
        real_parse = mooncake_module.parse_model_name_and_hash_from_whole_block_key
        for probe_ok in (False, True):
            with self.subTest(probe_ok=probe_ok):
                store = _store()
                spy = MagicMock(side_effect=real_parse)  # real values flow; call count observable
                logger = _start(
                    self,
                    patch.object(mooncake_module.MooncakeStoreConfig, "load_from_env", return_value=cfg),
                    patch.object(mooncake_module.MooncakeBackend, "_setup_store", return_value=store),
                    patch.object(mooncake_module.torch, "npu", MagicMock()),
                    patch.object(mooncake_module, "_mooncake_supports_group_semantics", return_value=probe_ok),
                    patch.object(mooncake_module, "ReplicateConfig", _GroupAwareReplicateConfig),
                    patch.object(mooncake_module, "parse_model_name_and_hash_from_whole_block_key", spy),
                    patch(f"{_MODULE}.logger"),
                )[-1]
                backend = mooncake_module.MooncakeBackend(MagicMock())
                self.assertIs(backend._group_semantics_enabled, probe_ok)
                keys = [_whole_block_key("llama", "hash1")]
                backend.put(keys, [[1000]], [[16]])
                backend.put(keys, [[1000]], [[16]])  # behavior stable across repeated puts
                calls = store.batch_put_from_multi_buffers.call_args_list
                if probe_ok:
                    self.assertEqual([list(c.args[3].group_ids) for c in calls], [[_group_id("llama", "hash1")]] * 2)
                else:
                    spy.assert_not_called()  # no per-key parse work while degraded
                    self.assertTrue(all(getattr(c.args[3], "group_ids", None) is None for c in calls))
                self.assertEqual(len(_warnings(logger, _PROBE)), 0 if probe_ok else 1)

    def test_put_survives_every_assignment_error(self):
        # _apply_group_ids forgives *any* rejection (old SDK AttributeError,
        # pybind11 TypeError, anything else): the batch still reaches the Store
        # ungrouped with real per-key results, never a whole-batch failure and
        # (MemFabric) never an os._exit worker teardown; the warning renders once.
        keys = [_whole_block_key("llama", "hash1"), _whole_block_key("llama", "hash2")]
        for kind in ("mooncake", "memfabric"):
            for fault in (AttributeError, TypeError, RuntimeError):
                with self.subTest(kind=kind, fault=fault.__name__):
                    backend, store = self._path_backend(kind, _rejecting_replicate_config(fault("injected")))
                    exit_spy = MagicMock()
                    with patch(f"{_MF}.os._exit", exit_spy), patch(f"{_MODULE}.logger") as mock_logger:
                        first = backend.put(keys, [[1000], [2000]], [[16], [16]])
                        second = backend.put(keys, [[1000], [2000]], [[16], [16]])
                    exit_spy.assert_not_called()
                    self.assertEqual(list(first), [True, True])
                    self.assertEqual(list(second), [True, True])  # real results, not whole-batch False
                    self.assertEqual(store.batch_put_from_multi_buffers.call_count, 2)
                    self.assertFalse(hasattr(store.batch_put_from_multi_buffers.call_args.args[3], "group_ids"))
                    warns = _warnings(mock_logger, _ASSIGN)
                    self.assertEqual(len(warns), 1)  # one warning across both puts
                    self.assertIn(f"error={fault.__name__}", warns[0])

    def test_two_tp_ranks_tag_one_chunk_with_the_same_group(self):
        # C4 real chain _handle_request -> put -> Store: each TP rank PUTs
        # different physical keys for one logical chunk; both final configs must
        # name one identical group, exactly matching the chunk hashes.

        def send(rank: int):
            backend, store = self._path_backend("mooncake", _GroupAwareReplicateConfig)
            thread = KVCacheStoreSendingThread(backend, _SendPathDatabase("llama", rank), 16, rank, put_step=1)
            req = ReqMeta(req_id="r1", token_len_chunk=32, block_ids=[1, 2], block_hashes=["h0", "h1"])
            thread.add_stored_request(req)
            thread.request_queue.put(req)
            thread._handle_request(req)
            return store

        rank_key = lambda h, r: PoolKey(KeyMetadata("llama", r, 0, 0), h).to_string()  # noqa: E731
        keys0, _, _, config0 = send(0).batch_put_from_multi_buffers.call_args.args
        keys1, _, _, config1 = send(1).batch_put_from_multi_buffers.call_args.args
        self.assertEqual(keys0, [rank_key("h0", 0), rank_key("h1", 0)])
        self.assertEqual(keys1, [rank_key("h0", 1), rank_key("h1", 1)])
        self.assertNotEqual(keys0, keys1)  # genuinely different physical keys
        self.assertEqual(list(config0.group_ids), list(config1.group_ids))
        self.assertEqual(list(config1.group_ids), [_group_id("llama", "h0"), _group_id("llama", "h1")])

    # (8) MemFabric safety boundary: only the group_ids assignment is forgiven (C13)
    def test_memfabric_transfer_failure_still_terminates_the_worker(self):
        # With group semantics active a Store transfer failure keeps its
        # "DMA state unknown" meaning and still ends the worker (mirrors
        # test_mooncake_memfabric.test_unconfirmed_transfer_stops_without_releasing_buffers).
        backend, store = self._path_backend("memfabric", _GroupAwareReplicateConfig)
        store.batch_put_from_multi_buffers.side_effect = RuntimeError("link down mid-DMA")
        exit_stub = MagicMock(side_effect=SystemExit(1))
        with (
            patch(f"{_MF}.os._exit", exit_stub),
            patch(f"{_MODULE}.logger"),
            self.assertRaises(SystemExit),
        ):
            backend.put([_whole_block_key("llama", "hash1")], [[100]], [[8]])
        exit_stub.assert_called_once_with(1)


class _SendPathDatabase(ChunkedTokenDatabase):
    """Real ChunkedTokenDatabase producing genuine whole-block keys."""

    def __init__(self, model: str, head_or_tp_rank: int, block_size: int = 16):
        super().__init__([KeyMetadata(model, head_or_tp_rank, 0, 0)], [block_size], None)
        self.set_group_buffers({0: [1000]}, {0: [block_size]}, {0: [1]}, group_num_layers={0: 1})
