#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import json
import os
import sys
import tempfile
import threading
import unittest
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    backend_map,
    get_backend_class,
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import base as backend_base
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import memcache_backend as memcache_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend as mooncake_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    parse_qos_from_extra_config,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    MemcacheBackend,
    MmcDirect,
    _inject_device_ub_qos,
    _validate_device_ub_qos,
    make_full_key,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import (
    DEFAULT_TENANT_ID,
    MooncakeBackend,
    MooncakeStoreConfig,
    SsdPrefetchConf,
    _convert_to_bytes,
    _inject_store_qos,
    _parse_global_segment_size,
    _resolve_ssd_prefetch,
    _ssd_setup_kwargs,
    _validate_store_qos,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend import (
    YuanrongBackend,
    YuanrongConfig,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation


@pytest.mark.parametrize("name,value", [("COPY_L2G", 0), ("COPY_G2L", 1), ("COPY_G2H", 2), ("COPY_H2G", 3)])
# Verify MmcDirect names and wire values remain bidirectionally consistent.
def test_memcache_copy_direction_wire_values(name, value):
    direction = MmcDirect[name]
    assert direction.value == value
    assert MmcDirect(value) is direction
    assert len(MmcDirect) == 4


# Verify set_device binds the selected NPU without initializing the store.
def test_memcache_binds_captured_device_without_initializing_store(monkeypatch):
    device_id = 1
    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend.device_id = device_id
    device_calls: list[int] = []
    initialize_calls = []
    monkeypatch.setattr(memcache_module.torch, "npu", SimpleNamespace(set_device=device_calls.append))
    with patch.object(MemcacheBackend, "ensure_initialized", side_effect=lambda: initialize_calls.append(True)):
        backend.set_device()
    assert device_calls == [device_id]
    assert initialize_calls == []


# Verify fabric-memory setup avoids a private transfer engine in both memory modes.
def test_mooncake_fabric_setup_never_creates_private_transfer_engine(monkeypatch):
    contribute_memory = True
    monkeypatch.setenv("ASCEND_ENABLE_USE_FABRIC_MEM", "1")
    monkeypatch.setenv("ASCEND_GLOBAL_RESOURCE_CONFIG", "")
    config = _make_mooncake_store_config(global_segment_size=1024, local_buffer_size=512)
    store = MagicMock()
    engine = MagicMock()
    setup_calls = []
    transfer_engine_calls = []

    # Bind leaf dependencies at execution time: whole-suite collection may
    # replace torch.npu or mooncake modules after this file was imported.
    package, store_module = ModuleType("mooncake"), ModuleType("mooncake.store")
    package.__dict__.update(__path__=[], store=store_module)
    store_module.__dict__["MooncakeDistributedStore"] = MagicMock(return_value=store)
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)
    monkeypatch.setattr(mooncake_module, "global_te", engine)
    monkeypatch.setattr(mooncake_module, "get_global_rank", lambda: 0)
    monkeypatch.setattr(mooncake_module, "get_ip", lambda: "10.0.0.7")

    def setup(**kwargs):
        setup_calls.append(kwargs)
        return 0

    store.setup.side_effect = setup
    engine.get_transfer_engine.side_effect = lambda *args, **kwargs: transfer_engine_calls.append((args, kwargs))
    with (
        patch.object(MooncakeStoreConfig, "load_from_env", return_value=config),
        patch.object(
            mooncake_module.torch,
            "npu",
            SimpleNamespace(current_device=lambda: 0, set_device=lambda device_id: None),
        ),
    ):
        backend = MooncakeBackend(MagicMock(), contribute_memory=contribute_memory)
    assert backend.store is store
    assert backend._use_fabric_mem
    assert backend._store_initialized
    assert len(setup_calls) == 1
    assert transfer_engine_calls == []
    kwargs = setup_calls[0]
    assert kwargs["local_buffer_size"] == 0
    assert kwargs["global_segment_size"] == (config.global_segment_size if contribute_memory else 0)
    assert "engine" not in kwargs
    assert backend.local_seg == "10.0.0.7"


def test_yuanrong_scheduler_needs_neither_sdk_config_nor_npu():
    with (
        patch.object(YuanrongConfig, "load_from_env") as load_config,
        patch.object(backend_base.torch, "npu") as npu,
        patch.object(sys.modules["yr.datasystem.hetero_client"], "HeteroClient") as client,
    ):
        backend = YuanrongBackend.create_scheduler_client(MagicMock())
        assert backend.device_id is None
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
        backend.close()
    load_config.assert_not_called()
    client.assert_not_called()
    npu.current_device.assert_not_called()
    npu.set_device.assert_not_called()


def _format_log_call(call):
    args = call.args
    return args[0] % args[1:]


class _FakeTextFile:
    """Minimal context-managed iterable standing in for ``open()`` output."""

    def __init__(self, lines: list[str]):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        return iter(self._lines)


# =========================================================================
# Backend ABC
# =========================================================================
class TestBackendABC(unittest.TestCase):
    def test_cannot_instantiate(self):
        with self.assertRaises(TypeError):
            Backend(MagicMock())  # type: ignore[abstract]


class TestBackendDeviceBinding(unittest.TestCase):
    def test_memcache_scheduler_factory_does_not_create_npu_context(self):
        npu = MagicMock()
        parallel_config = SimpleNamespace(assigned_physical_gpu_ids=[5])
        store = MagicMock()
        store.init.return_value = 0
        with (
            patch.object(memcache_module.torch, "npu", npu),
            patch.object(backend_base, "set_assigned_physical_gpu_ids"),
            patch.object(
                backend_base.current_platform,
                "logical_device_id_to_visible_device_id",
                return_value=2,
            ),
            patch.object(memcache_module, "_validate_device_ub_qos"),
            patch.object(sys.modules["memcache_hybrid"], "DistributedObjectStore", return_value=store, create=True),
            patch.object(memcache_module.time, "sleep"),
        ):
            backend = MemcacheBackend.create_scheduler_client(parallel_config)

        self.assertEqual(backend.device_id, 2)
        self.assertIs(backend.store, store)
        store.init.assert_called_once_with(2, init_bm=False)
        npu.current_device.assert_not_called()
        npu.set_device.assert_not_called()

    def test_memcache_scheduler_data_factory_initializes_data_plane(self):
        npu = MagicMock()
        parallel_config = SimpleNamespace(assigned_physical_gpu_ids=[5])
        store = MagicMock()
        store.init.return_value = 0
        with (
            patch.object(memcache_module.torch, "npu", npu),
            patch.object(backend_base, "set_assigned_physical_gpu_ids"),
            patch.object(
                backend_base.current_platform,
                "logical_device_id_to_visible_device_id",
                return_value=2,
            ),
            patch.object(memcache_module, "_validate_device_ub_qos"),
            patch.object(sys.modules["memcache_hybrid"], "DistributedObjectStore", return_value=store, create=True),
            patch.object(memcache_module.time, "sleep"),
        ):
            backend = MemcacheBackend.create_scheduler_data_client(parallel_config)

        self.assertEqual(backend.device_id, 2)
        self.assertIs(backend.store, store)
        store.init.assert_called_once_with(2, init_bm=True)
        npu.set_device.assert_called_once_with(2)

    def test_scheduler_device_id_does_not_bind_assigned_device(self):
        npu = MagicMock()
        parallel_config = SimpleNamespace(assigned_physical_gpu_ids=[5])
        with (
            patch.object(backend_base.torch, "npu", npu),
            patch.object(backend_base, "set_assigned_physical_gpu_ids") as set_ids,
            patch.object(
                backend_base.current_platform,
                "logical_device_id_to_visible_device_id",
                return_value=2,
            ),
        ):
            device_id = backend_base.get_scheduler_device_id(parallel_config)  # type: ignore[arg-type]

        self.assertEqual(device_id, 2)
        set_ids.assert_called_once_with([5])
        npu.current_device.assert_not_called()
        npu.set_device.assert_not_called()

    def test_scheduler_device(self):
        for assigned_ids, expected in (([5], 2), (None, 3)):
            with self.subTest(assigned_ids=assigned_ids):
                npu = MagicMock()
                npu.current_device.return_value = 3
                parallel_config = SimpleNamespace(assigned_physical_gpu_ids=assigned_ids)
                with (
                    patch.object(backend_base.torch, "npu", npu),
                    patch.object(backend_base, "set_assigned_physical_gpu_ids") as set_ids,
                    patch.object(
                        backend_base.current_platform,
                        "logical_device_id_to_visible_device_id",
                        return_value=2,
                    ),
                ):
                    backend_base.set_scheduler_device(parallel_config)  # type: ignore[arg-type]

                npu.set_device.assert_called_once_with(expected)
                if assigned_ids is not None:
                    set_ids.assert_called_once_with(assigned_ids)
                    npu.current_device.assert_not_called()


# =========================================================================
# Backend registry
# =========================================================================
class TestBackendRegistry(unittest.TestCase):
    """Resolve backend classes without constructing their store clients."""

    def test_get_backend_class_resolves_layerwise_capabilities(self):
        expected = {"memcache": "gva", "mooncake": "block_key"}
        for backend_name, data_plane in expected.items():
            with self.subTest(backend=backend_name):
                backend_class = get_backend_class(backend_name)
                assert backend_class is not None
                self.assertEqual(backend_class.layerwise_data_plane, data_plane)

    def test_get_backend_class_normalizes_name(self):
        for backend_name in ("MEMCACHE", " Memcache ", "MOONCAKE", " Mooncake "):
            with self.subTest(backend=backend_name):
                self.assertIsNotNone(get_backend_class(backend_name))

    def test_get_backend_class_returns_none_for_unknown_backend(self):
        self.assertIsNone(get_backend_class("nonexistent"))
        yuanrong_backend = get_backend_class("yuanrong")
        assert yuanrong_backend is not None
        self.assertIsNone(yuanrong_backend.layerwise_data_plane)

    def test_resolve_backend_defaults_to_mooncake_and_accepts_mixed_case(self):
        for extra_config, expected in (
            ({}, ("mooncake", MooncakeBackend)),
            ({"backend": "Mooncake"}, ("mooncake", MooncakeBackend)),
            ({"backend": "MEMCACHE"}, ("memcache", MemcacheBackend)),
        ):
            with self.subTest(extra_config=extra_config):
                self.assertEqual(resolve_backend(extra_config), expected)

    def test_resolve_backend_preserves_rejection_of_unknown_and_padded_names(self):
        for backend_name in ("unknown", " Mooncake "):
            with self.subTest(backend=backend_name):
                self.assertEqual(resolve_backend({"backend": backend_name}), (backend_name.lower(), None))


def _make_mooncake_store_config(**overrides) -> MooncakeStoreConfig:
    """Build MooncakeStoreConfig via from_file(); inherits from_file() defaults."""
    config = dict(overrides)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(config, f)
        f.flush()
        path = f.name
    try:
        return MooncakeStoreConfig.from_file(path)
    finally:
        os.unlink(path)


class _FakeExistOptions:
    """Stand-in for mooncake.store.ExistOptions where a real instance is needed."""

    def __init__(self):
        self.prefetch_to_memory = False


# =========================================================================
# MooncakeStoreConfig
# =========================================================================
class TestMooncakeStoreConfig(unittest.TestCase):
    def test_from_file(self):
        cfg = _make_mooncake_store_config(
            metadata_server="127.0.0.1:2379",
            global_segment_size="2GB",
            local_buffer_size="1GB",
            protocol="ascend",
            device_name="npu0",
            master_server_address="127.0.0.1:8080",
        )
        self.assertEqual(cfg.global_segment_size, 2 * 1024**3)
        self.assertEqual(cfg.local_buffer_size, 1024**3)
        self.assertEqual(cfg.device_name, "npu0")

        defaults = _make_mooncake_store_config()
        self.assertEqual(defaults.protocol, "ascend")
        self.assertEqual(defaults.device_name, "")
        self.assertFalse(defaults.enable_ssd_offload)
        self.assertEqual(defaults.tenant_id, DEFAULT_TENANT_ID)

        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        ssd = _make_mooncake_store_config(enable_ssd_offload=True, ssd_offload_path=ssd_path)
        self.assertEqual(ssd.ssd_offload_path, ssd_path)

    def test_from_file_normalizes_tenant_id(self):
        for value, expected in (
            (None, DEFAULT_TENANT_ID),
            ("", DEFAULT_TENANT_ID),
            ("   ", DEFAULT_TENANT_ID),
            ("tenant-a", "tenant-a"),
            ("  tenant-a  ", "tenant-a"),
        ):
            with self.subTest(value=value):
                cfg = _make_mooncake_store_config(tenant_id=value)
                self.assertEqual(cfg.tenant_id, expected)

    def test_from_file_rejects_non_string_tenant_id(self):
        with self.assertRaisesRegex(TypeError, "tenant_id must be a string or null"):
            _make_mooncake_store_config(tenant_id=False)

    def test_ssd_offload_validation(self):
        for path in ("relative/path", None):
            with self.subTest(path=path), self.assertRaises(ValueError):
                kwargs = {"ssd_offload_path": path} if path else {}
                _make_mooncake_store_config(enable_ssd_offload=True, **kwargs)

    @staticmethod
    def _writable_ssd_path() -> str:
        return tempfile.mkdtemp(prefix="mooncake_ssd_ut_")

    def test_ssd_setup_kwargs(self):
        target = (
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
            "mooncake_backend._mooncake_setup_supports_ssd_offload"
        )
        with patch(target, return_value=False):
            self.assertEqual(_ssd_setup_kwargs(_make_mooncake_store_config()), {})

        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(enable_ssd_offload=True, ssd_offload_path=ssd_path)
        with patch(target, return_value=False), self.assertRaises(RuntimeError):
            _ssd_setup_kwargs(cfg)
        with patch(target, return_value=True):
            self.assertEqual(
                _ssd_setup_kwargs(cfg),
                {"enable_ssd_offload": True, "ssd_offload_path": ssd_path},
            )

    def test_from_file_ssd_prefetch_default_off(self):
        cfg = _make_mooncake_store_config()
        self.assertFalse(cfg.enable_ssd_prefetch)
        self.assertIsNone(cfg.ssd_prefetch_cooldown_sec)
        self.assertIsNone(cfg.ssd_prefetch_dedup_ttl_sec)

    def test_from_file_ssd_prefetch_enabled(self):
        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True,
            ssd_offload_path=ssd_path,
            enable_ssd_prefetch=True,
            ssd_prefetch_cooldown_sec=5,
            ssd_prefetch_dedup_ttl_sec=30,
        )
        self.assertTrue(cfg.enable_ssd_prefetch)
        self.assertEqual(cfg.ssd_prefetch_cooldown_sec, 5)
        self.assertEqual(cfg.ssd_prefetch_dedup_ttl_sec, 30)

    def test_from_file_ssd_prefetch_with_null_values(self):
        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True,
            ssd_offload_path=ssd_path,
            enable_ssd_prefetch=True,
            ssd_prefetch_cooldown_sec=None,
            ssd_prefetch_dedup_ttl_sec=None,
        )
        self.assertTrue(cfg.enable_ssd_prefetch)
        self.assertIsNone(cfg.ssd_prefetch_cooldown_sec)
        self.assertIsNone(cfg.ssd_prefetch_dedup_ttl_sec)

    def test_prefetch_cooldown_forwarded_when_set(self):
        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True,
            ssd_offload_path=ssd_path,
            ssd_prefetch_cooldown_sec=5,
        )
        probe = (
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
            "mooncake_backend._mooncake_supports_exist_prefetch"
        )
        dict_probe = (
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
            "mooncake_backend._mooncake_setup_has_config_dict"
        )
        with patch(probe, return_value=True), patch(dict_probe, return_value=True):
            conf = _resolve_ssd_prefetch(cfg, contribute_memory=True)
        self.assertEqual(conf.knobs["ssd_prefetch_cooldown_sec"], 5)

    def test_prefetch_knobs_omitted_when_unset(self):
        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(enable_ssd_offload=True, ssd_offload_path=ssd_path)
        probe = (
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
            "mooncake_backend._mooncake_supports_exist_prefetch"
        )
        with patch(probe, return_value=True):
            conf = _resolve_ssd_prefetch(cfg, contribute_memory=True)
        self.assertEqual(conf.knobs, {})

    def test_prefetch_knobs_omitted_without_exist_options(self):
        ssd_path = TestMooncakeStoreConfig._writable_ssd_path()
        self.addCleanup(lambda: os.rmdir(ssd_path))
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True,
            ssd_offload_path=ssd_path,
            enable_ssd_prefetch=True,
            ssd_prefetch_cooldown_sec=5,
            ssd_prefetch_dedup_ttl_sec=30,
        )
        probe = (
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
            "mooncake_backend._mooncake_supports_exist_prefetch"
        )
        with patch(probe, return_value=False):
            conf = _resolve_ssd_prefetch(cfg, contribute_memory=True)
        self.assertEqual(conf.knobs, {})
        self.assertFalse(conf.enabled)

    def test_load_from_env(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            MooncakeStoreConfig.load_from_env()

        config = {"metadata_server": "host:1234", "master_server_address": "host:5678"}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config, f)
            f.flush()
            path = f.name

        try:
            with patch.dict(os.environ, {"MOONCAKE_CONFIG_PATH": path}):
                cfg = MooncakeStoreConfig.load_from_env()
                self.assertEqual(cfg.metadata_server, "host:1234")
        finally:
            os.unlink(path)


class TestParseGlobalSegmentSize(unittest.TestCase):
    def test_valid_values(self):
        cases = [
            (1024, 1024),
            ("2GB", 2 * 1024**3),
            ("512MB", 512 * 1024**2),
            ("256KB", 256 * 1024),
            ("4096B", 4096),
            ("2048", 2048),
            (2048.0, 2048),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_parse_global_segment_size(value), expected)

    def test_invalid_values(self):
        for value, error in [("", ValueError), ("abcGB", ValueError), (None, TypeError)]:
            with self.subTest(value=value), self.assertRaises(error):
                _parse_global_segment_size(value)  # type: ignore[arg-type]


class TestConvertToBytes(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(_convert_to_bytes("10", 1, "10"), 10)
        self.assertEqual(_convert_to_bytes("1.5", 1024, "1.5KB"), int(1.5 * 1024))

    def test_invalid_number(self):
        with self.assertRaises(ValueError):
            _convert_to_bytes("abc", 1, "abc")


# =========================================================================
# YuanrongConfig
# =========================================================================
class TestYuanrongConfig(unittest.TestCase):
    def _write_config(self, **overrides):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(overrides, f)
        self.addCleanup(os.remove, path)
        return path

    def test_worker_address_and_timeouts_with_sdk_options(self):
        path = self._write_config(
            worker_addr="host:1234",
            tenant_id="test-tenant",
            connect_timeout_ms=12000,
            req_timeout_ms=8000,
        )
        with patch.object(sys.modules[YuanrongConfig.__module__], "split_host_port", return_value=("host", 1234)):
            cfg = YuanrongConfig.from_file(path)
        self.assertEqual((cfg.host, cfg.port), ("host", 1234))
        self.assertEqual(
            cfg.client,
            {
                "tenant_id": "test-tenant",
                "connect_timeout_ms": 12000,
                "req_timeout_ms": 8000,
            },
        )


# =========================================================================
# MooncakeBackend (mocked store)
# =========================================================================
class TestMooncakeBackendSetup(unittest.TestCase):
    _MODULE_PATH = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend"

    def _make_backend(
        self,
        *,
        config: MooncakeStoreConfig,
        use_fabric_mem: bool,
        contribute_memory: bool = True,
    ) -> MooncakeBackend:
        backend = MooncakeBackend.__new__(MooncakeBackend)
        backend._store_init_lock = threading.Lock()
        backend.device_id = 0
        backend.parallel_config = MagicMock()
        backend.config = config
        backend.local_seg = None
        backend._use_fabric_mem = use_fabric_mem
        backend._use_store_independent_te = False
        backend._contribute_memory = contribute_memory
        backend._registered_regions = {}
        return backend

    def _setup_store(self, backend: MooncakeBackend, store: MagicMock, global_rank: int = 3):
        transfer_engine = MagicMock()
        transfer_engine.get_rpc_port.return_value = 50052
        fake_store_module = sys.modules["mooncake.store"]
        with (
            patch.object(
                fake_store_module,
                "MooncakeDistributedStore",
                return_value=store,
                create=True,
            ),
            patch(f"{self._MODULE_PATH}.get_ip", return_value="10.0.0.7"),
            patch(f"{self._MODULE_PATH}.global_te") as mock_global_te,
            patch(f"{self._MODULE_PATH}.get_global_rank", return_value=global_rank),
            patch(
                f"{self._MODULE_PATH}._mooncake_setup_supports_ssd_offload",
                return_value=True,
            ),
        ):
            mock_global_te.get_transfer_engine.return_value = transfer_engine
            return backend._setup_store()

    def test_independent_store_preference_uses_registered_segment(self):
        for hostname, expected in (("10.0.0.7:50053", "10.0.0.7:50053"), ("", "10.0.0.7"), (None, "10.0.0.7")):
            with self.subTest(hostname=hostname):
                backend = self._make_backend(
                    config=_make_mooncake_store_config(preferred_segment=True), use_fabric_mem=False
                )
                backend._use_store_independent_te = True
                store = MagicMock()
                store.setup.return_value = 0
                if hostname is None:
                    del store.get_hostname
                else:
                    store.get_hostname.return_value = hostname

                self._setup_store(backend, store)

                self.assertEqual(backend.local_seg, expected)

    def test_dp_clients_use_distinct_ssd_paths_and_log_actual_directories(self):
        for use_fabric_mem, use_store_independent_te in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(use_fabric_mem=use_fabric_mem, use_store_independent_te=use_store_independent_te),
                tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path,
                patch(f"{self._MODULE_PATH}.logger") as mock_logger,
            ):
                config = _make_mooncake_store_config(
                    tenant_id="tenant-a",
                    enable_ssd_offload=True,
                    ssd_offload_path=ssd_path,
                )
                setup_calls: list[dict[str, Any]] = []
                owned_paths: set[str] = set()

                def setup(setup_calls=setup_calls, owned_paths=owned_paths, **kwargs):
                    setup_calls.append(kwargs)
                    if kwargs.get("enable_ssd_offload", False):
                        path = kwargs["ssd_offload_path"]
                        if path in owned_paths:
                            return -1  # Mooncake rejects a second live owner.
                        owned_paths.add(path)
                    return 0

                for dp_rank in range(2):
                    for contribute_memory in (False, True):
                        backend = self._make_backend(
                            config=config,
                            use_fabric_mem=use_fabric_mem,
                            contribute_memory=contribute_memory,
                        )
                        backend._use_store_independent_te = use_store_independent_te
                        store = MagicMock()
                        store.setup.side_effect = setup
                        self.assertIs(self._setup_store(backend, store, global_rank=dp_rank), store)

                self.assertEqual(len(setup_calls), 4)
                for scheduler_setup in setup_calls[::2]:
                    self.assertEqual(scheduler_setup["protocol"], "rpc_only")
                    self.assertNotIn("engine", scheduler_setup)
                    self.assertEqual(scheduler_setup["global_segment_size"], 0)
                    self.assertEqual(scheduler_setup["local_buffer_size"], 0)
                    self.assertNotIn("enable_ssd_offload", scheduler_setup)
                    self.assertNotIn("ssd_offload_path", scheduler_setup)
                for rank, worker_setup in enumerate(setup_calls[1::2]):
                    rank_path = os.path.join(ssd_path, f"rank_{rank}")
                    self.assertTrue(worker_setup["enable_ssd_offload"])
                    self.assertEqual(worker_setup["ssd_offload_path"], rank_path)
                    self.assertGreater(worker_setup["global_segment_size"], 0)
                    self.assertTrue(os.path.isdir(rank_path))
                self.assertTrue(all(kwargs["tenant_id"] == "tenant-a" for kwargs in setup_calls))
                self.assertEqual(owned_paths, {os.path.join(ssd_path, f"rank_{rank}") for rank in range(2)})
                self.assertEqual(config.ssd_offload_path, ssd_path)
                ssd_logs = [
                    _format_log_call(log_call)
                    for log_call in mock_logger.info.call_args_list
                    if log_call.args[0] == "Mooncake SSD offload enabled (Mode A): path=%s"
                ]
                self.assertEqual(
                    ssd_logs,
                    [
                        f"Mooncake SSD offload enabled (Mode A): path={os.path.join(ssd_path, f'rank_{rank}')}"
                        for rank in range(2)
                    ],
                )

    def test_setup_omits_default_tenant_for_all_memory_paths(self):
        for use_fabric_mem in (False, True):
            with self.subTest(use_fabric_mem=use_fabric_mem):
                backend = self._make_backend(
                    config=_make_mooncake_store_config(),
                    use_fabric_mem=use_fabric_mem,
                )
                backend.device_id = 3
                store = MagicMock()
                store.setup.return_value = 0

                with patch(f"{self._MODULE_PATH}.torch.npu.set_device") as set_device:
                    result = self._setup_store(backend, store)

                self.assertIs(result, store)
                self.assertNotIn("tenant_id", store.setup.call_args.kwargs)
                set_device.assert_called_once_with(3)

    def test_init_preserves_configured_engine_selection(self):
        config = _make_mooncake_store_config()
        for fabric_mem, resource_config, expected_fabric, expected_independent in (
            ("0", "", False, False),
            ("1", "{}", True, False),
            ("0", "{}", False, True),
        ):
            with (
                self.subTest(fabric_mem=fabric_mem, resource_config=resource_config),
                patch.dict(
                    os.environ,
                    {"ASCEND_ENABLE_USE_FABRIC_MEM": fabric_mem, "ASCEND_GLOBAL_RESOURCE_CONFIG": resource_config},
                ),
                patch.object(MooncakeStoreConfig, "load_from_env", return_value=config),
                patch.object(MooncakeBackend, "_setup_store", return_value=MagicMock()),
            ):
                backend = MooncakeBackend(MagicMock())
                self.assertEqual(backend._use_fabric_mem, expected_fabric)
                self.assertEqual(backend._use_store_independent_te, expected_independent)
                self.assertEqual(os.environ["ASCEND_ENABLE_USE_FABRIC_MEM"], fabric_mem)
                self.assertEqual(os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"], resource_config)

    def test_hisparse_reuses_store_engine_with_ub_ctp(self):
        with (
            patch.dict(os.environ, {"ASCEND_ENABLE_USE_FABRIC_MEM": "0"}),
            patch.object(MooncakeStoreConfig, "load_from_env", return_value=_make_mooncake_store_config()),
            patch.object(MooncakeBackend, "_setup_store") as setup_store,
            patch.object(mooncake_module, "global_te") as global_engine,
        ):
            os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = '{"comm_resource_config.protocol_desc":"ub_ctp"}'
            backend = MooncakeBackend(MagicMock(), extra_config={"backend": "mooncake"})
            store = setup_store.return_value
            backend._setup_store_kwargs(store, "host", {})
            self.assertNotIn("engine", store.setup.call_args.kwargs)
            store.register_buffer.return_value = 0
            backend.register_buffer([BufferDescriptor(address=100, size_bytes=8, memory_location=MemoryLocation.HOST)])
            store.register_buffer.assert_called_once_with(100, 8)
            global_engine.get_transfer_engine.assert_not_called()
            config = json.loads(os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"])
            self.assertEqual(config["comm_resource_config.protocol_desc"], "ub_ctp")

    def test_shared_engine_preserves_configured_pool_and_local_buffer(self):
        config = _make_mooncake_store_config()
        with (
            patch.dict(os.environ, {"ASCEND_ENABLE_USE_FABRIC_MEM": "0", "ASCEND_GLOBAL_RESOURCE_CONFIG": ""}),
            patch.object(MooncakeStoreConfig, "load_from_env", return_value=config),
            patch.object(MooncakeBackend, "_setup_store", return_value=MagicMock()),
        ):
            backend = MooncakeBackend(MagicMock())
            self.assertFalse(backend._use_fabric_mem)
            self.assertFalse(backend._use_store_independent_te)
            store = MagicMock()
            engine = MagicMock()
            with patch.object(mooncake_module, "global_te") as global_engine:
                global_engine.get_transfer_engine.return_value = engine
                backend._setup_store_kwargs(store, "host", {})
                self.assertIs(store.setup.call_args.kwargs["engine"], engine.get_engine.return_value)
                self.assertEqual(store.setup.call_args.kwargs["local_buffer_size"], config.local_buffer_size)
                self.assertEqual(store.setup.call_args.kwargs["global_segment_size"], config.global_segment_size)
                backend.register_buffer([BufferDescriptor(address=2**21, size_bytes=4096)])
                global_engine.register_buffer.assert_called_once_with([2**21], [4096])
            store.register_buffer.assert_not_called()

    def test_setup_forwards_tenant_for_all_memory_paths(self):
        for use_fabric_mem in (False, True):
            with self.subTest(use_fabric_mem=use_fabric_mem):
                backend = self._make_backend(
                    config=_make_mooncake_store_config(tenant_id="  tenant-a  "),
                    use_fabric_mem=use_fabric_mem,
                )
                store = MagicMock()
                store.setup.return_value = 0

                self._setup_store(backend, store)

                self.assertEqual(store.setup.call_args.kwargs["tenant_id"], "tenant-a")

    def test_setup_preserves_ssd_kwargs_with_tenant(self):
        with tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path:
            config = _make_mooncake_store_config(
                tenant_id="tenant-a",
                enable_ssd_offload=True,
                ssd_offload_path=ssd_path,
            )
            for use_fabric_mem in (False, True):
                with self.subTest(use_fabric_mem=use_fabric_mem):
                    backend = self._make_backend(
                        config=config,
                        use_fabric_mem=use_fabric_mem,
                    )
                    store = MagicMock()
                    store.setup.return_value = 0

                    self._setup_store(backend, store)

                    setup_kwargs = store.setup.call_args.kwargs
                    self.assertEqual(setup_kwargs["tenant_id"], "tenant-a")
                    self.assertIs(setup_kwargs["enable_ssd_offload"], True)
                    self.assertEqual(setup_kwargs["ssd_offload_path"], os.path.join(ssd_path, "rank_3"))

    def test_scheduler_client_forwards_tenant(self):
        config = _make_mooncake_store_config(tenant_id="tenant-a")
        for use_fabric_mem in (False, True):
            with self.subTest(use_fabric_mem=use_fabric_mem):
                backend = self._make_backend(
                    config=config,
                    use_fabric_mem=use_fabric_mem,
                    contribute_memory=False,
                )
                store = MagicMock()
                store.setup.return_value = 0

                self._setup_store(backend, store)

                setup_kwargs = store.setup.call_args.kwargs
                self.assertEqual(setup_kwargs["protocol"], "rpc_only")
                self.assertNotIn("engine", setup_kwargs)
                self.assertEqual(setup_kwargs["tenant_id"], "tenant-a")
                self.assertEqual(setup_kwargs["global_segment_size"], 0)
                self.assertEqual(setup_kwargs["local_buffer_size"], 0)

    def test_scheduler_client_skips_ssd_offload(self):
        for use_fabric_mem, use_store_independent_te in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(use_fabric_mem=use_fabric_mem, use_store_independent_te=use_store_independent_te),
                tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path,
            ):
                backend = self._make_backend(
                    config=_make_mooncake_store_config(
                        tenant_id="tenant-a",
                        enable_ssd_offload=True,
                        ssd_offload_path=ssd_path,
                    ),
                    use_fabric_mem=use_fabric_mem,
                    contribute_memory=False,
                )
                backend._use_store_independent_te = use_store_independent_te
                store = MagicMock()
                store.setup.return_value = 0

                self.assertIs(self._setup_store(backend, store), store)

                store.setup.assert_called_once()
                setup_kwargs = store.setup.call_args.kwargs
                self.assertEqual(setup_kwargs["protocol"], "rpc_only")
                self.assertNotIn("engine", setup_kwargs)
                self.assertNotIn("enable_ssd_offload", setup_kwargs)
                self.assertNotIn("ssd_offload_path", setup_kwargs)
                self.assertEqual(setup_kwargs["tenant_id"], "tenant-a")
                self.assertEqual(setup_kwargs["global_segment_size"], 0)
                self.assertEqual(setup_kwargs["local_buffer_size"], 0)
                self.assertEqual(os.listdir(ssd_path), [])

    def test_non_default_tenant_preserves_setup_type_error(self):
        setup_error = TypeError("setup(): incompatible function arguments")
        backend = self._make_backend(
            config=_make_mooncake_store_config(tenant_id="tenant-a"),
            use_fabric_mem=False,
        )
        store = MagicMock()
        store.setup.side_effect = setup_error

        with self.assertRaises(TypeError) as context:
            self._setup_store(backend, store)

        self.assertIs(context.exception, setup_error)

    def test_prefetch_requester_setup_without_local_ssd(self):
        # Cover a segment-zero worker and schedulers with either SSD setting.
        for contribute_memory, enable_ssd_offload in ((True, False), (False, False), (False, True)):
            for use_fabric_mem, use_store_independent_te in ((False, False), (True, False), (False, True)):
                with (
                    self.subTest(
                        contribute_memory=contribute_memory,
                        enable_ssd_offload=enable_ssd_offload,
                        use_fabric_mem=use_fabric_mem,
                        use_store_independent_te=use_store_independent_te,
                    ),
                    patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=True),
                    patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=True),
                    patch(f"{self._MODULE_PATH}._mooncake_exist_options_class", return_value=_FakeExistOptions),
                    patch(f"{self._MODULE_PATH}.os.makedirs") as makedirs,
                ):
                    config = _make_mooncake_store_config(
                        global_segment_size="0",
                        local_buffer_size=0,
                        tenant_id="tenant-a",
                        enable_ssd_offload=enable_ssd_offload,
                        ssd_offload_path="/tmp/standalone-holder",
                        enable_ssd_prefetch=True,
                        ssd_prefetch_cooldown_sec=5,
                        ssd_prefetch_dedup_ttl_sec=30,
                    )
                    backend = self._make_backend(
                        config=config,
                        use_fabric_mem=use_fabric_mem,
                        contribute_memory=contribute_memory,
                    )
                    backend._use_store_independent_te = use_store_independent_te
                    store = MagicMock()
                    store.setup.return_value = 0
                    store.register_buffer.return_value = 0
                    backend.store = self._setup_store(backend, store)

                    store.setup.assert_called_once()
                    args, kwargs = store.setup.call_args
                    self.assertEqual(kwargs, {})
                    payload = args[0]
                    self.assertEqual(payload["enable_ssd_prefetch"], "true")
                    self.assertEqual(payload["global_segment_size"], "0")
                    self.assertEqual(payload["local_buffer_size"], "0")
                    self.assertEqual(payload["tenant_id"], "tenant-a")
                    self.assertNotIn("enable_ssd_offload", payload)
                    self.assertNotIn("ssd_offload_path", payload)
                    self.assertNotIn("ssd_prefetch_cooldown_sec", payload)
                    self.assertNotIn("ssd_prefetch_dedup_ttl_sec", payload)
                    makedirs.assert_not_called()
                    self.assertTrue(backend._prefetch_conf.use_dict_setup)

                    backend._lazy_init = False
                    store.batch_is_exist.return_value = [1, 0, 1]
                    self.assertEqual(backend.exists(["k1", "missing", "k2"]), [1, 0, 1])
                    store.batch_is_exist.assert_called_once_with(
                        ["k1", "missing", "k2"], backend._prefetch_conf.options
                    )
                    assert backend._prefetch_conf.options is not None
                    self.assertTrue(backend._prefetch_conf.options.prefetch_to_memory)
                    with patch(f"{self._MODULE_PATH}.global_te") as global_te:
                        backend.register_buffer([BufferDescriptor(address=1234, size_bytes=4096)])
                    store.register_buffer.assert_called_once_with(1234, 4096)
                    global_te.register_buffer.assert_not_called()

    def test_prefetch_requester_setup_requires_sdk_capabilities(self):
        for contribute_memory in (False, True):
            for supports_options, supports_config_dict in ((False, True), (True, False)):
                with (
                    self.subTest(
                        contribute_memory=contribute_memory,
                        supports_options=supports_options,
                        supports_config_dict=supports_config_dict,
                    ),
                    patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=supports_options),
                    patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=supports_config_dict),
                    patch(f"{self._MODULE_PATH}.logger") as logger,
                ):
                    backend = self._make_backend(
                        config=_make_mooncake_store_config(global_segment_size="0", enable_ssd_prefetch=True),
                        use_fabric_mem=False,
                        contribute_memory=contribute_memory,
                    )
                    store = MagicMock()
                    store.setup.return_value = 0
                    backend.store = self._setup_store(backend, store)
                    self.assertFalse(backend._prefetch_conf.enabled)
                    self.assertIsNone(backend._prefetch_conf.options)
                    self.assertFalse(backend._prefetch_conf.use_dict_setup)
                    self.assertEqual(store.setup.call_args.args, ())
                    self.assertNotIn("enable_ssd_prefetch", store.setup.call_args.kwargs)
                    logger.warning.assert_called_once()
                    self.assertIn("Prefetch will be disabled", logger.warning.call_args.args[0])

                    backend._lazy_init = False
                    store.batch_is_exist.return_value = [1, 0]
                    self.assertEqual(backend.exists(["k1", "missing"]), [1, 0])
                    store.batch_is_exist.assert_called_once_with(["k1", "missing"])

    def test_config_dict_forwards_prefetch_knobs_when_set(self):
        with tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path:
            config = _make_mooncake_store_config(
                enable_ssd_offload=True,
                ssd_offload_path=ssd_path,
                enable_ssd_prefetch=True,
                ssd_prefetch_cooldown_sec=5,
                ssd_prefetch_dedup_ttl_sec=30,
            )
            backend = self._make_backend(config=config, use_fabric_mem=False)
            store = MagicMock()
            store.setup.return_value = 0
            with (
                patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_exist_options_class", return_value=_FakeExistOptions),
            ):
                self._setup_store(backend, store)
            args, kwargs = store.setup.call_args
            self.assertEqual(kwargs, {})
            self.assertEqual(args[0]["ssd_prefetch_cooldown_sec"], "5")
            self.assertEqual(args[0]["ssd_prefetch_dedup_ttl_sec"], "30")
            self.assertEqual(args[0]["enable_ssd_prefetch"], "true")
            self.assertEqual(args[0]["enable_ssd_offload"], "true")
            self.assertTrue(backend._prefetch_conf.enabled)
            self.assertTrue(backend._prefetch_conf.use_dict_setup)

    def test_config_dict_omits_prefetch_knobs_when_unset(self):
        with tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path:
            config = _make_mooncake_store_config(
                enable_ssd_offload=True,
                ssd_offload_path=ssd_path,
                enable_ssd_prefetch=True,
            )
            backend = self._make_backend(config=config, use_fabric_mem=False)
            store = MagicMock()
            store.setup.return_value = 0
            with (
                patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_exist_options_class", return_value=_FakeExistOptions),
            ):
                self._setup_store(backend, store)
            payload = store.setup.call_args.args[0]
            self.assertNotIn("ssd_prefetch_cooldown_sec", payload)
            self.assertNotIn("ssd_prefetch_dedup_ttl_sec", payload)
            self.assertEqual(payload["enable_ssd_prefetch"], "true")

    def test_setup_omits_prefetch_knobs_without_exist_options(self):
        with tempfile.TemporaryDirectory(prefix="mooncake_ssd_ut_") as ssd_path:
            config = _make_mooncake_store_config(
                enable_ssd_offload=True,
                ssd_offload_path=ssd_path,
                enable_ssd_prefetch=True,
                ssd_prefetch_cooldown_sec=5,
            )
            backend = self._make_backend(config=config, use_fabric_mem=False)
            store = MagicMock()
            store.setup.return_value = 0
            with (
                patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=False),
                patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=True),
            ):
                self._setup_store(backend, store)
            self.assertIn("engine", store.setup.call_args.kwargs)
            self.assertNotIn("ssd_prefetch_cooldown_sec", store.setup.call_args.kwargs)
            self.assertNotIn("ssd_prefetch_dedup_ttl_sec", store.setup.call_args.kwargs)
            self.assertFalse(backend._prefetch_conf.enabled)
            self.assertFalse(backend._prefetch_conf.use_dict_setup)


class TestMooncakeSupportsExistPrefetch(unittest.TestCase):
    def setUp(self):
        mooncake_module._mooncake_exist_options_class.cache_clear()
        mooncake_module._mooncake_supports_exist_prefetch.cache_clear()

    def tearDown(self):
        mooncake_module._mooncake_exist_options_class.cache_clear()
        mooncake_module._mooncake_supports_exist_prefetch.cache_clear()

    def test_returns_true_when_exist_options_available(self):
        class ExistOptions:
            def __init__(self):
                self.prefetch_to_memory = False

        mock_module = MagicMock()
        mock_module.ExistOptions = ExistOptions
        with patch.dict("sys.modules", {"mooncake.store": mock_module}):
            self.assertTrue(mooncake_module._mooncake_supports_exist_prefetch())

    def test_returns_false_when_exist_options_missing(self):
        mock_module = MagicMock(spec=[])
        with patch.dict("sys.modules", {"mooncake.store": mock_module}):
            self.assertFalse(mooncake_module._mooncake_supports_exist_prefetch())


class TestMooncakeBackendMethods(unittest.TestCase):
    _MODULE_PATH = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend"

    def _make_backend(self):
        with (
            patch.dict(os.environ, {"MOONCAKE_CONFIG_PATH": "/dev/null"}),
            patch.object(MooncakeBackend, "__init__", lambda self, pc: None),
        ):
            backend = MooncakeBackend.__new__(MooncakeBackend)
            backend.device_id = 0
            backend.store = MagicMock()
            backend.config = MagicMock()
            backend.config.preferred_segment = False
            backend.config.prefer_alloc_in_same_node = True
            backend.local_seg = "127.0.0.1:1234"
            backend._lazy_init = False
            backend._store_initialized = True
            backend._use_fabric_mem = False
            backend._use_store_independent_te = False
            backend._prefetch_conf = SsdPrefetchConf.disabled()
            backend._store_init_lock = MagicMock()
            backend._uses_global_te = False
            backend._registered_regions = {}
            backend._released_regions = set()
            backend.local_seg = None
            return backend

    def _registered_mixed_backend(self):
        backend = self._make_backend()
        backend._use_store_independent_te = True
        backend.config.enable_ssd_offload = False
        backend.config.enable_ssd_prefetch = False
        store = backend.store
        store.register_buffer.return_value = 0
        store.unregister_buffer.return_value = 0
        store.close.return_value = 0
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=8, memory_location=MemoryLocation.HOST)])
        backend.register_buffer([BufferDescriptor(address=200, size_bytes=16)])
        store.reset_mock()
        return backend, store

    def test_close_mixed_store_keeps_process_exit_cleanup(self):
        backend, store = self._registered_mixed_backend()
        backend.close()
        self.assertIs(backend.store, store)
        self.assertEqual(store.method_calls, [])

    def test_close_device_store_keeps_process_exit_cleanup(self):
        backend = self._make_backend()
        backend._use_store_independent_te = True
        backend.store.register_buffer.return_value = 0
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=8)])
        backend.close()
        backend.store.unregister_buffer.assert_not_called()
        backend.store.close.assert_not_called()

    def test_recovery_release_mixed_store_after_sleep(self):
        backend, store = self._registered_mixed_backend()
        backend.unregister_kv_caches()
        backend.release_for_recovery()
        self.assertEqual(store.unregister_buffer.call_count, 2)
        store.close.assert_called_once_with()

    def test_mixed_unregister_retries_only_unfinished_regions(self):
        backend, store = self._registered_mixed_backend()
        store.unregister_buffer.side_effect = [0, -1, 0]
        with self.assertRaisesRegex(RuntimeError, "unregister_buffer"):
            backend.unregister_kv_caches()
        store.close.assert_not_called()
        backend.unregister_kv_caches()
        backend.release_for_recovery()
        self.assertEqual(store.unregister_buffer.call_args_list, [call(100), call(200), call(200)])
        store.close.assert_called_once_with()

    def test_failed_mixed_store_recovery_release_propagates(self):
        backend, store = self._registered_mixed_backend()
        store.close.side_effect = [-1, 0]
        with self.assertRaisesRegex(RuntimeError, "store close failed"):
            backend.release_for_recovery()
        self.assertIs(backend.store, store)
        backend.release_for_recovery()
        store.unregister_buffer.assert_not_called()
        self.assertIsNone(backend.store)

    def test_close_mixed_store_after_recovery_release(self):
        backend, store = self._registered_mixed_backend()
        backend.release_for_recovery()
        backend.close()
        store.close.assert_called_once_with()

    def test_mixed_store_transfers_original_addresses(self):
        backend, store = self._registered_mixed_backend()
        store.batch_put_from_multi_buffers.return_value = [0]
        store.batch_get_into_multi_buffers.return_value = [8]
        with patch.object(backend, "_build_replicate_config", return_value=None):
            for location, addr in [(MemoryLocation.HOST, 100), (MemoryLocation.DEVICE, 200)]:
                args = (["prefix"], [[addr, addr + 4]], [[4, 4]])
                self.assertEqual(backend.put(*args, memory_location=location), [True])
                store.batch_put_from_multi_buffers.assert_called_with(*args, None)
                self.assertEqual(backend.get(*args, memory_location=location), [0])
                store.batch_get_into_multi_buffers.assert_called_with(*args)

    def test_mixed_get_reuses_device_only_status_conversion(self):
        backend, store = self._registered_mixed_backend()
        plain = self._make_backend()
        for location, addr in [(MemoryLocation.HOST, 100), (MemoryLocation.DEVICE, 200)]:
            args = (["a", "b"], [[addr], [addr + 4]], [[4], [4]])
            for counts in ([4, 4], [0, 4], [3, -5], [5, 4], [4], [3, 5]):
                with self.subTest(location=location, counts=counts):
                    plain.store.batch_get_into_multi_buffers.return_value = counts
                    store.batch_get_into_multi_buffers.return_value = counts
                    self.assertEqual(backend.get(*args, memory_location=location), plain.get(*args))

    def test_mixed_get_propagates_store_failure_as_none(self):
        backend, store = self._registered_mixed_backend()
        store.batch_get_into_multi_buffers.side_effect = RuntimeError("GET failed")
        for location, addr in [(MemoryLocation.HOST, 100), (MemoryLocation.DEVICE, 200)]:
            self.assertIsNone(backend.get(["a"], [[addr]], [[4]], memory_location=location))

    def test_get_before_first_put_skips_lazy_store(self):
        backend = self._make_backend()
        backend._lazy_init = True
        backend._store_initialized = False
        backend.store = None

        with patch.object(backend, "ensure_initialized") as initialize:
            self.assertIsNone(backend.get(["a"], [[100]], [[8]]))
            initialize.assert_not_called()

    def test_device_only_get_keeps_original_status_conversion(self):
        backend = self._make_backend()
        backend.store.batch_get_into_multi_buffers.return_value = [3, 0, -5]
        result = backend.get(["a", "b", "c"], [[100], [104], [108]], [[4], [4], [4]])
        self.assertEqual(result, [0, 0, -5])

    def test_recovery_releases_partial_mixed_registration(self):
        for failure in (-1, RuntimeError("Failed to register buffer via store")):
            backend = self._make_backend()
            backend._use_store_independent_te = True
            backend.config.enable_ssd_offload = False
            backend.config.enable_ssd_prefetch = False
            store = backend.store
            store.register_buffer.side_effect = [0, failure]
            store.unregister_buffer.return_value = 0
            store.close.return_value = 0
            buffers = [
                BufferDescriptor(address=100, size_bytes=8),
                BufferDescriptor(address=200, size_bytes=16, memory_location=MemoryLocation.HOST),
            ]
            with self.assertRaisesRegex(RuntimeError, "Failed to register buffer via store"):
                backend.register_buffer(buffers)
            store.unregister_buffer.assert_not_called()
            store.close.assert_not_called()
            backend.unregister_kv_caches()
            backend.release_for_recovery()
            store.unregister_buffer.assert_called_once_with(100)
            store.close.assert_called_once_with()
            self.assertIsNone(backend.store)

    def test_retry_failed_unregister_after_partial_registration(self):
        backend = self._make_backend()
        backend._use_store_independent_te = True
        backend.config.enable_ssd_offload = False
        backend.config.enable_ssd_prefetch = False
        store = backend.store
        failure = RuntimeError("Host registration failed")
        store.register_buffer.side_effect = [0, failure]
        store.unregister_buffer.side_effect = [-1, 0]
        store.close.return_value = 0
        buffers = [
            BufferDescriptor(address=100, size_bytes=8),
            BufferDescriptor(address=200, size_bytes=16, memory_location=MemoryLocation.HOST),
        ]

        with self.assertRaises(RuntimeError) as caught:
            backend.register_buffer(buffers)
        self.assertIs(caught.exception, failure)
        with self.assertRaisesRegex(RuntimeError, "unregister_buffer failed"):
            backend.unregister_kv_caches()
        store.close.assert_not_called()

        backend.unregister_kv_caches()
        backend.release_for_recovery()
        self.assertEqual(store.unregister_buffer.call_args_list, [call(100), call(100)])
        store.close.assert_called_once_with()

    def test_device_only_registration_stops_at_first_failure(self):
        backend = self._make_backend()
        backend._use_store_independent_te = True
        store = backend.store
        store.register_buffer.side_effect = [-1, 0]
        buffers = [BufferDescriptor(address=100, size_bytes=8), BufferDescriptor(address=200, size_bytes=16)]

        with self.assertRaisesRegex(RuntimeError, "Failed to register buffer via store"):
            backend.register_buffer(buffers)
        store.register_buffer.assert_called_once_with(100, 8)
        self.assertFalse(backend._registered_regions)
        store.unregister_buffer.assert_not_called()
        store.close.assert_not_called()

    def test_device_registration_failure_preserves_previous_host_registration(self):
        backend, store = self._registered_mixed_backend()
        store.register_buffer.return_value = -1

        with self.assertRaisesRegex(RuntimeError, "Failed to register buffer via store"):
            backend.register_buffer([BufferDescriptor(address=300, size_bytes=32)])

        store.unregister_buffer.assert_not_called()
        store.close.assert_not_called()
        backend.unregister_kv_caches()
        backend.release_for_recovery()
        self.assertEqual(store.unregister_buffer.call_args_list, [call(100), call(200)])
        store.close.assert_called_once_with()

    def test_mixed_store_requires_independent_ddr_store(self):
        backend = self._make_backend()
        buffers = [BufferDescriptor(address=100, size_bytes=8, memory_location=MemoryLocation.HOST)]
        with self.assertRaisesRegex(ValueError, "Store-owned"):
            backend.register_buffer(buffers)
        backend._use_store_independent_te = True
        for offload, prefetch in [(True, False), (False, True)]:
            backend.config.enable_ssd_offload = offload
            backend.config.enable_ssd_prefetch = prefetch
            with self.assertRaisesRegex(ValueError, "DDR Store"):
                backend.register_buffer(buffers)
        backend.store.register_buffer.assert_not_called()

    def test_recovery_after_failed_first_host_registration(self):
        backend = self._make_backend()
        backend._use_store_independent_te = True
        backend.config.enable_ssd_offload = False
        backend.config.enable_ssd_prefetch = False
        store = backend.store
        store.register_buffer.return_value = -1
        store.close.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "Failed to register buffer via store"):
            backend.register_buffer([BufferDescriptor(address=100, size_bytes=8, memory_location=MemoryLocation.HOST)])
        store.close.assert_not_called()
        backend.release_for_recovery()
        store.unregister_buffer.assert_not_called()
        store.close.assert_called_once_with()

    def test_exists(self):
        b = self._make_backend()
        b.store.batch_is_exist.return_value = [1, 0]
        result = b.exists(["k1", "k2"])
        self.assertEqual(result, [1, 0])
        b.store.batch_is_exist.assert_called_once_with(["k1", "k2"])

    def test_exists_with_ssd_prefetch(self):
        b = self._make_backend()
        prefetch_options = object()
        b._prefetch_conf = SsdPrefetchConf(enabled=True, options=prefetch_options, knobs={}, use_dict_setup=False)
        b.store.batch_is_exist.return_value = [1, 0, 1]
        result = b.exists(["k1", "k2", "k3"])
        self.assertEqual(result, [1, 0, 1])
        b.store.batch_is_exist.assert_called_once_with(["k1", "k2", "k3"], prefetch_options)

    def test_resolve_disabled_by_config(self):
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True, ssd_offload_path="/tmp/ssd-prefetch", enable_ssd_prefetch=False
        )
        self.assertFalse(_resolve_ssd_prefetch(cfg, contribute_memory=True).enabled)

    def test_resolve_no_offload_still_initializes_prefetch(self):
        cfg = _make_mooncake_store_config(enable_ssd_offload=False, enable_ssd_prefetch=True)
        for contribute_memory in (False, True):
            with (
                self.subTest(contribute_memory=contribute_memory),
                patch(f"{self._MODULE_PATH}._mooncake_supports_exist_prefetch", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_setup_has_config_dict", return_value=True),
                patch(f"{self._MODULE_PATH}._mooncake_exist_options_class", return_value=_FakeExistOptions),
            ):
                conf = _resolve_ssd_prefetch(cfg, contribute_memory=contribute_memory)
            self.assertTrue(conf.enabled)
            self.assertTrue(conf.use_dict_setup)
            assert conf.options is not None
            self.assertTrue(conf.options.prefetch_to_memory)
            self.assertEqual(conf.knobs, {})

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
        "mooncake_backend._mooncake_supports_exist_prefetch",
        return_value=False,
    )
    def test_resolve_unsupported_mooncake(self, _mock):
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True, ssd_offload_path="/tmp/ssd-prefetch", enable_ssd_prefetch=True
        )
        self.assertFalse(_resolve_ssd_prefetch(cfg, contribute_memory=True).enabled)

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
        "mooncake_backend._mooncake_exist_options_class",
        return_value=_FakeExistOptions,
    )
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
        "mooncake_backend._mooncake_setup_has_config_dict",
        return_value=True,
    )
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend."
        "mooncake_backend._mooncake_supports_exist_prefetch",
        return_value=True,
    )
    def test_resolve_enabled(self, _mock, _mock_dict, _mock_cls):
        cfg = _make_mooncake_store_config(
            enable_ssd_offload=True, ssd_offload_path="/tmp/ssd-prefetch", enable_ssd_prefetch=True
        )
        self.assertTrue(_resolve_ssd_prefetch(cfg, contribute_memory=True).enabled)

    def test_remove_all_force(self):
        b = self._make_backend()
        for removed_count in (0, 3):
            with self.subTest(removed_count=removed_count):
                b.store.remove_all.reset_mock()
                b.store.remove_all.return_value = removed_count
                b.remove_all()
                b.store.remove_all.assert_called_once_with(force=True)

    def test_remove_all_reports_backend_failure(self):
        b = self._make_backend()
        b.store.remove_all.return_value = -1

        with self.assertRaisesRegex(RuntimeError, "Mooncake remove_all failed with code -1"):
            b.remove_all()

    def test_remove_all_skips_uninitialized_store(self):
        b = self._make_backend()
        b.store = None
        b._store_initialized = False
        b.remove_all()

    def test_batch_is_readable_uses_committed_object_state(self):
        b = self._make_backend()
        b.store.batch_is_exist.return_value = [1, 0]

        self.assertEqual(b.batch_is_readable(["k1", "k2"]), [True, False])

    def test_batch_is_readable_rejects_invalid_object_state(self):
        b = self._make_backend()
        b.store.batch_is_exist.return_value = [1, -1]

        with self.assertRaises(backend_base.BatchResultShapeError):
            b.batch_is_readable(["k1", "k2"])

    def test_transfers(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.logger"
        for operation, store_method in [
            ("put", "batch_put_from_multi_buffers"),
            ("get", "batch_get_into_multi_buffers"),
        ]:
            for result in ([0], [-1], RuntimeError("backend fail")):
                with self.subTest(operation=operation, result=result):
                    backend = self._make_backend()
                    method = getattr(backend.store, store_method)
                    if isinstance(result, Exception):
                        method.side_effect = result
                    else:
                        method.return_value = result
                    with patch(module) as logger:
                        transfer_result = getattr(backend, operation)(["k1"], [[100]], [[10]])
                    method.assert_called_once()
                    if result != [0]:
                        logger.error.assert_called()
                    if operation == "put":
                        expected = [True] if result == [0] else [False] if result == [-1] else False
                        self.assertEqual(transfer_result, expected)

    def test_register_buffer(self):
        b = self._make_backend()
        with (
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.global_te"
            ) as mock_te,
            patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.get_ip"),
        ):
            b.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
            mock_te.register_buffer.assert_called_once_with([100], [200])
            b.unregister_kv_caches()
            b.restore_kv_caches()
            mock_te.unregister_buffer.assert_called_once_with()
            mock_te.reregister_buffer.assert_called_once_with()
            b.store.unregister_buffer.assert_not_called()
            b.store.register_buffer.assert_not_called()

    def test_layerwise_put_start_passes_replicate_config(self):
        b = self._make_backend()
        b.config.preferred_segment = True
        b.config.prefer_alloc_in_same_node = False
        b.local_seg = "segment-0"
        b.store.batch_put_session_start.return_value = [0]
        replicate_config = MagicMock()
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.ReplicateConfig",
            return_value=replicate_config,
        ):
            result = b.batch_put_start(["k0"], [1024])

        self.assertEqual(result, [0])
        self.assertEqual(replicate_config.preferred_segment, "segment-0")
        self.assertFalse(replicate_config.prefer_alloc_in_same_node)
        b.store.batch_put_session_start.assert_called_once_with(["k0"], [1024], replicate_config)

    def test_layerwise_range_methods_are_aligned(self):
        b = self._make_backend()
        b.store.batch_put_from_multi_buffer_ranges.return_value = [0]
        b.store.batch_get_into_multi_buffer_ranges.return_value = [0]

        self.assertEqual(b.batch_copy_put(["k"], [[100]], [[16]], [[32]]), [0])
        result = b.batch_copy_get(["k"], [[200]], [[16]], [[32]])
        self.assertEqual(result, [0])
        self.assertIsNot(result, b.store.batch_get_into_multi_buffer_ranges.return_value)
        b.store.batch_put_from_multi_buffer_ranges.assert_called_once_with(["k"], [[100]], [[16]], [[32]])
        b.store.batch_get_into_multi_buffer_ranges.assert_called_once_with(["k"], [[200]], [[16]], [[32]])

    def test_layerwise_batch_normalizes_integral_results(self):
        class Code(int):
            pass

        b = self._make_backend()
        b.store.batch_get_session_start.return_value = iter([0, Code(-1)])
        results = b.batch_get_start(["a", "b"])
        self.assertEqual(results, [0, -1])
        self.assertIs(type(results[1]), int)

    def test_layerwise_batch_result_shape_is_rejected(self):
        b = self._make_backend()
        b.store.batch_get_session_start.return_value = []
        with self.assertRaisesRegex(RuntimeError, "returned 0 results for 1 keys"):
            b.batch_get_start(["k"])
        for invalid in (False, True, 1.0, "1", None):
            b.store.batch_get_session_start.return_value = [0, invalid]
            with self.subTest(value=invalid), self.assertRaisesRegex(backend_base.BatchResultShapeError, "non-integer"):
                b.batch_get_start(["a", "b"])

    def test_register_buffer_with_store_independent_te(self):
        b = self._make_backend()
        b._use_store_independent_te = True
        b.store.register_buffer.return_value = 0
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.global_te"
        ) as mock_te:
            b.register_buffer(
                [BufferDescriptor(address=100, size_bytes=200), BufferDescriptor(address=101, size_bytes=201)]
            )
            b.store.register_buffer.assert_any_call(100, 200)
            b.store.register_buffer.assert_any_call(101, 201)
            self.assertEqual(b.store.register_buffer.call_count, 2)
            b.store.unregister_buffer.return_value = 0
            b.unregister_kv_caches()
            b.restore_kv_caches()
            self.assertEqual(mock_te.mock_calls, [])

    def test_register_buffer_skips_fabric_mem(self):
        b = self._make_backend()
        b._use_fabric_mem = True
        b.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
        b.unregister_kv_caches()
        b.restore_kv_caches()
        b.store.unregister_buffer.assert_not_called()
        b.store.register_buffer.assert_not_called()

    def test_sleep_wake_retries_only_unfinished_store_registrations(self):
        buffers = [BufferDescriptor(address=100, size_bytes=8), BufferDescriptor(address=200, size_bytes=16)]
        for dict_setup in (False, True):
            with self.subTest(dict_setup=dict_setup):
                backend = self._make_backend()
                backend._use_store_independent_te = not dict_setup
                backend._prefetch_conf = SsdPrefetchConf(
                    enabled=False, options=None, knobs={}, use_dict_setup=dict_setup
                )
                store = backend.store
                store.register_buffer.return_value = 0
                backend.register_buffer(buffers)
                store.register_buffer.reset_mock()

                store.unregister_buffer.side_effect = [0, -1, 0]
                with self.assertRaisesRegex(RuntimeError, "unregister_buffer"):
                    backend.unregister_kv_caches()
                backend.unregister_kv_caches()
                backend.unregister_kv_caches()
                self.assertEqual(store.unregister_buffer.call_args_list, [call(100), call(200), call(200)])

                store.register_buffer.side_effect = [0, -1, 0]
                with self.assertRaisesRegex(RuntimeError, "register_buffer"):
                    backend.restore_kv_caches()
                backend.restore_kv_caches()
                backend.restore_kv_caches()
                self.assertEqual(store.register_buffer.call_args_list, [call(100, 8), call(200, 16), call(200, 16)])

    def test_setup_store_with_store_independent_te(self):
        b = self._make_backend()
        b._use_store_independent_te = True
        b._contribute_memory = True
        b.config = SimpleNamespace(
            metadata_server="P2PHANDSHAKE",
            global_segment_size=1024,
            local_buffer_size=2048,
            protocol="ascend",
            device_name="",
            master_server_address="127.0.0.1:50088",
            enable_ssd_offload=False,
            tenant_id="default",
            preferred_segment=False,
        )
        with (
            patch.object(sys.modules["mooncake.store"], "MooncakeDistributedStore", create=True) as mock_store_cls,
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.global_te"
            ) as mock_te,
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.get_ip",
                return_value="127.0.0.1",
            ),
        ):
            mock_store = mock_store_cls.return_value
            mock_store.setup.return_value = 0
            self.assertIs(b._setup_store(), mock_store)
            mock_te.get_transfer_engine.assert_not_called()
            mock_store.setup.assert_called_once()
            setup_kwargs = mock_store.setup.call_args.kwargs
            self.assertEqual(setup_kwargs["local_hostname"], "127.0.0.1")
            self.assertEqual(setup_kwargs["local_buffer_size"], 0)
            self.assertNotIn("engine", setup_kwargs)


# =========================================================================
# MooncakeBackend store QoS validation (ASCEND_GLOBAL_RESOURCE_CONFIG)
# =========================================================================
def _store_qos_env(qos) -> dict:
    return {"ASCEND_GLOBAL_RESOURCE_CONFIG": json.dumps({"store": {"comm_resource_config.qos": qos}})}


class TestMooncakeStoreQosValidation(unittest.TestCase):
    _ENV = "ASCEND_GLOBAL_RESOURCE_CONFIG"

    def test_unset_env_passes(self):
        with patch.dict(os.environ, {}, clear=True):
            _validate_store_qos()

    def test_valid_qos_values_pass(self):
        for qos in (0, 1, 2, 3, 4):
            with self.subTest(qos=qos), patch.dict(os.environ, _store_qos_env(qos)):
                _validate_store_qos()

    def test_out_of_range_qos_rejected(self):
        for qos in (8, -1):
            with (
                self.subTest(qos=qos),
                patch.dict(os.environ, _store_qos_env(qos)),
                self.assertRaisesRegex(ValueError, r"\[0, 7\]"),
            ):
                _validate_store_qos()

    def test_non_integer_qos_rejected(self):
        for qos in ("3", 2.5, True, None, [3]):
            with (
                self.subTest(qos=qos),
                patch.dict(os.environ, _store_qos_env(qos)),
                self.assertRaisesRegex(ValueError, "QoS must be an integer"),
            ):
                _validate_store_qos()

    def test_malformed_json_rejected(self):
        with patch.dict(os.environ, {self._ENV: "not-json"}), self.assertRaisesRegex(ValueError, "not valid JSON"):
            _validate_store_qos()

    def test_missing_store_qos_passes(self):
        # The top-level comm_resource_config.qos is not used by the KV pool and
        # must not be validated here.
        configs: tuple[dict, ...] = (
            {},
            {"comm_resource_config.qos": 8},
            {"store": {}},
            {"store": {"comm_resource_config.protocol_desc": "uboe:device"}},
            {"fabric_memory": {"max_capacity": 32}},
        )
        for config in configs:
            with self.subTest(config=config), patch.dict(os.environ, {self._ENV: json.dumps(config)}):
                _validate_store_qos()

    def test_init_rejects_invalid_store_qos(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"metadata_server": "192.168.0.1:2379"}, f)
            path = f.name
        try:
            env = {"MOONCAKE_CONFIG_PATH": path, **_store_qos_env(8)}
            with (
                patch.dict(os.environ, env),
                patch.object(MooncakeBackend, "_setup_store"),
                self.assertRaisesRegex(ValueError, r"\[0, 7\]"),
            ):
                MooncakeBackend(MagicMock())
        finally:
            os.unlink(path)


# =========================================================================
# QoS injection from kv_connector_extra_config
# =========================================================================
class TestExtraConfigQos(unittest.TestCase):
    def test_parse_qos_from_extra_config(self):
        self.assertIsNone(parse_qos_from_extra_config(None))
        self.assertIsNone(parse_qos_from_extra_config({}))
        self.assertIsNone(parse_qos_from_extra_config({"backend": "mooncake"}))
        for qos in range(8):
            with self.subTest(qos=qos):
                self.assertEqual(parse_qos_from_extra_config({"qos_priority": qos}), qos)

    def test_parse_qos_from_extra_config_rejects_invalid(self):
        for qos in (8, -1, "3", 2.5, True, None, [3]):
            with (
                self.subTest(qos=qos),
                self.assertRaisesRegex(ValueError, "kv_connector_extra_config"),
            ):
                parse_qos_from_extra_config({"qos_priority": qos})


def _qos_config(qos) -> dict | None:
    return None if qos is None else {"qos_priority": qos}


class TestMooncakeStoreQosInjection(unittest.TestCase):
    _ENV = "ASCEND_GLOBAL_RESOURCE_CONFIG"

    def test_inject_creates_config_when_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_store_qos(_qos_config(3))
            self.assertEqual(
                json.loads(os.environ[self._ENV]),
                {"store": {"comm_resource_config.qos": 3}},
            )

    def test_inject_noop_without_extra_config(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_store_qos(_qos_config(None))
            self.assertNotIn(self._ENV, os.environ)

    def test_default_preserves_pd_priority(self):
        with patch.dict(os.environ, {self._ENV: '{"comm_resource_config.qos": 1}'}):
            _inject_store_qos({})
            self.assertEqual(
                json.loads(os.environ[self._ENV]),
                {"comm_resource_config.qos": 1, "store": {"comm_resource_config.qos": 4}},
            )

    def test_default_preserves_store_priority(self):
        existing = _store_qos_env(2)
        with patch.dict(os.environ, existing):
            _inject_store_qos({})
            self.assertEqual(os.environ[self._ENV], existing[self._ENV])

    def test_inject_merges_into_existing_config(self):
        shared = {"comm_resource_config.protocol_desc": "uboe:device", "fabric_memory": {"max_capacity": 32}}
        store = {"comm_resource_config.protocol_desc": ["roce:device"], "comm_resource_config.listen_port": 16667}
        separate = {
            "comm_resource_config.protocol_desc": ["hccs:device"],
            "comm_resource_config.qos": 1,
            "store": store,
        }
        for existing, forwarded in ((shared, shared), (separate, store)):
            with self.subTest(existing=existing), patch.dict(os.environ, {self._ENV: json.dumps(existing)}):
                _inject_store_qos(_qos_config(4))
                # Mooncake passes only the store object to HIXL once it exists.
                expected_store = {**forwarded, "comm_resource_config.qos": 4}
                self.assertEqual(json.loads(os.environ[self._ENV]), {**existing, "store": expected_store})

    def test_inject_overrides_existing_qos(self):
        with (
            patch.dict(os.environ, _store_qos_env(1)),
            patch.object(mooncake_module, "logger") as mock_logger,
        ):
            _inject_store_qos(_qos_config(4))
            self.assertEqual(json.loads(os.environ[self._ENV])["store"], {"comm_resource_config.qos": 4})
            mock_logger.warning.assert_called_once()

    def test_inject_same_qos_does_not_warn(self):
        with (
            patch.dict(os.environ, _store_qos_env(3)),
            patch.object(mooncake_module, "logger") as mock_logger,
        ):
            _inject_store_qos(_qos_config(3))
            mock_logger.warning.assert_not_called()

    def test_inject_rejects_malformed_json(self):
        with (
            patch.dict(os.environ, {self._ENV: "not-json"}),
            self.assertRaisesRegex(ValueError, "not valid JSON"),
        ):
            _inject_store_qos(_qos_config(3))

    def test_inject_rejects_non_object_json(self):
        for bad in ("[]", '"str"', "3"):
            with (
                self.subTest(bad=bad),
                patch.dict(os.environ, {self._ENV: bad}),
                self.assertRaisesRegex(ValueError, "must be a JSON object"),
            ):
                _inject_store_qos(_qos_config(3))

    def test_inject_rejects_non_object_store(self):
        with (
            patch.dict(os.environ, {self._ENV: '{"store": 1}'}),
            self.assertRaisesRegex(ValueError, "must be a JSON object"),
        ):
            _inject_store_qos(_qos_config(3))

    def test_init_injects_qos_before_validation(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"metadata_server": "192.168.0.1:2379"}, f)
            path = f.name
        try:
            with (
                patch.dict(os.environ, {"MOONCAKE_CONFIG_PATH": path}, clear=True),
                patch.object(MooncakeBackend, "_setup_store"),
            ):
                with self.assertLogs("vllm", level="WARNING") as logs:
                    MooncakeBackend(MagicMock(), extra_config={"qos_priority": 7})
                self.assertEqual(json.loads(os.environ[self._ENV])["store"]["comm_resource_config.qos"], 7)
                self.assertEqual(len(logs.output), 1)
                self.assertIn("QoS 7", logs.output[0])
        finally:
            os.unlink(path)

    def test_init_without_extra_config_does_not_inject(self):
        # The scheduler client is created without an extra_config; it must not
        # touch ASCEND_GLOBAL_RESOURCE_CONFIG (only the worker process owns
        # the environment the HIXL store reads).
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"metadata_server": "192.168.0.1:2379"}, f)
            path = f.name
        try:
            with (
                patch.dict(os.environ, {"MOONCAKE_CONFIG_PATH": path}, clear=True),
                patch.object(MooncakeBackend, "_setup_store"),
            ):
                MooncakeBackend(MagicMock(), contribute_memory=False)
                self.assertNotIn(self._ENV, os.environ)
        finally:
            os.unlink(path)


class TestMemcacheQosInjection(unittest.TestCase):
    _ENV = "MF_DEVICE_UB_QOS"

    def test_inject_sets_env(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_device_ub_qos(_qos_config(3))
            self.assertEqual(os.environ[self._ENV], "3")

    def test_inject_noop_without_extra_config(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_device_ub_qos(_qos_config(None))
            self.assertNotIn(self._ENV, os.environ)

    def test_default_priority(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_device_ub_qos({})
            self.assertEqual(os.environ[self._ENV], "4")

    def test_default_preserves_env_priority(self):
        with patch.dict(os.environ, {self._ENV: "0"}):
            _inject_device_ub_qos({})
            self.assertEqual(os.environ[self._ENV], "0")

    def test_inject_overrides_existing_value(self):
        with (
            patch.dict(os.environ, {self._ENV: "1"}),
            patch.object(memcache_module, "logger") as mock_logger,
        ):
            _inject_device_ub_qos(_qos_config(2))
            self.assertEqual(os.environ[self._ENV], "2")
            mock_logger.warning.assert_called_once()

    def test_inject_same_value_does_not_warn(self):
        with (
            patch.dict(os.environ, {self._ENV: "2"}),
            patch.object(memcache_module, "logger") as mock_logger,
        ):
            _inject_device_ub_qos(_qos_config(2))
            mock_logger.warning.assert_not_called()

    def test_init_injects_qos_before_validation(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(MemcacheBackend, "_setup_store"),
        ):
            with self.assertLogs("vllm", level="WARNING") as logs:
                MemcacheBackend(MagicMock(), device_id=0, extra_config={"qos_priority": 5})
            self.assertEqual(os.environ[self._ENV], "5")
            self.assertEqual(len(logs.output), 1)
            self.assertIn("QoS 5", logs.output[0])


# =========================================================================
# YuanrongBackend (mocked store)
# =========================================================================
class TestYuanrongBackendMethods(unittest.TestCase):
    def _make_backend(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend import YuanrongBackend

        with patch.object(YuanrongBackend, "__init__", lambda self, pc: None):
            backend = YuanrongBackend.__new__(YuanrongBackend)
            backend.store = MagicMock()
            backend.store.mget_h2d_from_multi_buffers.return_value = []
            backend.store.mset_d2h_from_multi_buffers.return_value = None
            backend.store.batch_is_exist.return_value = [1, 0]
            backend._ds_set_param = MagicMock()
            backend.__dict__["rank"] = 0
            return backend

    def test_exists(self):
        b = self._make_backend()
        b.store.batch_is_exist.return_value = [1, 0]
        result = b.exists(["k1", "k2"])
        self.assertEqual(result, [1, 0])
        b.store.batch_is_exist.assert_called_once_with(["k1", "k2"])

    def test_exists_exception(self):
        b = self._make_backend()
        b.store.batch_is_exist.side_effect = Exception("fail")
        result = b.exists(["k1"])
        self.assertEqual(result, [0])

    def test_get(self):
        b = self._make_backend()
        b.store.mget_h2d_from_multi_buffers.return_value = []
        result = b.get(["k1"], [[100]], [[10]])
        self.assertEqual(result, [0])
        b.store.mget_h2d_from_multi_buffers.assert_called_once_with(["k1"], [[100]], [[10]])

    def test_get_partial_failure(self):
        b = self._make_backend()
        b.store.mget_h2d_from_multi_buffers.return_value = ["k2"]
        result = b.get(["k1", "k2", "k3"], [[100], [200], [300]], [[10], [20], [30]])
        self.assertEqual(result, [0, 1, 0])

    def test_get_failed_keys(self):
        b = self._make_backend()
        b.store.mget_h2d_from_multi_buffers.return_value = ["k1"]
        result = b.get(["k1"], [[100]], [[10]])  # Should log error
        self.assertEqual(result, [1])

    def test_get_exception(self):
        b = self._make_backend()
        b.store.mget_h2d_from_multi_buffers.side_effect = RuntimeError("backend fail")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend.logger"
        ) as mock_logger:
            result = b.get(["k1"], [[100]], [[10]])
        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIsNone(result)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_put(self):
        b = self._make_backend()
        self.assertTrue(b.put(["k1"], [[100]], [[10]]))
        b.store.mset_d2h_from_multi_buffers.assert_called_once_with(["k1"], [[100]], [[10]], b._ds_set_param)

    def test_put_exception(self):
        b = self._make_backend()
        b.store.mset_d2h_from_multi_buffers.side_effect = RuntimeError("backend fail")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend.logger"
        ) as mock_logger:
            result = b.put(["k1"], [[100]], [[10]])
        self.assertFalse(result)
        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_register_buffer_retries_after_failure(self):
        b = self._make_backend()
        buffers = [BufferDescriptor(address=100, size_bytes=200)]
        b.store.pre_register_device_memory.side_effect = [RuntimeError("registration failed"), None]
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            b.register_buffer(buffers)
        b.register_buffer(buffers)
        self.assertEqual(b.store.pre_register_device_memory.call_count, 2)


# =========================================================================
# Memcache layerwise backend capabilities
# =========================================================================
_LAYERWISE_KEY_FUNCTIONS = ("make_full_key",)

_LAYERWISE_STORE_METHODS = (
    "batch_get_key_info",
    "batch_alloc",
    "batch_add_lease",
    "batch_remove_lease",
    "batch_write_finish",
)


class TestLayerwiseBackendRegistration(unittest.TestCase):
    """Backend layerwise capabilities and store operations stay aligned."""

    def _backend_entries(self):
        import importlib

        for name, entry in backend_map.items():
            module = importlib.import_module(entry["path"])
            yield name, entry, module, getattr(module, entry["name"])

    def test_layerwise_capabilities_and_store_overrides(self):
        for name, entry, module, backend_class in self._backend_entries():
            with self.subTest(backend=name):
                exposes_layerwise_keys = all(callable(getattr(module, func, None)) for func in _LAYERWISE_KEY_FUNCTIONS)
                owns_overrides = all(
                    any(method in vars(cls) for cls in backend_class.__mro__ if cls is not Backend)
                    for method in _LAYERWISE_STORE_METHODS
                )
                self.assertEqual(exposes_layerwise_keys, name == "memcache")
                self.assertEqual(owns_overrides, name == "memcache")
                self.assertEqual(backend_class.layerwise_data_plane is not None, name in ("memcache", "mooncake"))
                self.assertIs(get_backend_class(name), backend_class)
                self.assertEqual(owns_overrides, exposes_layerwise_keys)


class TestLayerwiseKeyFormats(unittest.TestCase):
    """Byte-for-byte snapshots of the layerwise key formats.

    These strings are wire formats shared with deployed clusters: a single
    character of drift turns hits into misses after an upgrade. The
    expectations are transcribed from the pre-refactor pool_worker /
    pool_scheduler implementations.
    """

    @staticmethod
    def _bound_builder(num_groups: int, pp_size: int = 1) -> LayerwiseKeyBuilder:
        """The builder MemcacheBackend.bind_layerwise_keys binds for this layout."""

        def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
            return make_full_key("model", group, block_hash, head, num_groups, stage, pp_size)

        return LayerwiseKeyBuilder(make_key, pp_size)

    def test_full_key_single_group_keeps_pr_11585_format(self):
        self.assertEqual(
            make_full_key("model", 0, "hash0", 3, 1),
            "model@hash0@3",
        )

    def test_full_key_multi_group_includes_group_id(self):
        self.assertEqual(
            make_full_key("model", 2, "hash0", 3, 4),
            "model@2@hash0@3",
        )

    def test_partial_key_format(self):
        self.assertEqual(
            self._bound_builder(1).make_partial_key("model", "r1", 0, 1, 20, 3),
            "model@partial@r1@0@1@20@3",
        )

    def test_pipeline_parallel_keys_include_stage(self):
        self.assertEqual(
            make_full_key("model", 2, "hash0", 3, 4, 1, 2),
            "model@2@pp1@hash0@3",
        )
        self.assertEqual(
            self._bound_builder(1, 2).make_partial_key("model", "r1", 0, 1, 20, 3, 1),
            "model@partial@r1@0@1@20@pp1@3",
        )
        self.assertEqual(
            self._bound_builder(1, 2).make_hit_check_keys(0, "hash0", 2),
            [
                "model@pp0@hash0@0",
                "model@pp0@hash0@1",
                "model@pp1@hash0@0",
                "model@pp1@hash0@1",
            ],
        )

    def test_hit_check_keys_single_group_one_key_per_rank(self):
        self.assertEqual(
            self._bound_builder(1).make_hit_check_keys(0, "hash0", 4),
            ["model@hash0@0", "model@hash0@1", "model@hash0@2", "model@hash0@3"],
        )

    def test_hit_check_keys_multi_group_one_key_per_rank(self):
        self.assertEqual(
            self._bound_builder(3).make_hit_check_keys(1, "hash0", 2),
            ["model@1@hash0@0", "model@1@hash0@1"],
        )

    def test_hit_check_keys_empty_when_no_ranks(self):
        self.assertEqual(self._bound_builder(1).make_hit_check_keys(0, "hash0", 0), [])

    def test_full_key_and_hit_check_key_share_rank_format(self):
        """The hit-check key of rank r must equal that rank's full key."""
        for num_groups in (1, 2):
            for rank in range(3):
                with self.subTest(num_groups=num_groups, rank=rank):
                    self.assertEqual(
                        self._bound_builder(num_groups).make_hit_check_keys(0, "hash0", 3)[rank],
                        make_full_key("model", 0, "hash0", rank, num_groups),
                    )


# =========================================================================
# MemcacheBackend (mocked store)
# =========================================================================
class TestMemcacheBackendMethods(unittest.TestCase):
    def _make_backend(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend

        with patch.object(MemcacheBackend, "__init__", lambda self, pc: None):
            backend = MemcacheBackend.__new__(MemcacheBackend)
            backend.store = MagicMock()
            backend.device_id = 0
            # Set internal state to avoid lazy init logic during tests
            backend._lazy_init = False
            backend._store_initialized = True
            backend._pending_buffers = None
            backend._checked_buffer_sizes = {}
            return backend

    def test_load_uses_only_sdk_key_info(self):
        b = self._make_backend()
        keys = ["rewarmed", "ssd-only", "missing"]
        infos = [
            SimpleNamespace(size=lambda: 64, type_list=lambda: [1], gva_list=lambda: [4096]),
            SimpleNamespace(size=lambda: 64, type_list=lambda: [2], gva_list=lambda: [0]),
            None,
        ]
        b.store.batch_get_key_info.return_value = infos

        self.assertIs(b.batch_get_key_info(keys), infos)

        b.store.batch_get_key_info.assert_called_once_with(keys)
        b.store.register_buffer.assert_not_called()
        b.store.batch_get_into.assert_not_called()

    def test_key_info_before_initialization_skips_query(self):
        b = self._make_backend()
        b._lazy_init = True
        b._store_initialized = False

        self.assertEqual(b.batch_get_key_info(["key"]), [])
        b.store.batch_get_key_info.assert_not_called()

    def test_key_info_preserves_incomplete_sdk_response(self):
        b = self._make_backend()
        for infos in (None, [], [None]):
            with self.subTest(infos=infos):
                b.store.batch_get_key_info.return_value = infos
                self.assertIs(b.batch_get_key_info(["k1", "k2"]), infos)

    def test_exists(self):
        b = self._make_backend()
        b.store.batch_is_exist.return_value = [1]
        self.assertEqual(b.exists(["k1"]), [1])

    def test_batch_is_readable_accepts_non_first_valid_gva(self):
        b = self._make_backend()
        ssd_and_dram = SimpleNamespace(size=lambda: 64, type_list=lambda: [2, 1], gva_list=lambda: [0, 0x2000])
        ssd_only = SimpleNamespace(size=lambda: 64, type_list=lambda: [2], gva_list=lambda: [0])
        null_gvas = SimpleNamespace(size=lambda: 64, type_list=lambda: [], gva_list=lambda: None)
        b.store.batch_get_key_info.return_value = [ssd_and_dram, ssd_only, null_gvas]
        self.assertEqual(b.batch_is_readable(["k-both", "k-ssd", "k-null"]), [True, False, False])

    def test_batch_is_readable_uses_valid_gva_metadata(self):
        b = self._make_backend()
        readable = MagicMock()
        readable.size.return_value = 64
        readable.gva_list.return_value = [0x1000]
        missing = MagicMock()
        missing.size.return_value = 0
        missing.gva_list.return_value = []
        no_gva = MagicMock()
        no_gva.size.return_value = 64
        no_gva.gva_list.return_value = []
        b.store.batch_get_key_info.return_value = [readable, missing, no_gva]

        self.assertEqual(b.batch_is_readable(["k1", "k2", "k3"]), [True, False, False])

    def test_batch_is_readable_treats_absent_key_as_miss(self):
        b = self._make_backend()
        readable = SimpleNamespace(size=lambda: 64, gva_list=lambda: [0x1000])
        writing = SimpleNamespace(size=lambda: 64, gva_list=lambda: [0])
        b.store.batch_get_key_info.return_value = [readable, None, writing]

        self.assertEqual(b.batch_is_readable(["hit", "missing", "writing"]), [True, False, False])
        b.store.batch_get_key_info.assert_called_once_with(["hit", "missing", "writing"])
        b.store.batch_get_into.assert_not_called()

    def test_batch_is_readable_rejects_malformed_non_null_metadata(self):
        for info in (
            object(),
            SimpleNamespace(size=lambda: "invalid", gva_list=lambda: [0x1000]),
            SimpleNamespace(size=lambda: 64, gva_list=lambda: ["invalid"]),
        ):
            with self.subTest(info=info):
                b = self._make_backend()
                b.store.batch_get_key_info.return_value = [None, info]

                with self.assertRaises(backend_base.BatchResultShapeError):
                    b.batch_is_readable(["missing", "malformed"])

    def test_batch_is_readable_query_failure_is_miss(self):
        b = self._make_backend()
        keys = [f"k{i}" for i in range(495)]
        for key_infos in ([], None, [None]):
            with self.subTest(key_infos=key_infos):
                b.store.batch_get_key_info.return_value = key_infos
                self.assertEqual(b.batch_is_readable(keys), [False] * len(keys))

    def test_setup_uses_captured_device(self):
        b = self._make_backend()
        b.device_id = 3
        b._init_bm = True
        store = MagicMock()
        store.init.return_value = 0
        module_path = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend"

        with (
            patch.object(
                sys.modules["memcache_hybrid"],
                "DistributedObjectStore",
                return_value=store,
                create=True,
            ),
            patch(f"{module_path}.torch.npu.set_device") as set_device,
            patch(f"{module_path}.time.sleep"),
        ):
            self.assertIs(b._setup_store(), store)

        set_device.assert_called_once_with(3)
        store.init.assert_called_once_with(3, init_bm=True)

    def test_scheduler_setup_does_not_create_npu_context(self):
        b = self._make_backend()
        b.device_id = 3
        b._init_bm = False
        store = MagicMock()
        store.init.return_value = 0
        module_path = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend"

        with (
            patch.object(
                sys.modules["memcache_hybrid"],
                "DistributedObjectStore",
                return_value=store,
                create=True,
            ),
            patch(f"{module_path}.torch.npu.set_device") as set_device,
            patch(f"{module_path}.time.sleep"),
        ):
            self.assertIs(b._setup_store(), store)

        set_device.assert_not_called()
        store.init.assert_called_once_with(3, init_bm=False)

    def test_setup_store_raises_on_nonzero_init_result(self):
        b = self._make_backend()
        b.device_id = 3
        b._init_bm = True
        store = MagicMock()
        store.init.return_value = -1
        module_path = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend"

        with (
            patch.object(
                sys.modules["memcache_hybrid"],
                "DistributedObjectStore",
                return_value=store,
                create=True,
            ),
            patch(f"{module_path}.torch.npu.set_device"),
            patch(f"{module_path}.time.sleep"),
            patch(f"{module_path}._read_driver_innerversion", return_value=None),
            self.assertRaisesRegex(
                RuntimeError,
                r"return code -1.*missing/empty driver version file",
            ),
        ):
            b._setup_store()

    def test_read_driver_innerversion_missing_file(self):
        with patch.object(memcache_module.os.path, "isfile", return_value=False):
            self.assertIsNone(memcache_module._read_driver_innerversion())

    def test_read_driver_innerversion_prefers_innerversion_field(self):
        lines = ["Version=V100R001C21B035\n", "Innerversion=V100R001C23SPC008B220\n"]
        fake_file = _FakeTextFile(lines)
        with (
            patch.object(memcache_module.os.path, "isfile", return_value=True),
            patch("builtins.open", return_value=fake_file),
        ):
            self.assertEqual(
                memcache_module._read_driver_innerversion(),
                "V100R001C23SPC008B220",
            )

    def test_read_driver_innerversion_falls_back_to_version_field(self):
        lines = ["Version=V100R001C21B035\n", "Innerversion=\n"]
        fake_file = _FakeTextFile(lines)
        with (
            patch.object(memcache_module.os.path, "isfile", return_value=True),
            patch("builtins.open", return_value=fake_file),
        ):
            self.assertEqual(
                memcache_module._read_driver_innerversion(),
                "V100R001C21B035",
            )

    def test_memcache_meta_prefetch_configured(self):
        key = "ock.mmc.storage.prefetch.enabled"
        with tempfile.TemporaryDirectory() as tmp_dir:
            files = {
                "enabled": f"# {key} = false\n{key} = true\n",
                "disabled": f"{key} = false\n",
                "unset": "ock.mmc.local_service.protocol = device_sdma\n",
            }
            paths = {}
            for name, content in files.items():
                path = os.path.join(tmp_dir, f"{name}.conf")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                paths[name] = path
            paths["missing"] = os.path.join(tmp_dir, "missing.conf")

            cases = [
                ({"MMC_META_CONFIG_PATH": paths["enabled"]}, True),
                ({"MMC_META_CONFIG_PATH": paths["disabled"], "MMC_LOCAL_CONFIG_PATH": paths["enabled"]}, False),
                ({"MMC_LOCAL_CONFIG_PATH": paths["enabled"]}, True),
                ({"MMC_LOCAL_CONFIG_PATH": paths["unset"]}, False),
                ({}, False),
                ({"MMC_META_CONFIG_PATH": paths["missing"]}, False),
            ]
            for env, expected in cases:
                with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                    self.assertIs(memcache_module.memcache_meta_prefetch_configured(), expected)

    def test_register_buffer(self):
        b = self._make_backend()
        b.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
        b.store.register_buffer.assert_called_once()

    def test_unregister_buffer(self):
        b = self._make_backend()

        b.unregister_buffer([100, 200], [300, 400])

        self.assertEqual(
            b.store.unregister_buffer.call_args_list,
            [call(100, 300), call(200, 400)],
        )

    def test_unregister_buffer_rejects_mismatched_ptrs_and_sizes(self):
        b = self._make_backend()

        with self.assertRaisesRegex(ValueError, "same length"):
            b.unregister_buffer([100, 200], [300])

        b.store.unregister_buffer.assert_not_called()

    def test_unregister_buffer_before_store_initialization_is_noop(self):
        b = self._make_backend()
        b._store_initialized = False

        b.unregister_buffer([100], [200])

        b.store.unregister_buffer.assert_not_called()

    def test_batch_write_finish(self):
        b = self._make_backend()
        b.store.batch_write_finish.return_value = [0]

        self.assertEqual(b.batch_write_finish(["k1"], [0]), [0])
        b.store.batch_write_finish.assert_called_once_with(["k1"], [0])

    def test_get(self):
        b = self._make_backend()
        b.store.batch_get_into_layers.return_value = [0]
        b.get(["k1"], [[100]], [[10]])
        b.store.batch_get_into_layers.assert_called_once()

    def test_batch_get_into_buffers(self):
        b = self._make_backend()
        b.store.batch_get_into.return_value = [0]

        result = b.batch_get_into_buffers(["k1"], [100], [10])

        self.assertEqual(result, [0])
        b.store.batch_get_into.assert_called_once_with(["k1"], [100], [10], MmcDirect.COPY_G2L.value)

    def test_batch_get_into_buffers_error(self):
        b = self._make_backend()
        b.store.batch_get_into.return_value = [1]

        self.assertEqual(b.batch_get_into_buffers(["k1"], [100], [10]), [1])

    def test_batch_get_into_buffers_exception(self):
        b = self._make_backend()
        b.store.batch_get_into.side_effect = RuntimeError("backend fail")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend.logger"
        ) as mock_logger:
            self.assertIsNone(b.batch_get_into_buffers(["k1"], [100], [10]))
        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_get_error(self):
        b = self._make_backend()
        b.store.batch_get_into_layers.return_value = [1]  # non-zero = error
        # Error codes are surfaced to the caller, not swallowed or raised.
        self.assertEqual(b.get(["k1"], [[100]], [[10]]), [1])

    def test_get_exception(self):
        b = self._make_backend()
        b.store.batch_get_into_layers.side_effect = RuntimeError("backend fail")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend.logger"
        ) as mock_logger:
            b.get(["k1"], [[100]], [[10]])
        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_put(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.return_value = [0]
        self.assertEqual(b.put(["k1"], [[100]], [[10]]), [True])
        b.store.batch_put_from_layers.assert_called_once()

    def test_put_error(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.return_value = [1]
        self.assertEqual(b.put(["k1"], [[100]], [[10]]), [False])
        for malformed in ([False], ["0"], [], [0, 0]):
            with self.subTest(malformed=malformed):
                b.store.batch_put_from_layers.return_value = malformed
                self.assertIs(b.put(["k1"], [[100]], [[10]], memory_location=MemoryLocation.HOST), False)

    def test_put_exception(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.side_effect = RuntimeError("backend fail")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend.logger"
        ) as mock_logger:
            result = b.put(["k1"], [[100]], [[10]])
        self.assertFalse(result)
        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_put_with_session_ids_builds_replicate_config(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.return_value = [0, 0]

        self.assertEqual(b.put(["k1", "k2"], [[100], [200]], [[10], [20]], ["req-1", "req-1"]), [True, True])

        args = b.store.batch_put_from_layers.call_args.args
        self.assertEqual(args[0], ["k1", "k2"])
        self.assertEqual(args[3], MmcDirect.COPY_L2G.value)
        self.assertEqual(args[4].sessionIds, ["req-1", "req-1"])

    def test_put_without_session_ids_keeps_legacy_call_shape(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.return_value = [0]

        self.assertEqual(b.put(["k1"], [[100]], [[10]]), [True])

        self.assertEqual(
            b.store.batch_put_from_layers.call_args.args,
            (["k1"], [[100]], [[10]], MmcDirect.COPY_L2G.value),
        )

    def test_put_with_mismatched_session_ids_raises(self):
        b = self._make_backend()

        with self.assertRaises(ValueError):
            b.put(["k1", "k2"], [[100], [200]], [[10], [20]], ["req-1"])

        b.store.batch_put_from_layers.assert_not_called()

    def test_put_from(self):
        b = self._make_backend()
        b.store.put_from.return_value = 0

        self.assertEqual(b.put_from("k1", 100, 10), 0)
        b.store.put_from.assert_called_once_with("k1", 100, 10, MmcDirect.COPY_L2G.value)

    def test_put_from_error(self):
        b = self._make_backend()
        b.store.put_from.return_value = -1

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend.logger"
        ) as mock_logger:
            self.assertEqual(b.put_from("k1", 100, 10), -1)

        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("k1", error_log)
        self.assertIn("-1", error_log)

    def test_put_from_exception(self):
        b = self._make_backend()
        b.store.put_from.side_effect = RuntimeError("backend fail")

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend.logger"
        ) as mock_logger:
            self.assertIsNone(b.put_from("k1", 100, 10))

        error_log = _format_log_call(mock_logger.error.call_args)
        self.assertIn("RuntimeError", error_log)
        self.assertIn("backend fail", error_log)

    def test_batch_alloc_with_session_ids_builds_replicate_config(self):
        b = self._make_backend()
        b.store.batch_alloc.return_value = [4096, 8192]

        self.assertEqual(b.batch_alloc(["k1", "k2"], [64, 64], 500, ["req-1", "req-1"]), [4096, 8192])

        args = b.store.batch_alloc.call_args.args
        self.assertEqual(args[0], ["k1", "k2"])
        self.assertEqual(args[1], [64, 64])
        self.assertEqual(args[2], 1)
        self.assertEqual(args[3], 500)
        self.assertEqual(args[4].sessionIds, ["req-1", "req-1"])

    def test_batch_alloc_without_session_ids_keeps_legacy_call_shape(self):
        b = self._make_backend()
        b.store.batch_alloc.return_value = [4096]

        self.assertEqual(b.batch_alloc(["k1"], [64]), [4096])

        self.assertEqual(b.store.batch_alloc.call_args.args, (["k1"], [64], 1, 0))

    def test_batch_alloc_with_mismatched_session_ids_raises(self):
        b = self._make_backend()

        with self.assertRaises(ValueError):
            b.batch_alloc(["k1", "k2"], [64, 64], 0, ["req-1"])

        b.store.batch_alloc.assert_not_called()

    def test_put_from_with_session_id_builds_replicate_config(self):
        b = self._make_backend()
        b.store.put_from.return_value = 0

        self.assertEqual(b.put_from("k1", 100, 10, session_id="req-1"), 0)

        args = b.store.put_from.call_args.args
        self.assertEqual(args[:4], ("k1", 100, 10, MmcDirect.COPY_L2G.value))
        self.assertEqual(args[4].sessionIds, ["req-1"])

    def test_session_ids_fall_back_to_legacy_call_shape_on_legacy_sdk(self):
        b = self._make_backend()
        b.store.batch_put_from_layers.return_value = [0]
        b.store.batch_alloc.return_value = [4096]
        b.store.put_from.return_value = 0

        with patch.object(memcache_module, "_session_placement_supported", False):
            self.assertEqual(b.put(["k1"], [[100]], [[10]], ["req-1"]), [True])
            self.assertEqual(b.batch_alloc(["k1"], [64], 0, ["req-1"]), [4096])
            self.assertEqual(b.put_from("k1", 100, 10, session_id="req-1"), 0)

        self.assertEqual(
            b.store.batch_put_from_layers.call_args.args,
            (["k1"], [[100]], [[10]], MmcDirect.COPY_L2G.value),
        )
        self.assertEqual(b.store.batch_alloc.call_args.args, (["k1"], [64], 1, 0))
        b.store.put_from.assert_called_once_with("k1", 100, 10, MmcDirect.COPY_L2G.value)

    def test_probe_disables_session_placement_when_sdk_lacks_session_ids(self):
        class LegacyReplicateConfig:
            # pybind11-style class without dynamic attributes: setting
            # ``sessionIds`` raises AttributeError, like memcache_hybrid < session support.
            __slots__ = ()

        legacy_sdk = SimpleNamespace(ReplicateConfig=LegacyReplicateConfig)
        with (
            patch.dict(sys.modules, {"memcache_hybrid": legacy_sdk}),
            patch.object(memcache_module, "_session_placement_supported", None),
        ):
            self.assertFalse(memcache_module._probe_session_placement())
            b = self._make_backend()
            b.store.batch_put_from_layers.return_value = [0]

            self.assertEqual(b.put(["k1"], [[100]], [[10]], ["req-1"]), [True])

            self.assertEqual(len(b.store.batch_put_from_layers.call_args.args), 4)

    def test_put_retries_without_config_when_sdk_rejects_replicate_config(self):
        b = self._make_backend()

        def legacy_only(*args):
            if len(args) == 5:
                raise TypeError("batch_put_from_layers() takes 4 positional arguments but 5 were given")
            return [0, 0]

        b.store.batch_put_from_layers.side_effect = legacy_only
        with (
            patch.object(memcache_module, "_session_placement_supported", True),
            patch.object(memcache_module, "logger") as mock_logger,
        ):
            self.assertEqual(b.put(["k1", "k2"], [[100], [200]], [[10], [20]], ["req-1", "req-1"]), [True, True])
            self.assertFalse(memcache_module._session_placement_supported)

        self.assertEqual(b.store.batch_put_from_layers.call_count, 2)
        self.assertEqual(
            b.store.batch_put_from_layers.call_args.args,
            (["k1", "k2"], [[100], [200]], [[10], [20]], MmcDirect.COPY_L2G.value),
        )
        self.assertIn("session placement", _format_log_call(mock_logger.warning.call_args))


# =========================================================================
# MooncakeBackend local_seg resolution via store.get_hostname()
# =========================================================================
class TestMooncakeLocalSegResolution(unittest.TestCase):
    _MODULE_PATH = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend"

    def _make_config(
        self,
        *,
        preferred_segment: bool = True,
        prefer_alloc_in_same_node: bool = True,
        enable_ssd_offload: bool = False,
        ssd_offload_path: str = "",
        enable_ssd_prefetch: bool = False,
    ) -> MooncakeStoreConfig:
        return MooncakeStoreConfig(
            metadata_server="P2PHANDSHAKE",
            global_segment_size=1024**3,
            local_buffer_size=1024**3,
            protocol="ascend",
            device_name="",
            master_server_address="127.0.0.1:50088",
            preferred_segment=preferred_segment,
            prefer_alloc_in_same_node=prefer_alloc_in_same_node,
            enable_ssd_offload=enable_ssd_offload,
            ssd_offload_path=ssd_offload_path,
            enable_ssd_prefetch=enable_ssd_prefetch,
        )

    def _run_setup(
        self,
        cfg: MooncakeStoreConfig,
        fake_store: Any,
        *,
        use_fabric_mem: bool = False,
        use_indep_te: bool = False,
    ) -> MooncakeBackend:
        backend = MooncakeBackend.__new__(MooncakeBackend)
        backend.device_id = 0
        backend.parallel_config = MagicMock()
        backend.config = cfg
        backend.local_seg = None
        backend._use_fabric_mem = use_fabric_mem
        backend._use_store_independent_te = use_indep_te
        backend._contribute_memory = True

        fake_te = MagicMock()
        fake_te.get_rpc_port.return_value = 16001
        fake_te.get_engine.return_value = MagicMock()
        fake_store_mod = sys.modules["mooncake.store"]
        prefetch_conf = (
            SsdPrefetchConf(enabled=True, use_dict_setup=True, knobs={}, options=None)
            if cfg.enable_ssd_prefetch
            else SsdPrefetchConf.disabled()
        )
        with (
            patch.object(fake_store_mod, "MooncakeDistributedStore", return_value=fake_store, create=True),
            patch.object(backend, "set_device"),
            patch(f"{self._MODULE_PATH}.get_ip", return_value="10.0.0.1"),
            patch(f"{self._MODULE_PATH}.global_te") as mock_global_te,
            patch(f"{self._MODULE_PATH}.get_global_rank", return_value=0),
            patch(f"{self._MODULE_PATH}._mooncake_setup_supports_ssd_offload", return_value=True),
            patch(f"{self._MODULE_PATH}._resolve_ssd_prefetch", return_value=prefetch_conf),
        ):
            mock_global_te.get_transfer_engine.return_value = fake_te
            backend._setup_store()
        return backend

    def test_shared_te_path_uses_store_get_hostname(self):
        fake_store = MagicMock()
        fake_store.setup.return_value = 0
        fake_store.get_hostname.return_value = "10.0.0.1:12345"
        backend = self._run_setup(self._make_config(), fake_store)
        self.assertEqual(backend.local_seg, "10.0.0.1:12345")

    def test_registered_hostname_preserves_host_and_port_forms(self):
        for hostname in ("worker.local:1", "10.0.0.1:65535", "[2001:db8::1]:12345", "2001:db8::1:12345"):
            with self.subTest(hostname=hostname):
                fake_store = MagicMock()
                fake_store.setup.return_value = 0
                fake_store.get_hostname.return_value = hostname
                backend = self._run_setup(self._make_config(), fake_store)
                self.assertEqual(backend.local_seg, hostname)

    def test_dict_setup_path_uses_store_get_hostname_and_feeds_replicate_config(self):
        fake_store = MagicMock()
        fake_store.setup.return_value = 0
        fake_store.get_hostname.return_value = "10.0.0.1:14567"
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._make_config(
                enable_ssd_offload=True,
                ssd_offload_path=tmpdir,
                enable_ssd_prefetch=True,
            )
            backend = self._run_setup(cfg, fake_store)
        self.assertEqual(backend.local_seg, "10.0.0.1:14567")
        rep_cfg = MagicMock()
        with patch.object(mooncake_module, "ReplicateConfig", return_value=rep_cfg):
            res = backend._build_replicate_config()
        self.assertIs(res, rep_cfg)
        self.assertEqual(rep_cfg.preferred_segment, "10.0.0.1:14567")

    def test_fabric_mem_and_independent_te_paths_use_store_get_hostname(self):
        for flag_kwargs in ({"use_fabric_mem": True}, {"use_indep_te": True}):
            with self.subTest(**flag_kwargs):
                fake_store = MagicMock()
                fake_store.setup.return_value = 0
                fake_store.get_hostname.return_value = "10.0.0.1:13579"
                backend = self._run_setup(self._make_config(), fake_store, **flag_kwargs)
                self.assertEqual(backend.local_seg, "10.0.0.1:13579")

    def test_legacy_store_without_get_hostname_falls_back(self):
        class _LegacyStore:
            def setup(self, *args, **kwargs):
                return 0

        backend = self._run_setup(self._make_config(), _LegacyStore())
        self.assertEqual(backend.local_seg, "10.0.0.1:16001")

    def test_legacy_store_bare_ip_warns_when_preferred_segment_enabled(self):
        class _LegacyStore:
            def setup(self, *args, **kwargs):
                return 0

        with patch(f"{self._MODULE_PATH}.logger") as mock_logger:
            backend = self._run_setup(self._make_config(), _LegacyStore(), use_fabric_mem=True)
        self.assertEqual(backend.local_seg, "10.0.0.1")
        mock_logger.warning.assert_called()

    def test_invalid_get_hostname_values_fall_back_with_warning(self):
        for bad_value in (
            "",
            "   ",
            "10.0.0.1",
            None,
            12345,
            ":12345",
            "10.0.0.1:",
            ":",
            "10.0.0.1:not-a-port",
            "10.0.0.1:0",
            "10.0.0.1:-1",
            "10.0.0.1:65536",
            "10.0.0.1: 12345",
            "bad host:12345",
            "host:１２３",
        ):
            with self.subTest(bad_value=bad_value):
                fake_store = MagicMock()
                fake_store.setup.return_value = 0
                fake_store.get_hostname.return_value = bad_value
                with patch(f"{self._MODULE_PATH}.logger") as mock_logger:
                    backend = self._run_setup(self._make_config(), fake_store)
                self.assertEqual(backend.local_seg, "10.0.0.1:16001")
                mock_logger.warning.assert_called()

    def test_get_hostname_exception_falls_back_with_warning(self):
        fake_store = MagicMock()
        fake_store.setup.return_value = 0
        fake_store.get_hostname.side_effect = RuntimeError("rpc error")
        with patch(f"{self._MODULE_PATH}.logger") as mock_logger:
            backend = self._run_setup(self._make_config(), fake_store)
        self.assertEqual(backend.local_seg, "10.0.0.1:16001")
        mock_logger.warning.assert_called()

    def test_setup_failure_does_not_query_get_hostname(self):
        fake_store = MagicMock()
        fake_store.setup.return_value = -1
        with self.assertRaises(RuntimeError):
            self._run_setup(self._make_config(), fake_store)
        fake_store.get_hostname.assert_not_called()


# =========================================================================
# MemcacheBackend QoS validation (MF_DEVICE_UB_QOS)
# =========================================================================
class TestMemcacheQosValidation(unittest.TestCase):
    _ENV = "MF_DEVICE_UB_QOS"

    def test_unset_or_empty_env_passes(self):
        with patch.dict(os.environ, {}, clear=True):
            _validate_device_ub_qos()
        with patch.dict(os.environ, {self._ENV: ""}):
            _validate_device_ub_qos()

    def test_valid_qos_values_pass(self):
        for qos in ("0", "1", "2", "3", "4", " 3 "):
            with self.subTest(qos=qos), patch.dict(os.environ, {self._ENV: qos}):
                _validate_device_ub_qos()

    def test_out_of_range_qos_rejected(self):
        for qos in ("8", "-1", "100"):
            with (
                self.subTest(qos=qos),
                patch.dict(os.environ, {self._ENV: qos}),
                self.assertRaisesRegex(ValueError, r"\[0, 7\]"),
            ):
                _validate_device_ub_qos()

    def test_non_integer_qos_rejected(self):
        for qos in ("abc", "3.5", "0x3"):
            with (
                self.subTest(qos=qos),
                patch.dict(os.environ, {self._ENV: qos}),
                self.assertRaisesRegex(ValueError, "QoS must be an integer"),
            ):
                _validate_device_ub_qos()

    def test_init_rejects_invalid_qos(self):
        with patch.dict(os.environ, {self._ENV: "8"}), self.assertRaisesRegex(ValueError, r"\[0, 7\]"):
            MemcacheBackend(MagicMock())


if __name__ == "__main__":
    unittest.main()
