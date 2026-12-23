# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import yuanrong_backend as yuanrong_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend import (
    YuanrongBackend,
    YuanrongConfig,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation


def test_yuanrong_put_does_not_require_exists_check():
    assert YuanrongBackend.requires_exists_before_put is False


def _make_backend():
    backend = YuanrongBackend.__new__(YuanrongBackend)
    backend._ds_set_param = object()
    backend.config = SimpleNamespace(get_sub_timeout_ms=1234)
    backend.store = MagicMock()
    backend.store.mget_h2d_from_multi_buffers.return_value = []
    backend.store.mset_d2h_from_multi_buffers.return_value = None
    backend.store.batch_is_exist.return_value = [1, 0]
    return backend


@pytest.mark.parametrize("memory_location", [None, MemoryLocation.DEVICE])
def test_get_and_put_use_multi_buffer_apis(memory_location):
    backend = _make_backend()
    keys = ["Qwen2.5-7B@pcp0@dcp0@head_or_tp_rank:0@pp_rank:0@abcdef"]
    addrs = [[100, 200]]
    sizes = [[10, 20]]

    assert backend.get(keys, addrs, sizes, memory_location=memory_location) == [0]
    backend.put(keys, addrs, sizes, memory_location=memory_location)

    backend.store.mget_h2d_from_multi_buffers.assert_called_once_with(keys, addrs, sizes, 1234)
    backend.store.mset_d2h_from_multi_buffers.assert_called_once_with(keys, addrs, sizes, backend._ds_set_param)
    assert backend.store.mget_h2d_from_multi_buffers.call_args.args[0] is keys
    assert backend.store.mset_d2h_from_multi_buffers.call_args.args[0] is keys


def test_get_forwards_empty_keys_to_sdk():
    backend = _make_backend()
    backend.store.mget_h2d_from_multi_buffers.return_value = []
    assert backend.get([], [], []) == []
    backend.store.mget_h2d_from_multi_buffers.assert_called_once_with([], [], [], 1234)


def test_get_marks_failed_keys():
    backend = _make_backend()
    keys = ["k1", "k2", "k3"]
    addrs = [[100], [200], [300]]
    sizes = [[10], [20], [30]]
    backend.store.mget_h2d_from_multi_buffers.return_value = ["k2"]

    assert backend.get(keys, addrs, sizes) == [0, 1, 0]
    backend.store.mget_h2d_from_multi_buffers.assert_called_once_with(keys, addrs, sizes, 1234)


def test_get_returns_none_on_exception():
    backend = _make_backend()
    backend.store.mget_h2d_from_multi_buffers.side_effect = Exception("fail")
    assert backend.get(["k1"], [[100]], [[10]]) is None


def test_put_forwards_empty_keys_to_sdk():
    backend = _make_backend()
    backend.put([], [], [])
    backend.store.mset_d2h_from_multi_buffers.assert_called_once_with([], [], [], backend._ds_set_param)


def test_put_logs_on_exception():
    backend = _make_backend()
    backend.store.mset_d2h_from_multi_buffers.side_effect = Exception("fail")
    backend.put(["k1"], [[100]], [[10]])  # Should log but not raise


def test_exists_returns_native_int_list():
    backend = _make_backend()
    keys = ["Qwen2.5-key0", "Qwen2.5-key1"]
    result = backend.exists(keys)

    assert result == [1, 0]
    backend.store.batch_is_exist.assert_called_once_with(keys)
    assert backend.store.batch_is_exist.call_args.args[0] is keys


def test_exists_forwards_empty_keys_to_sdk():
    backend = _make_backend()
    backend.store.batch_is_exist.return_value = []
    assert backend.exists([]) == []
    backend.store.batch_is_exist.assert_called_once_with([])


def test_exists_exception_returns_zeros():
    backend = _make_backend()
    backend.store.batch_is_exist.side_effect = Exception("fail")
    assert backend.exists(["k1", "k2"]) == [0, 0]
    with pytest.raises(Exception, match="fail"):
        backend.exists_for_save(["k1", "k2"])


def test_set_device_reuses_captured_device(monkeypatch):
    npu = MagicMock()
    backend = YuanrongBackend.__new__(YuanrongBackend)
    backend.device_id = 6

    monkeypatch.setattr(yuanrong_module.torch, "npu", npu)
    backend.set_device()

    npu.set_device.assert_called_once_with(6)


def test_constructor_captures_current_device(tmp_path, monkeypatch):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps({"worker_addr": "127.0.0.1:31501"}))
    monkeypatch.setenv("YR_CONFIG_PATH", str(cfg_path))

    native_client = MagicMock()
    hetero_client = MagicMock(return_value=native_client)
    monkeypatch.setattr(sys.modules["yr.datasystem.hetero_client"], "HeteroClient", hetero_client)
    backend_module = sys.modules[YuanrongBackend.__module__]
    monkeypatch.setattr(backend_module, "split_host_port", lambda _: ("127.0.0.1", 31501))
    npu = MagicMock()
    npu.current_device.return_value = 7
    monkeypatch.setattr(backend_module.torch, "npu", npu)

    backend = YuanrongBackend(MagicMock())

    assert backend.device_id == 7
    npu.current_device.assert_called_once_with()
    npu.set_device.assert_not_called()


def test_scheduler_client_does_not_resolve_npu_device(tmp_path, monkeypatch):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps({"worker_addr": "127.0.0.1:31501"}))
    monkeypatch.setenv("YR_CONFIG_PATH", str(cfg_path))

    hetero_client = MagicMock()
    monkeypatch.setattr(sys.modules["yr.datasystem.hetero_client"], "HeteroClient", hetero_client)
    backend_module = sys.modules[YuanrongBackend.__module__]
    monkeypatch.setattr(backend_module, "split_host_port", lambda _: ("127.0.0.1", 31501))
    npu = MagicMock()
    monkeypatch.setattr(backend_module.torch, "npu", npu)

    backend = YuanrongBackend.create_scheduler_client(MagicMock())

    assert backend.device_id is None
    hetero_client.assert_called_once_with(
        "127.0.0.1",
        31501,
        connect_timeout_ms=9000,
        req_timeout_ms=0,
        enable_remote_h2d=False,
    )
    hetero_client.return_value.init.assert_not_called()
    npu.current_device.assert_not_called()
    npu.set_device.assert_not_called()


def test_metadata_only_client_rejects_device_binding(monkeypatch):
    npu = MagicMock()
    backend = YuanrongBackend.__new__(YuanrongBackend)
    backend.device_id = None
    monkeypatch.setattr(yuanrong_module.torch, "npu", npu)

    with pytest.raises(RuntimeError, match="Metadata-only Yuanrong clients"):
        backend.set_device()

    npu.set_device.assert_not_called()


def test_scheduler_client_may_initialize_store_without_binding_device(tmp_path, monkeypatch):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps({"worker_addr": "127.0.0.1:31501", "use_layerwise": True}))
    monkeypatch.setenv("YR_CONFIG_PATH", str(cfg_path))

    hetero_client = MagicMock()
    monkeypatch.setattr(sys.modules["yr.datasystem.hetero_client"], "HeteroClient", hetero_client)
    backend_module = sys.modules[YuanrongBackend.__module__]
    monkeypatch.setattr(backend_module, "split_host_port", lambda _: ("127.0.0.1", 31501))
    npu = MagicMock()
    monkeypatch.setattr(backend_module.torch, "npu", npu)

    backend = YuanrongBackend.create_scheduler_client(MagicMock())

    assert backend.device_id is None
    hetero_client.return_value.init.assert_called_once_with()
    npu.current_device.assert_not_called()
    npu.set_device.assert_not_called()


def test_yuanrong_config_loads_from_file(tmp_path):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(
        json.dumps(
            {
                "worker_addr": "127.0.0.1:31501",
                "enable_remote_h2d": False,
                "connect_timeout_ms": 12000,
                "request_timeout_ms": 8000,
                "get_sub_timeout_ms": 3000,
                "enable_dev_mem_pregister": True,
            }
        )
    )

    cfg = YuanrongConfig.from_file(str(cfg_path))

    assert cfg.worker_addr == "127.0.0.1:31501"
    assert cfg.enable_remote_h2d is False
    assert cfg.connect_timeout_ms == 12000
    assert cfg.request_timeout_ms == 8000
    assert cfg.get_sub_timeout_ms == 3000
    assert cfg.enable_dev_mem_pregister is True


def test_yuanrong_config_defaults_from_file(tmp_path):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps({"worker_addr": "h:1"}))

    cfg = YuanrongConfig.from_file(str(cfg_path))

    assert cfg.enable_remote_h2d is False
    assert cfg.connect_timeout_ms == 9000
    assert cfg.request_timeout_ms == 0
    assert cfg.get_sub_timeout_ms == 0
    assert cfg.enable_dev_mem_pregister is False


@pytest.mark.parametrize("invalid_config", [None, []])
def test_yuanrong_config_rejects_non_object_json(tmp_path, invalid_config):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps(invalid_config))

    with pytest.raises(ValueError, match="expected a dictionary/object"):
        YuanrongConfig.from_file(str(cfg_path))


def test_yuanrong_config_load_from_env_requires_path(monkeypatch):
    monkeypatch.delenv("YR_CONFIG_PATH", raising=False)

    with pytest.raises(ValueError, match="YR_CONFIG_PATH"):
        YuanrongConfig.load_from_env()


def test_backend_forwards_configured_timeouts(tmp_path, monkeypatch):
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(
        json.dumps(
            {
                "worker_addr": "127.0.0.1:31501",
                "connect_timeout_ms": 12000,
                "request_timeout_ms": 8000,
                "get_sub_timeout_ms": 3000,
            }
        )
    )
    monkeypatch.setenv("YR_CONFIG_PATH", str(cfg_path))

    native_client = MagicMock()
    native_client.mget_h2d_from_multi_buffers.return_value = []
    hetero_client = MagicMock(return_value=native_client)
    monkeypatch.setattr(sys.modules["yr.datasystem.hetero_client"], "HeteroClient", hetero_client)
    backend_module = sys.modules[YuanrongBackend.__module__]
    monkeypatch.setattr(backend_module, "split_host_port", lambda _: ("127.0.0.1", 31501))

    backend = YuanrongBackend(MagicMock())

    hetero_client.assert_called_once_with(
        "127.0.0.1",
        31501,
        connect_timeout_ms=12000,
        req_timeout_ms=8000,
        enable_remote_h2d=False,
    )
    native_client.init.assert_called_once_with()
    backend.get(["k1"], [[100]], [[10]])
    native_client.mget_h2d_from_multi_buffers.assert_called_once_with(["k1"], [[100]], [[10]], 3000)


def _make_full_backend(tmp_path, monkeypatch, **overrides):
    """Build a real YuanrongBackend (with mocked HeteroClient) from JSON config."""
    cfg = {
        "worker_addr": "127.0.0.1:31501",
        "enable_remote_h2d": True,
        "remote_h2d_transport_backend": "HIXL",
        "enable_fabric_mem": False,
        "enable_dev_mem_pregister": False,
    }
    cfg.update(overrides)
    cfg_path = tmp_path / "yuanrong.json"
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setenv("YR_CONFIG_PATH", str(cfg_path))

    native_client = MagicMock()
    hetero_client = MagicMock(return_value=native_client)
    monkeypatch.setattr(sys.modules["yr.datasystem.hetero_client"], "HeteroClient", hetero_client)
    backend_module = sys.modules[YuanrongBackend.__module__]
    monkeypatch.setattr(backend_module, "split_host_port", lambda _: ("127.0.0.1", 31501))
    return YuanrongBackend(MagicMock())


def test_backend_uses_nx_existence_for_put(tmp_path, monkeypatch):
    backend = _make_full_backend(tmp_path, monkeypatch)

    existence_opt = sys.modules["yr.datasystem.kv_client"].ExistenceOpt
    assert backend._ds_set_param.existence is existence_opt.NX


def test_dev_mem_pregister_disabled_by_default(tmp_path, monkeypatch):
    # All HIXL conditions met, but the new toggle defaults to false -> no pre-registration.
    backend = _make_full_backend(tmp_path, monkeypatch)
    assert backend._needs_dev_mem_pregister is False


def test_dev_mem_pregister_enabled_triggers_registration(tmp_path, monkeypatch):
    backend = _make_full_backend(tmp_path, monkeypatch, enable_dev_mem_pregister=True)
    assert backend._needs_dev_mem_pregister is True
    backend.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
    backend.store.pre_register_device_memory.assert_called_once_with([100], [200])


def test_dev_mem_pregister_skipped_when_fabric_mem(tmp_path, monkeypatch):
    # FabricMem mode still skips pre-registration even if the toggle is on.
    backend = _make_full_backend(tmp_path, monkeypatch, enable_dev_mem_pregister=True, enable_fabric_mem=True)
    assert backend._needs_dev_mem_pregister is False
    backend.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
    backend.store.pre_register_device_memory.assert_not_called()


def test_dev_mem_pregister_skipped_for_p2p_transfer(tmp_path, monkeypatch):
    # P2P_TRANSFER transport never uses device memory pre-registration.
    backend = _make_full_backend(
        tmp_path, monkeypatch, enable_dev_mem_pregister=True, remote_h2d_transport_backend="P2P_TRANSFER"
    )
    assert backend._needs_dev_mem_pregister is False
    backend.register_buffer([BufferDescriptor(address=100, size_bytes=200)])
    backend.store.pre_register_device_memory.assert_not_called()
