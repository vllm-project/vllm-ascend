# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-only tests for A2 embedded vs A3 standalone MemCache pool runtimes."""

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.multi_node.external_dp import runtime as external_dp_runtime
from tests.e2e.common.single_node import kv_pool_runtime
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile

A2_PROFILE = get_hardware_profile(AscendDeviceType.A2)
A3_PROFILE = get_hardware_profile(AscendDeviceType.A3)


def _memcache_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=5001,
        config_store_port=6001,
        standalone_dram_size="8GB",
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.local_service.protocol": "device_rdma",
                "ock.mmc.local_service.dram.size": "4GB",
                "ock.mmc.local_service.storage.enabled": True,
                "ubsio.disk.path": "/dev/nvme0n1",
                "ock.mmc.meta_service_url": "tcp://${NODE_0_IP}:5000",
            },
        },
    )


def _single_node_manager(tmp_path, monkeypatch, profile):
    monkeypatch.setattr(kv_pool_runtime, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(kv_pool_runtime.tempfile, "gettempdir", lambda: str(tmp_path))
    return kv_pool_runtime.SingleNodeMemcacheManager(_memcache_config(), "memcache-case")


def _external_manager(tmp_path, monkeypatch, profile):
    monkeypatch.setattr(external_dp_runtime, "get_current_hardware_profile", lambda: profile)
    config = SimpleNamespace(kv_pool=_memcache_config(), cluster_ips=["10.0.0.1", "10.0.0.2"])
    return external_dp_runtime.ExternalDPMemcacheManager(
        config=config,
        current_node_index=1,
        log_root=tmp_path,
        kill_process_group=False,
    )


@pytest.mark.parametrize(
    ("profile", "expect_standalone"),
    [(A2_PROFILE, False), (A3_PROFILE, True)],
    ids=["a2-embedded", "a3-standalone"],
)
def test_single_node_memcache_config_generation(tmp_path, monkeypatch, profile, expect_standalone):
    manager = _single_node_manager(tmp_path, monkeypatch, profile)

    assert (manager.standalone_config_path is not None) is expect_standalone
    manager._write_config()

    meta_text = manager.meta_config_path.read_text(encoding="utf-8")
    local_text = manager.local_config_path.read_text(encoding="utf-8")
    assert "ock.mmc.meta_service_url = tcp://127.0.0.1:5001\n" in meta_text
    assert "ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:6001\n" in meta_text
    assert "ock.mmc.meta_service_url = tcp://127.0.0.1:5001\n" in local_text
    assert "ock.mmc.local_service.config_store_url = tcp://127.0.0.1:6001\n" in local_text
    assert "ock.mmc.local_service.protocol = device_rdma\n" in local_text
    assert manager.server_envs == {"MMC_LOCAL_CONFIG_PATH": str(manager.local_config_path)}

    standalone_path = manager.runtime_dir / "mmc-local-standalone.conf"
    if expect_standalone:
        assert manager.standalone_config_path == standalone_path
        standalone_text = standalone_path.read_text(encoding="utf-8")
        assert "ock.mmc.local_service.dram.size = 8GB\n" in standalone_text
        assert "ock.mmc.local_service.max.dram.size = 8GB\n" in standalone_text
        assert "ock.mmc.local_service.storage.enabled = true\n" in standalone_text
        assert "ubsio.disk.path = /dev/nvme0n1\n" in standalone_text
        assert "ubsio.standalone.device_count = 1\n" in standalone_text
        assert "ock.mmc.local_service.dram.size = 0GB\n" in local_text
        assert "ock.mmc.local_service.hbm.size = 0GB\n" in local_text
        assert "ock.mmc.local_service.max.dram.size = 8GB\n" in local_text
        assert "ock.mmc.local_service.storage.enabled = false\n" in local_text
        assert "ubsio." not in local_text
    else:
        assert not standalone_path.exists()
        assert "ock.mmc.local_service.dram.size = 4GB\n" in local_text
        assert "ock.mmc.local_service.storage.enabled = true\n" in local_text
        assert "ubsio.disk.path = /dev/nvme0n1\n" in local_text
        assert "ock.mmc.local_service.max.dram.size" not in local_text


@pytest.mark.parametrize(
    ("profile", "expect_standalone"),
    [(A2_PROFILE, False), (A3_PROFILE, True)],
    ids=["a2-embedded", "a3-standalone"],
)
def test_external_dp_memcache_config_generation(tmp_path, monkeypatch, profile, expect_standalone):
    manager = _external_manager(tmp_path, monkeypatch, profile)

    assert (manager.standalone_config_path is not None) is expect_standalone
    manager._write_config()

    meta_text = manager.meta_config_path.read_text(encoding="utf-8")
    local_text = manager.local_config_path.read_text(encoding="utf-8")
    assert "ock.mmc.meta_service_url = tcp://10.0.0.1:5001\n" in meta_text
    assert "ock.mmc.meta_service.config_store_url = tcp://10.0.0.1:6001\n" in meta_text
    assert "ock.mmc.local_service.config_store_url = tcp://10.0.0.1:6001\n" in local_text
    assert "ock.mmc.meta_service_url = tcp://10.0.0.1:5001\n" in local_text
    assert manager.server_envs == {"MMC_LOCAL_CONFIG_PATH": str(manager.local_config_path)}

    if expect_standalone:
        standalone_text = manager.standalone_config_path.read_text(encoding="utf-8")
        assert "ock.mmc.local_service.dram.size = 8GB\n" in standalone_text
        assert "ock.mmc.local_service.storage.enabled = true\n" in standalone_text
        assert "ock.mmc.local_service.dram.size = 0GB\n" in local_text
        assert "ock.mmc.local_service.storage.enabled = false\n" in local_text
        assert "ubsio." not in local_text
    else:
        assert not manager.local_config_path.with_name("mmc-local-standalone.conf").exists()
        assert "ock.mmc.local_service.dram.size = 4GB\n" in local_text
        assert "ock.mmc.local_service.storage.enabled = true\n" in local_text
        assert "ubsio.disk.path = /dev/nvme0n1\n" in local_text


@contextlib.contextmanager
def _record_provider_call(calls, path, timeout):
    calls.append((path, timeout))
    yield


@pytest.mark.parametrize(
    ("profile", "expect_standalone"),
    [(A2_PROFILE, False), (A3_PROFILE, True)],
    ids=["a2-embedded", "a3-standalone"],
)
def test_single_node_start_only_launches_provider_for_standalone_hardware(
    tmp_path, monkeypatch, profile, expect_standalone
):
    manager = _single_node_manager(tmp_path, monkeypatch, profile)
    monkeypatch.setattr(manager, "_write_config", lambda: None)
    monkeypatch.setattr(manager, "_start_service", lambda: None)
    monkeypatch.setattr(manager, "_wait_ready", lambda: None)
    provider_calls: list[tuple[Path | None, int]] = []
    monkeypatch.setattr(
        kv_pool_runtime,
        "run_standalone_memcache",
        lambda path, timeout: _record_provider_call(provider_calls, path, timeout),
    )
    manager.start()
    if expect_standalone:
        assert provider_calls == [(manager.standalone_config_path, kv_pool_runtime.KV_POOL_READY_TIMEOUT_SECONDS)]
    else:
        assert provider_calls == []
    manager.cleanup()


@pytest.mark.parametrize(
    ("profile", "expect_standalone"),
    [(A2_PROFILE, False), (A3_PROFILE, True)],
    ids=["a2-embedded", "a3-standalone"],
)
def test_external_dp_start_only_launches_provider_for_standalone_hardware(
    tmp_path, monkeypatch, profile, expect_standalone
):
    manager = _external_manager(tmp_path, monkeypatch, profile)
    monkeypatch.setattr(manager, "_write_config", lambda: None)
    monkeypatch.setattr(manager, "_start_service", lambda: None)
    monkeypatch.setattr(manager, "_wait_ready", lambda: None)
    provider_calls: list[tuple[Path | None, int]] = []
    monkeypatch.setattr(
        external_dp_runtime.utils,
        "run_standalone_memcache",
        lambda path, timeout: _record_provider_call(provider_calls, path, timeout),
    )
    manager.start()
    if expect_standalone:
        assert provider_calls == [(manager.standalone_config_path, external_dp_runtime.KV_POOL_READY_TIMEOUT_SECONDS)]
    else:
        assert provider_calls == []
    manager.cleanup()
