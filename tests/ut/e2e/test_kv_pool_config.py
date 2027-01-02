# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-only unit tests for the managed KV-pool MemCache config helpers."""

from typing import Any

import pytest

from tests.e2e.common.kv_pool.config import (
    MemcacheKVPoolConfig,
    format_memcache_config,
    parse_kv_pool_config,
    validate_kv_pool_config,
    write_standalone_memcache_config,
)


def test_format_memcache_config_renders_bools_lowercase_and_preserves_order():
    rendered = format_memcache_config(
        {
            "ock.mmc.local_service.storage.enabled": True,
            "ock.mmc.meta_service_url": "tcp://127.0.0.1:5000",
            "ubsio.mem.size_in_gb": 10,
            "ock.mmc.local_service.dram.size": "4GB",
        }
    )
    assert rendered == (
        "ock.mmc.local_service.storage.enabled = true\n"
        "ock.mmc.meta_service_url = tcp://127.0.0.1:5000\n"
        "ubsio.mem.size_in_gb = 10\n"
        "ock.mmc.local_service.dram.size = 4GB\n"
    )


def test_write_standalone_memcache_config_splits_provider_and_worker(tmp_path):
    local_config = {
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.dram.size": "4GB",
        "ock.mmc.local_service.hbm.size": "1GB",
        "ock.mmc.local_service.max.hbm.size": "8GB",
        "ock.mmc.local_service.storage.enabled": True,
        "ubsio.disk.path": "/dev/nvme0n1",
        "ubsio.mem.size_in_gb": 10,
    }
    provider_path = tmp_path / "mmc-local-standalone.conf"

    worker = write_standalone_memcache_config(provider_path, local_config, "16GB")

    assert provider_path.read_text(encoding="utf-8") == (
        "ock.mmc.local_service.protocol = device_sdma\n"
        "ock.mmc.local_service.dram.size = 16GB\n"
        "ock.mmc.local_service.hbm.size = 1GB\n"
        "ock.mmc.local_service.max.hbm.size = 8GB\n"
        "ock.mmc.local_service.storage.enabled = true\n"
        "ubsio.disk.path = /dev/nvme0n1\n"
        "ubsio.mem.size_in_gb = 10\n"
        "ock.mmc.local_service.max.dram.size = 16GB\n"
        "ubsio.standalone.device_count = 1\n"
    )
    assert worker == {
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.max.dram.size": "16GB",
        "ock.mmc.local_service.dram.size": "0GB",
        "ock.mmc.local_service.hbm.size": "0GB",
        "ock.mmc.local_service.max.hbm.size": "8GB",
        "ock.mmc.local_service.storage.enabled": False,
    }
    # The provider config is derived from a copy; the caller's local config is
    # never rewritten.
    assert local_config["ock.mmc.local_service.dram.size"] == "4GB"
    assert "ock.mmc.local_service.max.dram.size" not in local_config


def test_write_standalone_memcache_config_defaults_max_dram_from_local(tmp_path):
    provider_path = tmp_path / "mmc-local-standalone.conf"
    local_config = {
        "ock.mmc.local_service.dram.size": "6GB",
        "ock.mmc.local_service.storage.enabled": False,
    }

    worker = write_standalone_memcache_config(provider_path, local_config)

    provider_text = provider_path.read_text(encoding="utf-8")
    assert "ock.mmc.local_service.dram.size = 6GB\n" in provider_text
    assert "ock.mmc.local_service.max.dram.size = 6GB\n" in provider_text
    assert "ubsio.standalone.device_count" not in provider_text
    assert worker == {
        "ock.mmc.local_service.max.dram.size": "6GB",
        "ock.mmc.local_service.dram.size": "0GB",
        "ock.mmc.local_service.hbm.size": "0GB",
        "ock.mmc.local_service.storage.enabled": False,
    }


@pytest.mark.parametrize(
    ("local_config", "standalone_dram_size"),
    [
        ({}, None),
        ({"ock.mmc.local_service.dram.size": "0GB"}, None),
        ({"ock.mmc.local_service.dram.size": "0.0GB"}, None),
        ({"ock.mmc.local_service.dram.size": "-1GB"}, None),
        ({"ock.mmc.local_service.dram.size": "1GiB"}, None),
        ({"ock.mmc.local_service.dram.size": "not-a-size"}, None),
        ({"ock.mmc.local_service.dram.size": "4GB"}, "0GB"),
    ],
)
def test_write_standalone_memcache_config_rejects_invalid_dram_size(tmp_path, local_config, standalone_dram_size):
    provider_path = tmp_path / "mmc-local-standalone.conf"
    with pytest.raises(ValueError, match="positive DRAM size"):
        write_standalone_memcache_config(provider_path, local_config, standalone_dram_size)
    assert not provider_path.exists()


def test_parse_kv_pool_config_memcache():
    raw = {
        "type": "Memcache",
        "meta_service_port": 5000,
        "config_store_port": 6000,
        "standalone_dram_size": "16GB",
        "config": {"meta": {"ock.mmc.log_level": "error"}, "local": {"dram": "1GB"}},
    }

    parsed = parse_kv_pool_config(raw)

    assert parsed == MemcacheKVPoolConfig(
        config={"meta": {"ock.mmc.log_level": "error"}, "local": {"dram": "1GB"}},
        meta_service_port=5000,
        config_store_port=6000,
        standalone_dram_size="16GB",
    )
    assert parse_kv_pool_config(None) is None


@pytest.mark.parametrize(
    ("raw", "error_type", "message"),
    [
        (["memcache"], TypeError, "kv_pool must be a mapping"),
        ({"type": "unknown"}, ValueError, "Unsupported kv_pool.type"),
        ({"type": "memcache"}, TypeError, "kv_pool.config must be a mapping"),
        (
            {
                "type": "memcache",
                "meta_service_port": 70000,
                "config_store_port": 6000,
                "config": {"meta": {}, "local": {}},
            },
            ValueError,
            "meta_service_port must be between 1 and 65535",
        ),
        (
            {
                "type": "memcache",
                "meta_service_port": 5000,
                "config_store_port": 5000,
                "config": {"meta": {}, "local": {}},
            },
            ValueError,
            "must be different",
        ),
        (
            {
                "type": "memcache",
                "meta_service_port": 5000,
                "config_store_port": 6000,
                "config": {"meta": {}, "local": []},
            },
            TypeError,
            "kv_pool.config.local must be a mapping",
        ),
    ],
)
def test_parse_kv_pool_config_memcache_rejects_invalid_inputs(raw, error_type, message):
    with pytest.raises(error_type, match=message):
        parse_kv_pool_config(raw)


def test_validate_kv_pool_config_rejects_missing_config_sections():
    for missing in ("meta", "local"):
        config: dict[str, Any] = {"meta": {}, "local": {}}
        config.pop(missing)
        pool = MemcacheKVPoolConfig(config=config, meta_service_port=5000, config_store_port=6000)
        with pytest.raises(TypeError, match=f"kv_pool.config.{missing} must be a mapping"):
            validate_kv_pool_config(pool)


def test_parse_kv_pool_config_does_not_share_raw_config_dict():
    raw_config: dict[str, Any] = {"meta": {}, "local": {}}
    raw = {
        "type": "memcache",
        "meta_service_port": 5000,
        "config_store_port": 6000,
        "config": raw_config,
    }
    parsed = parse_kv_pool_config(raw)
    assert isinstance(parsed, MemcacheKVPoolConfig)
    assert parsed.config is not raw_config
