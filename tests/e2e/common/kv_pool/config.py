from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import regex as re

SUPPORTED_KV_POOL_TYPES = {"memcache", "mooncake"}
_MEMCACHE_SIZE = re.compile(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*([kmgt]?)b?", re.ASCII | re.IGNORECASE)
_MEMCACHE_UNIT_BYTES = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}


@dataclass(frozen=True)
class KVPoolConfig:
    """Base configuration shared by managed KV pool backends."""

    config: dict[str, Any]

    @property
    def type(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class MooncakeKVPoolConfig(KVPoolConfig):
    """Mooncake master configuration."""

    master_port: int
    metrics_port: int
    # Extra CLI flags for mooncake_master (e.g. ["--enable_offload=true"] for
    # the tier-3 SSD-offload scenarios). The harness owns flag spelling.
    master_extra_args: tuple[str, ...] = ()
    # Opt-in high-watermark override for tier-3 cases: None keeps the runtime default.
    eviction_high_watermark_ratio: float | None = None

    @property
    def type(self) -> str:
        return "mooncake"


@dataclass(frozen=True)
class MemcacheKVPoolConfig(KVPoolConfig):
    """Memcache MetaService configuration."""

    meta_service_port: int
    config_store_port: int
    standalone_dram_size: str | int | None = None

    @property
    def type(self) -> str:
        return "memcache"


def format_memcache_config(config: dict[str, Any]) -> str:
    def format_value(value: Any) -> str:
        return str(value).lower() if isinstance(value, bool) else str(value)

    return "".join(f"{key} = {format_value(value)}\n" for key, value in config.items())


def write_standalone_memcache_config(
    path: Path, local_config: dict[str, Any], standalone_dram_size: str | int | None = None
) -> dict[str, Any]:
    """Write the provider config and return the worker's zero-capacity config."""
    provider = dict(local_config)
    dram_key = "ock.mmc.local_service.dram.size"
    if standalone_dram_size is not None:
        provider[dram_key] = standalone_dram_size
        provider["ock.mmc.local_service.max.dram.size"] = standalone_dram_size
    dram_size = provider.get(dram_key)
    match = _MEMCACHE_SIZE.fullmatch(str(dram_size).strip())
    # The SDK truncates to whole bytes before applying its alignment rules.
    if match is None or Decimal(match[1]) * _MEMCACHE_UNIT_BYTES[match[2].lower()] < 1:
        raise ValueError(
            "Standalone MemCache requires a positive DRAM size. "
            f"Set kv_pool.standalone_dram_size or {dram_key} (got {dram_size!r})."
        )

    worker = {key: value for key, value in local_config.items() if not key.startswith("ubsio.")}
    for medium in ("dram", "hbm"):
        size = f"ock.mmc.local_service.{medium}.size"
        maximum = f"ock.mmc.local_service.max.{medium}.size"
        if size in provider:
            worker[maximum] = provider.setdefault(maximum, provider[size])
        worker[size] = "0GB"
    storage = "ock.mmc.local_service.storage.enabled"
    if str(provider.get(storage, False)).lower() == "true":
        provider["ubsio.standalone.device_count"] = 1
    worker[storage] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_memcache_config(provider), encoding="utf-8")
    return worker


def parse_kv_pool_config(raw_kv_pool: Any) -> KVPoolConfig | None:
    if raw_kv_pool is None:
        return None
    if not isinstance(raw_kv_pool, dict):
        raise TypeError("kv_pool must be a mapping")

    pool_type = str(raw_kv_pool.get("type", "")).lower()
    if pool_type not in SUPPORTED_KV_POOL_TYPES:
        raise ValueError(f"Unsupported kv_pool.type: {pool_type!r}")

    pool_config = raw_kv_pool.get("config")
    if not isinstance(pool_config, dict):
        raise TypeError("kv_pool.config must be a mapping")
    kv_pool: KVPoolConfig
    if pool_type == "mooncake":
        # Extra CLI flags for mooncake_master (e.g. ["--enable_offload=true"]
        # for the tier-3 SSD-offload scenarios). The harness owns flag spelling.
        raw_extra_args = raw_kv_pool.get("master_extra_args", [])
        if isinstance(raw_extra_args, str) or not isinstance(raw_extra_args, (list, tuple)):
            raise TypeError("kv_pool.master_extra_args must be a list of CLI flag strings")
        master_extra_args = tuple(str(flag) for flag in raw_extra_args)
        raw_watermark = raw_kv_pool.get("eviction_high_watermark_ratio")
        kv_pool = MooncakeKVPoolConfig(
            config=dict(pool_config),
            master_port=int(raw_kv_pool["master_port"]),
            metrics_port=int(raw_kv_pool["metrics_port"]),
            master_extra_args=master_extra_args,
            eviction_high_watermark_ratio=(float(raw_watermark) if raw_watermark is not None else None),
        )
    else:
        kv_pool = MemcacheKVPoolConfig(
            config=dict(pool_config),
            standalone_dram_size=raw_kv_pool.get("standalone_dram_size"),
            meta_service_port=int(raw_kv_pool["meta_service_port"]),
            config_store_port=int(raw_kv_pool["config_store_port"]),
        )
    validate_kv_pool_config(kv_pool)
    return kv_pool


def validate_kv_pool_config(kv_pool: KVPoolConfig) -> None:
    if isinstance(kv_pool, MooncakeKVPoolConfig):
        ports = (
            ("master_port", kv_pool.master_port),
            ("metrics_port", kv_pool.metrics_port),
        )
    elif isinstance(kv_pool, MemcacheKVPoolConfig):
        ports = (
            ("meta_service_port", kv_pool.meta_service_port),
            ("config_store_port", kv_pool.config_store_port),
        )
    else:
        raise TypeError(f"Unsupported KV pool config: {type(kv_pool).__name__}")

    for field_name, port in ports:
        if port < 1 or port > 65535:
            raise ValueError(f"kv_pool.{field_name} must be between 1 and 65535")
    if ports[0][1] == ports[1][1]:
        raise ValueError(f"kv_pool.{ports[0][0]} and kv_pool.{ports[1][0]} must be different")

    if isinstance(kv_pool, MemcacheKVPoolConfig):
        for section in ("meta", "local"):
            if not isinstance(kv_pool.config.get(section), dict):
                raise TypeError(f"kv_pool.config.{section} must be a mapping for memcache")
