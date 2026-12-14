# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Zero-DRAM NVMe-to-HBM KV pool backend powered by mflashkv_ascend."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import ParallelConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    BatchResultShapeError,
    parse_qos_from_extra_config,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
)

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "endpoint_dir",
        "endpoint_dirs",
        "hca_topology",
        "shm_name",
        "max_blocks",
        "read_links_per_rank",
        "write_links_per_rank",
    }
)
_ALLOWED_TOPOLOGY_KEYS = frozenset({"rank_start", "rank_end", "cpu_device", "eid_pattern"})
_DEFAULT_SHM_NAME = "/mflashkv_meta"
_DEFAULT_MAX_BLOCKS = 850_000_000
_DEFAULT_READ_LINKS_PER_RANK = 8
_DEFAULT_WRITE_LINKS_PER_RANK = 4
_MAX_DISKS = 8


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"MFlashKV config '{name}' must be an integer >= {minimum}, got {value!r}.")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"MFlashKV config '{name}' must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True)
class HcaTopologyRule:
    """Explicit mapping from a contiguous NPU rank range to a host UB device."""

    rank_start: int
    rank_end: int
    cpu_device: str
    eid_pattern: str

    def __post_init__(self) -> None:
        _require_int(self.rank_start, "rank_start", minimum=0)
        _require_int(self.rank_end, "rank_end", minimum=0)
        if self.rank_start > self.rank_end:
            raise ValueError(
                f"MFlashKV hca_topology rank_start ({self.rank_start}) exceeds rank_end ({self.rank_end})."
            )
        _require_non_empty_str(self.cpu_device, "cpu_device")
        _require_non_empty_str(self.eid_pattern, "eid_pattern")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HcaTopologyRule:
        if not isinstance(raw, Mapping):
            raise ValueError("Each MFlashKV hca_topology entry must be a JSON object.")
        unknown = set(raw.keys()) - _ALLOWED_TOPOLOGY_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in MFlashKV hca_topology entry: {sorted(unknown)}.")
        missing = _ALLOWED_TOPOLOGY_KEYS - set(raw.keys())
        if missing:
            raise ValueError(f"Missing required keys in MFlashKV hca_topology entry: {sorted(missing)}.")
        return cls(
            rank_start=_require_int(raw["rank_start"], "rank_start", minimum=0),
            rank_end=_require_int(raw["rank_end"], "rank_end", minimum=0),
            cpu_device=_require_non_empty_str(raw["cpu_device"], "cpu_device"),
            eid_pattern=_require_non_empty_str(raw["eid_pattern"], "eid_pattern"),
        )


@dataclass(frozen=True)
class MFlashKVConfig:
    """Typed configuration for single-SSD and multi-SSD MFlashKVBackend."""

    endpoint_dirs: tuple[str, ...]
    hca_topology: tuple[HcaTopologyRule, ...]
    shm_name: str = _DEFAULT_SHM_NAME
    max_blocks: int = _DEFAULT_MAX_BLOCKS
    read_links_per_rank: int = _DEFAULT_READ_LINKS_PER_RANK
    write_links_per_rank: int = _DEFAULT_WRITE_LINKS_PER_RANK

    def __post_init__(self) -> None:
        if not isinstance(self.endpoint_dirs, tuple) or not (1 <= len(self.endpoint_dirs) <= _MAX_DISKS):
            raise ValueError(f"MFlashKV config 'endpoint_dirs' must contain 1..{_MAX_DISKS} paths.")
        normalized = tuple(_require_non_empty_str(d, "endpoint_dirs") for d in self.endpoint_dirs)
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"MFlashKV config 'endpoint_dirs' contains duplicate paths: {list(normalized)}.")
        if normalized != self.endpoint_dirs:
            object.__setattr__(self, "endpoint_dirs", normalized)

        shm = _require_non_empty_str(self.shm_name, "shm_name")
        if not shm.startswith("/") or "/" in shm[1:]:
            raise ValueError(f"MFlashKV config 'shm_name' must be a single-segment POSIX name, got {shm!r}.")
        _require_int(self.max_blocks, "max_blocks", minimum=1)
        _require_int(self.read_links_per_rank, "read_links_per_rank", minimum=1)
        _require_int(self.write_links_per_rank, "write_links_per_rank", minimum=1)
        if not self.hca_topology:
            raise ValueError("MFlashKV config 'hca_topology' must contain at least one rule.")
        ordered = sorted(self.hca_topology, key=lambda rule: (rule.rank_start, rule.rank_end))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.rank_start <= prev.rank_end:
                raise ValueError(
                    f"Overlapping MFlashKV hca_topology ranges: "
                    f"[{prev.rank_start}, {prev.rank_end}] and [{curr.rank_start}, {curr.rank_end}]."
                )

    @property
    def endpoint_dir(self) -> str:
        return self.endpoint_dirs[0]

    @property
    def num_disks(self) -> int:
        return len(self.endpoint_dirs)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MFlashKVConfig:
        if not isinstance(raw, Mapping):
            raise ValueError("MFlashKV configuration must be a JSON object.")
        unknown = set(raw.keys()) - _ALLOWED_CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unknown keys in MFlashKV configuration: {sorted(unknown)}.")
        has_single = "endpoint_dir" in raw
        has_multi = "endpoint_dirs" in raw
        if has_single and has_multi:
            raise ValueError("Specify only one of 'endpoint_dir' or 'endpoint_dirs'.")
        if not (has_single or has_multi) or "hca_topology" not in raw:
            raise ValueError("MFlashKV configuration requires 'endpoint_dir' (or 'endpoint_dirs') and 'hca_topology'.")
        if has_multi:
            raw_dirs = raw["endpoint_dirs"]
            if not isinstance(raw_dirs, list) or not raw_dirs:
                raise ValueError("MFlashKV config 'endpoint_dirs' must be a non-empty list of directory paths.")
            dirs = tuple(_require_non_empty_str(item, "endpoint_dirs") for item in raw_dirs)
        else:
            dirs = (_require_non_empty_str(raw["endpoint_dir"], "endpoint_dir"),)

        topo_raw = raw["hca_topology"]
        if not isinstance(topo_raw, list) or not topo_raw:
            raise ValueError("MFlashKV config 'hca_topology' must be a non-empty list.")
        rules = tuple(HcaTopologyRule.from_dict(item) for item in topo_raw)
        return cls(
            endpoint_dirs=dirs,
            hca_topology=rules,
            shm_name=_require_non_empty_str(raw.get("shm_name", _DEFAULT_SHM_NAME), "shm_name"),
            max_blocks=_require_int(raw.get("max_blocks", _DEFAULT_MAX_BLOCKS), "max_blocks", minimum=1),
            read_links_per_rank=_require_int(
                raw.get("read_links_per_rank", _DEFAULT_READ_LINKS_PER_RANK),
                "read_links_per_rank",
                minimum=1,
            ),
            write_links_per_rank=_require_int(
                raw.get("write_links_per_rank", _DEFAULT_WRITE_LINKS_PER_RANK),
                "write_links_per_rank",
                minimum=1,
            ),
        )

    @classmethod
    def from_extra_config(cls, extra_config: Mapping[str, Any] | None) -> MFlashKVConfig:
        if not extra_config:
            raise ValueError(
                "MFlashKVBackend requires 'mflashkv_config_file' or 'mflashkv_config' in kv_connector_extra_config."
            )
        has_file = "mflashkv_config_file" in extra_config and extra_config["mflashkv_config_file"] is not None
        has_inline = "mflashkv_config" in extra_config and extra_config["mflashkv_config"] is not None
        if has_file and has_inline:
            raise ValueError("Specify only one of 'mflashkv_config_file' or 'mflashkv_config'.")
        if has_file:
            path = _require_non_empty_str(extra_config["mflashkv_config_file"], "mflashkv_config_file")
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            return cls.from_dict(data)
        if has_inline:
            return cls.from_dict(extra_config["mflashkv_config"])
        raise ValueError(
            "MFlashKVBackend requires 'mflashkv_config_file' or 'mflashkv_config' in kv_connector_extra_config."
        )

    def resolve_hca(self, rank: int) -> HcaTopologyRule:
        for rule in self.hca_topology:
            if rule.rank_start <= rank <= rule.rank_end:
                return rule
        raise ValueError(f"No MFlashKV hca_topology rule matches rank {rank}.")

    def _endpoint_paths_for_dir(self, endpoint_dir: str, rank: int) -> tuple[list[str], list[str]]:
        stride = self.read_links_per_rank + self.write_links_per_rank
        base_qid = rank * stride + 1
        read_paths = [
            os.path.join(endpoint_dir, f"ep_q{base_qid + idx:03d}.bin") for idx in range(self.read_links_per_rank)
        ]
        write_start = base_qid + self.read_links_per_rank
        write_paths = [
            os.path.join(endpoint_dir, f"ep_q{write_start + idx:03d}.bin") for idx in range(self.write_links_per_rank)
        ]
        return read_paths, write_paths

    def endpoint_paths_per_disk_for_rank(self, rank: int) -> tuple[list[list[str]], list[list[str]]]:
        disk_read_paths: list[list[str]] = []
        disk_write_paths: list[list[str]] = []
        for endpoint_dir in self.endpoint_dirs:
            r_paths, w_paths = self._endpoint_paths_for_dir(endpoint_dir, rank)
            disk_read_paths.append(r_paths)
            disk_write_paths.append(w_paths)
        return disk_read_paths, disk_write_paths


def _import_mflashkv_module() -> Any:
    try:
        return importlib.import_module("mflashkv_ascend")
    except ImportError as exc:
        raise ImportError(
            "MFlashKVBackend requires the optional 'mflashkv_ascend' package. "
            "Install it from MiniMax-AI/MFlashKV (python/mflashkv_ascend) on 950DT&950PR hosts."
        ) from exc


def _resolve_worker_device_id() -> int:
    try:
        return int(torch.npu.current_device())
    except Exception:
        return int(get_world_group().local_rank)


def _resolve_physical_device(parallel_config: ParallelConfig, device_id: int) -> int:
    assigned = getattr(parallel_config, "assigned_physical_gpu_ids", None)
    if assigned and device_id < len(assigned):
        return int(assigned[device_id])
    resolver = getattr(current_platform, "visible_device_id_to_physical_device_id", None)
    if callable(resolver):
        try:
            resolved = resolver(device_id)
            if isinstance(resolved, int) and not isinstance(resolved, bool):
                return resolved
        except Exception:
            pass
    return device_id


class MFlashKVBackend(Backend):
    """AscendStoreConnector backend backed by external mflashkv_ascend UDMA engine."""

    requires_exists_before_put = False
    strict_get_results = True

    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        enable_data_plane: bool = True,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        if lazy_init:
            logger.debug("MFlashKVBackend does not defer initialization; initializing eagerly.")
        self.qos_priority = parse_qos_from_extra_config(extra_config)
        self.config = MFlashKVConfig.from_extra_config(extra_config)
        module = _import_mflashkv_module()
        if self.config.num_disks > 1:
            self._meta: Any = module.ShmMetaClient(
                shm_name=self.config.shm_name,
                max_blocks=self.config.max_blocks,
                num_disks=self.config.num_disks,
            )
        else:
            self._meta = module.ShmMetaClient(
                shm_name=self.config.shm_name,
                max_blocks=self.config.max_blocks,
            )
        self._engine: Any = None
        self.store = self._meta
        self._device_id = 0
        self._registered_buffer_count = 0
        self._closed = False
        if enable_data_plane:
            try:
                self._init_data_plane(module, parallel_config)
            except Exception:
                self.close()
                raise

    def _init_data_plane(self, module: Any, parallel_config: ParallelConfig) -> None:
        device_id = _resolve_worker_device_id()
        physical_device = _resolve_physical_device(parallel_config, device_id)
        self._device_id = device_id
        rule = self.config.resolve_hca(physical_device)
        disk_read_paths, disk_write_paths = self.config.endpoint_paths_per_disk_for_rank(physical_device)
        all_paths = [p for group in (*disk_read_paths, *disk_write_paths) for p in group]
        missing = [path for path in all_paths if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"MFlashKV endpoint file not found: {missing[0]}")
        npu_eid = module.auto_detect_npu_eid(physical_device, rule.eid_pattern)
        qos = 0 if self.qos_priority is None else self.qos_priority
        if self.config.num_disks > 1:
            self._engine = module.MFlashKVEngine(
                device_id=device_id,
                physical_device=physical_device,
                cpu_device=rule.cpu_device,
                npu_eid=npu_eid,
                disk_read_ep_paths=disk_read_paths,
                disk_write_ep_paths=disk_write_paths,
                qos_priority=qos,
            )
        else:
            self._engine = module.MFlashKVEngine(
                device_id=device_id,
                physical_device=physical_device,
                cpu_device=rule.cpu_device,
                npu_eid=npu_eid,
                read_ep_paths=disk_read_paths[0],
                write_ep_paths=disk_write_paths[0],
                qos_priority=qos,
            )
        self._engine.attach_shm(self._meta)
        logger.info(
            "Initialized MFlashKVBackend device_id=%d phy_dev=%d hca=%s disks=%d read_links=%d write_links=%d.",
            device_id,
            physical_device,
            rule.cpu_device,
            self.config.num_disks,
            sum(len(g) for g in disk_read_paths),
            sum(len(g) for g in disk_write_paths),
        )

    @classmethod
    def create_scheduler_client(
        cls,
        parallel_config: ParallelConfig,
        extra_config: dict[str, Any] | None = None,
    ) -> MFlashKVBackend:
        return cls(parallel_config, enable_data_plane=False, extra_config=extra_config)

    def set_device(self) -> None:
        torch.npu.set_device(torch.device(f"npu:{self._device_id}"))

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("MFlashKVBackend transfers directly to device HBM and rejects Host buffers.")
        self._registered_buffer_count = len(buffers)

    def unregister_kv_caches(self) -> None:
        raise NotImplementedError("MFlashKVBackend does not support sleep/wakeup KV cache unregistration.")

    def restore_kv_caches(self) -> None:
        raise NotImplementedError("MFlashKVBackend does not support sleep/wakeup KV cache restoration.")

    def exists(self, keys: list[str]) -> list[int]:
        if not keys:
            return []
        return require_aligned_batch_results("MFlashKVBackend.exists", keys, self._meta.exists(keys))

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[int]:
        if memory_location is MemoryLocation.HOST:
            raise ValueError("MFlashKVBackend does not support Host pool transfers.")
        if not keys:
            return []
        if self._engine is None:
            raise RuntimeError("MFlashKVBackend data plane is not initialized on scheduler clients.")
        raw_ok = self._engine.meta_get(self._meta, keys, addrs, sizes)
        statuses = [0 if ok else 1 for ok in raw_ok]
        return require_aligned_batch_results("MFlashKVBackend.get", keys, statuses)

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool]:
        if memory_location is MemoryLocation.HOST:
            raise ValueError("MFlashKVBackend does not support Host pool transfers.")
        if not keys:
            return []
        if self._engine is None:
            raise RuntimeError("MFlashKVBackend data plane is not initialized on scheduler clients.")
        raw_ok = list(self._engine.meta_put(self._meta, keys, addrs, sizes))
        if len(raw_ok) != len(keys):
            raise BatchResultShapeError(f"MFlashKVBackend.put returned {len(raw_ok)} results for {len(keys)} keys")
        return [bool(ok) for ok in raw_ok]

    def get_stats(self) -> dict[str, Any]:
        """Return runtime metadata and UDMA transfer counters for diagnostics."""
        stats: dict[str, Any] = {
            "num_disks": self.config.num_disks,
            "meta": dict(self._meta.get_stats()) if self._meta is not None else {},
        }
        if self._engine is not None:
            stats["engine"] = dict(self._engine.get_stats())
        return stats

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._engine is not None:
                self._engine.close()
        finally:
            if self._meta is not None:
                self._meta.close()
