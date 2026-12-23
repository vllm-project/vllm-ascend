import json
import os
from dataclasses import dataclass

import torch
from vllm.config import ParallelConfig
from vllm.logger import logger
from vllm.utils.network_utils import split_host_port

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import Backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)


@dataclass
class YuanrongConfig:
    worker_addr: str
    enable_remote_h2d: bool
    remote_h2d_transport_backend: str
    enable_fabric_mem: bool
    use_layerwise: bool = False
    connect_timeout_ms: int = 9000
    request_timeout_ms: int = 0
    get_sub_timeout_ms: int = 0
    enable_dev_mem_pregister: bool = False

    @staticmethod
    def from_file(file_path: str) -> "YuanrongConfig":
        with open(file_path) as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError(f"Invalid JSON content in {file_path}, expected a dictionary/object.")
        return YuanrongConfig(
            worker_addr=config.get("worker_addr", ""),
            enable_remote_h2d=bool(config.get("enable_remote_h2d", False)),
            remote_h2d_transport_backend=config.get("remote_h2d_transport_backend", "HIXL"),
            enable_fabric_mem=bool(config.get("enable_fabric_mem", False)),
            use_layerwise=bool(config.get("use_layerwise", False)),
            connect_timeout_ms=config.get("connect_timeout_ms", 9000),
            request_timeout_ms=config.get("request_timeout_ms", 0),
            get_sub_timeout_ms=config.get("get_sub_timeout_ms", 0),
            enable_dev_mem_pregister=bool(config.get("enable_dev_mem_pregister", False)),
        )

    @staticmethod
    def load_from_env() -> "YuanrongConfig":
        config_path = os.getenv("YR_CONFIG_PATH")
        if not config_path:
            raise ValueError("The environment variable 'YR_CONFIG_PATH' is not set.")
        return YuanrongConfig.from_file(config_path)


class YuanrongBackend(Backend):
    # MSetD2H filters existing keys and applies NX on publish, so no connector-side existence check needed.
    requires_exists_before_put = False

    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        enable_data_plane: bool = True,
        extra_config: dict | None = None,
    ):
        if lazy_init:
            logger.warning("YuanrongBackend does not support lazy initialization; initializing eagerly.")
        try:
            from yr.datasystem.hetero_client import HeteroClient  # type: ignore[import-not-found]
            from yr.datasystem.kv_client import ExistenceOpt, SetParam  # type: ignore[import-not-found]
            from yr.datasystem.object_client import WriteMode  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Please install openyuanrong-datasystem by following the instructions at "
                "https://atomgit.com/openeuler/yuanrong-datasystem/blob/master/docs/source_zh_cn/installation/installation_linux.md "  # noqa: E501
                "to run vLLM with AscendStoreConnector."
            ) from exc

        self._ds_set_param = SetParam()
        self._ds_set_param.write_mode = WriteMode.NONE_L2_CACHE_EVICT
        self._ds_set_param.existence = ExistenceOpt.NX

        self.config = YuanrongConfig.load_from_env()
        try:
            host, port = split_host_port(self.config.worker_addr)
        except Exception as exc:
            raise ValueError(
                f"Invalid worker_addr {self.config.worker_addr} in yuanrong config, expected '<host>:<port>'."
            ) from exc
        enable_remote_h2d = enable_data_plane and self.config.enable_remote_h2d
        self.store = HeteroClient(
            host,
            int(port),
            connect_timeout_ms=self.config.connect_timeout_ms,
            req_timeout_ms=self.config.request_timeout_ms,
            enable_remote_h2d=enable_remote_h2d,
        )
        if enable_data_plane or self.config.use_layerwise:
            self.store.init()
        self._needs_dev_mem_pregister = (
            enable_remote_h2d
            and self.config.remote_h2d_transport_backend == "HIXL"
            and not self.config.enable_fabric_mem
            and self.config.enable_dev_mem_pregister
        )
        self._registered_buffers: tuple[list[int], list[int]] | None = None
        self._buffers_registered = False
        self.device_id = torch.npu.current_device() if enable_data_plane else None

    def set_device(self):
        if self.device_id is None:
            raise RuntimeError("Metadata-only Yuanrong clients do not bind an NPU device.")
        torch.npu.set_device(self.device_id)

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        # Scheduler clients are metadata-only and never bind an NPU device.
        return cls(parallel_config, enable_data_plane=False)

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Yuanrong does not support Host pool buffers")
        self._registered_buffers = buffer_arrays(buffers)
        self._register_buffers_if_needed()

    def _register_buffers_if_needed(self):
        if not self._needs_dev_mem_pregister:
            return
        if self._registered_buffers is None or self._buffers_registered:
            return
        ptrs, lengths = self._registered_buffers
        assert self.store is not None
        self.store.pre_register_device_memory(ptrs, lengths)
        self._buffers_registered = True

    def exists(self, keys: list[str]) -> list[int]:
        assert self.store is not None
        try:
            return self.store.batch_is_exist(keys)
        except Exception as exc:
            logger.error(
                "Failed to check keys. keys_count=%d, type=%s, error=%s. Check network and yuanrong service.",
                len(keys),
                type(exc).__name__,
                exc,
            )
            return [0] * len(keys)

    def exists_for_save(self, keys: list[str]) -> list[int]:
        assert self.store is not None
        return self.store.batch_is_exist(keys)

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[int] | None:
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Yuanrong does not support Host pool transfers")
        assert self.store is not None
        failed_keys_for_log = keys
        try:
            failed_keys = self.store.mget_h2d_from_multi_buffers(keys, addrs, sizes, self.config.get_sub_timeout_ms)
            if failed_keys:
                logger.error(
                    "Failed to get %d keys out of %d. Check key existence and memory state.",
                    len(failed_keys),
                    len(keys),
                )
                logger.debug("Failed to get key details. failed_keys=%s", failed_keys)
            failed_set = set(failed_keys)
            return [1 if k in failed_set else 0 for k in keys]
        except Exception as exc:
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check network and yuanrong service.",
                len(failed_keys_for_log),
                len(keys),
                type(exc).__name__,
                exc,
            )
            logger.debug("Failed to get key details. keys=%s", failed_keys_for_log)
            return None

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        session_ids: list[str] | None = None,
        *,
        memory_location: MemoryLocation | None = None,
    ) -> bool:
        # session_ids (per-key session affinity) is a MemCache-only placement
        # hint; yuanrong placement is not request-affine.
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Yuanrong does not support Host pool transfers")
        assert self.store is not None
        failed_keys_for_log = keys
        try:
            self.store.mset_d2h_from_multi_buffers(keys, addrs, sizes, self._ds_set_param)
            return True
        except Exception as exc:
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check network and yuanrong service.",
                len(failed_keys_for_log),
                len(keys),
                type(exc).__name__,
                exc,
            )
            logger.debug("Failed to put key details. keys=%s", failed_keys_for_log)
            return False
