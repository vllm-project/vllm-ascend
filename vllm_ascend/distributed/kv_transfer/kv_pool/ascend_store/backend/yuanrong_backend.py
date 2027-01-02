import json
import os
from dataclasses import dataclass, field
from typing import Any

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
    host: str
    port: int
    client: dict[str, Any] = field(repr=False)

    @staticmethod
    def from_file(file_path: str) -> "YuanrongConfig":
        with open(file_path) as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError(f"Invalid JSON content in {file_path}, expected a dictionary/object.")
        if "host" in config or "port" in config:
            raise ValueError("Use worker_addr in yuanrong config, not separate host or port fields.")
        worker_addr = config.pop("worker_addr", None)
        if not isinstance(worker_addr, str) or not worker_addr:
            raise ValueError("Missing or invalid worker_addr in yuanrong config, expected '<host>:<port>'.")
        try:
            host, port = split_host_port(worker_addr)
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("Invalid worker_addr in yuanrong config, expected '<host>:<port>'.") from exc
        return YuanrongConfig(host=host, port=port, client=config)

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
        # Whole-block lookups run on the worker. The scheduler needs neither an SDK client nor an NPU context.
        self.device_id: int | None = None
        if not enable_data_plane:
            return
        if lazy_init:
            logger.warning("YuanrongBackend does not support lazy initialization; initializing eagerly.")
        config = YuanrongConfig.load_from_env()
        try:
            from yr.datasystem.hetero_client import HeteroClient  # type: ignore[import-not-found]
            from yr.datasystem.kv_client import (  # type: ignore[import-not-found]
                DataPlacementPolicy,
                ExistenceOpt,
                SetParam,
            )
            from yr.datasystem.object_client import WriteMode  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Please install openyuanrong-datasystem with DataPlacementPolicy and multi-buffer support following "
                "https://atomgit.com/openeuler/yuanrong-datasystem/blob/master/docs/source_zh_cn/installation/installation_linux.md "  # noqa: E501
                "to run vLLM with AscendStoreConnector."
            ) from exc

        self._ds_set_param = SetParam()
        self._ds_set_param.write_mode = WriteMode.NONE_L2_CACHE_EVICT
        self._ds_set_param.existence = ExistenceOpt.NX

        client = config.client
        if "data_placement_policy" in client:
            policy_name = client["data_placement_policy"]
            if not isinstance(policy_name, str) or policy_name not in DataPlacementPolicy.__members__:
                raise ValueError(
                    f"Invalid data_placement_policy {policy_name!r} in yuanrong config, "
                    f"expected one of {', '.join(DataPlacementPolicy.__members__)}."
                )
            client["data_placement_policy"] = DataPlacementPolicy[policy_name]
        # Transfer threads must bind the worker's actual NPU, not its local rank.
        self.device_id = torch.npu.current_device()
        self.store = HeteroClient(config.host, config.port, **client)
        self.store.init()

    def set_device(self):
        if self.device_id is None:
            raise RuntimeError("Metadata-only Yuanrong clients do not bind an NPU device.")
        torch.npu.set_device(self.device_id)

    @classmethod
    def create_scheduler_client(
        cls,
        parallel_config: ParallelConfig,
        extra_config: dict | None = None,
    ):
        # Scheduler clients are metadata-only and never bind an NPU device.
        return cls(parallel_config, enable_data_plane=False, extra_config=extra_config)

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Yuanrong does not support Host pool buffers")
        if not buffers or self.store is None:
            return
        # The SDK decides which ranges need registration for each batch.
        self.store.pre_register_device_memory(*buffer_arrays(buffers))

    def exists(self, keys: list[str]) -> list[int]:
        if not keys:
            return []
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
        if not keys and not addrs and not sizes:
            return []
        assert self.store is not None
        failed_keys_for_log = keys
        try:
            failed_keys = self.store.mget_h2d_from_multi_buffers(keys, addrs, sizes)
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
        if not keys and not addrs and not sizes:
            return True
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
