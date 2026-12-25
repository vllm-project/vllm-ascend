from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from numbers import Integral
from typing import Any

import torch
from vllm.config import ParallelConfig
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation

# QoS range supported by the pooled KV store backends. A larger value
# means a higher transfer priority.
QOS_DEFAULT = 4
QOS_VALUE_MIN = 0
QOS_VALUE_MAX = 7
QOS_WARNING_THRESHOLD = 4


def parse_qos_from_extra_config(extra_config: dict[str, Any] | None) -> int | None:
    """Parse and validate the ``qos_priority`` field of kv_connector_extra_config.

    Returns None when the field is absent; otherwise the QoS integer in
    [QOS_VALUE_MIN, QOS_VALUE_MAX]. Only integers are supported; an invalid
    value fails fast with a clear error instead of an obscure failure inside
    the store backends.
    """
    if not extra_config or "qos_priority" not in extra_config:
        return None
    qos = extra_config["qos_priority"]
    if isinstance(qos, bool) or not isinstance(qos, int) or not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid qos_priority {qos!r} in kv_connector_extra_config: "
            f"QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    return qos


def writer_state_getter(backend: Any):
    """The backend's `get_with_writer_state` when the backend really provides it.

    `getattr(backend, "get_with_writer_state", None)` alone is not a capability
    probe: a duck-typed test double (MagicMock) auto-creates any attribute, and
    calling the created mock returns a mock that cannot be unpacked into
    `(codes, writer_state_unknown)`. A backend declares the classifier on its
    class (MooncakeBackend); a test double may inject it on the instance. Both
    are honoured, an auto-created attribute is not.
    """
    getter = getattr(backend, "get_with_writer_state", None)
    if getter is None:
        return None
    if getattr(type(backend), "get_with_writer_state", None) is not None:
        return getter
    if "get_with_writer_state" in getattr(backend, "__dict__", {}):
        return getter
    return None


def query_block_hits(backend: Backend, keys_by_block: list[list[str]], max_transfer_blocks: int = 0) -> list[bool]:
    """Query a cache group's physical keys in batches, then require every shard of each block."""
    all_keys = [key for block_keys in keys_by_block for key in block_keys]
    if not all_keys:
        return []

    keys_per_block = max(len(block_keys) for block_keys in keys_by_block)
    batch_size = max_transfer_blocks * keys_per_block if max_transfer_blocks > 0 else len(all_keys)
    readable: list[bool] = []
    for start in range(0, len(all_keys), batch_size):
        batch = all_keys[start : start + batch_size]
        batch_readable = backend.batch_is_readable(batch)
        if (
            batch_readable is None
            or len(batch_readable) != len(batch)
            or any(type(state) is not bool for state in batch_readable)
        ):
            logger.error("Invalid layerwise readability results for %d keys, treating as misses", len(batch))
            return [False] * len(keys_by_block)
        readable.extend(batch_readable)

    block_hits = []
    offset = 0
    for block_keys in keys_by_block:
        block_hits.append(all(readable[offset : offset + len(block_keys)]))
        offset += len(block_keys)
    return block_hits


class BatchResultShapeError(RuntimeError):
    """Raised when a backend returns malformed per-key batch results."""


def require_aligned_batch_results(
    operation: str,
    keys: list[str],
    results: Iterable[int] | None,
) -> list[int]:
    """Return integer results after validating one result per input key."""
    try:
        values = list(results) if results is not None else []
    except (TypeError, ValueError) as exc:
        raise BatchResultShapeError(f"{operation} returned non-integer batch results") from exc
    # Native backends return Python ints for each block on every layer. Keep the
    # snapshot above, but avoid ABC checks and conversion for these exact ints.
    if not all(type(value) is int for value in values):
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
            raise BatchResultShapeError(f"{operation} returned non-integer batch results")
        values = [int(value) for value in values]
    if len(values) != len(keys):
        raise BatchResultShapeError(f"{operation} returned {len(values)} results for {len(keys)} keys")
    return values


def get_scheduler_device_id(parallel_config: ParallelConfig) -> int:
    """Resolve a scheduler's device without creating an NPU context."""
    assigned_ids = parallel_config.assigned_physical_gpu_ids
    if assigned_ids is not None:
        set_assigned_physical_gpu_ids(assigned_ids)
        return current_platform.logical_device_id_to_visible_device_id(0)
    return torch.npu.current_device()


def set_scheduler_device(parallel_config: ParallelConfig) -> None:
    torch.npu.set_device(get_scheduler_device_id(parallel_config))


class Backend(ABC):
    store: Any | None = None
    layerwise_data_plane: str | None = None
    # Whether the connector must filter existing keys before calling put().
    requires_exists_before_put: bool = True
    strict_get_results: bool = False
    hisparse_validation_worker_only: bool = False

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        """Opt in to whole-block transfer of both DDR and device buffers."""
        raise ValueError(f"{cls.__name__} does not support mixed Host/Device bulk transfers")

    @abstractmethod
    def __init__(self, parallel_config: ParallelConfig, lazy_init: bool = False):
        pass

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(parallel_config)

    def close(self) -> None:
        """Release backend resources after all store operations have stopped."""
        return None

    def release_for_recovery(self) -> None:
        """Release backend resources before an in-place worker recovery."""
        self.close()

    def ensure_initialized(self) -> None:
        """Initialize the store if this backend supports lazy initialization."""
        return None

    # The connector and scheduler need these capabilities before a store client exists.
    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: KVCacheConfig,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> Any:
        raise NotImplementedError(f"{cls.__name__} does not support layerwise keys")

    @classmethod
    def fence_drains_recv(cls) -> bool:
        return False

    @classmethod
    def send_fence_backlog(cls) -> int:
        return 0

    @abstractmethod
    def set_device(self):
        pass

    @abstractmethod
    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        """Register typed ranges; Host buffers require checked registration."""
        pass

    def unregister_kv_caches(self) -> None:
        """Release backend-owned KV registrations before the device memory is unmapped."""
        return None

    def restore_kv_caches(self) -> None:
        """Restore backend-owned KV registrations after the device memory is remapped."""
        return None

    @abstractmethod
    def exists(self, keys: list[str]) -> list[int]:
        pass

    def exists_for_save(self, keys: list[str]) -> list[int]:
        """Check key existence before an optional save, propagating SDK errors."""
        return self.exists(keys)

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return self.exists(keys)

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Return whether each key is committed and readable.

        Layerwise backends may use different metadata and data planes to
        determine readiness, so each supporting backend owns this mapping.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support batch_is_readable")

    def batch_get_key_info(self, keys: list[str]):
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_key_info")

    def batch_alloc(
        self,
        keys: list[str],
        sizes: list[int],
        lease_ttl_ms: int = 0,
        session_ids: list[str] | None = None,
    ) -> list[int]:
        # session_ids (per-key session affinity) is a MemCache-only placement
        # hint; backends without placement control ignore it.
        raise NotImplementedError(f"{type(self).__name__} does not support batch_alloc")

    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_add_lease")

    def batch_remove_lease(self, keys: list[str]) -> int:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_remove_lease")

    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_write_finish")

    def validate_layerwise_support(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support block-key layerwise transfer")

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_put_start")

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        """Treat size and offset rows as read-only because keys may share them."""
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_put")

    def batch_commit(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_commit")

    def batch_revoke(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_revoke")

    def batch_get_start(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_start")

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        """Treat size and offset rows as read-only because keys may share them."""
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_get")

    def batch_get_end(self, keys: list[str]) -> int:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_end")

    @abstractmethod
    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        session_ids: list[str] | None = None,
        *,
        memory_location: MemoryLocation | None = None,
    ) -> bool | list[bool] | None:
        """Store a batch, returning False for a detected backend failure.

        A per-key boolean list preserves partial-success information. ``None``
        remains valid for legacy backends that report failures by raising.
        ``session_ids`` optionally carries one session id per key so backends
        can co-locate the KV cache of the same request; backends without
        placement control ignore it.
        ``memory_location`` identifies the local source buffers for this batch.
        ``None`` uses the original backend path and its result conventions.
        """
        pass

    @abstractmethod
    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        """Read a batch into local buffers at the given memory location.

        Returns one status per key (zero on success). ``None`` for
        ``memory_location`` uses the original backend path.
        """
        pass
