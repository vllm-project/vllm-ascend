from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.utils.utils import validate_uint64_transfer_columns

if TYPE_CHECKING:
    import torch

# Shared by V1/Hybrid receive executors during initialization and recovery.
MOONCAKE_RECEIVE_MAX_WORKERS = 32


def invalidate_cached_metadata(cache, key, snapshot, lock) -> None:
    """Discard a failed transfer's snapshot without evicting a newer lookup."""
    with lock:
        if cache.get(key) is snapshot:
            cache.pop(key, None)


def _resolve_batch_arrays_fn(engine: Any, method_name: str) -> Callable[..., int] | None:
    """Return Mooncake's array-transfer API when explicitly exposed and callable (>= v0.3.14)."""
    # Probe statically first so dynamic __getattr__ objects (e.g. unconfigured Mock())
    # do not synthesize a fake callable attribute.
    if inspect.getattr_static(engine, method_name, None) is None:
        return None
    array_fn = getattr(engine, method_name, None)
    return array_fn if callable(array_fn) else None


def _batch_transfer_sync(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
    method_name: str,
) -> int:
    if validate_uint64_transfer_columns(src_addrs, dst_addrs, lengths) == 0:
        return 0
    array_fn = _resolve_batch_arrays_fn(engine, f"{method_name}_arrays")
    if array_fn is not None:
        return array_fn(session_id, src_addrs, dst_addrs, lengths)
    return getattr(engine, method_name)(session_id, src_addrs.tolist(), dst_addrs.tolist(), lengths.tolist())


def batch_transfer_sync_write(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Submit contiguous uint64 write descriptors, falling back to list API on < v0.3.14."""
    return _batch_transfer_sync(engine, session_id, src_addrs, dst_addrs, lengths, "batch_transfer_sync_write")


def batch_transfer_sync_read(
    engine: Any,
    session_id: str,
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Submit contiguous uint64 read descriptors, falling back to list API on < v0.3.14."""
    return _batch_transfer_sync(engine, session_id, src_addrs, dst_addrs, lengths, "batch_transfer_sync_read")


class BufferRegistrationError(RuntimeError):
    """Registration failed with startup-owned regions still needing rollback."""

    def __init__(self, error: Exception, remaining_regions: list[tuple[int, int]]):
        super().__init__(str(error))
        self.remaining_regions = remaining_regions


class GlobalTE:
    def __init__(self):
        self.transfer_engine = None
        self.initialization_args: tuple[str, str | None] | None = None
        self._initialization_attempted = False
        self.supports_write_arrays: bool = False
        self.supports_read_arrays: bool = False
        self.registered_buffers: list[tuple[int, int]] = []
        # Failed startup owns any regions left by rollback until cleanup succeeds.
        self._pending_rollback_ptrs: set[int] = set()
        # Keep retired staging allocations alive until the next safe native unregister.
        self._retired_buffers: dict[int, torch.Tensor] = {}
        # Buffers unregistered since the last full (re)registration, so a
        # failure part-way through either direction can be resumed.
        self._unregistered_ptrs: set[int] = set()
        self.transfer_engine_lock = threading.Lock()
        self.register_buffer_lock = threading.Lock()

    def get_transfer_engine(self, hostname: str, device_name: str | None):
        if self.transfer_engine is None:
            with self.transfer_engine_lock:
                # Double-Checked Locking
                if self.transfer_engine is None:
                    if self._initialization_attempted:
                        raise RuntimeError(
                            "TransferEngine initialization previously failed. "
                            "Restart the process before retrying to avoid leaking native resources."
                        )
                    try:
                        from mooncake.engine import TransferEngine  # type: ignore
                    except ImportError as e:
                        raise ImportError(
                            "Please install mooncake by following the instructions at "
                            "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                            "to run vLLM with MooncakeConnector."
                        ) from e
                    # Mooncake 0.3.11.post1 leaks transport resources on failed
                    # initialization (kvcache-ai/Mooncake#2332). Mark the attempt
                    # before native construction, including exceptions. Revisit
                    # retries once the minimum supported version includes that
                    # fix and repeated-failure resource cleanup is verified.
                    self._initialization_attempted = True
                    engine = TransferEngine()
                    initialization_args = (hostname, device_name)
                    device_name = device_name if device_name is not None else ""
                    ret_value = engine.initialize(hostname, "P2PHANDSHAKE", "ascend", device_name)
                    if ret_value != 0:
                        raise RuntimeError(
                            f"TransferEngine initialization failed with ret_value: {ret_value}. "
                            "Restart the process before retrying."
                        )
                    self.supports_write_arrays = (
                        _resolve_batch_arrays_fn(engine, "batch_transfer_sync_write_arrays") is not None
                    )
                    self.supports_read_arrays = (
                        _resolve_batch_arrays_fn(engine, "batch_transfer_sync_read_arrays") is not None
                    )
                    missing_array_apis = [
                        name
                        for name, supported in (
                            ("batch_transfer_sync_write_arrays", self.supports_write_arrays),
                            ("batch_transfer_sync_read_arrays", self.supports_read_arrays),
                        )
                        if not supported
                    ]
                    if missing_array_apis:
                        logger.info(
                            "Mooncake Transfer Engine does not expose callable %s; falling back to "
                            "the list API. Install mooncake-transfer-engine v0.3.14 or newer "
                            "to use the array API.",
                            ", ".join(missing_array_apis),
                        )
                    self.initialization_args = initialization_args
                    self.transfer_engine = engine
        return self.transfer_engine

    def _check_rollback_complete(self) -> None:
        if self._pending_rollback_ptrs:
            raise RuntimeError("Mooncake memory rollback is incomplete. Retry startup cleanup before reusing buffers.")

    def release_engine_and_registrations(self) -> list[tuple[int, int]]:
        """After clients stop I/O and release engine references, reset state and return regions to re-register."""
        with self.transfer_engine_lock, self.register_buffer_lock:
            self._check_rollback_complete()
            if self.transfer_engine is None or not self.registered_buffers:
                raise RuntimeError("Expected registered Mooncake transfer engine before release")
            self.transfer_engine = None
            self._retired_buffers.clear()
            regions = self.registered_buffers
            self.registered_buffers = []
            self._unregistered_ptrs.clear()
            self.supports_write_arrays = False
            self.supports_read_arrays = False
            self._initialization_attempted = False
            return regions

    def register_buffer(self, ptrs: list[int], sizes: list[int]) -> bool:
        """Register the buffers once; return whether this call registered them.

        Returns False when the process-wide transfer engine already tracks a
        registration (another connector or an earlier startup) and nothing was
        done here.
        """
        with self.register_buffer_lock:
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            self._check_rollback_complete()
            # Register once per process. Once recorded, buffers dropped by
            # unregister_buffer() come back through reregister_buffer(), so a
            # stray call here cannot register a still-registered buffer twice.
            if self.registered_buffers:
                return False
            try:
                for ptr, size in zip(ptrs, sizes):
                    self._register_region(ptr, size)
            except Exception as error:
                remaining = self._release_buffers(self.registered_buffers.copy())
                if remaining:
                    raise BufferRegistrationError(error, remaining) from error
                raise
            return True

    def register_private_buffer(self, ptr: int, size: int) -> None:
        """Track a worker-owned staging buffer even when a sibling registered the shared KV cache."""
        with self.register_buffer_lock:
            self._check_rollback_complete()
            if ptr in self._retired_buffers or any(addr == ptr for addr, _ in self.registered_buffers):
                raise RuntimeError(f"Mooncake memory already registered for ptr={ptr:#x}")
            self._register_region(ptr, size)

    def retire_private_buffers(self, *buffers: torch.Tensor) -> None:
        """Stop replaying scratch addresses without disconnecting active sibling connectors."""
        with self.register_buffer_lock:
            for tensor in buffers:
                ptr = tensor.data_ptr()
                self.registered_buffers.remove((ptr, tensor.numel() * tensor.element_size()))
                if ptr in self._unregistered_ptrs:
                    self._unregistered_ptrs.remove(ptr)
                else:
                    self._retired_buffers[ptr] = tensor

    def _register_region(self, ptr: int, size: int) -> None:
        # Caller holds register_buffer_lock. Only record successful native calls.
        assert self.transfer_engine is not None, "Transfer engine must be initialized"
        ret_value = self.transfer_engine.register_memory(ptr, size)
        if ret_value != 0:
            raise RuntimeError(f"Mooncake memory registration failed for ptr={ptr:#x}, ret_value={ret_value}")
        self.registered_buffers.append((ptr, size))

    def release_buffers(self, regions: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Release startup-owned regions, retaining failures for a later retry."""
        with self.register_buffer_lock:
            return self._release_buffers(regions)

    def _release_buffers(self, regions: list[tuple[int, int]]) -> list[tuple[int, int]]:
        # Caller holds register_buffer_lock. Keep every native registration
        # accounted for, including a failed rollback after partial registration.
        remaining = []
        for ptr, size in regions:
            if (ptr, size) not in self.registered_buffers:
                continue
            try:
                if ptr not in self._unregistered_ptrs:
                    assert self.transfer_engine is not None, "Transfer engine must be initialized"
                    ret_value = self.transfer_engine.unregister_memory(ptr)
                    if ret_value != 0:
                        raise RuntimeError(f"ret_value={ret_value}")
            except Exception as error:
                self._pending_rollback_ptrs.add(ptr)
                logger.warning("Mooncake memory rollback failed for ptr=%#x, error=%s", ptr, error)
                remaining.append((ptr, size))
                continue
            self.registered_buffers.remove((ptr, size))
            self._unregistered_ptrs.discard(ptr)
            self._pending_rollback_ptrs.discard(ptr)
        return remaining

    def unregister_buffer(self):
        with self.register_buffer_lock:
            self._check_rollback_complete()
            if not self._retired_buffers and len(self._unregistered_ptrs) == len(self.registered_buffers):
                return
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            # Record each buffer as it goes, so that after a failure part-way
            # reregister_buffer() restores exactly the ones this call dropped.
            # Ascend Direct unregister_memory also disconnects peers.
            active = (ptr for ptr, _ in self.registered_buffers)
            for ptr in chain(active, tuple(self._retired_buffers)):
                if ptr in self._unregistered_ptrs:
                    continue
                ret_value = self.transfer_engine.unregister_memory(ptr)
                if ret_value != 0:
                    raise RuntimeError(f"Mooncake memory unregistration failed for ptr={ptr:#x}, ret_value={ret_value}")
                if self._retired_buffers.pop(ptr, None) is None:
                    self._unregistered_ptrs.add(ptr)

    def reregister_buffer(self):
        with self.register_buffer_lock:
            self._check_rollback_complete()
            if not self._unregistered_ptrs:
                return
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            for ptr, size in self.registered_buffers:
                if ptr not in self._unregistered_ptrs:
                    continue
                ret_value = self.transfer_engine.register_memory(ptr, size)
                if ret_value != 0:
                    raise RuntimeError(
                        f"Mooncake memory re-registration failed for ptr={ptr:#x}, ret_value={ret_value}"
                    )
                self._unregistered_ptrs.discard(ptr)

    def disconnect_all_peers(self) -> None:
        with self.register_buffer_lock:
            if self.transfer_engine is None:
                return
            ret = self.transfer_engine.disconnect_all_peers()
            if ret != 0:
                raise RuntimeError(f"Mooncake peer disconnection failed with ret_value: {ret}")


global_te = GlobalTE()


class MooncakeKVCacheMixin:
    """Follow KV remaps only for P/D workers using the shared Mooncake engine."""

    connector_worker: Any

    def _uses_global_te(self) -> bool:
        # V2 can also select MemFabric. A sibling connector may still use GlobalTE.
        worker = self.connector_worker
        return worker is not None and worker.engine is not None and worker.engine is global_te.transfer_engine

    def unregister_kv_caches(self) -> None:
        if self._uses_global_te():
            global_te.unregister_buffer()

    def restore_kv_caches(self) -> None:
        if self._uses_global_te():
            global_te.reregister_buffer()
