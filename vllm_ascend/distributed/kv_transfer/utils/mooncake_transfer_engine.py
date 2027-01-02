from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.utils.utils import validate_uint64_transfer_columns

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


class GlobalTE:
    def __init__(self):
        self.transfer_engine = None
        self.initialization_args: tuple[str, str | None] | None = None
        self._initialization_attempted = False
        self.supports_write_arrays: bool = False
        self.supports_read_arrays: bool = False
        self.registered_buffers: list[tuple[int, int]] = []
        # Buffers unregistered since the last full (re)registration, so a
        # failure part-way through either direction can be resumed.
        self._unregistered_ptrs: set[int] = set()
        self._release_pending = False
        self._keep_engine_alive = False
        self._worker_users = 0
        self.transfer_engine_lock = threading.Lock()
        self.register_buffer_lock = threading.Lock()

    def get_transfer_engine(
        self, hostname: str, device_name: str | None, *, worker_managed: bool = False, for_recovery: bool = False
    ):
        with self.transfer_engine_lock:
            if self.transfer_engine is None:
                with self.register_buffer_lock:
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
            if for_recovery:
                # Sentinel rebinds existing clients. Their worker count and
                # process-lifetime ownership survive release_engine_and_registrations().
                return self.transfer_engine
            if worker_managed:
                self._worker_users += 1
            else:
                # Store and other process-lifetime clients may retain raw
                # pointers. The last worker cannot release their engine.
                self._keep_engine_alive = True
            return self.transfer_engine

    def release_engine_and_registrations(self) -> list[tuple[int, int]]:
        """After clients stop I/O and release engine references, reset state and return regions to re-register."""
        with self.transfer_engine_lock, self.register_buffer_lock:
            if self.transfer_engine is None or not self.registered_buffers:
                raise RuntimeError("Expected registered Mooncake transfer engine before release")
            self.transfer_engine = None
            regions = self.registered_buffers
            self.registered_buffers = []
            self._unregistered_ptrs.clear()
            self.supports_write_arrays = False
            self.supports_read_arrays = False
            self._initialization_attempted = False
            return regions

    def register_buffer(self, ptrs: list[int], sizes: list[int]):
        with self.register_buffer_lock:
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            if self._release_pending:
                raise RuntimeError(
                    "Mooncake cleanup incomplete. Retry release_buffers() before registering new buffers."
                )
            # Connector views share the first batch. Buffers dropped by
            # unregister_buffer() come back through reregister_buffer(), so a
            # stray call here cannot register a still-registered buffer twice.
            if self.registered_buffers:
                return
            registered: list[tuple[int, int]] = []
            try:
                for ptr, size in zip(ptrs, sizes, strict=True):
                    ret_value = self.transfer_engine.register_memory(ptr, size)
                    if ret_value != 0:
                        raise RuntimeError(
                            f"Mooncake memory registration failed for ptr={ptr:#x}, ret_value={ret_value}"
                        )
                    registered.append((ptr, size))
            except Exception:
                self._release_buffers_locked(registered)
                raise
            self.registered_buffers = registered

    def _unregister_memory(self, ptr: int) -> None:
        assert self.transfer_engine is not None, "Transfer engine must be initialized"
        ret_value = self.transfer_engine.unregister_memory(ptr)
        if ret_value != 0:
            raise RuntimeError(f"Mooncake memory unregistration failed for ptr={ptr:#x}, ret_value={ret_value}")

    def release_buffers(self) -> None:
        """Permanently release the shared batch after all connector users have stopped."""
        with self.register_buffer_lock:
            self._release_buffers_locked(self.registered_buffers)

    def release_worker_engine(self, engine: Any) -> None:
        """Drop the final worker-owned engine before distributed runtime teardown."""
        with self.transfer_engine_lock, self.register_buffer_lock:
            if engine is not self.transfer_engine or not self._worker_users:
                return
            last_user = self._worker_users == 1 and not self._keep_engine_alive
            if last_user and (self.registered_buffers or self._release_pending):
                raise RuntimeError("Unregister Mooncake buffers before releasing the transfer engine")
            self._worker_users -= 1
            if last_user:
                # Mooncake 0.3.13 destroys Ascend Direct on the last Python
                # reference. Interpreter shutdown is too late for ADXL cleanup.
                self.transfer_engine = None
                self.supports_read_arrays = self.supports_write_arrays = False
                self._initialization_attempted = False

    def _release_buffers_locked(self, buffers: list[tuple[int, int]]) -> None:
        # Try every active region, including on rollback. Only regions that
        # could not be released must remain tracked for a subsequent retry.
        remaining: list[tuple[int, int]] = []
        first_error: Exception | None = None
        for ptr, size in buffers:
            if ptr in self._unregistered_ptrs:
                continue
            try:
                self._unregister_memory(ptr)
            except Exception as exc:
                remaining.append((ptr, size))
                if first_error is None:
                    first_error = exc
        self.registered_buffers = remaining
        self._unregistered_ptrs.clear()
        self._release_pending = bool(remaining)
        if first_error is not None:
            raise first_error

    def unregister_buffer(self):
        with self.register_buffer_lock:
            if len(self._unregistered_ptrs) == len(self.registered_buffers):
                return

            # Record each buffer as it goes, so that after a failure part-way
            # reregister_buffer() restores exactly the ones this call dropped.
            # Ascend Direct unregister_memory also disconnects peers.
            for ptr, _ in self.registered_buffers:
                if ptr in self._unregistered_ptrs:
                    continue
                self._unregister_memory(ptr)
                self._unregistered_ptrs.add(ptr)

    def reregister_buffer(self):
        with self.register_buffer_lock:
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
