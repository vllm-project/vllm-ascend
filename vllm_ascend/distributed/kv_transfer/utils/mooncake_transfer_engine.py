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
        # Non-default MR options must survive unregister/reregister (sleep/wake).
        self._registration_options: dict[int, tuple[str, bool]] = {}
        self._registration_rollback_failed = False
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

    def _check_registration_rollback(self) -> None:
        if self._registration_rollback_failed:
            raise RuntimeError("Mooncake registration rollback failed; restart the process before retrying.")

    def release_engine_and_registrations(self) -> list[tuple[int, int]]:
        """After clients stop I/O and release engine references, reset state and return regions to re-register."""
        with self.transfer_engine_lock, self.register_buffer_lock:
            self._check_registration_rollback()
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

    def _register_memory(self, ptr: int, size: int) -> int:
        assert self.transfer_engine is not None, "Transfer engine must be initialized"
        options = self._registration_options.get(ptr)
        if options is None:
            # Keep the ordinary HBM API unchanged, including older SDKs.
            return self.transfer_engine.register_memory(ptr, size)
        location, remote_accessible = options
        return self.transfer_engine.register_memory(ptr, size, location, remote_accessible)

    def register_buffer(
        self,
        ptrs: list[int],
        sizes: list[int],
        *,
        locations: list[str] | None = None,
        remote_accessible: list[bool] | None = None,
    ):
        count = len(ptrs)
        if len(sizes) != count or (locations is not None and len(locations) != count):
            raise ValueError("Mooncake registration pointer, size and location counts must match")
        if remote_accessible is not None and len(remote_accessible) != count:
            raise ValueError("Mooncake registration remote-accessible count must match pointer count")
        with self.register_buffer_lock:
            self._check_registration_rollback()
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            # Register once per process. Once recorded, buffers dropped by
            # unregister_buffer() come back through reregister_buffer(), so a
            # stray call here cannot register a still-registered buffer twice.
            if self.registered_buffers:
                return
            previous_options = self._registration_options
            # Engine recovery uses the two-argument API. Inherit only options
            # from a committed batch, never from a failed registration attempt.
            locations = (
                locations if locations is not None else [previous_options.get(ptr, ("*", True))[0] for ptr in ptrs]
            )
            remote_accessible = (
                remote_accessible
                if remote_accessible is not None
                else [previous_options.get(ptr, ("*", True))[1] for ptr in ptrs]
            )
            self._registration_options = {
                ptr: (location, accessible)
                for ptr, location, accessible in zip(ptrs, locations, remote_accessible, strict=True)
                if location != "*" or not accessible
            }
            registered = []
            try:
                for ptr, size in zip(ptrs, sizes):
                    ret_value = self._register_memory(ptr, size)
                    if ret_value != 0:
                        raise RuntimeError(
                            f"Mooncake memory registration failed for ptr={ptr:#x}, ret_value={ret_value}"
                        )
                    registered.append((ptr, size))
            except BaseException as error:
                remaining = []
                for ptr, size in reversed(registered):
                    try:
                        ret_value = self.transfer_engine.unregister_memory(ptr)
                        if ret_value != 0:
                            raise RuntimeError(f"unregister_memory returned {ret_value}")
                    except Exception:
                        logger.exception("Mooncake registration rollback failed for ptr=%#x", ptr)
                        remaining.append((ptr, size))
                self._registration_options = previous_options
                if remaining:
                    # Retain failed cleanup ranges, but never expose a partial
                    # batch as usable or recover it as a complete registration.
                    self.registered_buffers = list(reversed(remaining))
                    self._registration_rollback_failed = True
                    raise RuntimeError(
                        "Mooncake registration rollback failed; restart the process before retrying."
                    ) from error
                raise
            self.registered_buffers = registered

    def unregister_buffer(self):
        with self.register_buffer_lock:
            if len(self._unregistered_ptrs) == len(self.registered_buffers):
                return
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            # Record each buffer as it goes, so that after a failure part-way
            # reregister_buffer() restores exactly the ones this call dropped.
            # Ascend Direct unregister_memory also disconnects peers.
            for ptr, _ in self.registered_buffers:
                if ptr in self._unregistered_ptrs:
                    continue
                ret_value = self.transfer_engine.unregister_memory(ptr)
                if ret_value != 0:
                    raise RuntimeError(f"Mooncake memory unregistration failed for ptr={ptr:#x}, ret_value={ret_value}")
                self._unregistered_ptrs.add(ptr)

    def reregister_buffer(self):
        with self.register_buffer_lock:
            self._check_registration_rollback()
            if not self._unregistered_ptrs:
                return
            assert self.transfer_engine is not None, "Transfer engine must be initialized"

            for ptr, size in self.registered_buffers:
                if ptr not in self._unregistered_ptrs:
                    continue
                ret_value = self._register_memory(ptr, size)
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
