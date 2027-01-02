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


# Symbol that a Mooncake build with ``USE_ASCEND_HETEROGENEOUS=ON`` carries. A
# build without it loads fine but crashes on NPU HBM operations, so the
# heterogeneous connector checks for it eagerly.
HETEROGENEOUS_TRANSPORT_SYMBOL = b"HeterogeneousRdmaTransport"
# Size of the chunks used to scan a shared object for that symbol.
SYMBOL_SCAN_CHUNK_BYTES = 8 * 1024 * 1024


def _shared_object_provides_heterogeneous_transport(so_path: str) -> bool | None:
    """Whether ``so_path`` defines a heterogeneous RDMA transport.

    Scans the shared object's string/symbol tables for the transport symbol
    instead of shelling out to ``nm``: no external tool, no shell quoting, and
    the same answer on hosts where binutils is not installed.

    Returns ``None`` when the file cannot be read, which the caller treats as
    "cannot verify" rather than as a hard failure.
    """
    overlap = len(HETEROGENEOUS_TRANSPORT_SYMBOL) - 1
    tail = b""
    try:
        with open(so_path, "rb") as shared_object:
            while chunk := shared_object.read(SYMBOL_SCAN_CHUNK_BYTES):
                if HETEROGENEOUS_TRANSPORT_SYMBOL in tail + chunk:
                    return True
                tail = chunk[-overlap:] if overlap else b""
    except OSError as error:
        logger.warning("Could not read Mooncake library %s: %s", so_path, error)
        return None
    return False


def verify_heterogeneous_mooncake() -> None:
    """Fail fast when Mooncake was built without heterogeneous transport support.

    A Mooncake built with ``USE_ASCEND`` instead of ``USE_ASCEND_HETEROGENEOUS``
    loads cleanly but segfaults on NPU HBM operations (for example
    ``batch_register_memory`` dereferencing an uninitialized segment
    descriptor). Catching it here turns an unexplained crash into an actionable
    error. Only the heterogeneous connector calls this; same-vendor connectors
    use the plain Ascend transport and must not be checked.
    """
    try:
        import mooncake.engine as mooncake_engine  # type: ignore
    except ImportError:
        # Let the caller's ImportError handler produce the install hint.
        return
    so_path = getattr(mooncake_engine, "__file__", None)
    if not so_path:
        return
    provided = _shared_object_provides_heterogeneous_transport(so_path)
    if provided is None:
        return
    if not provided:
        raise RuntimeError(
            f"Mooncake at {so_path} does not provide heterogeneous RDMA transport "
            f"(no {HETEROGENEOUS_TRANSPORT_SYMBOL.decode()} symbol). On Ascend NPU this leads to "
            "segfaults during KV transfer. Rebuild Mooncake with -DUSE_ASCEND_HETEROGENEOUS=ON, or set "
            "verify_mooncake_build=false in kv_connector_extra_config to skip this check."
        )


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
        self.transfer_engine_lock = threading.Lock()
        self.register_buffer_lock = threading.Lock()

    def get_transfer_engine(
        self,
        hostname: str,
        device_name: str | None,
        heterogeneous: bool = False,
        verify_heterogeneous_build: bool = True,
    ):
        """Return the process-wide transfer engine, creating it on first use.

        Args:
            hostname: TransferEngine RPC identity of this process.
            device_name: RDMA NIC whitelist, or ``None`` to enumerate every NIC.
            heterogeneous: Select the cross-vendor transport. Only the
                heterogeneous PD connector sets it.
            verify_heterogeneous_build: Check that the loaded Mooncake library
                provides that transport before initializing it, so an
                incompatible build fails with an actionable error instead of a
                segfault.
        """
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
                    if heterogeneous and verify_heterogeneous_build:
                        verify_heterogeneous_mooncake()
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
            # Register once per process. Once recorded, buffers dropped by
            # unregister_buffer() come back through reregister_buffer(), so a
            # stray call here cannot register a still-registered buffer twice.
            if self.registered_buffers:
                return
            for ptr, size in zip(ptrs, sizes):
                ret_value = self.transfer_engine.register_memory(ptr, size)
                if ret_value != 0:
                    raise RuntimeError("Mooncake memory registration failed.")
            self.registered_buffers = list(zip(ptrs, sizes))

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
