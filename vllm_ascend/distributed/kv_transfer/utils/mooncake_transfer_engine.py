from __future__ import annotations

import hashlib
import inspect
import sys
import threading
from collections.abc import Callable
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
from pathlib import Path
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


MOONCAKE_DISTRIBUTIONS = (
    "mooncake-transfer-engine-npu",
    "mooncake-transfer-engine-ascend",
    "mooncake-transfer-engine",
)


def _get_installed_mooncake_distributions() -> list[tuple[str, importlib_metadata.Distribution]]:
    installed_distributions = []
    for distribution_name in MOONCAKE_DISTRIBUTIONS:
        try:
            distribution = importlib_metadata.distribution(distribution_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        installed_distributions.append((distribution_name, distribution))
    return installed_distributions


def _find_mooncake_engine_file() -> str:
    engine_module = sys.modules.get("mooncake.engine")
    module_file = getattr(engine_module, "__file__", "")
    if module_file:
        return str(module_file)
    try:
        module_spec = importlib_util.find_spec("mooncake.engine")
    except (ImportError, ValueError):
        return ""
    return str(getattr(module_spec, "origin", "") or "")


def validate_mooncake_runtime_installation() -> None:
    """Reject namespace collisions and stale Mooncake extension modules."""
    installed_distributions = _get_installed_mooncake_distributions()
    if len(installed_distributions) > 1:
        names = ", ".join(name for name, _ in installed_distributions)
        raise RuntimeError(
            "Multiple Mooncake distributions are installed in the same Python environment: "
            f"{names}. Uninstall all Mooncake distributions and install only mooncake-transfer-engine-npu."
        )

    if not installed_distributions:
        return

    distribution_name, distribution = installed_distributions[0]
    recorded_engine_files: list[Path] = []
    for package_file in distribution.files or ():
        relative_path = Path(str(package_file))
        if (
            len(relative_path.parts) >= 2
            and relative_path.parts[-2] == "mooncake"
            and relative_path.name.startswith("engine")
            and relative_path.suffix == ".so"
        ):
            recorded_engine_files.append(Path(distribution.locate_file(package_file)).resolve())

    module_file = _find_mooncake_engine_file()
    if recorded_engine_files and not module_file:
        expected_files = ", ".join(str(path) for path in recorded_engine_files)
        raise RuntimeError(
            f"Mooncake engine module cannot be resolved for installed distribution {distribution_name}. "
            f"Expected one of: {expected_files}. A stale mooncake package directory is likely shadowing the "
            "installed wheel. Remove stale Mooncake packages before Python starts, then reinstall "
            "mooncake-transfer-engine-npu."
        )
    if not module_file:
        return

    loaded_engine_file = Path(module_file).resolve()
    if recorded_engine_files and loaded_engine_file not in recorded_engine_files:
        expected_files = ", ".join(str(path) for path in recorded_engine_files)
        raise RuntimeError(
            f"Loaded Mooncake engine module {loaded_engine_file} is not owned by installed distribution "
            f"{distribution_name}. Expected one of: {expected_files}. A stale engine.cpython-*.so is likely "
            "shadowing the installed wheel. Remove stale Mooncake extension files before Python starts, then "
            "reinstall mooncake-transfer-engine-npu."
        )


def get_mooncake_runtime_identity() -> tuple[str, str]:
    """Return the installed package versions and loaded engine binary digest."""
    installed_distributions = [
        f"{name}=={distribution.version}" for name, distribution in _get_installed_mooncake_distributions()
    ]

    module_file = _find_mooncake_engine_file()
    module_digest = "unavailable"
    if module_file:
        try:
            digest = hashlib.sha256()
            with Path(module_file).open("rb") as module_handle:
                while chunk := module_handle.read(1024 * 1024):
                    digest.update(chunk)
            module_digest = digest.hexdigest()
        except OSError:
            logger.warning("Unable to hash the loaded Mooncake engine module: %s", module_file)

    package_identity = ",".join(installed_distributions) or "unknown-distribution"
    return f"{package_identity};engine_sha256={module_digest}", str(module_file)


class GlobalTE:
    def __init__(self):
        self.transfer_engine = None
        self.initialization_args: tuple[str, str | None] | None = None
        self._initialization_attempted = False
        self.supports_write_arrays: bool = False
        self.supports_read_arrays: bool = False
        self.additional_registered_buffers: set[tuple[int, int]] = set()
        self.registered_buffers: list[tuple[int, int]] = []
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
                    validate_mooncake_runtime_installation()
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

    def release_engine_and_registrations(self) -> list[tuple[int, int]]:
        """After clients stop I/O and release engine references, reset state and return regions to re-register."""
        with self.transfer_engine_lock, self.register_buffer_lock:
            if self.transfer_engine is None or not self.registered_buffers:
                raise RuntimeError("Expected registered Mooncake transfer engine before release")
            self.transfer_engine = None
            regions = self.registered_buffers
            self.registered_buffers = []
            self._unregistered_ptrs.clear()
            self.additional_registered_buffers.clear()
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

    def register_additional_buffer(self, ptrs: list[int], sizes: list[int]):
        """Register buffers allocated after the initial KV cache registration."""
        with self.register_buffer_lock:
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            for ptr, size in zip(ptrs, sizes, strict=True):
                region = (ptr, size)
                if region in self.additional_registered_buffers or region in self.registered_buffers:
                    continue
                ret_value = self.transfer_engine.register_memory(ptr, size)
                if ret_value != 0:
                    raise RuntimeError(
                        f"Mooncake additional memory registration failed: ptr={ptr}, size={size}, ret={ret_value}"
                    )
                self.additional_registered_buffers.add(region)
                # Include C128 pages in the same unregister, restore and
                # engine-recovery lifecycle as the initial KV buffers.
                self.registered_buffers.append(region)


global_te = GlobalTE()


if __name__ == "__main__":
    validate_mooncake_runtime_installation()
    runtime_identity, engine_module_path = get_mooncake_runtime_identity()
    if not engine_module_path:
        raise RuntimeError("Mooncake engine module is not installed or cannot be resolved.")
    print(f"Mooncake runtime validation passed: {runtime_identity} (module={engine_module_path})")
