"""MoonEP expert-parallel communication runtime for Ascend950.

Buffer launches the registered torch.ops._C_ascend operators on VMM-backed
storage registered collectively by ShmemRuntime.
"""

import ctypes
import os
from pathlib import Path

from .launchers import launch_prefetch

_PKG_DIR = Path(__file__).resolve().parent


def _load_package_shmem_libs():
    """Load the SHMEM runtime built and packaged with the native extension."""
    from .runtime_audit import audit_loaded_shmem_library

    lib_dir = _PKG_DIR / "lib"
    loaded = audit_loaded_shmem_library(allow_unloaded=True)
    if loaded is not None:
        bundled = lib_dir / "libshmem.so"
        if not bundled.exists() or not bundled.samefile(str(loaded["realpath"])):
            raise ImportError(
                f"Another SHMEM runtime is already loaded at {loaded['realpath']}. "
                "Start a fresh process with the SHMEM libraries packaged with vllm-ascend."
            )

    required_libs = [
        "libshmem_utils.so",
        "aclshmem_bootstrap_config_store.so",
        "libshmem.so",
    ]
    optional_libs = [
        "aclshmem_bootstrap_uid.so",
    ]
    mode = getattr(os, "RTLD_NOW", 0) | getattr(ctypes, "RTLD_GLOBAL", 0)
    for lib_name in required_libs + optional_libs:
        lib_path = lib_dir / lib_name
        if not lib_path.exists():
            if lib_name in required_libs:
                raise ImportError(f"required SHMEM shared library not found: {lib_path}")
            continue
        try:
            ctypes.CDLL(str(lib_path), mode=mode)
        except OSError as exc:
            raise ImportError(f"failed to load SHMEM shared library {lib_path}: {exc}") from exc


def _has_cpp_extension() -> bool:
    """True when the C++ ``_C`` extension has been built into the package."""
    return any(_PKG_DIR.glob("_C*.so")) or any(_PKG_DIR.glob("_C*.pyd"))


if _has_cpp_extension():
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    _load_package_shmem_libs()
    # Load the Torch libraries before resolving the native extension's dependencies.
    import torch  # noqa: F401,E402
    import torch_npu  # noqa: F401,E402

    from vllm_ascend import vllm_ascend_C  # noqa: F401,E402

    from . import _C as _C  # noqa: F401,E402
else:
    # Keep native exports discoverable when the extension is absent.
    _C = None


def _load_buffer_api():
    """Load Buffer and SHMEM lifecycle helpers on first access."""
    from .api import Buffer
    from .planning import MoonEPCommPlan
    from .shmem_runtime import ShmemRuntime

    return {
        "Buffer": Buffer,
        "MoonEPCommPlan": MoonEPCommPlan,
        "ShmemRuntime": ShmemRuntime,
    }


_BUFFER_API_NAMES = frozenset({"Buffer", "MoonEPCommPlan", "ShmemRuntime"})
_BUF_API_CACHE = None


def __getattr__(name):
    if name in _BUFFER_API_NAMES:
        global _BUF_API_CACHE
        if _BUF_API_CACHE is None:
            _BUF_API_CACHE = _load_buffer_api()
        return _BUF_API_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Buffer",
    "MoonEPCommPlan",
    "ShmemRuntime",
    "launch_prefetch",
]
