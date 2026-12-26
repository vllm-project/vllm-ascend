import contextlib
import os
import tempfile
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

_NUM_AICORE = -1
_NUM_VECTORCORE = -1
_UB_SIZE_BYTES = -1
_extension_module = None

# Safe default for Ascend 910B (A2) and 910C (A3), both have 192 KB UB.
# Used when device properties do not expose UB size and no env override is set.
DEFAULT_UB_SIZE_BYTES = 192 * 1024

# Minimum plausible UB size in bytes. Some Ascend driver versions return
# invalid values (e.g., 1) for UB-related device properties when the real
# information is unavailable. Any detected value below this threshold is
# treated as invalid and falls back to DEFAULT_UB_SIZE_BYTES. The smallest
# real UB on any shipping Ascend NPU is 128 KB (older 310P), so 4 KB is a
# conservative floor that rejects sentinel/error values while accepting any
# genuine UB report.
_MIN_UB_SIZE_BYTES = 4 * 1024

# Candidate keys that Triton Ascend driver may use to report UB size.
_UB_SIZE_PROPERTY_KEYS = (
    "ub_size",
    "max_ub_size",
    "unified_buffer_size",
    "max_shared_memory",
    "max_shared_mem",
)

if HAS_TRITON:
    try:
        import triton.language.extra.cann.extension as _extension_module  # type: ignore
    except ImportError:
        _extension_module = None


def _resolve_triton_ascend_op(op_name: str):
    if not HAS_TRITON:
        raise RuntimeError(f"Triton op '{op_name}' cannot be resolved because HAS_TRITON is False")

    if _extension_module is not None:
        extension_op = getattr(_extension_module, op_name, None)
        if extension_op is not None:
            return extension_op

    tl_op = getattr(tl, op_name, None)
    if tl_op is not None:
        return tl_op

    raise RuntimeError(
        f"Failed to resolve Triton op '{op_name}': "
        "neither triton.language.extra.cann.extension nor triton.language provides it."
    )


if HAS_TRITON:
    insert_slice = _resolve_triton_ascend_op("insert_slice")
    extract_slice = _resolve_triton_ascend_op("extract_slice")
    get_element = _resolve_triton_ascend_op("get_element")
else:
    insert_slice = None
    extract_slice = None
    get_element = None


def _is_dir_writable(path: str) -> bool:
    """Return True iff ``path`` exists (or can be created) and accepts writes."""
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
        return True
    except OSError:
        return False


def _sync_triton_cache_knob(cache_dir: str) -> None:
    """Update Triton's in-process cache knob if it exposes ``knobs.cache.dir``."""
    if not HAS_TRITON:
        return
    knobs = getattr(triton, "knobs", None)
    cache_knobs = getattr(knobs, "cache", None) if knobs is not None else None
    if cache_knobs is not None and hasattr(cache_knobs, "dir"):
        with contextlib.suppress(Exception):
            cache_knobs.dir = cache_dir


def ensure_writable_triton_cache_dir() -> str | None:
    """Ensure Triton has a writable cache directory in non-root/read-only-HOME containers.

    Preserves explicit ``TRITON_CACHE_DIR`` overrides and default
    ``$TRITON_HOME/.triton/cache`` (or ``~/.triton/cache``) when writable.
    Falls back to a per-PID directory under ``VLLM_CACHE_ROOT`` or the system
    temp directory only when the default cache path cannot be written.
    """
    explicit = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if explicit:
        return explicit

    triton_home = os.path.expanduser(os.environ.get("TRITON_HOME") or "~")
    default_cache_dir = os.path.join(triton_home, ".triton", "cache")
    if _is_dir_writable(default_cache_dir):
        return None

    uid = getattr(os, "getuid", lambda: 0)()
    pid = os.getpid()
    candidates: list[str] = []
    try:
        from vllm import envs as vllm_envs

        vllm_cache_root = getattr(vllm_envs, "VLLM_CACHE_ROOT", None)
        if vllm_cache_root:
            candidates.append(os.path.join(os.fspath(vllm_cache_root), "triton", f"pid_{pid}"))
    except Exception:
        pass
    candidates.append(os.path.join(tempfile.gettempdir(), f"vllm_ascend_triton_cache_{uid}_{pid}"))

    for candidate in candidates:
        if _is_dir_writable(candidate):
            os.environ["TRITON_CACHE_DIR"] = candidate
            _sync_triton_cache_knob(candidate)
            logger.warning(
                "Default Triton cache directory %r is not writable; falling back to %r.",
                default_cache_dir,
                candidate,
            )
            return candidate

    logger.warning(
        "Default Triton cache directory %r is not writable and no writable fallback was found.",
        default_cache_dir,
    )
    return None


def init_device_properties_triton():
    global _NUM_AICORE, _NUM_VECTORCORE, _UB_SIZE_BYTES
    if HAS_TRITON:
        ensure_writable_triton_cache_dir()
    if _NUM_AICORE == -1 and HAS_TRITON:
        device_properties: dict[str, Any] = triton.runtime.driver.active.utils.get_device_properties(
            torch.npu.current_device()
        )
        _NUM_AICORE = device_properties.get("num_aicore", -1)
        _NUM_VECTORCORE = device_properties.get("num_vectorcore", -1)
        assert _NUM_AICORE > 0 and _NUM_VECTORCORE > 0, "Failed to detect device properties."

        # Detect UB size: try each candidate key from device properties.
        # Reject values below _MIN_UB_SIZE_BYTES: some driver versions return
        # sentinels (e.g., 1) when UB info is unavailable, which would produce
        # absurdly small tiles and kernel compilation failures.
        for key in _UB_SIZE_PROPERTY_KEYS:
            value = device_properties.get(key)
            if isinstance(value, (int, float)) and value >= _MIN_UB_SIZE_BYTES:
                _UB_SIZE_BYTES = int(value)
                break
        # Fall back to safe default if not found or invalid.
        if _UB_SIZE_BYTES <= 0:
            _UB_SIZE_BYTES = DEFAULT_UB_SIZE_BYTES


def get_aicore_num():
    global _NUM_AICORE
    assert _NUM_AICORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_AICORE


def get_vectorcore_num():
    global _NUM_VECTORCORE
    assert _NUM_VECTORCORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_VECTORCORE


def get_ub_size_bytes():
    """Return the Unified Buffer (UB) size in bytes for the current NPU.

    Used by Triton kernels to dynamically size tiles so they fit within UB.
    The value is auto-detected from device properties during
    ``init_device_properties_triton()``, with a safe fallback of 192 KB
    (covering Ascend 910B/A3).
    """
    global _UB_SIZE_BYTES
    assert _UB_SIZE_BYTES > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _UB_SIZE_BYTES
