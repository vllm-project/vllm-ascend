from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_NUM_AICORE = -1
_NUM_VECTORCORE = -1
_UB_SIZE_BYTES = -1
# Same process/initialization lifetime as the cached properties above.
_UB_SIZE_SOURCE: str | None = None
_extension_module = None

# Compatibility default for existing callers when UB capacity is unavailable.
# It must not be treated as a detected device capacity.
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


def init_device_properties_triton():
    global _NUM_AICORE, _NUM_VECTORCORE, _UB_SIZE_BYTES, _UB_SIZE_SOURCE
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
        _UB_SIZE_SOURCE = None
        for key in _UB_SIZE_PROPERTY_KEYS:
            value = device_properties.get(key)
            if isinstance(value, (int, float)) and value >= _MIN_UB_SIZE_BYTES:
                _UB_SIZE_BYTES = int(value)
                _UB_SIZE_SOURCE = "detected"
                break
        # Preserve the existing compatibility default for all no-argument callers.
        if _UB_SIZE_BYTES <= 0:
            _UB_SIZE_BYTES = DEFAULT_UB_SIZE_BYTES
            _UB_SIZE_SOURCE = "compatibility_default"
            try:
                # These compatibility helpers exist in v0.23.0rc1 and current
                # main. Validate runtime identity before trusting the build's
                # family; a missing build field can otherwise default to A2.
                from vllm_ascend.utils import AscendDeviceType, check_ascend_device_type, get_ascend_device_type

                check_ascend_device_type()
                if get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3):
                    _UB_SIZE_SOURCE = "device_default"
            except (ImportError, RuntimeError, AssertionError, KeyError, AttributeError):
                # Unknown/mismatched identity retains the legacy value only.
                pass


def get_aicore_num():
    global _NUM_AICORE
    assert _NUM_AICORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_AICORE


def get_vectorcore_num(*, allow_uninitialized: bool = False):
    """Read the cached core count; optionally return None before initialization."""
    global _NUM_VECTORCORE
    if allow_uninitialized and _NUM_VECTORCORE <= 0:
        return None
    assert _NUM_VECTORCORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_VECTORCORE


def get_ub_size_bytes(*, require_known_capacity: bool = False):
    """Return the Unified Buffer (UB) size in bytes for the current NPU.

    Used by Triton kernels to dynamically size tiles so they fit within UB.
    The value is auto-detected from device properties during
    ``init_device_properties_triton()``, with a compatibility fallback of 192 KiB.
    With ``require_known_capacity=True``, accept a detected value or the
    existing 192 KiB default for a runtime-validated A2/A3 device. Return None
    before initialization or for an unqualified compatibility default. Source
    qualification is cached during initialization; reads never query a device.
    """
    global _UB_SIZE_BYTES
    if require_known_capacity and _UB_SIZE_SOURCE not in ("detected", "device_default"):
        return None
    assert _UB_SIZE_BYTES > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _UB_SIZE_BYTES
