from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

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


def init_device_properties_triton():
    global _NUM_AICORE, _NUM_VECTORCORE, _UB_SIZE_BYTES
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


# Element budget for a single ``chunk_local_cumsum`` tile. The kernel wrapper uses it to size
# BLOCK_T, and the GDN metadata builder has to pre-build ``block_indices`` for the very same
# tile length, so both sides share the value and the helper below.
CUMSUM_TILE_ELEMENT_BUDGET = 2**18


def chunk_local_cumsum_tile_size(num_heads: int, chunk_size: int) -> int:
    """Tokens per program used by ``chunk_local_cumsum``.

    The tile has to span at least one chunk: the scalar kernel reshapes each tile into
    ``(N_CHUNKS, CHUNK_SIZE, H)`` with ``N_CHUNKS = BLOCK_T // CHUNK_SIZE``, so a smaller tile
    makes ``N_CHUNKS`` zero and the reshape fails. For head counts whose raw heuristic value is
    already at least ``chunk_size`` the historical tile is returned unchanged.

    Anything that pre-builds this kernel's ``block_indices`` must use this exact value: the
    indices are ``(seq_id, chunk_in_seq)`` pairs, so a producer working with a smaller tile
    shifts every sequence's block offsets.
    """
    elements = max(CUMSUM_TILE_ELEMENT_BUDGET // (num_heads * chunk_size), 1)
    # Same as triton.next_power_of_2 for positive input, without pulling triton into the caller.
    power_of_two = 1 << (elements - 1).bit_length()
    return max(power_of_two, chunk_size)
