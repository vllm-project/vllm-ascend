# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the FlashMLA extension bundled with vLLM Ascend and expose its availability.

Importing this module loads ``vllm_ascend/_flashmla_C.so`` through ``torch.ops.load_library``,
which registers ``torch.ops.flash_mla::*`` with the stable dispatcher API. Nothing is imported
from the upstream ``flash_mla`` package. Importing never raises; callers check
:data:`AVAILABLE` instead.
"""

from pathlib import Path

import torch

LIBRARY_PATH = Path(__file__).resolve().parents[2] / "_flashmla_C.so"

# Schemas registered by FlashMLA's ``csrc/api/api.cpp`` for Ascend.
OPERATOR_NAMES = (
    "sparse_decode_fwd",
    "sparse_prefill_fwd",
    "fused_norm_rope_attn_rope_cast_fwd",
    "fused_norm_rope_attn_rope_cast_decode",
    "permute_q_b_proj",
    "permute_wv_proj",
)


def load_library() -> str | None:
    """Load the extension and return why it is unavailable, or ``None`` when it is ready."""
    if not LIBRARY_PATH.is_file():
        return f"FlashMLA extension not found at {LIBRARY_PATH} (it is built on Ascend 950 only)"
    try:
        import torch_npu  # noqa: F401 -- loads the NPU runtime libraries the extension links against
    except ImportError as e:
        return f"FlashMLA requires torch_npu: {e}"
    try:
        torch.ops.load_library(str(LIBRARY_PATH))
    except (OSError, RuntimeError) as e:
        return f"Failed to load {LIBRARY_PATH}: {e}"
    missing = [name for name in OPERATOR_NAMES if not hasattr(torch.ops.flash_mla, name)]
    if missing:
        return f"{LIBRARY_PATH} does not register {', '.join(f'flash_mla::{name}' for name in missing)}"
    return None


UNAVAILABLE_REASON: str | None = load_library()
AVAILABLE = UNAVAILABLE_REASON is None


def is_flashmla_available() -> bool:
    """Return whether the FlashMLA Ascend operators can be used in this process."""
    return AVAILABLE


def get_op(name: str):
    """Return the ``torch.ops.flash_mla`` op ``name``, or raise while the extension is unavailable."""
    if not AVAILABLE:
        raise RuntimeError(f"FlashMLA is unavailable: {UNAVAILABLE_REASON}")
    return getattr(torch.ops.flash_mla, name)
