# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the Ascend FlashMLA dispatcher from an external operator wheel."""

from pathlib import Path

import torch

from vllm_ascend.third_party.flashmla_assets import find_flashmla_asset


def external_flashmla_root() -> Path | None:
    asset = find_flashmla_asset("_flashmla_C.so")
    return None if asset is None else asset.parent


LIBRARY_PATH = find_flashmla_asset("_flashmla_C.so")

# Dispatcher schemas called by the V4.1 FlashMLA backend.
OPERATOR_NAMES = (
    "fused_norm_rope_attn_rope_cast_fwd",
    "fused_norm_rope_attn_rope_cast_decode",
)


def load_library() -> str | None:
    """Load the extension and return why it is unavailable, or ``None`` when it is ready."""
    if LIBRARY_PATH is None or not LIBRARY_PATH.is_file():
        return "FlashMLA extension not found. Install the external Ascend FlashMLA wheel."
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
