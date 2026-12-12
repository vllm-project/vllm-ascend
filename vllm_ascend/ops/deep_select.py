# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy loader and layout checks for the bundled DeepSelect top-k kernels.

DeepSelect is built as part of vllm-ascend on Ascend 950 and staged under
``vllm_ascend.third_party.deep_select``. Only that absolute import is allowed:
a top-level ``deep_select`` package would be a second, independently built
extension with its own runtime state.
"""

import importlib
import sys
from functools import cache
from types import ModuleType

import torch

_BUNDLED_PACKAGE = "vllm_ascend.third_party.deep_select"

# DeepSelect Ascend kernel limits (csrc/structs.h, csrc/ascend_kernels/*).
_MAX_TOPK = 4096
_MAX_VOCAB_SIZE = 2 * 1024 * 1024

__all__ = [
    "DeepSelectConflict",
    "DeepSelectError",
    "DeepSelectLoadError",
    "DeepSelectUnavailable",
    "get_stride_requirement",
    "is_supported",
    "load_deep_select",
    "topk",
]


class DeepSelectError(RuntimeError):
    """Base class for adapter-level DeepSelect failures."""


class DeepSelectUnavailable(DeepSelectError):
    """The bundled package cannot be used; the caller may fall back."""


class DeepSelectConflict(DeepSelectError):
    """Another DeepSelect build is already loaded; refuse to mix builds."""


class DeepSelectLoadError(DeepSelectError):
    """The bundled extension exists but failed to load."""


@cache
def load_deep_select() -> ModuleType:
    """Import the bundled extension once and keep import failures actionable."""
    if "deep_select" in sys.modules:
        raise DeepSelectConflict(
            "A top-level `deep_select` package is already imported; refusing to "
            "mix two DeepSelect builds in one process. Remove the standalone "
            "installation and rebuild vllm-ascend."
        )
    if "vllm._deepselect_C" in sys.modules:
        raise DeepSelectConflict(
            "vllm._deepselect_C is already imported; refusing to mix two DeepSelect "
            "builds in one process. Remove the standalone installation and rebuild "
            "vllm-ascend."
        )
    try:
        import torch_npu  # noqa: F401 -- load NPU shared libraries first

        return importlib.import_module(_BUNDLED_PACKAGE)
    except ModuleNotFoundError as exc:
        if exc.name is None or not _BUNDLED_PACKAGE.startswith(exc.name):
            raise
        raise DeepSelectUnavailable(
            "The bundled DeepSelect package was not built. Rebuild "
            "vllm-ascend on Ascend 950 with COMPILE_CUSTOM_KERNELS=1 "
            "(pip install -e . --no-build-isolation)."
        ) from exc
    except ImportError as exc:
        raise DeepSelectLoadError(
            "The bundled DeepSelect extension failed to load (or one of its Python "
            "dependencies is missing). Check the CANN/torch_npu environment and "
            "rebuild vllm-ascend on Ascend 950."
        ) from exc


@cache
def get_stride_requirement() -> tuple[int, int]:
    """Input/output row-stride alignment in bytes required by DeepSelect."""
    return load_deep_select().get_stride_requirement()


def _resolve_indices_type(logits: torch.Tensor, indices_type: torch.dtype | None) -> torch.dtype | None:
    if indices_type is not None:
        return indices_type
    if logits.dtype == torch.bfloat16:
        return torch.int32
    if logits.dtype == torch.float32:
        return torch.int64
    return None


def _is_same_device(tensor: torch.Tensor, logits: torch.Tensor) -> bool:
    """Whether an auxiliary tensor lives on the same device as ``logits``."""
    return (
        tensor.device.type == logits.device.type
        and getattr(tensor.device, "index", None) == getattr(logits.device, "index", None)
    )


def _unsupported_reason(
    logits: torch.Tensor,
    topk: int,
    *,
    sorted: bool = False,
    sorted_index: bool = False,
    indices_type: torch.dtype | None = None,
    return_value: bool = True,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
) -> str | None:
    """Return why the Ascend kernel rejects this call, or None when it accepts it.

    The row-stride requirement comes from the extension, so this may load the
    bundled package on first use. ``end`` values are not read here to avoid a
    host synchronization; the kernel enforces ``end <= vocab_size``.
    """
    if logits.dim() != 2:
        return f"expected 2-D logits, got {logits.dim()}-D"
    if logits.dtype == torch.float32:
        allowed_indices = (torch.int32, torch.int64)
    elif logits.dtype == torch.bfloat16:
        allowed_indices = (torch.int32,)
        if sorted:
            return "sorted=True is only supported for float32 input"
    else:
        return f"expected float32 or bfloat16 logits, got {logits.dtype}"
    if indices_type is None:
        indices_type = _resolve_indices_type(logits, None)
    if indices_type not in allowed_indices:
        return f"{logits.dtype} input requires indices_type in {allowed_indices}, got {indices_type}"
    if sorted and sorted_index:
        return "sorted=True cannot be combined with sorted_index=True"
    if sorted and not return_value:
        return "sorted=True requires return_value=True"
    if topk <= 0 or topk > _MAX_TOPK:
        return f"topk must be in [1, {_MAX_TOPK}], got {topk}"
    rows, vocab_size = logits.shape
    if rows == 0:
        return "expected a non-empty batch"
    if vocab_size >= _MAX_VOCAB_SIZE:
        return f"vocabulary size {vocab_size} exceeds the kernel limit"
    if topk > vocab_size:
        return f"topk ({topk}) exceeds the vocabulary size ({vocab_size})"
    if logits.device.type != "npu":
        return f"expected an NPU tensor, got {logits.device.type}"
    if logits.stride(1) != 1:
        return "expected a contiguous last dimension"
    if end is not None:
        if not torch.is_tensor(end):
            return "end must be a torch.Tensor"
        if end.shape != (rows,):
            return f"end must have shape ({rows},), got {tuple(end.shape)}"
        if end.dtype != torch.int32:
            return f"end must be int32, got {end.dtype}"
        if end.stride(0) != 1:
            return "end must be contiguous"
        if not _is_same_device(end, logits):
            return f"end must be on the same device as logits ({logits.device}), got {end.device}"
    if output_idx is not None:
        if not torch.is_tensor(output_idx):
            return "output_idx must be a torch.Tensor"
        if output_idx.shape != (rows, topk):
            return f"output_idx must have shape ({rows}, {topk}), got {tuple(output_idx.shape)}"
        if output_idx.dtype != indices_type:
            return f"output_idx must have dtype {indices_type}, got {output_idx.dtype}"
        if output_idx.stride(1) != 1:
            return "output_idx must have a contiguous last dimension"
    if output_idx_offset is not None:
        if not torch.is_tensor(output_idx_offset):
            return "output_idx_offset must be a torch.Tensor"
        if output_idx_offset.shape != (rows,):
            return f"output_idx_offset must have shape ({rows},), got {tuple(output_idx_offset.shape)}"
        if output_idx_offset.dtype != torch.int32:
            return f"output_idx_offset must be int32, got {output_idx_offset.dtype}"
        if output_idx_offset.stride(0) != 1:
            return "output_idx_offset must be contiguous"
        if not _is_same_device(output_idx_offset, logits):
            return (
                f"output_idx_offset must be on the same device as logits "
                f"({logits.device}), got {output_idx_offset.device}"
            )
    input_align, output_align = get_stride_requirement()
    if input_align <= 0:
        return f"invalid input stride requirement: {input_align}"
    if logits.stride(0) * logits.element_size() % input_align != 0:
        return f"row stride is not aligned to {input_align} bytes"
    if output_idx is not None:
        if output_align <= 0:
            return f"invalid output stride requirement: {output_align}"
        if output_idx.stride(0) * output_idx.element_size() % output_align != 0:
            return f"output_idx row stride is not aligned to {output_align} bytes"
        if not _is_same_device(output_idx, logits):
            return (
                f"output_idx must be on the same device as logits "
                f"({logits.device}), got {output_idx.device}"
            )
    return None


def is_supported(
    logits: torch.Tensor,
    topk: int,
    *,
    sorted: bool = False,
    sorted_index: bool = False,
    indices_type: torch.dtype | None = None,
    return_value: bool = True,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
) -> bool:
    """Whether the Ascend kernel accepts this call; see :func:`topk`."""
    try:
        return (
            _unsupported_reason(
                logits,
                topk,
                sorted=sorted,
                sorted_index=sorted_index,
                indices_type=indices_type,
                return_value=return_value,
                end=end,
                output_idx=output_idx,
                output_idx_offset=output_idx_offset,
            )
            is None
        )
    except DeepSelectUnavailable:
        return False


def topk(
    logits: torch.Tensor,
    topk: int,
    *,
    sorted: bool = False,
    sorted_index: bool = False,
    indices_type: torch.dtype | None = None,
    return_value: bool = True,
    abort_when_nan_found: bool = True,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Run the bundled DeepSelect top-k kernel.

    This mirrors the supported subset of ``deep_select.topk`` from the pinned
    upstream package. ``indices_type`` defaults to ``torch.int32`` for bf16
    input and ``torch.int64`` for fp32 input.

    Constraints (see :func:`is_supported`):
        - input must be 2-D fp32/bf16 on NPU, contiguous last dimension, and
          row-stride aligned to the kernel requirement;
        - ``end``, ``output_idx`` and ``output_idx_offset`` must be on the same
          NPU device as ``logits``; ``output_idx`` must have a contiguous last
          dimension and a row stride aligned to the output requirement;
        - ``1 <= topk <= min(4096, vocab_size)``;
        - bf16 input supports only ``indices_type=torch.int32``;
        - ``sorted=True`` is supported only for fp32, requires
          ``return_value=True``, and cannot be combined with
          ``sorted_index=True``.

    ``abort_when_nan_found=False`` makes a NaN row return the
    ``0x3F3F3F3F`` sentinel indices; ``True`` aborts the kernel. Ties are not
    guaranteed to match ``torch.topk`` ordering.

    Returns:
        ``(values, indices)``. ``values`` is ``None`` when
        ``return_value=False``.

    Raises:
        ValueError: if the input does not satisfy the kernel constraints.
        DeepSelectUnavailable: if the bundled package was not built.
        DeepSelectConflict: if a standalone DeepSelect build was imported.
        DeepSelectLoadError: if the bundled extension exists but fails to load.
    """
    reason = _unsupported_reason(
        logits,
        topk,
        sorted=sorted,
        sorted_index=sorted_index,
        indices_type=indices_type,
        return_value=return_value,
        end=end,
        output_idx=output_idx,
        output_idx_offset=output_idx_offset,
    )
    if reason is not None:
        raise ValueError(f"DeepSelect topk does not support this call: {reason}")
    if indices_type is None:
        indices_type = _resolve_indices_type(logits, None)
    assert indices_type is not None  # _unsupported_reason rejected unknown dtypes.
    return load_deep_select().topk(
        logits,
        topk,
        sorted=sorted,
        end=end,
        indices_type=indices_type,
        sorted_index=sorted_index,
        output_idx=output_idx,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=idx_oob_fill_value,
        value_oob_fill_value=value_oob_fill_value,
        return_value=return_value,
        abort_when_nan_found=abort_when_nan_found,
    )
