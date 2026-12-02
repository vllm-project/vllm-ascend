# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Optional native Ascend DeepSelect TopK adapter and fallback dispatcher.

Lazily integrates ``deepseek-ai/DeepSelect`` built for Ascend
(``DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND``, ``deep_select.interface.topk``),
supporting ``bfloat16`` (``int32``, unsorted) and ``float32`` (``int32`` or
``int64``, optional descending value sort ``sorted=True``) up to ``topk <= 4096``
and ``vocab_size < 2M``. Falls back transparently to ``torch.topk`` whenever
``deep_select`` is absent or an input violates Ascend kernel constraints.
"""

from __future__ import annotations

import importlib
from functools import cache
from typing import Any, Final

import torch

MAX_ASCEND_TOPK: Final[int] = 4096
MAX_ASCEND_VOCAB_SIZE: Final[int] = 2 * 1024 * 1024
MAX_ASCEND_BATCH_SIZE: Final[int] = (1 << 32) - 1


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_supported_device(device: torch.device) -> bool:
    return device.type == "npu"


@cache
def _load_deep_select_interface() -> Any | None:
    """Lazily import optional ``deep_select.interface`` without failing if absent."""
    try:
        module = importlib.import_module("deep_select.interface")
    except (ImportError, OSError, RuntimeError):
        return None
    if not callable(getattr(module, "topk", None)) or not callable(getattr(module, "get_stride_requirement", None)):
        return None
    return module


def _stride_requirement_for(module: Any) -> tuple[int, int] | None:
    try:
        req = module.get_stride_requirement()
    except (RuntimeError, OSError, AttributeError, TypeError, ValueError):
        return None
    if not isinstance(req, (tuple, list)) or len(req) != 2:
        return None
    in_align, out_align = req
    if not (_is_int_not_bool(in_align) and _is_int_not_bool(out_align)) or in_align <= 0 or out_align <= 0:
        return None
    return in_align, out_align


@torch.compiler.assume_constant_result
def _get_deep_select_alignment() -> tuple[int, int] | None:
    """Return ``(input_align_bytes, output_align_bytes)`` or ``None`` if unavailable.

    Kept as a plain function wrapped in ``assume_constant_result`` (not stacked
    on ``@functools.cache``) so TorchDynamo treats the probe result as constant
    without tracing into ``importlib.import_module`` or ``@lru_cache``.
    """
    module = _load_deep_select_interface()
    if module is None:
        return None
    return _stride_requirement_for(module)


torch.library.define(
    "vllm_ascend::deep_select_topk",
    "(Tensor input, int topk, bool sorted, ScalarType indices_dtype, "
    "bool return_value, bool require_contiguous_output, "
    "int output_align_bytes, bool abort_when_nan_found) -> (Tensor, Tensor)",
)


def _aligned_output_tensor(
    batch_size: Any,
    topk: int,
    dtype: torch.dtype,
    device: torch.device,
    output_align_bytes: int,
) -> torch.Tensor:
    """Allocate a fake output matching ``deep_select.interface`` 32B-aligned slice strides."""
    align_elems = output_align_bytes // dtype.itemsize
    if align_elems <= 1:
        return torch.empty((batch_size, topk), dtype=dtype, device=device)
    rounded = ((topk + align_elems - 1) // align_elems) * align_elems
    return torch.empty((batch_size, rounded), dtype=dtype, device=device)[:, :topk]


@torch.library.register_fake("vllm_ascend::deep_select_topk")
def _deep_select_topk_fake(
    input: torch.Tensor,
    topk: int,
    sorted: bool,
    indices_dtype: torch.dtype,
    return_value: bool,
    require_contiguous_output: bool,
    output_align_bytes: int,
    abort_when_nan_found: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep input.shape[0] symbolic (SymInt) so torch.compile dynamic shapes never specialize.
    batch_size = input.shape[0]
    if require_contiguous_output:
        values = (
            torch.empty((batch_size, topk), dtype=input.dtype, device=input.device)
            if return_value
            else torch.empty((0,), dtype=input.dtype, device=input.device)
        )
        indices = torch.empty((batch_size, topk), dtype=indices_dtype, device=input.device)
    else:
        values = (
            _aligned_output_tensor(batch_size, topk, input.dtype, input.device, output_align_bytes)
            if return_value
            else torch.empty((0,), dtype=input.dtype, device=input.device)
        )
        indices = _aligned_output_tensor(batch_size, topk, indices_dtype, input.device, output_align_bytes)
    return values, indices


def _ensure_contiguous_2d(tensor: torch.Tensor, topk: int) -> torch.Tensor:
    if tensor.stride() == (topk, 1):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _fallback_topk_with_strides(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool,
    indices_dtype: torch.dtype,
    return_value: bool,
    require_contiguous_output: bool,
    output_align_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``torch.topk`` while preserving the custom op's fake-tensor output strides."""
    vals, idxs = torch.topk(input, topk, dim=-1, sorted=sorted)
    if idxs.dtype != indices_dtype:
        idxs = idxs.to(indices_dtype)
    if require_contiguous_output:
        out_val = (
            _ensure_contiguous_2d(vals, topk)
            if return_value
            else torch.empty((0,), dtype=input.dtype, device=input.device)
        )
        return out_val, _ensure_contiguous_2d(idxs, topk)
    if return_value:
        out_val = _aligned_output_tensor(input.shape[0], topk, input.dtype, input.device, output_align_bytes)
        out_val.copy_(vals)
    else:
        out_val = torch.empty((0,), dtype=input.dtype, device=input.device)
    out_idx = _aligned_output_tensor(input.shape[0], topk, indices_dtype, input.device, output_align_bytes)
    out_idx.copy_(idxs)
    return out_val, out_idx


@torch.library.impl("vllm_ascend::deep_select_topk", "CompositeExplicitAutograd")
def _deep_select_topk_impl(
    input: torch.Tensor,
    topk: int,
    sorted: bool,
    indices_dtype: torch.dtype,
    return_value: bool,
    require_contiguous_output: bool,
    output_align_bytes: int,
    abort_when_nan_found: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    backend = _load_deep_select_interface()
    if backend is None:
        raise RuntimeError(
            "deep_select.interface is not available; build and install "
            "deepseek-ai/DeepSelect with DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND."
        )
    align = _stride_requirement_for(backend)
    if align is not None and (input.storage_offset() * input.element_size()) % align[0] != 0:
        return _fallback_topk_with_strides(
            input,
            topk,
            sorted=sorted,
            indices_dtype=indices_dtype,
            return_value=return_value,
            require_contiguous_output=require_contiguous_output,
            output_align_bytes=output_align_bytes,
        )
    values, indices = backend.topk(
        input,
        topk,
        sorted=sorted,
        indices_type=indices_dtype,
        return_value=return_value,
        abort_when_nan_found=abort_when_nan_found,
    )
    if values is None:
        values = torch.empty((0,), dtype=input.dtype, device=input.device)
    if require_contiguous_output:
        if return_value:
            values = _ensure_contiguous_2d(values, topk)
        indices = _ensure_contiguous_2d(indices, topk)
    return values, indices


def _check_supported(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool,
    indices_dtype: torch.dtype,
    return_value: bool,
) -> tuple[int, int] | None:
    align = _get_deep_select_alignment()
    if align is None:
        return None
    in_align_bytes, out_align_bytes = align

    if not _is_int_not_bool(topk) or topk <= 0 or topk > MAX_ASCEND_TOPK:
        return None
    if sorted and not return_value:
        return None
    if not _is_supported_device(input.device) or input.ndim != 2 or input.stride(1) != 1:
        return None
    if input.dtype == torch.bfloat16:
        if sorted or indices_dtype != torch.int32:
            return None
    elif input.dtype == torch.float32:
        if indices_dtype not in (torch.int32, torch.int64):
            return None
    else:
        return None

    elem_size = input.element_size()
    if out_align_bytes % indices_dtype.itemsize != 0 or (return_value and out_align_bytes % elem_size != 0):
        return None
    batch_size, vocab_size = input.shape
    if batch_size <= 0 or batch_size > MAX_ASCEND_BATCH_SIZE:
        return None
    if vocab_size <= 0 or vocab_size >= MAX_ASCEND_VOCAB_SIZE or topk > vocab_size:
        return None
    if (input.stride(0) * elem_size) % in_align_bytes != 0:
        return None
    # Guard column-sliced views whose base address is not aligned to in_align_bytes.
    # TorchDynamo does not trace Tensor.storage_offset() without a graph break, so
    # compiled graphs enforce the same check at runtime in _deep_select_topk_impl.
    if not torch.compiler.is_compiling() and (input.storage_offset() * elem_size) % in_align_bytes != 0:
        return None
    return align


def is_deep_select_supported(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool = False,
    indices_dtype: torch.dtype = torch.int64,
    return_value: bool = True,
) -> bool:
    """Return True iff Ascend DeepSelect can execute this 2D last-dim TopK call."""
    return (
        _check_supported(
            input,
            topk,
            sorted=sorted,
            indices_dtype=indices_dtype,
            return_value=return_value,
        )
        is not None
    )


def topk_with_deep_select(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool = True,
    indices_dtype: torch.dtype = torch.int64,
    return_value: bool = True,
    require_contiguous_output: bool = False,
    abort_when_nan_found: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Run last-dim 2D TopK via Ascend DeepSelect when eligible, else ``torch.topk``."""
    # Ascend DeepSelect requires return_value=True whenever sorted=True.
    ds_return_value = return_value or sorted
    align = _check_supported(
        input,
        topk,
        sorted=sorted,
        indices_dtype=indices_dtype,
        return_value=ds_return_value,
    )
    if align is not None:
        raw_values, indices = torch.ops.vllm_ascend.deep_select_topk(
            input,
            topk,
            sorted,
            indices_dtype,
            ds_return_value,
            require_contiguous_output,
            align[1],
            abort_when_nan_found,
        )
        return (raw_values if return_value else None), indices

    values, indices = torch.topk(input, topk, dim=-1, sorted=sorted)
    if indices.dtype != indices_dtype:
        indices = indices.to(indices_dtype)
    return (values if return_value else None), indices
