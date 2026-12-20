# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Shims for the delivered ``cann_ops_nn`` package (CANN 9.3.0).

The delivered package bundles the aclnn operators that used to live in this
repository's own ``csrc`` tree, with the torch schemas under
``torch.ops.cann_ops_nn``. Like ``dsa_cann_ops`` for ``cann_ops_transformer``,
this module adapts this fork's call convention (which matched the in-tree
``_C_ascend`` custom ops) to that package's schema and gives an explicit error
when the package or one of its ops is missing.

Only the operator needed by the MoE/shared-expert MXFP8 path is wrapped:

* :func:`swiglu_group_quant` -- our ``_C_ascend.npu_swiglu_group_quant``
  contract -> ``cann_ops_nn.swiglu_group_quant``.  Enumeration and attribute
  names differ, so the mapping below is a translation, not a pass-through:

  ======================  ===========================  =======================
  fork custom             delivered cann_ops_nn         note
  ======================  ===========================  =======================
  ``quant_mode=2``        ``quant_mode=1``             custom: 1 group/FP8,
  (MX)                                                2 MX, 3 FP8; delivered:
                                                       0 block FP8, 1 MX,
                                                       2/3 HiFp8, 4 HiF4,
                                                       5 MX V2
  ``dst_type=torch.``     ``dst_type=292``             delivered accepts int
  ``float8_e4m3fn``                                    codes 23/24/291/292
                                                       (fp8) / 296/297 (fp4)
                                                       -- NOT the aclnn codes
                                                       35/36/40/41 used by
                                                       ``situ_mx_quant``
  ``clamp_value=0.0``     ``clamp_limit=-1.0``         0 disables clamping on
  (disabled)                                           the custom op; -1.0 does
                                                       on the delivered one.
                                                       A positive limit is
                                                       passed through.
  ``topk_weight``         ``weight``                   per-token weight
  ``group_index``         ``group_index``              1-D int64, count
  ``group_list_type=0``   ``group_list_type=1``        custom op only supports
  (count)                                             0 (count); delivered
                                                       1=COUNT, 2=PAIR
                                                       (``[E, 2]`` pairs)
  ``round_scale``         ``round_scale=True``         MX mode (1) requires
  (custom MX ignores it)                               True on the delivered op

  The delivered op's input constraints depend on ``quant_mode`` (CANN trunk
  ``ops-nn/activation/swiglu_group_quant/README.md``):

  * block FP8 (delivered ``quant_mode=0``): rank 2-8, last input dim ``D >= 256``
    and divisible by 256;
  * MX (delivered ``quant_mode=1``): rank 2-7, ``D >= 64`` and divisible by 64.

  :func:`swiglu_group_quant` checks the constraint that applies to the delivered
  mode and refuses a misaligned call with a clear error instead of silently
  changing the shape contract, so callers keep their pre-delivery fallback when
  the alignment does not hold.

The resolver deliberately does not guess alternate spellings: a name missing
from ``torch.ops.cann_ops_nn`` raises, so an install that stops delivering an
op shows up as that op being unavailable.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any

import torch
from vllm.logger import logger

_NN_PACKAGE = "cann_ops_nn"

# fork custom quant_mode -> delivered cann_ops_nn quant_mode.
# Only the modes the fork actually defines (1=group/FP8, 2=MX) are mapped:
# 3 (FP8) has no call site and its ``ue8m0_scale`` switch does not exist on the
# delivered op, so it is refused rather than guessed.
_SWIGLU_QUANT_MODE = {1: 0, 2: 1}
_SWIGLU_MX_QUANT_MODE = 1

# fork custom ``dst_type`` is a torch dtype; the delivered schema declares a
# plain ``int`` (torch dtype / torch_npu extension codes, see the module
# docstring). FP4 codes (296, 297) are accepted via ``_SWIGLU_DST_TYPE_INTS``
# when callers pass integer codes directly.
_SWIGLU_DST_TYPE = {
    torch.float8_e5m2: 291,
    torch.float8_e4m3fn: 292,
}
_SWIGLU_DST_TYPE_INTS = frozenset({23, 24, 291, 292, 296, 297})

# fork custom group_list_type (0=count, 1=cumsum, rejected by its own tiling)
# -> delivered group_list_type (1=COUNT, 2=PAIR/[E, 2]).
_SWIGLU_GROUP_LIST_TYPE = {0: 1}

# Input constraints of the delivered op, by delivered quant_mode (CANN trunk
# ``ops-nn/activation/swiglu_group_quant/README.md``):
#   quant_mode=0 (block FP8): rank 2-8, last dim D >= 256 and D % 256 == 0
#   quant_mode=1 (MX):        rank 2-7, last dim D >= 64  and D % 64  == 0
_SWIGLU_BLOCK_INPUT_ALIGNMENT = 256
_SWIGLU_BLOCK_MAX_RANK = 8
SWIGLU_DELIVERED_MX_INPUT_ALIGNMENT = 64
_SWIGLU_MAX_RANK = 7


@lru_cache(maxsize=1)
def nn_ops() -> Any:
    """The ``cann_ops_nn.ops`` module, or None when the package is not installed."""
    try:
        return importlib.import_module(f"{_NN_PACKAGE}.ops")
    except Exception as exc:  # noqa: BLE001 - not installed / import failure
        logger.warning("cann_ops_nn is not importable (%s: %s)", type(exc).__name__, exc)
        return None


def nn_op(name: str):
    """The delivered op ``name`` from ``torch.ops.cann_ops_nn``, or None."""
    if nn_ops() is None:
        return None
    ns = getattr(torch.ops, _NN_PACKAGE, None)
    if ns is None:
        return None
    try:
        return getattr(ns, name)
    except (AttributeError, RuntimeError):
        return None


def _nn_impl(name: str):
    """The delivered implementation a shim body calls, or an explicit error."""
    fn = nn_op(name)
    if fn is None:
        raise RuntimeError(
            f"the delivered op '{_NN_PACKAGE}.{name}' is unavailable in this process -- "
            f"'{_NN_PACKAGE}' is either not installed or does not register this op. "
            "Install the CANN package that ships cann_ops_nn (9.3.0+)."
        )
    return fn


@lru_cache(maxsize=1)
def warmup_cann_nn_ops() -> None:
    """Import ``cann_ops_nn`` and resolve the wrapped ops before graph capture.

    The delivered package compiles/loads its extensions on first import, and
    importing it inside a captured forward is fatal under ACLGraph /
    ``torch.compile``, so model constructors call this before the profiling
    forward.  Idempotent and never raises: an unavailable package is reported
    at the call site instead of failing construction.
    """
    try:
        if nn_ops() is None:
            return
        if nn_op("swiglu_group_quant") is None:
            logger.warning("cann_ops_nn warmup: op 'swiglu_group_quant' is not registered")
    except Exception as exc:  # noqa: BLE001 - warmup must never block construction
        logger.warning("cann_ops_nn warmup failed (%s: %s)", type(exc).__name__, exc)


def _resolve_dst_type(dst_type) -> int:
    """Translate the fork's torch dtype (or an already-int code) to the delivered int."""
    if isinstance(dst_type, torch.dtype):
        code = _SWIGLU_DST_TYPE.get(dst_type)
        if code is None:
            raise ValueError(
                f"unsupported dst_type {dst_type!r} for cann_ops_nn.swiglu_group_quant; "
                f"supported torch dtypes are {sorted(str(d) for d in _SWIGLU_DST_TYPE)}"
            )
        return code
    if isinstance(dst_type, bool) or not isinstance(dst_type, int):
        raise TypeError(f"dst_type must be a torch.dtype or int, got {type(dst_type).__name__}")
    if dst_type not in _SWIGLU_DST_TYPE_INTS:
        raise ValueError(
            f"unsupported dst_type int {dst_type} for cann_ops_nn.swiglu_group_quant; "
            f"accepted codes are {sorted(_SWIGLU_DST_TYPE_INTS)} (23/24/291/292=fp8, 296/297=fp4). "
            "Note: 35/36/40/41 are aclnn codes used by situ_mx_quant / add_rms_norm_dynamic_quant, "
            "not by swiglu_group_quant."
        )
    return dst_type


def _resolve_clamp_limit(clamp_value) -> float:
    """Map the custom op's ``clamp_value`` (0.0 = disabled) to the delivered ``clamp_limit`` (-1.0)."""
    if clamp_value is None or clamp_value <= 0.0:
        return -1.0
    return float(clamp_value)


def _resolve_group_list_type(group_list_type: int) -> int:
    """Map the fork's count/cumsum selector to the delivered COUNT/PAIR selector."""
    try:
        return _SWIGLU_GROUP_LIST_TYPE[group_list_type]
    except KeyError:
        raise ValueError(
            f"unsupported group_list_type={group_list_type!r} for cann_ops_nn.swiglu_group_quant; "
            "the in-tree npu_swiglu_group_quant only implemented 0 (count) and the delivered op's "
            "PAIR mode takes an [E, 2] pair tensor, not a cumsum vector. Convert the list to "
            "per-expert counts (moe_utils.cumsum_group_list(..., dst_list_type=1)) before calling."
        ) from None


def swiglu_group_quant(
    x: torch.Tensor,
    topk_weight: torch.Tensor | None = None,
    group_index: torch.Tensor | None = None,
    *,
    dst_type: torch.dtype | int = torch.float8_e4m3fn,
    quant_mode: int = 2,
    clamp_value: float = 0.0,
    group_list_type: int = 0,
):
    """Fused SwiGLU + group/MX quant on the delivered ``cann_ops_nn.swiglu_group_quant``.

    Signature mirrors ``torch.ops._C_ascend.npu_swiglu_group_quant`` so call
    sites can switch on the capability without changing their arguments:

        npu_swiglu_group_quant(x, topk_weight=None, group_index=None,
                               dst_type=torch.float8_e4m3fn, quant_mode=2,
                               clamp_value=self.swiglu_limit)

    Returns the delivered op's ``(y, y_scale, y_origin)`` tuple.  With the
    default ``output_origin=False`` the third value is an empty ``[0]`` tensor,
    which callers that ignore it (``quantized_x, scale, _ = ...``) discard.

    ``group_index`` keeps the call site's count semantics: the delivered op
    computes ``real_bs = min(sum(group_index), N)`` and processes that many
    rows, so ``group_list[-1:]`` (cumsum total) and the per-expert count vector
    both remain valid count-mode inputs, passed as ``group_list_type=1``.
    """
    fn = _nn_impl("swiglu_group_quant")

    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"swiglu_group_quant needs bf16/fp16 x, got {x.dtype}")
    if not x.is_contiguous():
        x = x.contiguous()
    try:
        delivered_mode = _SWIGLU_QUANT_MODE[quant_mode]
    except KeyError:
        raise ValueError(
            f"unsupported quant_mode={quant_mode!r} for cann_ops_nn.swiglu_group_quant; the fork "
            f"defines {sorted(_SWIGLU_QUANT_MODE)} (1=group/FP8, 2=MX). Refusing to guess a "
            "delivered quant mode."
        ) from None
    if delivered_mode == _SWIGLU_MX_QUANT_MODE:
        mode_name = "MX"
        input_alignment = SWIGLU_DELIVERED_MX_INPUT_ALIGNMENT
        max_rank = _SWIGLU_MAX_RANK
    else:
        mode_name = "block FP8"
        input_alignment = _SWIGLU_BLOCK_INPUT_ALIGNMENT
        max_rank = _SWIGLU_BLOCK_MAX_RANK
    if x.ndim < 2 or x.ndim > max_rank:
        raise ValueError(f"swiglu_group_quant expects x rank in [2, {max_rank}] for {mode_name} quant, got {x.ndim}")
    last_dim = int(x.shape[-1])
    # CANN tiling allows empty x (last_dim == 0) for modes 0 and 1.
    if last_dim != 0 and (last_dim < input_alignment or last_dim % input_alignment != 0):
        raise ValueError(
            f"cann_ops_nn.swiglu_group_quant requires the last input dim D to be 0 or >= "
            f"{input_alignment} and divisible by it for {mode_name} quant "
            f"(quant_mode={delivered_mode}), got D={last_dim}. Callers should keep the unfused "
            "path for this width."
        )
    delivered_dst_type = _resolve_dst_type(dst_type)
    delivered_group_list_type = _resolve_group_list_type(group_list_type)

    if group_index is not None:
        if group_index.dim() != 1:
            raise ValueError(
                "swiglu_group_quant group_index must be a 1-D count tensor for the delivered COUNT "
                f"mode (group_list_type=1), got shape {tuple(group_index.shape)}"
            )
        if group_index.dtype != torch.int64:
            group_index = group_index.to(torch.int64)
        if not group_index.is_contiguous():
            group_index = group_index.contiguous()
    if topk_weight is not None:
        if topk_weight.dtype != torch.float32:
            raise ValueError(
                f"cann_ops_nn.swiglu_group_quant requires float32 topk_weight for modes 0/1, got {topk_weight.dtype}"
            )
        if not topk_weight.is_contiguous():
            topk_weight = topk_weight.contiguous()

    # MX quant (delivered quant_mode=1) requires round_scale=True on the
    # delivered kernel; the custom op ignored its round_scale flag.
    round_scale = delivered_mode == _SWIGLU_MX_QUANT_MODE
    return fn(
        x,
        weight=topk_weight,
        group_index=group_index,
        scale=None,
        dst_type=delivered_dst_type,
        quant_mode=delivered_mode,
        block_size=0,
        round_scale=round_scale,
        clamp_limit=_resolve_clamp_limit(clamp_value),
        dst_type_max=15.0,
        output_origin=False,
        alpha=1.0,
        bias=0.0,
        group_list_type=delivered_group_list_type,
    )
