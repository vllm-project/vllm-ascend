# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python adapters for CANN ops-transformer mHC pre/post operators."""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from typing import Any

import torch


@lru_cache
def _get_mhc_pre_sinkhorn_op() -> Callable[..., Any]:
    """Load CANN ``mhc_pre_sinkhorn`` without pulling in custom C++ kernels."""
    try:
        import_module("cann_ops_transformer")
        return torch.ops.cann_ops_transformer.mhc_pre_sinkhorn
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "mHC pre requires cann_ops_transformer with torch.ops.cann_ops_transformer.mhc_pre_sinkhorn."
        ) from exc


@lru_cache
def _get_mhc_post_op() -> Callable[..., Any]:
    """Load CANN ``mhc_post`` without pulling in custom C++ kernels."""
    try:
        import_module("cann_ops_transformer")
        return torch.ops.cann_ops_transformer.mhc_post
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "mHC post requires cann_ops_transformer with torch.ops.cann_ops_transformer.mhc_post."
        ) from exc


def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    hc_mult: int,
    num_iters: int,
    *,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run CANN ``mhc_pre_sinkhorn`` in inference mode and return ``(hin, h_post, h_res)``."""
    hin, h_post, h_res = _get_mhc_pre_sinkhorn_op()(
        x,
        phi,
        alpha,
        bias,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
        False,
        None,
    )[:3]
    return hin, h_post, h_res.unflatten(-1, (hc_mult, hc_mult))


def mhc_pre_sinkhorn_with_pre(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_mult: int,
    num_iters: int,
    *,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run CANN ``mhc_pre_sinkhorn`` and also return ``h_pre`` for delayed stream collapse."""
    # CANN writes h_pre with outFlag=False only when pre_mix is provided.
    out_flag = pre_mix is None
    hin, h_post, h_res, h_pre = _get_mhc_pre_sinkhorn_op()(
        x,
        phi,
        alpha,
        bias,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
        out_flag,
        pre_mix,
    )[:4]
    return hin, h_post, h_res.unflatten(-1, (hc_mult, hc_mult)), h_pre


def mhc_post(
    x: torch.Tensor,
    h_res: torch.Tensor | None,
    h_out: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor:
    """Run CANN ``mhc_post(x, h_res, h_out, h_post)`` on 3D TND or 4D BSND streams."""
    return _get_mhc_post_op()(x, h_res, h_out, h_post)
