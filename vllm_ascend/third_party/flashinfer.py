# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the public FlashInfer-Ascend entry points only on supported devices."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from inspect import signature


def _require(name: str, positional: int, arguments: str) -> Callable:
    """Check the complete call shape before weight packing or EP initialization."""
    try:
        op = getattr(import_module("flashinfer.deepseek_v4_1"), name)
        abi = signature(op)
        keywords = arguments.split()
        missing = set(keywords).difference(abi.parameters)
        if missing:
            raise TypeError(f"missing arguments: {sorted(missing)}")
        abi.bind(*([None] * positional), **dict.fromkeys(keywords))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"28-core Ascend requires compatible FlashInfer-Ascend {name}: {exc}") from exc
    return op


@cache
def load_flashinfer_mega_mhc() -> Callable:
    return _require(
        "mega_mhc",
        9,
        "sinkhorn_iters rmsnorm_eps hc_norm_eps hc_pre_eps hc_post_scale sinkhorn_eps "
        "rmsnorm_scale y_sf_layout y_bf16 y_fp8 y_fp4 y_fp4_sf_layout out",
    )


@cache
def load_flashinfer_mla_3op() -> tuple[Callable, Callable, Callable]:
    return (
        _require("mla_prolog_950", 14, "norm_eps"),
        _require(
            "mixed_quant_sparse_flash_mla",
            14,
            "cmp_ratio ori_mask_mode cmp_mask_mode ori_win_left ori_win_right "
            "layout_q layout_kv softmax_scale backend return_softmax_lse ori_topk_length",
        ),
        _require("mla_epilogue_950", 7, "out backend"),
    )
