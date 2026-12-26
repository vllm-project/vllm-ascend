# SPDX-License-Identifier: Apache-2.0
"""Resolve optional 310P Qwen4 bindings only when the selected path uses them."""

import os
import sys
from functools import lru_cache
from importlib import import_module

import torch
from vllm.logger import logger


@lru_cache
def _optional_binding(kind):
    standard = f"cann_ops_{kind}"
    vendor = f"qwen4_{kind}_{kind}"
    # Importing the entire system package can JIT unrelated kernels on 310P.
    # Use registered standard bindings or the explicitly activated Qwen4 OPP.
    if standard in sys.modules:
        return sys.modules[standard]
    if vendor not in {
        os.path.basename(root.rstrip("/")) for root in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    }:
        return None
    try:
        return import_module(f"{standard}_qwen4_{kind}")
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once("310P Qwen4 %s unavailable, using fallback: %s", standard, exc)
        return None


@lru_cache
def transformer_ops(*, hc=False):
    names = (
        ("text_gated_residual",)
        if hc
        else (
            "lightning_indexer",
            "lightning_indexer_metadata",
            "generic_block_sparse_attention",
            "generic_block_sparse_attention_metadata",
        )
    )
    ops = torch.ops.cann_ops_transformer
    if all(hasattr(ops, name) for name in names) and "cann_ops_transformer_qwen4_transformer" not in sys.modules:
        return True
    package = _optional_binding("transformer")
    return package is not None and all(hasattr(ops, name) for name in names)


@lru_cache
def union_op():
    package = _optional_binding("nn")
    op = getattr(package, "union_sparse_gen", None)
    return op if callable(op) else None
