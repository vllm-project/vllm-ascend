# SPDX-License-Identifier: Apache-2.0
"""Resolve optional 310P Qwen4 bindings only when the selected path uses them."""

import os
import sys
from importlib import import_module

import torch
from vllm.logger import logger


def _optional_binding(kind):
    standard = f"cann_ops_{kind}"
    vendor = f"qwen4_{kind}_{kind}"
    # Importing the entire system package can JIT unrelated kernels on 310P.
    # Use registered standard bindings or the explicitly activated Qwen4 OPP.
    explicit = f"{standard}_qwen4_{kind}"
    if explicit in sys.modules:
        return sys.modules[explicit]
    loaded = sys.modules.get(standard)
    if loaded is not None and (kind != "nn" or callable(getattr(loaded, "union_sparse_gen", None))):
        return loaded
    # The Qwen4 NN package can extend an older NN namespace, but cannot
    # redefine an existing launch schema. Transformer libraries overlap.
    if kind == "nn" and hasattr(torch.ops.cann_ops_nn, "union_sparse_gen_launch"):
        return loaded
    if vendor not in {
        os.path.basename(root.rstrip("/")) for root in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    }:
        return loaded
    try:
        return import_module(explicit)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once("310P Qwen4 %s unavailable, using fallback: %s", standard, exc)
        return loaded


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
    if all(hasattr(ops, name) for name in names):
        return True
    package = _optional_binding("transformer")
    missing = [name for name in names if not hasattr(ops, name)]
    if package is not None and missing:
        logger.warning_once(
            "310P Qwen4 binding %s lacks %s. Skipping this native path to avoid duplicate registration.",
            getattr(package, "__name__", "cann_ops_transformer"),
            ", ".join(missing),
        )
    return not missing


def union_op():
    package = _optional_binding("nn")
    op = getattr(package, "union_sparse_gen", None)
    if package is not None and not callable(op):
        logger.warning_once("310P Qwen4 NN binding lacks union_sparse_gen. Union is disabled.")
    return op if callable(op) else None
