# SPDX-License-Identifier: Apache-2.0
"""Resolve optional 310P Qwen4 bindings only when the selected path uses them."""

from functools import lru_cache
from importlib import import_module

import torch


def _bindings(standard, experimental):
    # A system package may coexist with an explicitly installed Qwen4 OPP.
    # Importing both can register conflicting schemas or compile unrelated kernels.
    for name in (experimental, standard):
        try:
            yield import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise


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
    if all(hasattr(torch.ops.cann_ops_transformer, name) for name in names):
        return
    for package in _bindings("cann_ops_transformer", "cann_ops_transformer_qwen4_transformer"):
        if (
            hc
            and getattr(package, "__name__", None) == "cann_ops_transformer"
            and not hasattr(torch.ops.cann_ops_transformer, names[0])
        ):
            try:
                import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
            except ModuleNotFoundError as exc:
                if not exc.name.startswith("cann_ops_transformer."):
                    raise
        if all(hasattr(torch.ops.cann_ops_transformer, name) for name in names):
            # Resolve the namespace at use time, including after operator reloads.
            return
    raise ImportError(f"310P Qwen4 requires transformer bindings for {names}")


@lru_cache
def union_op():
    for package in _bindings("cann_ops_nn", "cann_ops_nn_qwen4_nn"):
        op = getattr(package, "union_sparse_gen", None)
        if callable(op):
            return op
    raise ImportError("310P Qwen4 union prefill requires cann_ops_nn.union_sparse_gen")
