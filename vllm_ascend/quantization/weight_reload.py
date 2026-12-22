# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Preservation checks for quantized weight reloads."""

from collections.abc import Iterator
from contextlib import contextmanager
from fnmatch import fnmatchcase
from glob import escape

import torch
from vllm.config import ModelConfig
from vllm.model_executor.model_loader.reload.direct import reloads_directly

from .method_adapters import AscendFusedMoEMethod, AscendLinearMethod
from .methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod, AscendW8A8MXFP8DynamicLinearMethod


def _preserved_parameters(
    model: torch.nn.Module, patterns: list[str], *, is_draft: bool = False
) -> dict[str, torch.nn.Parameter]:
    return {
        name: param
        for name, param in model.named_parameters(prefix="draft" if is_draft else "", remove_duplicate=False)
        if any(fnmatchcase(name, pattern) for pattern in patterns)
    }


def _mxfp8_layers(
    model: torch.nn.Module,
) -> Iterator[tuple[torch.nn.Module, AscendW8A8MXFP8DynamicLinearMethod | AscendW8A8MXFP8DynamicFusedMoEMethod]]:
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        scheme = method.quant_method if isinstance(method, (AscendLinearMethod, AscendFusedMoEMethod)) else method
        if isinstance(scheme, (AscendW8A8MXFP8DynamicLinearMethod, AscendW8A8MXFP8DynamicFusedMoEMethod)):
            yield layer, scheme


def _repacked_mxfp8_parameters(model: torch.nn.Module) -> set[torch.nn.Parameter]:
    # Match by identity so a tied parameter cannot be exempted under another name.
    repacked = set()
    for layer, scheme in _mxfp8_layers(model):
        if not isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
            continue
        for name, param in layer.named_parameters(recurse=False, remove_duplicate=False):
            if name in ("weight", "weight_scale") and not scheme.can_preserve_for_direct_reload(layer, name):
                repacked.add(param)
    return repacked


def validate_quantized_weight_reload(model: torch.nn.Module, model_config: ModelConfig, *, is_draft: bool) -> None:
    """Check configured omissions before a transfer or checkpoint iterator starts."""
    patterns = model_config.sleep_preserve_parameter_names
    if not patterns:
        return

    matched = _preserved_parameters(model, patterns, is_draft=is_draft)
    if not matched:
        return

    if reloads_directly(model):
        repacked = _repacked_mxfp8_parameters(model)
        for name, param in matched.items():
            if param in repacked:
                raise ValueError(
                    f"Direct reload cannot preserve MXFP8 parameter {name!r}. "
                    "Remove it from sleep_preserve_parameter_names and resend both weight and weight_scale."
                )
        return

    # Layerwise reload restores the previous storage only for untouched layers.
    # Loading even a bias materializes fresh tensors for the entire layer.
    preserved = {param: name for name, param in matched.items()}
    for layer, _ in _mxfp8_layers(model):
        params = list(layer.parameters(recurse=False))
        kept = [preserved[param] for param in params if param in preserved]
        if kept and len(kept) < len(params):
            raise ValueError(
                f"Layerwise reload cannot preserve MXFP8 parameter {kept[0]!r} while loading part of its layer. "
                "Resend all parameters of the layer or preserve the entire layer."
            )


@contextmanager
def require_repacked_mxfp8_weights(model: torch.nn.Module, model_config: ModelConfig) -> Iterator[None]:
    """Let vLLM check actual delivery before repacking a direct disk reload."""
    patterns = model_config.sleep_preserve_parameter_names
    if not patterns or not reloads_directly(model):
        yield
        return

    # A glob can cover both packed and view-only parameters. Keep exemptions
    # for the latter and restore the original rules even if the loader fails.
    matched = _preserved_parameters(model, patterns)
    repacked = _repacked_mxfp8_parameters(model)
    if repacked.isdisjoint(matched.values()):
        yield
        return

    model_config.sleep_preserve_parameter_names = [
        escape(name) for name, param in matched.items() if param not in repacked
    ]
    try:
        yield
    finally:
        model_config.sleep_preserve_parameter_names = patterns
