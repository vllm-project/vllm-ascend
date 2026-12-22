# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Preflight checks and retry handling for quantized weight reloads."""

from fnmatch import fnmatchcase

import torch
from vllm.config import ModelConfig
from vllm.model_executor.model_loader.reload import layerwise

from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts


def _preserved_parameters(
    model: torch.nn.Module, patterns: list[str], *, is_draft: bool = False
) -> dict[str, torch.nn.Parameter]:
    return {
        name: param
        for name, param in model.named_parameters(prefix="draft" if is_draft else "", remove_duplicate=False)
        if any(fnmatchcase(name, pattern) for pattern in patterns)
    }


def reset_incomplete_layerwise_reload(model: torch.nn.Module) -> None:
    """Drop other layers' buffered fragments when retrying a failed MXFP4 update."""
    experts = {m for m in model.modules() if isinstance(m, AscendRoutedExperts) and m.mxfp4_reload_parameters()}
    if not experts:
        return
    for layer in model.modules():
        if layer in experts:
            # The layer validator also restores the MXFP4 post-load guard.
            continue
        info = layerwise.LAYERWISE_INFO.get(layer)
        if info is not None and info.kernel_tensors is not None and info.loaded_weights:
            layerwise._place_kernel_tensors(layer, info)
            info.reset()
            layerwise.LOADING_LAYERS.discard(layer)


def validate_quantized_weight_reload(model: torch.nn.Module, model_config: ModelConfig, *, is_draft: bool) -> None:
    """Check configured omissions before a weight transfer starts."""
    patterns = model_config.sleep_preserve_parameter_names
    if not patterns:
        return

    matched = _preserved_parameters(model, patterns, is_draft=is_draft)
    if not matched:
        return

    # Both reload modes require every batched MXFP4 weight and scale, even under an alias.
    preserved = {param: name for name, param in matched.items()}
    for layer in model.modules():
        if not isinstance(layer, AscendRoutedExperts):
            continue
        for param in layer.mxfp4_reload_parameters().values():
            if param in preserved:
                raise ValueError(f"MXFP4 reload requires a full update and cannot preserve {preserved[param]}")
