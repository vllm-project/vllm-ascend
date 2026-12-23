# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scope the v0.34 layerwise reload traversal to device-resident layers."""

from collections.abc import Iterator
from typing import cast

import torch
from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled


class _LayerwiseReloadView:
    """Delegate model state while excluding marked layers from modules().

    The upstream layerwise lifecycle traverses modules() to replace and wrap
    parameters. Keep the original model and its children available for final
    post-load hooks and keep all attribute writes on the original model.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str):
        return getattr(self._model, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._model, name, value)

    def modules(self) -> Iterator[torch.nn.Module]:
        for module in self._model.modules():
            if not getattr(module, "_skip_layerwise_reload", False):
                yield module


def layerwise_reload_model(model: torch.nn.Module) -> torch.nn.Module:
    """Select a filtered traversal only for layerwise updates with offload."""
    if direct_reload_enabled() or not any(
        getattr(module, "_skip_layerwise_reload", False) for module in model.modules()
    ):
        return model
    # The upstream lifecycle consumes the Module interface delegated above.
    return cast(torch.nn.Module, _LayerwiseReloadView(model))
