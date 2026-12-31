# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Validate sleep retention before a quantized weight update starts."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from fnmatch import fnmatchcase

from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.model_loader.reload.direct import reloads_directly


class WeightPreservationPolicy(Enum):
    UNRESTRICTED = auto()
    FULL_UPDATE_ONLY = auto()
    ALL_OR_NONE = auto()


@dataclass(frozen=True)
class WeightReloadGroup:
    """Parameters repacked together, declared by a scheme on its runtime layer."""

    names: tuple[str, ...]
    direct: WeightPreservationPolicy = WeightPreservationPolicy.UNRESTRICTED
    layerwise: WeightPreservationPolicy = WeightPreservationPolicy.UNRESTRICTED

    def validate(self, layer: nn.Module, prefix: str, patterns: Sequence[str], *, is_direct: bool) -> None:
        policy = self.direct if is_direct else self.layerwise
        if not patterns or policy is WeightPreservationPolicy.UNRESTRICTED:
            return

        names = self.names
        if not is_direct and policy is WeightPreservationPolicy.ALL_OR_NONE:
            # Even a bias update makes Layerwise copy the entire layer back.
            names = tuple(name for name, _ in layer.named_parameters(recurse=False))
        qualified = [f"{prefix}.{name}" if prefix else name for name in names]
        kept = [name for name in qualified if any(fnmatchcase(name, pattern) for pattern in patterns)]
        if not kept:
            return
        if policy is WeightPreservationPolicy.ALL_OR_NONE:
            if len(kept) == len(qualified):
                return
            raise RuntimeError(
                f"Weight reload cannot partially preserve {prefix!r}. sleep_preserve_parameter_names matches {kept[0]}."
            )
        raise RuntimeError(
            f"Weight reload requires a full update, but sleep_preserve_parameter_names matches {kept[0]}."
        )


def validate_weight_preservation(model: nn.Module, config: VllmConfig, *, is_draft: bool = False) -> None:
    """Check all opted-in layers before any per-layer validator prepares storage."""
    # The target configuration owns the retention patterns for both models.
    patterns = getattr(getattr(config, "model_config", None), "sleep_preserve_parameter_names", ())
    if not patterns:
        return
    is_direct = reloads_directly(model)
    # Use registered names. Empty checkpoint parameters can share a null data pointer.
    for prefix, layer in model.named_modules(prefix="draft" if is_draft else ""):
        group = getattr(layer, "_weight_reload_group", None)
        if isinstance(group, WeightReloadGroup):
            group.validate(layer, prefix, patterns, is_direct=is_direct)
