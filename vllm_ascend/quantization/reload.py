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
    """Which parameters a weight reload may leave unchanged."""

    ALLOW_ANY_SUBSET = auto()
    FORBID_PRESERVATION = auto()
    ALLOW_WHOLE_GROUP_ONLY = auto()


@dataclass(frozen=True)
class WeightReloadGroup:
    """Parameters repacked together, declared by a scheme on its runtime layer."""

    names: tuple[str, ...]
    direct: WeightPreservationPolicy = WeightPreservationPolicy.ALLOW_ANY_SUBSET
    layerwise: WeightPreservationPolicy = WeightPreservationPolicy.ALLOW_ANY_SUBSET

    def validate(self, layer: nn.Module, prefix: str, patterns: Sequence[str], *, is_direct: bool) -> None:
        policy = self.direct if is_direct else self.layerwise
        if not patterns or policy is WeightPreservationPolicy.ALLOW_ANY_SUBSET:
            return

        whole_group_only = policy is WeightPreservationPolicy.ALLOW_WHOLE_GROUP_ONLY
        parameter_names = self.names
        if whole_group_only and not is_direct:
            # Even a bias update makes Layerwise copy the entire layer back.
            parameter_names = tuple(name for name, _ in layer.named_parameters(recurse=False))

        preserved_names = []
        for name in parameter_names:
            full_name = f"{prefix}.{name}" if prefix else name
            if any(fnmatchcase(full_name, pattern) for pattern in patterns):
                preserved_names.append(full_name)

        if not preserved_names:
            return

        if policy is WeightPreservationPolicy.FORBID_PRESERVATION:
            raise RuntimeError(
                "Weight reload requires a full update, but "
                f"sleep_preserve_parameter_names matches {preserved_names[0]}."
            )

        if whole_group_only and len(preserved_names) != len(parameter_names):
            raise RuntimeError(
                f"Weight reload cannot partially preserve {prefix!r}. "
                f"sleep_preserve_parameter_names matches {preserved_names[0]}."
            )


def validate_weight_preservation(model: nn.Module, config: VllmConfig, *, is_draft: bool = False) -> None:
    """Check all opted-in layers before any per-layer validator prepares storage."""
    # The target configuration owns the retention patterns for both models.
    model_config = getattr(config, "model_config", None)
    patterns = getattr(model_config, "sleep_preserve_parameter_names", ())
    if not patterns:
        return

    model_prefix = "draft" if is_draft else ""
    is_direct = reloads_directly(model)

    # Use registered names. Empty checkpoint parameters can share a null data pointer.
    for layer_name, layer in model.named_modules(prefix=model_prefix):
        group = getattr(layer, "_weight_reload_group", None)
        if not isinstance(group, WeightReloadGroup):
            continue
        group.validate(layer, layer_name, patterns, is_direct=is_direct)
