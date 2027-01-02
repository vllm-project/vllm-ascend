# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Check configured sleep omissions before a checkpoint update starts."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from fnmatch import fnmatchcase

from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.model_loader.reload.direct import reloads_directly
from vllm.model_executor.model_loader.reload.meta import SKIP_LOAD_TENSORS, SKIP_TENSORS


class WeightPreservationPolicy(Enum):
    ALLOW_ANY_SUBSET = auto()
    FORBID_PRESERVATION = auto()
    ALLOW_WHOLE_GROUP_ONLY = auto()


@dataclass(frozen=True)
class WeightReloadGroup:
    """A scheme declares which checkpoint tensors its post-load step repacks."""

    names: tuple[str, ...]
    direct: WeightPreservationPolicy = WeightPreservationPolicy.FORBID_PRESERVATION
    layerwise: WeightPreservationPolicy = WeightPreservationPolicy.ALLOW_WHOLE_GROUP_ONLY

    def validate(self, layer: nn.Module, prefix: str, patterns: Sequence[str], *, is_direct: bool) -> None:
        policy = self.direct if is_direct else self.layerwise
        if policy is WeightPreservationPolicy.ALLOW_ANY_SUBSET:
            return

        names = self.names
        whole_layer = not is_direct and policy is WeightPreservationPolicy.ALLOW_WHOLE_GROUP_ONLY
        if whole_layer:
            # Loading even a bias triggers processing of the entire temporary layer.
            names = tuple(name for name, _ in layer.named_parameters(recurse=False) if name not in SKIP_LOAD_TENSORS)

        has_updates = False
        preserved = []
        for name in names:
            full_name = f"{prefix}.{name}" if prefix else name
            if not any(fnmatchcase(full_name, pattern) for pattern in patterns):
                has_updates = True
            elif not whole_layer or name not in SKIP_TENSORS:
                # A preserved bias stays live instead of being materialized from meta.
                preserved.append(full_name)

        if not preserved:
            return
        if policy is WeightPreservationPolicy.FORBID_PRESERVATION:
            raise RuntimeError(
                f"Weight reload requires a full update, but sleep_preserve_parameter_names matches {preserved[0]}."
            )

        if has_updates:
            raise RuntimeError(
                f"Weight reload cannot partially preserve {prefix!r}. "
                f"sleep_preserve_parameter_names matches {preserved[0]}."
            )


def validate_weight_preservation(model: nn.Module, config: VllmConfig, *, is_draft: bool = False) -> None:
    """Check all opted-in layers before any loader changes the live model."""
    model_config = getattr(config, "model_config", None)
    patterns = getattr(model_config, "sleep_preserve_parameter_names", ())
    if not patterns:
        return

    is_direct = reloads_directly(model)
    model_prefix = "draft" if is_draft else ""
    for prefix, layer in model.named_modules(prefix=model_prefix):
        group = getattr(layer, "_weight_reload_group", None)
        if isinstance(group, WeightReloadGroup):
            group.validate(layer, prefix, patterns, is_direct=is_direct)
