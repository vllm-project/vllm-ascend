# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

from torch import nn
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator


def validate_model_weight_reload(model: nn.Module, *, prefix: str, preserved: Sequence[str]) -> None:
    """Check module restrictions before the transfer engine starts writing weights."""
    for name, module in model.named_modules(prefix=prefix):
        if not isinstance(module, WeightReloadValidator):
            continue

        if preserved:
            validate_preserved = getattr(module, "validate_preserved_parameters", None)
            if validate_preserved is not None:
                validate_preserved(name, preserved)
        module.validate_weight_reload()
