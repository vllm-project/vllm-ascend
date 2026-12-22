# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preflight checks for quantized weight updates."""

from fnmatch import fnmatchcase

import torch
from vllm.config import ModelConfig


def validate_quantized_weight_reload(model: torch.nn.Module, model_config: ModelConfig, *, is_draft: bool) -> None:
    """Reject unsafe parameter preservation before direct reload changes tensor views.

    A checkpoint view cannot undo physical packing. If the trainer omits a
    preserved parameter, post-load processing would repack its runtime bytes.
    """
    from vllm.model_executor.model_loader.reload.direct import reloads_directly

    if not reloads_directly(model):
        return
    patterns = model_config.sleep_preserve_parameter_names
    if not patterns:
        return

    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod

    # Match registered names, including aliases, just as direct reload does.
    for name, _ in model.named_parameters(remove_duplicate=False):
        prefix, _, param = name.rpartition(".")
        if param not in ("weight", "weight_scale"):
            continue
        full_name = f"draft.{name}" if is_draft else name
        if not any(fnmatchcase(full_name, pattern) for pattern in patterns):
            continue
        layer = model.get_submodule(prefix)
        method = getattr(layer, "quant_method", None)
        scheme = method.quant_method if isinstance(method, AscendLinearMethod) else method
        if not isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod):
            continue
        if not scheme.can_preserve_for_direct_reload(layer, param):
            raise ValueError(
                f"Direct reload cannot preserve MXFP8 parameter {full_name!r}. "
                "Remove it from sleep_preserve_parameter_names and resend both weight and weight_scale."
            )
