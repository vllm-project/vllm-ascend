# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Preservation checks for quantized weight reloads."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from fnmatch import fnmatchcase
from glob import escape

import torch
from vllm.config import ModelConfig
from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.model_loader.reload.direct import reloads_directly
from vllm.model_executor.model_loader.reload.inplace import get_parameter_for_reload
from vllm.model_executor.model_loader.reload.meta import SKIP_LOAD_TENSORS, SKIP_TENSORS

from .methods.w8a8.fp8_block import AscendFp8BlockLinearMethod
from .methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod, AscendW8A8MXFP8DynamicLinearMethod

_MXFP8_METHODS = (AscendW8A8MXFP8DynamicLinearMethod, AscendW8A8MXFP8DynamicFusedMoEMethod)
_MXFP8_WEIGHTS = {"weight", "weight_scale", "w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
_BLOCK_FP8_WEIGHTS = {"weight", "weight_scale_inv"}
_missing_checkpoint_weights: ContextVar[list[str] | None] = ContextVar("missing_mxfp8_checkpoint_weights", default=None)


@contextmanager
def check_layerwise_checkpoint_reload(missing: list[str] | None = None, *, final: bool = True) -> Iterator[None]:
    """Collect missing names across chunks, but let vLLM finish restoring all layers before raising."""
    if missing is None:
        missing = []
    token = _missing_checkpoint_weights.set(missing)
    try:
        yield
        if final and missing:
            raise ValueError(f"Layerwise reload is missing MXFP8 parameters: {missing}. Resend the full layer.")
    except BaseException:
        # A failed update ends the session. Never carry its errors into a retry.
        missing.clear()
        raise
    finally:
        _missing_checkpoint_weights.reset(token)


def _uses_mxfp8(scheme: object) -> bool:
    if isinstance(scheme, AscendFp8BlockLinearMethod):
        # Cold-start processing selects MXFP8 or the dense fallback per projection.
        return scheme.use_mxfp8
    return isinstance(scheme, _MXFP8_METHODS)


def skip_incomplete_mxfp8_layer(layer: torch.nn.Module, scheme: object) -> bool:
    """Keep a touched layer's kernel weights if its checkpoint omits a weight or scale."""
    missing = _missing_checkpoint_weights.get()
    if missing is None or not _uses_mxfp8(scheme):
        return False

    info = layerwise.LAYERWISE_INFO.get(layer)
    if info is None or info.kernel_tensors is None or not info.loaded_weights:
        return False

    # Check the names reported by the buffered loaders. Bias stays in
    # place, but loading it alone still materializes zero-filled MXFP8 tensors.
    loaded = {name for name, _ in info.loaded_weights}
    required = _BLOCK_FP8_WEIGHTS if isinstance(scheme, AscendFp8BlockLinearMethod) else _MXFP8_WEIGHTS
    absent = (info.restore_metadata[0].keys() & required) - loaded
    if not absent:
        return False

    prefix = getattr(layer, "prefix", type(layer).__name__)
    missing.extend(f"{prefix}.{name}" for name in sorted(absent))
    # Skip repacking and let vLLM finish its normal copy-back and metadata reset.
    # Reattach the original tensors just as it does for an untouched layer.
    layerwise._place_kernel_tensors(layer, info)
    layer._already_called_process_weights_after_loading = True
    return True


def _preserved_parameters(
    model: torch.nn.Module, patterns: list[str], *, is_draft: bool = False
) -> dict[str, torch.nn.Parameter]:
    prefix = "draft." if is_draft else ""
    live = dict(model.named_parameters(remove_duplicate=False))
    matched = {
        prefix + name: param
        for name, param in live.items()
        if any(fnmatchcase(prefix + name, pattern) for pattern in patterns)
    }
    if not reloads_directly(model):
        return matched

    # LoRA may be installed after cold start and unwrapped at start_reload.
    # Match both namespaces and resolve every checkpoint alias to its live parameter.
    for name in model._ckpt_param_names - live.keys():
        if any(fnmatchcase(prefix + name, pattern) for pattern in patterns):
            try:
                matched[prefix + name] = get_parameter_for_reload(model, name)
            except AttributeError:
                # A module removed after cold start has no live parameter to preserve.
                continue
    return matched


def _mxfp8_layers(model: torch.nn.Module, *, is_draft: bool = False) -> Iterator[tuple[str, torch.nn.Module, object]]:
    for prefix, layer in model.named_modules(prefix="draft" if is_draft else ""):
        method = getattr(layer, "quant_method", None)
        scheme = method if _uses_mxfp8(method) else getattr(method, "quant_method", None)
        if _uses_mxfp8(scheme):
            yield prefix, layer, scheme


def _repacked_mxfp8_parameters(model: torch.nn.Module) -> set[torch.nn.Parameter]:
    # Match by identity so a tied parameter cannot be exempted under another name.
    repacked = set()
    for _, layer, scheme in _mxfp8_layers(model):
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
    if reloads_directly(model):
        if not matched:
            return
        repacked = _repacked_mxfp8_parameters(model)
        for name, param in matched.items():
            if param in repacked:
                raise ValueError(
                    f"Direct reload cannot preserve MXFP8 parameter {name!r}. "
                    "Remove it from sleep_preserve_parameter_names and resend both weight and weight_scale."
                )
        return

    # Bias can trigger processing but stays in its original storage. Only
    # omitted parameters that vLLM materializes from meta risk being zeroed.
    preserved = {param: name for name, param in matched.items()}
    for prefix, layer, scheme in _mxfp8_layers(model, is_draft=is_draft):
        params = dict(layer.named_parameters(recurse=False))
        if isinstance(scheme, AscendFp8BlockLinearMethod):
            # The live weight_scale was derived at cold start. Match the original
            # weight_scale_inv even though the layer no longer registers it.
            names = _BLOCK_FP8_WEIGHTS | ({"bias"} if "bias" in params else set())
            paths = {name: f"{prefix}.{name}" if prefix else name for name in names}
            kept = {name: path for name, path in paths.items() if any(fnmatchcase(path, p) for p in patterns)}
        else:
            names = set(params)
            kept = {name: preserved[param] for name, param in params.items() if param in preserved}

        if not names - kept.keys() - SKIP_LOAD_TENSORS:
            continue
        for name, path in kept.items():
            if name not in SKIP_TENSORS:
                raise ValueError(
                    f"Layerwise reload cannot preserve MXFP8 parameter {path!r} "
                    "while loading part of its layer. Resend its weights and scales or preserve the entire layer."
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
