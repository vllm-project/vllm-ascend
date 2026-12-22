# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Validation and recovery for quantized weight reloads."""

from collections.abc import Callable
from fnmatch import fnmatchcase
from functools import wraps
from inspect import signature

import torch
from vllm.config import ModelConfig
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.model_loader.reload import layerwise, weight_update_active
from vllm.model_executor.model_loader.reload.direct import reloads_directly
from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import is_weights_pre_processed

from vllm_ascend.model_executor.offloader.prefetch import find_prefetched_parameter

_MXFP4_RELOAD_PARAMETERS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


class _MXFP4Reload:
    """Track local expert shards across meta, checkpoint and kernel parameters."""

    def __init__(self, layer: RoutedExperts) -> None:
        self.layer_name = layer.layer_name
        config = layer.moe_config
        hidden = config.hidden_dim_unpadded or config.hidden_dim
        intermediate = config.intermediate_size
        if not config.tp_shard_with_padding:
            local_size = config.intermediate_size_per_partition_unpadded or config.intermediate_size_per_partition
            intermediate = local_size * config.moe_parallel_config.tp_size
        group_size = layer.quant_method.quant_method.group_size
        missing = (1 << layer.local_num_experts) - 1
        self.shards = {
            "w13_weight": ((intermediate, hidden // 2), {"w1": missing, "w3": missing}),
            "w13_weight_scale": ((intermediate, hidden // group_size), {"w1": missing, "w3": missing}),
            "w2_weight": ((hidden, intermediate // 2), {"w2": missing}),
            "w2_weight_scale": ((hidden, intermediate // group_size), {"w2": missing}),
        }
        self.buffered: set[tuple[str, str, int]] = set()
        self.closed = False
        self.error: str | None = None

    def accepts_shard(self, name: str, shard_id: str, expert_id: int, shape: torch.Size) -> bool:
        # A rank-local exception during receive prevents the sender from
        # finishing the other EP ranks. Skip the write and fail at finish.
        if self.error is not None:
            return False
        expected, _ = self.shards[name]
        if self.closed:
            self.error = f"MXFP4 reload: {self.layer_name}.{name} arrived after processing {self.layer_name}"
        elif shape != expected:
            # A 3D tensor under a single expert name would overwrite every expert.
            self.error = (
                f"MXFP4 reload: {self.layer_name}.{name} {shard_id} for expert {expert_id} "
                f"expected {expected}, got {tuple(shape)}"
            )
        return self.error is None

    def record_loaded_shard(self, name: str, shard_id: str, slot: int, *, is_meta: bool) -> None:
        if is_meta:
            self.buffered.add((name, shard_id, slot))
        else:
            _, missing = self.shards[name]
            missing[shard_id] &= ~(1 << slot)

    def validate_complete(self, layer: RoutedExperts) -> None:
        for name, (_, shards) in self.shards.items():
            for shard, missing in shards.items():
                if missing:
                    _discard_mxfp4_reload(layer)
                    raise RuntimeError(
                        f"MXFP4 reload: {layer.layer_name}.{name} is missing {shard} for local expert "
                        f"{missing.bit_length() - 1}. Start a new full update."
                    )
        # Keep retry state until NZ conversion and layerwise copy-back finish.
        self.closed = True
        self.buffered.clear()


def _mxfp4_reload_parameters(layer: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    if not isinstance(layer, RoutedExperts):
        return {}
    weight = layer._parameters.get("w13_weight")
    # A failed layerwise update can leave temporary parameters without NZ metadata.
    if not (hasattr(weight, "_mxfp4_nz") or hasattr(weight, "_mxfp4_nz_spec") or hasattr(layer, "_mxfp4_reload")):
        return {}
    return {
        name: param
        for name, param in layer.named_parameters(recurse=False, remove_duplicate=False)
        if name in _MXFP4_RELOAD_PARAMETERS
    }


def _restore_layerwise_tensors(layer: torch.nn.Module, info: LayerReloadingInfo) -> None:
    layerwise._place_kernel_tensors(layer, info)
    info.reset()
    layerwise.LOADING_LAYERS.discard(layer)


def _discard_mxfp4_reload(layer: RoutedExperts) -> None:
    del layer._mxfp4_reload
    info = layerwise.LAYERWISE_INFO.get(layer)
    if info is not None and info.kernel_tensors is not None:
        _restore_layerwise_tensors(layer, info)
        layer._already_called_process_weights_after_loading = True


def prepare_expert_weight_reload(layer: RoutedExperts) -> None:
    """Check batched MXFP4 weights and scales before the first write."""
    if hasattr(layer, "_mxfp4_reload"):
        _discard_mxfp4_reload(layer)
    params = _mxfp4_reload_parameters(layer)
    if not params:
        return
    name = find_prefetched_parameter(params)
    if name is not None:
        raise NotImplementedError(f"Cannot reload prefetched MXFP4 expert weights: {layer.layer_name}.{name}")
    layer._mxfp4_reload = _MXFP4Reload(layer)


def load_expert_weight(
    layer: RoutedExperts,
    loader: Callable[..., bool | None],
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool,
) -> bool | None:
    """Validate tracked shards before loading and count only successful writes."""
    state = layer.__dict__.get("_mxfp4_reload")
    name = weight_name.rsplit(".", 1)[-1]
    if state is None or name not in state.shards:
        return loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success)

    slot = layer._map_global_expert_id_to_local_expert_id(expert_id)
    if slot < 0 or not state.accepts_shard(name, shard_id, expert_id, loaded_weight.shape):
        return False if return_success else None

    # vLLM counts meta copies to trigger online processing. Count duplicates
    # only once so an incomplete EP rank waits for the remaining shards.
    if param.is_meta and (name, shard_id, slot) in state.buffered:
        return True if return_success else None
    loaded = loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
    if loaded:
        state.record_loaded_shard(name, shard_id, slot, is_meta=param.is_meta)
    return loaded if return_success else None


def validate_mxfp4_reload(layer: RoutedExperts) -> None:
    """Check local coverage before repacking the checkpoint into NZ."""
    state = layer.__dict__.get("_mxfp4_reload")
    if state is None:
        return
    if state.error is not None:
        _discard_mxfp4_reload(layer)
        raise ValueError(state.error)
    if not state.closed:
        state.validate_complete(layer)


def finalize_expert_weight_reload(layer: RoutedExperts) -> None:
    """The final module hook also runs for layers skipped by the checkpoint."""
    if not hasattr(layer, "_mxfp4_reload"):
        return
    if not is_weights_pre_processed():
        validate_mxfp4_reload(layer)
    del layer._mxfp4_reload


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
    experts = {layer for layer in model.modules() if _mxfp4_reload_parameters(layer)}
    if not experts and not any(_is_mxfp4_linear(layer) for layer in model.modules()):
        return
    for layer in model.modules():
        if layer in experts:
            # The layer validator also restores the MXFP4 post-load guard.
            continue
        info = layerwise.LAYERWISE_INFO.get(layer)
        if info is not None and info.kernel_tensors is not None:
            _restore_layerwise_tensors(layer, info)


def _is_mxfp4_linear(layer: torch.nn.Module) -> bool:
    # Only the Linear scheme records this pair of checkpoint shapes.
    return "weight" in layer.__dict__.get("_mxfp4_original_shapes", {})


def validate_quantized_weight_reload(
    model: torch.nn.Module, model_config: ModelConfig | None = None, *, is_draft: bool = False
) -> None:
    """Reject unsupported offload slots and configured omissions before writing."""
    patterns = model_config.sleep_preserve_parameter_names if model_config is not None else None
    matched = _preserved_parameters(model, patterns, is_draft=is_draft) if patterns else {}
    preserved = {param: name for name, param in matched.items()}
    direct = reloads_directly(model)
    linear_params = {}
    for prefix, layer in model.named_modules():
        if _is_mxfp4_linear(layer):
            params = dict(layer.named_parameters(recurse=False, remove_duplicate=False))
            linear_params.update({f"{prefix}.{name}": params[name] for name in ("weight", "weight_scale")})
            if not direct and preserved:
                kept = [preserved[p] for p in params.values() if p in preserved]
                if kept and len(kept) != len(params):
                    raise ValueError(f"Layerwise MXFP4 reload cannot partially preserve {prefix}: {kept}")
        elif preserved:
            # Both modes require every batched expert weight and scale, even under an alias.
            for param in _mxfp4_reload_parameters(layer).values():
                if param in preserved:
                    raise ValueError(f"MXFP4 reload requires a full update and cannot preserve {preserved[param]}")
    if linear_params and (name := find_prefetched_parameter(linear_params)) is not None:
        raise NotImplementedError(f"Cannot reload prefetched MXFP4 Linear parameter: {name}")


def _linear_shards(shard_id, all_shards) -> set:
    if shard_id is None:
        return set(all_shards)
    return set(shard_id) if isinstance(shard_id, tuple) else {shard_id}


def _unique_shard_loader(loader: Callable, info: LayerReloadingInfo, name: str, shard_ids: tuple) -> Callable:
    loader_signature = signature(loader)

    @wraps(loader)
    def load(*args, **kwargs):
        # Do not let duplicate copies trigger online processing before scale arrives.
        shard_id = loader_signature.bind(*args, **kwargs).arguments.get("loaded_shard_id")
        incoming = _linear_shards(shard_id, shard_ids)
        seen = set()
        for key, bound in info.loaded_weights:
            if key == name:
                seen.update(_linear_shards(bound.arguments.get("loaded_shard_id"), shard_ids))
        if incoming <= seen:
            return None
        if incoming & seen:
            raise ValueError(f"Overlapping MXFP4 Linear shards for {name}: {incoming & seen}")
        return loader(*args, **kwargs)

    load._mxfp4_unique = True
    return load


def prepare_quantized_layerwise_reload(model: torch.nn.Module) -> None:
    """Wrap the online loaders installed by start_reload, leaving kernel loaders untouched."""
    if reloads_directly(model):
        return
    for layer in model.modules():
        if not _is_mxfp4_linear(layer):
            continue
        info = layerwise.LAYERWISE_INFO.get(layer)
        if info is None or not info.can_load():
            continue
        for name in ("weight", "weight_scale"):
            param = getattr(layer, name)
            if param.is_meta and not getattr(param.weight_loader, "_mxfp4_unique", False):
                param.weight_loader = _unique_shard_loader(
                    param.weight_loader, info, name, getattr(layer, "shard_ids", (None,))
                )


def _guard_processed_linear(loader: Callable) -> Callable:
    @wraps(loader)
    def load(*args, **kwargs):
        # A new chunk may resolve the already restored (transposed) kernel parameter.
        # Only the checkpoint loaders on meta and materialized tensors may write.
        if not weight_update_active():
            return loader(*args, **kwargs)

    load._mxfp4_processed = True
    return load


def validate_mxfp4_linear_reload(layer: torch.nn.Module) -> None:
    """A partially delivered layer would copy zero-filled checkpoint regions into the kernel."""
    info = layerwise.LAYERWISE_INFO.get(layer)
    if info is None or info.kernel_tensors is None or not info.loaded_weights:
        return
    shard_ids = getattr(layer, "shard_ids", (None,))
    missing = {name: set(shard_ids) for name in ("weight", "weight_scale")}
    for name, args in info.loaded_weights:
        if name in missing:
            missing[name] -= _linear_shards(args.arguments.get("loaded_shard_id"), shard_ids)
    for name, shards in missing.items():
        if shards:
            _restore_layerwise_tensors(layer, info)
            layer._already_called_process_weights_after_loading = True
            raise ValueError(f"MXFP4 Linear reload is missing {name} shards {shards}")
    for name in missing:
        kernel = info.kernel_tensors[0][name]
        loader = getattr(kernel, "weight_loader", default_weight_loader)
        if not getattr(loader, "_mxfp4_processed", False):
            kernel.weight_loader = _guard_processed_linear(loader)
