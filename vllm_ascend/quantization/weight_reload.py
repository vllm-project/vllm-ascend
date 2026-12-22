# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Validation and recovery for quantized weight reloads."""

from collections.abc import Callable
from fnmatch import fnmatchcase

import torch
from vllm.config import ModelConfig
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.model_loader.reload import layerwise
from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo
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

    def validate_shard(self, name: str, shard_id: str, expert_id: int, shape: torch.Size) -> None:
        weight_name = f"{self.layer_name}.{name}"
        if self.closed:
            raise ValueError(f"MXFP4 reload: {weight_name} arrived after processing {self.layer_name}")
        # Fused checkpoints are unbound upstream. A 3D tensor here would
        # overwrite every local expert through the parent's full-load path.
        expected, _ = self.shards[name]
        if shape != expected:
            raise ValueError(
                f"MXFP4 reload: {weight_name} {shard_id} for expert {expert_id} expected {expected}, got {tuple(shape)}"
            )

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
    if slot < 0:
        return False if return_success else None
    state.validate_shard(name, shard_id, expert_id, loaded_weight.shape)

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
    if state is not None and not state.closed:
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
    if not experts:
        return
    for layer in model.modules():
        if layer in experts:
            # The layer validator also restores the MXFP4 post-load guard.
            continue
        info = layerwise.LAYERWISE_INFO.get(layer)
        if info is not None and info.kernel_tensors is not None and info.loaded_weights:
            _restore_layerwise_tensors(layer, info)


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
        for param in _mxfp4_reload_parameters(layer).values():
            if param in preserved:
                raise ValueError(f"MXFP4 reload requires a full update and cannot preserve {preserved[param]}")
