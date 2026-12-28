# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream MoE safetensors on a checkpoint L2 wake, without caching weights."""

from collections.abc import Callable, Iterable, Iterator
from copy import copy
from pathlib import Path

import torch
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported, RoutedExperts
from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader
from vllm.model_executor.models.interfaces import MixtureOfExperts, get_mixture_of_experts_model
from vllm.model_executor.models.utils import WeightsMapper

_PREFIX = "ascend_checkpoint_"
# Bound both a single transfer and all partial groups, even for interleaved shards.
_MAX_BATCH_BYTES = 64 << 20
# A shard boundary may cross multiple projections or layers. Pending
# tensors are mmap views. Only a completed batch is copied by torch.stack.
_MAX_PENDING_BYTES = 4 * _MAX_BATCH_BYTES


_Weight = tuple[str, torch.Tensor]
_Projection = tuple[str, str]
_ResolveScale = Callable[[str], tuple[_Projection, int] | None]


def _local_experts(moe: MixtureOfExperts) -> tuple[int, ...] | None:
    """Require one unambiguous physical order for the whole weight iterator."""
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

    count = moe.num_routed_experts
    if count <= 0 or moe.num_redundant_experts or moe.num_logical_experts != count or moe.num_physical_experts != count:
        return None
    order: tuple[int, ...] | None = None
    for runner in moe.moe_layers:
        layer = getattr(runner, "routed_experts", None)
        if (
            not isinstance(layer, AscendRoutedExperts)
            or layer.moe_config.num_logical_experts != count
            or layer.mix_placement
            or layer.shared_expert_online_loader is not None
            or layer.expert_map_manager.num_fused_shared_experts
            or getattr(layer, "expert_substitution", None) is not None
            or getattr(layer, "_static_logical_to_local_slot", None) is not None
        ):
            return None
        mapping = layer.ascend_expert_map
        if mapping is not None and (mapping.shape != (count,) or mapping.dtype not in (torch.int32, torch.int64)):
            return None
        slots = range(count) if mapping is None else mapping.tolist()
        local = [-1] * layer.local_num_experts
        for expert, slot in enumerate(slots):
            if slot == -1:
                continue
            if not 0 <= slot < len(local) or local[slot] != -1:
                return None
            local[slot] = expert
        current = tuple(local)
        if not current or -1 in current or (order is not None and current != order):
            return None
        order = current
    return order


def _scale_targets(model, local: tuple[int, ...]) -> _ResolveScale | None:
    """Resolve model-declared checkpoint projections to real routed parameters.

    Models using only AutoWeightsLoader still get streaming and EP filtering.
    Do not infer the destination of a scale from its checkpoint name alone.
    """
    mapping = getattr(model, "get_expert_mapping", None)
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    if not callable(mapping) or (
        mapper is not None
        and (not isinstance(mapper, WeightsMapper) or mapper.weights_transforms or mapper.orig_to_new_stacked)
    ):
        return None
    projections = {}
    try:
        entries = mapping()
    except (NotImplementedError, TypeError):
        return None
    if not isinstance(entries, (tuple, list)):
        return None
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 4:
            return None
        target, source, expert, shard = entry
        if (
            not isinstance(target, str)
            or not isinstance(source, str)
            or not isinstance(expert, int)
            or not isinstance(shard, str)
        ):
            return None
        if (
            not source.endswith(".")
            or source in projections
            or not 0 <= expert < model.num_routed_experts
            or shard not in ("w1", "w2", "w3")
        ):
            return None
        projections[source] = (target, expert, shard)
    # Derive the suffix width from the model, including the trailing dot.
    widths = {name.count(".") for name in projections}
    if len(widths) != 1:
        return None
    width = widths.pop()
    owners = {runner.routed_experts for runner in model.moe_layers}
    targets = {}
    for name, param in model.named_parameters():
        if param.ndim != 3 or param.shape[0] != len(local) or getattr(param, "is_transposed", False):
            continue
        loader = getattr(param, "weight_loader", None)
        owner = getattr(loader, "__self__", None)
        if owner not in owners or loader != owner.weight_loader or not getattr(loader, "supports_moe_loading", False):
            continue
        # Only the channel/group scale paths in RoutedExperts.weight_loader
        # accept a full [local experts, rows, columns] tensor. Scalar and
        # global input scales must still be seen for every logical expert.
        if getattr(param, "quant_method", None) not in (
            FusedMoeWeightScaleSupported.CHANNEL.value,
            FusedMoeWeightScaleSupported.GROUP.value,
        ):
            continue
        # supports_moe_loading by itself promises expert_id, not 3-D inputs.
        underlying, rename = getattr(loader, "moe_loader_mapping", (getattr(loader, "__func__", None), None))
        if underlying is RoutedExperts.weight_loader:
            targets[name] = rename(name) if rename else name
    if not targets:
        return None

    def resolve(name):
        mapped = mapper.map_name(name) if mapper is not None else name
        if not mapped:
            return None
        parts = mapped.rsplit(".", width + 1)
        if len(parts) != width + 2:
            return None
        entry = projections.get(".".join(parts[1:-1]) + ".")
        if entry is None:
            return None
        prefix, expert, shard = entry
        base = parts[0] + "." + prefix
        target = base + parts[-1]
        effective = targets.get(target)
        # Match the entire projection field, never arbitrary *_scale metadata.
        if effective is None or effective.removeprefix(base) not in ("weight_scale", "weight_offset", "scale"):
            return None
        return (target, shard), expert

    return resolve


def _batch_experts(
    weights: Iterable[_Weight], resolve: _ResolveScale, local: tuple[int, ...], stats: dict[str, int]
) -> Iterator[_Weight]:
    keep = set(local)
    groups: dict[_Projection, dict[int, _Weight]] = {}
    pending = 0
    for name, tensor in weights:
        if tensor.ndim != 2 or not tensor.numel() or tensor.nbytes * len(local) > _MAX_BATCH_BYTES:
            yield name, tensor
            continue
        match = resolve(name)
        if match is None:
            yield name, tensor
            continue
        key, expert = match
        if expert not in keep:
            stats["skipped"] += 1
            continue
        # A batched w13 copy can target a strided slice across experts.
        # CANN ViewCopy does not support E8M0. Keep EP filtering but let
        # the loader copy each contiguous expert scale separately.
        if len(local) == 1 or tensor.dtype == torch.float8_e8m0fnu:
            yield name, tensor
            continue
        # Retiring a whole partial group allows subsequent projections to
        # complete. Bypassing each incoming tensor instead would permanently
        # strand the oldest views and disable batching for the rest of the load.
        while groups and pending + tensor.nbytes > _MAX_PENDING_BYTES:
            oldest = groups.pop(next(iter(groups)))
            pending -= sum(t.nbytes for _, t in oldest.values())
            yield from oldest.values()
        group = groups.setdefault(key, {})
        if expert in group:
            # Multiple checkpoint aliases may point at the same parameter.
            # Preserve their order and let the model handle them individually.
            pending -= sum(t.nbytes for _, t in group.values())
            yield from group.values()
            group.clear()
        group[expert] = (name, tensor)
        pending += tensor.nbytes
        if len(group) == len(local):
            del groups[key]
            ordered = [group[i][1] for i in local]
            pending -= sum(t.nbytes for t in ordered)
            if all(t.dtype == tensor.dtype and t.shape == tensor.shape for t in ordered):
                stats["batches"] += 1
                yield group[local[0]][0], torch.stack(ordered)
            else:
                yield from group.values()
    for group in groups.values():
        yield from group.values()


@register_model_loader(_PREFIX + "auto")
@register_model_loader(_PREFIX + "safetensors")
class CheckpointExpertLoader(DefaultModelLoader):
    def __init__(self, load_config):
        load_config.load_format = load_config.load_format.removeprefix(_PREFIX)
        super().__init__(load_config)

    def get_all_weights(self, model_config, model):
        moe = get_mixture_of_experts_model(model)
        if (
            moe is None
            or getattr(model, "secondary_weights", None)
            or getattr(model, "allow_patterns_overrides", None)
            or self.load_config.safetensors_load_strategy not in (None, "lazy")
            or not any(Path(model_config.model).glob("*.safetensors"))
        ):
            yield from super().get_all_weights(model_config, model)
            return

        # vLLM's threaded reader materializes entire shards and bypasses
        # local_expert_ids. Keep per-load overrides private to this iterator.
        local = _local_experts(moe) if moe is model else None
        resolve = _scale_targets(model, local) if local else None
        filter_ids = set(local) if local and len(local) < moe.num_routed_experts else None
        stats = {"skipped": 0, "batches": 0}
        original, original_ids = self.load_config, self.local_expert_ids
        try:
            self.load_config = copy(original)
            self.load_config.model_loader_extra_config = {
                **original.model_loader_extra_config,
                "enable_multithread_load": False,
            }
            self.load_config.safetensors_load_strategy = "lazy"
            self.local_expert_ids = filter_ids
            weights = super().get_all_weights(model_config, model)
            if resolve is None or local is None:
                yield from weights
            else:
                yield from _batch_experts(weights, resolve, local, stats)
        finally:
            self.load_config, self.local_expert_ids = original, original_ids
        logger.info(
            "Checkpoint L2 MoE lazy reader: EP filter=%s, local=%d/%d, skipped scales=%d, scale batches=%d",
            filter_ids is not None,
            len(local or ()),
            moe.num_routed_experts,
            stats["skipped"],
            stats["batches"],
        )


def select_expert_loader(config):
    load = config.load_config
    if (
        load.load_format in ("auto", "safetensors")
        and load.model_loader_extra_config.get("enable_multithread_load")
        and load.safetensors_load_strategy in (None, "lazy")
        and config.model_config.is_moe
        and not config.parallel_config.enable_eplb
    ):
        load.load_format = _PREFIX + load.load_format
