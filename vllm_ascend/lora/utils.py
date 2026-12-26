from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.logger import logger
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearVariableSliceWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import GateLinear, MoERunner
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.deepseek_v41 import configure_deepseek_v41_lora_model
from vllm_ascend.lora.dsa import (
    rebind_dsa_projection_layers,
    tag_dsa_lora_constraints,
)
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    get_moe_lora_unsupported_reason,
    sync_ep_flags,
)
from vllm_ascend.utils import oproj_tp_enable


def _safe_oproj_tp_enable() -> bool:
    try:
        return bool(oproj_tp_enable())
    except RuntimeError:
        return False


def _oot_types(base_cls: type[nn.Module]) -> tuple[type[nn.Module], ...]:
    oot = maybe_get_oot_by_class(base_cls)
    return (base_cls,) if oot is base_cls else (base_cls, oot)


def _get_unsupported_lora_module_reason(source_layer: nn.Module, lora_config: LoRAConfig | None) -> str | None:
    """Return an explicit error reason when a projection or MoE layer must stay unwrapped."""
    explicit_reason = getattr(source_layer, "_ascend_lora_unsupported_reason", None)
    if explicit_reason:
        return str(explicit_reason)

    n_local_groups = getattr(source_layer, "_ascend_dsa_n_local_groups", None)
    if n_local_groups is not None:
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            return "LoRA on wo_a does not support --fully-sharded-loras. Disable it or drop wo_a from the adapter."
        otp_enabled = _safe_oproj_tp_enable()
        if otp_enabled or n_local_groups != 1:
            return (
                f"LoRA on wo_a requires a single local o_proj group per rank (got n_local_groups={n_local_groups}, "
                f"fine-grained o_proj TP={otp_enabled}). Use TP equal to o_groups, or drop wo_a."
            )
    if getattr(source_layer, "_ascend_dsa_wo_b", False) and _safe_oproj_tp_enable():
        return "LoRA on wo_b does not support fine-grained o_proj TP. Disable fine-grained o_proj TP or drop wo_b."
    if isinstance(source_layer, _oot_types(MoERunner)):
        return get_moe_lora_unsupported_reason(getattr(source_layer, "moe_config", None), lora_config)
    return None


if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.lora.model_manager import LoRAModelManager


def finalize_mla_lora(model: nn.Module, *, pp_group: "GroupCoordinator | None") -> None:
    """Bind MLA/SFA projections and register KV-B exclusions before the first adapter load."""
    from vllm_ascend.attention.projection_binding import rebind_mla_projections
    from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention

    manager = cast("LoRAModelManager", model.lora_manager)
    # Adapter switches update the existing wrappers' weight slots in place.
    wrappers = {id(layer.base_layer): layer for layer in manager.modules.values() if hasattr(layer, "base_layer")}
    # Include absorbed KV-B layers excluded by the deployment target filter.
    # Wrapped projections carry the marker on their original base layer.
    absorbed_kv_b: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, AscendMultiHeadLatentAttention):
            rebind_mla_projections(module.mla_attn.impl, wrappers)
        if getattr(module, "_ascend_mla_absorbed_kv_b", False) is not True:
            continue
        canonical_name = name.removesuffix(".base_layer")
        absorbed_kv_b.add(canonical_name)
        # Match the pooling fallback in LoRAModelManager._get_lora_layer_weights.
        if manager.is_pooling_model:
            absorbed_kv_b.add(canonical_name.removeprefix("model."))
        absorbed_kv_b.update(manager._get_text_lora_names(canonical_name))

    if pp_group is not None:
        # Even stages without local KV-B layers must reject the same payload
        # before any stage replaces an existing adapter in place.
        per_stage: list[set[str]] = [set() for _ in range(pp_group.world_size)]
        torch.distributed.all_gather_object(per_stage, absorbed_kv_b, group=pp_group.cpu_group)
        absorbed_kv_b.update(*per_stage)
    manager.unsupported_lora_modules.update(absorbed_kv_b)


class AscendLoRAValidation(BaseLayerWithLoRA):
    """Validate selected targets before dispatch; never replace a layer itself."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        path = getattr(source_layer, "_fused_preprocess_lora_unsupported", None)
        if isinstance(path, str):
            projection = getattr(source_layer, "prefix", type(source_layer).__name__)
            children = f" (packed targets: {', '.join(packed_modules_list)})" if packed_modules_list else ""
            raise ValueError(
                f"LoRA on {projection}{children} is not supported with {path}: "
                "fused preprocessing reads the base projection weights directly. "
                "Exclude this projection from LoRA target_modules or use native preprocessing."
            )
        return False


def _apply_packed_lora(layer, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    original_shape = output.shape if output.ndim == 3 else None
    if original_shape is not None and x.ndim == 3:
        x, output = x.flatten(0, 1), output.flatten(0, 1)
    lora_output = layer.punica_wrapper.add_lora_linear(
        output,
        x,
        layer.lora_a_stacked,
        layer.lora_b_stacked,
        1.0,
        layer.output_slices,
        packed_lora_a=getattr(layer, "lora_a_packed", None),
        packed_lora_b=layer.lora_b_packed,
    )
    if not current_platform.can_update_inplace():
        output = lora_output
    return output.reshape(original_shape) if original_shape is not None else output


class _LoRASlotTrackingMixin(BaseLinearLayerWithLoRA):
    """Track populated adapter slots across single-slot, multi-slot, and sharded linear wrappers."""

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._lora_slots: set[int] = set()

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        if hasattr(self, "_lora_slots"):
            self._lora_slots.discard(index)

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        if not hasattr(self, "_lora_slots"):
            self._lora_slots = set()
        self._lora_slots.add(index)


class _PackedLoRAAWeightsMixin(_LoRASlotTrackingMixin, MergedColumnParallelLinearWithLoRA):
    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        rank = self.lora_a_stacked[0].size(2)
        self.lora_a_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            self.input_size,
            dtype=lora_config.lora_dtype,
            device=self.device,
        )
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            sum(self.output_slices),
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_a_packed[index].zero_()
        self.lora_b_packed[index].zero_()

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        rank = self.lora_a_stacked[0].size(2)
        for slice_index, slice_weight in enumerate(self.lora_a_stacked):
            packed_slice = self.lora_a_packed[index, 0].narrow(0, slice_index * rank, rank)
            packed_slice.copy_(slice_weight[index, 0], non_blocking=True)
        packed_b = self.lora_b_packed[index, 0].zero_()
        offset = 0
        for slice_index, slice_weight in enumerate(self.lora_b_stacked):
            out_size = self.output_slices[slice_index]
            block = packed_b.narrow(0, slice_index * rank, rank).narrow(1, offset, out_size)
            block.copy_(
                slice_weight[index, 0, :out_size].transpose(0, 1),
                non_blocking=True,
            )
            offset += out_size

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class AscendMergedColumnParallelLinearWithLoRA(_PackedLoRAAWeightsMixin):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        return (
            lora_config.max_loras == 1
            and type(source_layer) is maybe_get_oot_by_class(MergedColumnParallelLinear)
            and len(packed_modules_list) == 2
        )


class AscendMergedQKVParallelLinearWithLoRA(_PackedLoRAAWeightsMixin, MergedQKVParallelLinearWithLoRA):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        return (
            lora_config.max_loras == 1
            and type(source_layer) is AscendQKVParallelLinear
            and len(packed_modules_list) == 3
        )


class _TransposedLoRABMixin(_LoRASlotTrackingMixin):
    """Keep a contiguous [rank, output] B copy for the Triton expand kernel."""

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        rank = self.lora_a_stacked[0].size(2)
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            rank,
            self.output_slices[0],
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_b_packed[index].zero_()

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        self.lora_b_packed[index, 0].copy_(
            self.lora_b_stacked[0][index, 0].transpose(0, 1),
            non_blocking=True,
        )

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class _SingleLinearLoRAWrapper(_TransposedLoRABMixin):
    base_layer_cls: type[nn.Module]
    extra_base_layer_classes: tuple[type[nn.Module], ...] = ()

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        allowed = tuple(maybe_get_oot_by_class(c) for c in (cls.base_layer_cls, *cls.extra_base_layer_classes))
        return lora_config.max_loras == 1 and type(source_layer) in allowed


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        custom_op = getattr(source_layer, "custom_op", None)
        if custom_op is not None:
            from vllm_ascend.ops.linear_op import OProjRowParallelOp

            if isinstance(custom_op, OProjRowParallelOp):
                # The manager has already applied the LoRA target filter.
                # TODO: Allow this once LoRA supports O-TP communication,
                # weight sharding, and token-to-adapter mapping.
                raise ValueError(
                    "LoRA on o_proj does not support fine-grained output-projection "
                    "tensor parallelism (oproj_tensor_parallel_size > 1). "
                    "Exclude o_proj from LoRA target_modules or disable fine-grained O-TP."
                )
        return super().can_replace_layer(
            source_layer=source_layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        )


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendVariableSliceWithLoRA(MergedColumnParallelLinearVariableSliceWithLoRA):
    """Select upstream variable-slice LoRA for KDA's ordinary TP projections."""

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        # KDA's loader-only subclass derives from the core linear class, so
        # upstream's OOT class check misses it. Its inherited forward can reuse
        # the upstream TP wrapper; custom context-parallel forwards cannot.
        return (
            isinstance(source_layer, MergedColumnParallelLinear)
            and getattr(source_layer, "replicated_shard_ids", None) is not None
            and len(packed_modules_list) > 2
            and len(packed_modules_list) == len(source_layer.output_sizes)
            and type(source_layer).forward is MergedColumnParallelLinear.forward
        )


class AscendUnshardedMergedSubclassWithLoRA(MergedColumnParallelLinearWithLoRA):
    """Select upstream LoRA for the unsharded fused MLA A projection."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if MergedColumnParallelLinearWithLoRA.can_replace_layer(
            source_layer=source_layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        ):
            return False
        # MLA fused-A subclasses inherit the core class rather than its OOT
        # replacement. Only unsharded layers can reuse the upstream execution,
        # including when fully-sharded LoRA is enabled: their TP size is one.
        # Other merged subclasses may need specialized handling for tuple outputs.

        # TODO: Once our vLLM version includes the fix for https://github.com/vllm-project/vllm/issues/76798,
        # retest --lora-target-modules with #24520 and an adapter containing both weights.
        # Targeting either child should update only its slice. Targeting fused_qkv_a_proj should update both.
        return (
            isinstance(source_layer, MergedColumnParallelLinear)
            and type(source_layer).__name__ == "DeepSeekV2FusedQkvAProjLinear"
            and packed_modules_list == ["q_a_proj", "kv_a_proj_with_mqa"]
            and source_layer.tp_size == 1
        )


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear
    extra_base_layer_classes = (GateLinear,)


class AscendGateLinearWithLoRA(_LoRASlotTrackingMixin, ReplicatedLinearWithLoRA):
    """Wrap AscendGateLinear for multi-slot or fully-sharded LoRA configs."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        return _get_unsupported_lora_module_reason(source_layer, lora_config) is None and isinstance(
            source_layer, _oot_types(GateLinear)
        )


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    names = {name}
    if callable(get_text := getattr(adapter_manager, "_get_text_lora_names", None)):
        names.update(get_text(name))
    if callable(get_mm := getattr(model, "get_mm_mapping", None)):
        for mm_prefix in getattr(get_mm(), "language_model", ()) or ():
            if mm_prefix and name.startswith(prefix := f"{mm_prefix.rstrip('.')}."):
                names.add(name.removeprefix(prefix))
    return names | {key.removeprefix("model.") for key in names}


def _collect_skipped_lora_exclusions(adapter_manager) -> dict[str, str]:
    """Collect unwrapped unsupported projections and MoE prefixes with their rejection reasons."""
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return {}
    wrapped = getattr(adapter_manager, "modules", None) or {}
    lora_config = getattr(adapter_manager, "lora_config", None)
    unsupported: dict[str, str] = {}
    logged_reasons: set[str] = set()
    for name, module in model.named_modules():
        if not name or name in wrapped:
            continue
        reason = _get_unsupported_lora_module_reason(module, lora_config)
        if reason is None:
            continue
        if reason not in logged_reasons:
            logged_reasons.add(reason)
            logger.warning_once(
                "Ascend LoRA skipping wrapping unsupported module '%s' and equivalent layers: %s",
                name,
                reason,
            )
        for candidate in _expand_skipped_module_names(model, adapter_manager, name):
            unsupported.setdefault(candidate, reason)
    return unsupported


@dataclass(eq=False, repr=False)
class _AscendLoRALoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject adapters targeting skipped unsupported layers."""

    orig_load_adapter: Callable
    skipped_unsupported: dict[str, str]

    def __post_init__(self) -> None:
        self._unsupported_prefixes = tuple((f"{p}.", r) for p, r in self.skipped_unsupported.items())

    def __call__(self, lora_request):
        lora_model = self.orig_load_adapter(lora_request)
        loras = getattr(lora_model, "loras", None)
        if not isinstance(loras, dict) or not loras or not self.skipped_unsupported:
            return lora_model
        for key in loras:
            reason = self.skipped_unsupported.get(key) or next(
                (r for p_dot, r in self._unsupported_prefixes if key.startswith(p_dot)), None
            )
            if reason is not None:
                raise NotImplementedError(f"{reason} Unsupported adapter key: {key}.")
        return lora_model


def _snapshot_ep_cache(cache_obj: Any) -> tuple[list[tuple[int, Any]], set[int]]:
    items = list(cache_obj.cache.items()) if hasattr(cache_obj, "cache") else list(cache_obj.items())
    return items, set(getattr(cache_obj, "pinned_items", ()))


def _restore_ep_cache(cache_obj: Any, snap: tuple[list[tuple[int, Any]], set[int]]) -> None:
    items, pinned = snap
    cache_obj.clear()
    for key, val in items:
        cache_obj[key] = val
    if hasattr(cache_obj, "pinned_items"):
        cache_obj.pinned_items = set(pinned)


def _snapshot_ep_manager_state(adapter_manager: Any) -> tuple[Any, Any, list[int | None]]:
    return (
        _snapshot_ep_cache(adapter_manager._registered_adapters),
        _snapshot_ep_cache(adapter_manager._active_adapters),
        list(adapter_manager.lora_index_to_id),
    )


def _peek_ep_cache(cache_obj: Any, key: int) -> Any:
    return cache_obj.peek(key) if hasattr(cache_obj, "peek") else cache_obj.get(key)


def _restore_ep_slot(
    adapter_manager: Any,
    ep_moes: list[tuple[str, AscendFusedMoEWithLoRA]],
    slot_idx: int,
    prev_id: int | None,
) -> None:
    modules = getattr(adapter_manager, "modules", None) or {}
    get_mts = getattr(adapter_manager, "_get_module_to_save_weights", None)
    prev_model = _peek_ep_cache(adapter_manager._registered_adapters, prev_id) if prev_id is not None else None
    for mod_name, mod in modules.items():
        if hasattr(mod, "reset_module_to_save"):
            full_mod = get_mts(prev_model, mod_name) if (prev_model is not None and callable(get_mts)) else None
            if full_mod is None:
                mod.reset_module_to_save(slot_idx)
            else:
                mod.set_module_to_save(slot_idx, full_mod.weight, full_mod.bias)
        mod_lora = adapter_manager._get_lora_layer_weights(prev_model, mod_name) if prev_model is not None else None
        if not mod_lora:
            mod.reset_lora(slot_idx)
        else:
            mod.set_lora(slot_idx, mod_lora.lora_a, mod_lora.lora_b)
    ep_layers = getattr(prev_model, "_ascend_ep_moe_layers", None) if prev_model is not None else None
    for name, moe_mod in ep_moes:
        if ep_layers is not None and name in ep_layers:
            moe_mod._ep_lora_slots.add(slot_idx)
        else:
            moe_mod._ep_lora_slots.discard(slot_idx)


def _restore_ep_manager_state(
    adapter_manager: Any,
    ep_moes: list[tuple[str, AscendFusedMoEWithLoRA]],
    snap: tuple[Any, Any, list[int | None]],
) -> None:
    """Restore CPU/device caches, pins, LRU order, and slot buffers after a failed EP update."""
    prev_reg, prev_act, prev_slots = snap
    _restore_ep_cache(adapter_manager._registered_adapters, prev_reg)
    _restore_ep_cache(adapter_manager._active_adapters, prev_act)
    for slot_idx, prev_id in enumerate(prev_slots):
        _restore_ep_slot(adapter_manager, ep_moes, slot_idx, prev_id)
    adapter_manager.lora_index_to_id[:] = prev_slots
    if hasattr(adapter_manager, "_last_mapping"):
        adapter_manager._last_mapping = None


def _sync_ep_slot_membership(
    adapter_manager: Any,
    ep_moes: list[tuple[str, AscendFusedMoEWithLoRA]],
    lora_id: int,
) -> None:
    if lora_id in adapter_manager.lora_index_to_id:
        slot = adapter_manager.lora_index_to_id.index(lora_id)
        ep_layers = getattr(
            _peek_ep_cache(adapter_manager._registered_adapters, lora_id), "_ascend_ep_moe_layers", None
        )
        if ep_layers is not None:
            for name, moe_mod in ep_moes:
                (moe_mod._ep_lora_slots.add if name in ep_layers else moe_mod._ep_lora_slots.discard)(slot)


def _install_ep_moe_lora_hooks(lora_manager: Any, adapter_manager: Any) -> None:
    """Install lightweight EP hooks for synchronized validation/merge, transactional eviction, and slot ordering."""
    if getattr(lora_manager, "_ascend_ep_lora_hooks_installed", False) or getattr(
        adapter_manager, "_ascend_ep_lora_hooks_installed", False
    ):
        return
    ep_moes = [
        (n, m)
        for n, m in (getattr(adapter_manager, "modules", None) or {}).items()
        if isinstance(m, AscendFusedMoEWithLoRA) and m.use_ep
    ]
    if not ep_moes:
        return
    lora_manager._ascend_ep_lora_hooks_installed = True
    adapter_manager._ascend_ep_lora_hooks_installed = True
    device = getattr(lora_manager, "device", None)
    orig_validate = getattr(adapter_manager, "_validate_moe_lora_format", None)
    orig_merge = getattr(adapter_manager, "_create_merged_loras_inplace", None)
    in_worker_add = False

    def _probe_direct_add_slot(lora_model: Any) -> None:
        slots = getattr(adapter_manager, "lora_index_to_id", None)
        modules = getattr(adapter_manager, "modules", None) or {}
        if not slots or not modules:
            return
        prev_slot0 = slots[0]
        get_mts = getattr(adapter_manager, "_get_module_to_save_weights", None)
        try:
            for mod_name, mod in modules.items():
                if hasattr(mod, "set_module_to_save") and callable(get_mts):
                    if (full_mod := get_mts(lora_model, mod_name)) is not None:
                        mod.set_module_to_save(0, full_mod.weight, full_mod.bias)
                if mod_lora := adapter_manager._get_lora_layer_weights(lora_model, mod_name):
                    mod.set_lora(0, mod_lora.lora_a, mod_lora.lora_b)
        finally:
            _restore_ep_slot(adapter_manager, ep_moes, 0, prev_slot0)

    def _prepare_ep_lora_model(lora_model: Any) -> None:
        if getattr(lora_model, "_ascend_ep_prepared", False):
            return
        local_err: Exception | None = None
        try:
            if callable(orig_validate):
                orig_validate(lora_model)
            if getattr(lora_model, "loras", None):
                if callable(orig_merge):
                    orig_merge(lora_model)
            elif modules_to_save := getattr(lora_model, "modules_to_save", None):
                from vllm.utils.platform_utils import is_pin_memory_available

                if is_pin_memory_available():
                    for full_mod in modules_to_save.values():
                        full_mod.pin_memory()
            if not in_worker_add:
                _probe_direct_add_slot(lora_model)
        except Exception as err:
            local_err = err
        flags = sync_ep_flags(
            [
                int(local_err is not None),
                *(
                    0
                    if local_err is not None
                    else int(adapter_manager._get_lora_layer_weights(lora_model, n) is not None)
                    for n, _ in ep_moes
                ),
            ],
            device=device,
        )
        if flags[0]:
            if local_err is not None:
                raise local_err
            raise RuntimeError("Peer EP rank failed while validating or merging LoRA adapter; cache unchanged.")
        lora_model._ascend_ep_moe_layers = {n for (n, _), f in zip(ep_moes, flags[1:], strict=True) if f}
        lora_model._ascend_ep_prepared = True

    if callable(orig_validate):
        adapter_manager._validate_moe_lora_format = lambda _m: None
    if callable(orig_merge):
        adapter_manager._create_merged_loras_inplace = _prepare_ep_lora_model

    if callable(orig_load := getattr(lora_manager, "_load_adapter", None)):

        def _load_adapter(lora_request, *args, **kwargs):
            try:
                lora_model = orig_load(lora_request, *args, **kwargs)
            except Exception:
                sync_ep_flags([1, *([0] * len(ep_moes))], device=device)
                raise
            _prepare_ep_lora_model(lora_model)
            return lora_model

        lora_manager._load_adapter = _load_adapter

    if callable(orig_activate := getattr(adapter_manager, "activate_adapter", None)):

        def _activate_adapter(lora_id: int) -> bool:
            if in_worker_add or lora_id in getattr(adapter_manager, "_active_adapters", ()):
                activated = orig_activate(lora_id)
                if activated:
                    _sync_ep_slot_membership(adapter_manager, ep_moes, lora_id)
                return activated
            snap = _snapshot_ep_manager_state(adapter_manager)
            local_err: Exception | None = None
            activated = False
            try:
                activated = orig_activate(lora_id)
            except Exception as err:
                local_err = err
            if sync_ep_flags([int(local_err is not None)], device=device)[0]:
                _restore_ep_manager_state(adapter_manager, ep_moes, snap)
                if local_err is not None:
                    raise local_err
                raise RuntimeError(f"Peer EP rank failed while activating LoRA adapter {lora_id}.")
            if activated:
                _sync_ep_slot_membership(adapter_manager, ep_moes, lora_id)
            return activated

        adapter_manager.activate_adapter = _activate_adapter

    if callable(orig_worker_add := getattr(lora_manager, "add_adapter", None)):

        def _is_active_ep_adapter_hit(lora_request: Any) -> bool:
            if getattr(lora_request, "load_inplace", False):
                return False
            lora_id = getattr(lora_request, "lora_int_id", getattr(lora_request, "adapter_id", None))
            return (
                lora_id is not None
                and lora_id in getattr(adapter_manager, "_registered_adapters", ())
                and lora_id in getattr(adapter_manager, "_active_adapters", ())
            )

        def _add_adapter(lora_request, *args, **kwargs) -> bool:
            nonlocal in_worker_add
            if not args and not kwargs and _is_active_ep_adapter_hit(lora_request):
                in_worker_add = True
                try:
                    return orig_worker_add(lora_request)
                finally:
                    in_worker_add = False
            snap = _snapshot_ep_manager_state(adapter_manager)
            local_err: Exception | None = None
            loaded = False
            in_worker_add = True
            try:
                loaded = orig_worker_add(lora_request, *args, **kwargs)
            except Exception as err:
                local_err = err
            finally:
                in_worker_add = False
            if sync_ep_flags([int(local_err is not None)], device=device)[0]:
                _restore_ep_manager_state(adapter_manager, ep_moes, snap)
                if local_err is not None:
                    raise local_err
                lora_id = getattr(lora_request, "lora_int_id", getattr(lora_request, "adapter_id", None))
                raise RuntimeError(f"Peer EP rank failed while adding LoRA adapter {lora_id}; cache unchanged.")
            return loaded

        lora_manager.add_adapter = _add_adapter

    if callable(orig_apply := getattr(lora_manager, "_apply_adapters", None)):
        lora_manager._apply_adapters = lambda reqs: orig_apply(
            sorted((r for r in reqs if r), key=lambda r: getattr(r, "lora_int_id", getattr(r, "adapter_id", 0)))
        )


def _rebind_aliased_moe_gates(model: nn.Module, base_to_wrapped: dict[int, BaseLayerWithLoRA]) -> None:
    """Re-bind MoERunner.gate aliases when the owning MoE module's gate was wrapped for LoRA."""
    moe_types = _oot_types(MoERunner)
    for module in model.modules():
        target = module.base_layer if isinstance(module, AscendFusedMoEWithLoRA) else module
        if not isinstance(target, moe_types):
            continue
        gate = getattr(target, "gate", None)
        wrapped_gate = base_to_wrapped.get(id(gate))
        if wrapped_gate is not None:
            target.gate = wrapped_gate
            if getattr(target, "_gate", None) is gate:
                target._gate = wrapped_gate


def prepare_model_for_lora(model: nn.Module) -> None:
    """Attach Ascend model-specific LoRA metadata and topology tags before wrapping."""
    configure_deepseek_v41_lora_model(model)
    tag_dsa_lora_constraints(model)


def install_dp_moe_lora_load_guard(lora_manager) -> None:
    """Install Ascend LoRA load guards, aliased MoE/DSA rebinding, and EP load sync."""
    adapter_manager = getattr(lora_manager, "_adapter_manager", None)
    if adapter_manager is None:
        return
    model, wrapped = getattr(adapter_manager, "model", None), getattr(adapter_manager, "modules", None) or {}
    if model is not None and wrapped and callable(getattr(model, "modules", None)):
        base_to_wrapped = {
            id(w.base_layer): w
            for w in wrapped.values()
            if isinstance(w, BaseLayerWithLoRA) and hasattr(w, "base_layer")
        }
        if base_to_wrapped:
            _rebind_aliased_moe_gates(model, base_to_wrapped)
            rebind_dsa_projection_layers(adapter_manager, base_to_wrapped=base_to_wrapped)
    orig_load = getattr(lora_manager, "_load_adapter", None)
    if callable(orig_load) and not isinstance(orig_load, _AscendLoRALoadGuard):
        if unsupported := _collect_skipped_lora_exclusions(adapter_manager):
            lora_manager._load_adapter = _AscendLoRALoadGuard(orig_load, unsupported)
    _install_ep_moe_lora_hooks(lora_manager, adapter_manager)


def _guard_upstream_lora_class(cls: object) -> object:
    """Wrap upstream linear LoRA classes so unsupported projections stay unwrapped."""
    if (
        not isinstance(cls, type)
        or not issubclass(cls, BaseLinearLayerWithLoRA)
        or not cls.__module__.startswith("vllm.")
        or getattr(cls, "_ascend_unsupported_lora_guarded", False)
    ):
        return cls

    @classmethod  # type: ignore[misc]
    def can_replace_layer(
        sub_cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
        **kwargs,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        parent: Any = super(guarded_cls, sub_cls)  # type: ignore[arg-type]
        return bool(
            parent.can_replace_layer(
                source_layer=source_layer,
                lora_config=lora_config,
                packed_modules_list=packed_modules_list,
                model_config=model_config,
                **kwargs,
            )
        )

    bases = (_LoRASlotTrackingMixin, cls) if not issubclass(cls, _LoRASlotTrackingMixin) else (cls,)
    guarded_cls = type(
        f"_AscendGuarded{cls.__name__}",
        bases,
        {"__module__": __name__, "_ascend_unsupported_lora_guarded": True, "can_replace_layer": can_replace_layer},
    )
    return guarded_cls


def refresh_all_lora_classes():
    ascend_classes = (
        AscendLoRAValidation,
        AscendVariableSliceWithLoRA,
        AscendUnshardedMergedSubclassWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendReplicatedLinearWithLoRA,
        AscendGateLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )
    # Exclude GPU FusedMoE wrappers and guard upstream linear fallbacks.
    seen: set[object] = {*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA}
    existing = []
    for cls in vllm.lora.utils._all_lora_classes:
        mapped = _guard_upstream_lora_class(cls) if cls not in seen else cls
        if mapped not in seen:
            seen.add(mapped)
            existing.append(mapped)
    vllm.lora.utils._all_lora_classes = (*ascend_classes, *existing)


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Keep validation first and deduplicate vLLM's ordered wrapper dispatch."""
    existing = vllm.lora.utils._all_lora_classes
    # from_layer stops at the first match, including model-specific selectors.
    vllm.lora.utils._all_lora_classes = tuple(dict.fromkeys((AscendLoRAValidation, *wrappers, *existing)))
