from typing import TYPE_CHECKING, cast

import torch
import vllm.config
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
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
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    _has_nonzero_lora_weights,
    routed_moe_lora_unsupported_reason,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.lora.model_manager import LoRAModelManager


_ROUTED_GUARD_REASON_TAG = "__ascend_routed_moe_reason__:"
_ROUTED_GUARD_NAME_TAG = "__ascend_routed_moe_name__:"
_ROUTED_GUARD_PREFIX_TAG = "__ascend_routed_moe_pfx__:"


def _collect_routed_moe_lora_guard(
    model: nn.Module, manager: "LoRAModelManager", expand_names
) -> tuple[str | None, set[str], set[str]]:
    from vllm.model_executor.layers.fused_moe.layer import MoERunner

    routed_names: set[str] = set()
    routed_prefixes: set[str] = set()
    routed_reason: str | None = None
    packed_map = getattr(manager, "packed_modules_mapping", None) or getattr(model, "packed_modules_mapping", {})
    wrapped_bases = {id(layer.base_layer) for layer in manager.modules.values() if hasattr(layer, "base_layer")}
    candidates: list[tuple[str, nn.Module]] = [
        (mod_name, layer) for mod_name, layer in manager.modules.items() if isinstance(layer, AscendFusedMoEWithLoRA)
    ]
    candidates.extend(
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, MoERunner) and not name.endswith(".base_layer") and id(mod) not in wrapped_bases
    )
    for mod_name, layer in candidates:
        reason = routed_moe_lora_unsupported_reason(layer, getattr(manager, "lora_config", None))
        if reason is None:
            continue
        routed_reason = reason
        base_names = expand_names(mod_name)
        routed_names.update(base_names, expand_names(f"{mod_name}.base_layer"))
        routed_prefixes.update(f"{n}." for n in base_names)
        for child in manager.packed_modules.get(mod_name, ()):
            routed_names.update(expand_names(child))
        mod_parent, _, mod_leaf = mod_name.rpartition(".")
        for child in packed_map.get(mod_leaf, ()):
            if not child.startswith(f"{mod_leaf}."):
                routed_names.update(expand_names(f"{mod_parent}.{child}" if mod_parent else child))
    return routed_reason, routed_names, routed_prefixes


def _install_routed_moe_lora_guard(
    manager: "LoRAModelManager",
    routed_reason: str | None,
    routed_names: set[str],
    routed_prefixes: set[str],
) -> None:
    if routed_reason is None:
        return
    # Keep remote EP expert keys visible so every rank rejects the same payload during _load_adapter.
    manager.moe_ep_load_spec = None
    prefix_tuple = tuple(sorted(routed_prefixes))
    in_add_adapter = 0

    def _check_routed(lora, *, allow_zero: bool) -> None:
        for key, weights in getattr(lora, "loras", {}).items():
            is_routed = (
                key in routed_names or key.startswith(prefix_tuple) or ".experts." in key or key.endswith(".experts")
            )
            if (
                is_routed
                and "_shared_experts" not in key
                and ".shared_expert" not in key
                and not key.endswith((".gate", ".shared_expert_gate"))
                and (
                    not allow_zero
                    or _has_nonzero_lora_weights(getattr(weights, "lora_a", None))
                    or _has_nonzero_lora_weights(getattr(weights, "lora_b", None))
                )
            ):
                raise ValueError(routed_reason)

    orig_validate = getattr(manager, "_validate_moe_lora_format", None)
    if orig_validate is not None:

        def _checked_validate_moe(lora) -> None:
            # Real checkpoint loads invoke _validate_moe_lora_format outside _add_adapter
            # (rejecting even all-zero expert tensors before any in-place removal or LRU eviction),
            # whereas add_dummy_lora() invokes _add_adapter directly with zero warmup tensors.
            _check_routed(lora, allow_zero=in_add_adapter > 0)
            orig_validate(lora)

        manager._validate_moe_lora_format = _checked_validate_moe  # type: ignore[method-assign]
    orig_add = manager._add_adapter

    def _checked_routed_add(lora):
        nonlocal in_add_adapter
        _check_routed(lora, allow_zero=True)
        in_add_adapter += 1
        try:
            return orig_add(lora)
        finally:
            in_add_adapter -= 1

    manager._add_adapter = _checked_routed_add  # type: ignore[method-assign]


def finalize_mla_lora(model: nn.Module, *, pp_group: "GroupCoordinator | None") -> None:
    """Bind MLA/SFA projections and register unwrapped/KV-B exclusions before the first adapter load."""
    from vllm.model_executor.layers.fused_moe.layer import MoERunner

    from vllm_ascend.attention.projection_binding import rebind_mla_projections
    from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention

    manager = cast("LoRAModelManager", model.lora_manager)
    # Adapter switches update the existing wrappers' weight slots in place.
    wrappers = {id(layer.base_layer): layer for layer in manager.modules.values() if hasattr(layer, "base_layer")}
    skip_prefixes = tuple(getattr(model, "lora_skip_prefixes", None) or ())
    disabled_embeddings = getattr(manager, "disabled_embedding_modules", ())
    # Include absorbed KV-B layers and matched projections (plus their packed
    # children, e.g. 3-slice Qwen4Exp HC under --fully-sharded-loras) that
    # remain unwrapped under implicit targeting.
    unsupported: set[str] = set()

    def _expand_names(full_name: str) -> set[str]:
        names = {full_name}
        # Match the pooling fallback in LoRAModelManager._get_lora_layer_weights.
        if manager.is_pooling_model:
            names.add(full_name.removeprefix("model."))
        names.update(manager._get_text_lora_names(full_name))
        return names

    for name, module in model.named_modules():
        if isinstance(module, AscendMultiHeadLatentAttention):
            rebind_mla_projections(module.mla_attn.impl, wrappers)
        if getattr(module, "_ascend_mla_absorbed_kv_b", False) is True:
            unsupported.update(_expand_names(name.removesuffix(".base_layer")))
            continue
        if (
            manager.lora_config.target_modules is None
            and not name.endswith(".base_layer")
            and not isinstance(module, (BaseLayerWithLoRA, MoERunner))
            and id(module) not in wrappers
            and name not in manager.modules
            and name.rsplit(".", 1)[-1] not in disabled_embeddings
            and not (skip_prefixes and any(name.startswith(p) or f".{p}" in name for p in skip_prefixes))
            and not (manager._is_non_gated_moe and name.endswith("mixer.gate"))
            and vllm.lora.utils.is_supported_lora_module(name, module, manager.supported_lora_modules)
            and manager._get_punica_wrapper(name) is not None
        ):
            unsupported.update(_expand_names(name))
            parent_prefix, _, leaf = name.rpartition(".")
            replacements = getattr(module, "lora_packed_modules", None) or manager.packed_modules_mapping.get(leaf, ())
            for child in replacements:
                unsupported.update(_expand_names(f"{parent_prefix}.{child}" if parent_prefix else child))

    routed_reason, routed_names, routed_prefixes = _collect_routed_moe_lora_guard(model, manager, _expand_names)
    if pp_group is not None:
        # Even stages without local unsupported layers or routed-expert wrappers
        # must reject the same payload before replacing an existing adapter in place.
        wire_set = set(unsupported)
        if routed_reason is not None:
            wire_set.add(f"{_ROUTED_GUARD_REASON_TAG}{routed_reason}")
            wire_set.update(f"{_ROUTED_GUARD_NAME_TAG}{n}" for n in routed_names)
            wire_set.update(f"{_ROUTED_GUARD_PREFIX_TAG}{p}" for p in routed_prefixes)
        per_stage: list[set[str]] = [set() for _ in range(pp_group.world_size)]
        torch.distributed.all_gather_object(per_stage, wire_set, group=pp_group.cpu_group)
        for stage_entries in per_stage:
            for entry in stage_entries:
                if entry.startswith(_ROUTED_GUARD_REASON_TAG):
                    if routed_reason is None:
                        routed_reason = entry.removeprefix(_ROUTED_GUARD_REASON_TAG)
                elif entry.startswith(_ROUTED_GUARD_NAME_TAG):
                    routed_names.add(entry.removeprefix(_ROUTED_GUARD_NAME_TAG))
                elif entry.startswith(_ROUTED_GUARD_PREFIX_TAG):
                    routed_prefixes.add(entry.removeprefix(_ROUTED_GUARD_PREFIX_TAG))
                else:
                    unsupported.add(entry)
    manager.unsupported_lora_modules.update(unsupported)

    orig_add_adapter = manager._add_adapter

    def _checked_add_adapter(lora):
        bad = sorted(k for k in getattr(lora, "loras", ()) if k in manager.unsupported_lora_modules)
        if bad:
            raise ValueError(f"Unsupported LoRA target modules for current configuration: {bad}")
        return orig_add_adapter(lora)

    manager._add_adapter = _checked_add_adapter  # type: ignore[method-assign]
    _install_routed_moe_lora_guard(manager, routed_reason, routed_names, routed_prefixes)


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


class _PackedLoRAAWeightsMixin(MergedColumnParallelLinearWithLoRA):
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
        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        return (
            lora_config.max_loras == 1
            and type(source_layer) is AscendQKVParallelLinear
            and len(packed_modules_list) == 3
        )


class _TransposedLoRABMixin(BaseLinearLayerWithLoRA):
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

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        return lora_config.max_loras == 1 and type(source_layer) is maybe_get_oot_by_class(cls.base_layer_cls)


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


class AscendGateLinearWithLoRA(ReplicatedLinearWithLoRA):
    """Wrap AscendGateLinear (a GateLinear subclass) via ReplicatedLinearWithLoRA."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if not isinstance(source_layer, GateLinear):
            return False
        vllm_config = vllm.config.get_current_vllm_config_or_none()
        if vllm_config is not None:
            parallel = vllm_config.parallel_config
            if parallel.tensor_parallel_size > 1 and parallel.use_sequence_parallel_moe:
                # SP MoE routers receive TP-local token shards and require TP-shard-aware Punica mapping.
                return bool(getattr(source_layer, "_ascend_sp_lora_mapped", False))
        return True


def refresh_all_lora_classes():
    register_lora_wrappers(
        AscendVariableSliceWithLoRA,
        AscendUnshardedMergedSubclassWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendGateLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Keep validation first and deduplicate vLLM's ordered wrapper dispatch."""
    existing = vllm.lora.utils._all_lora_classes
    # from_layer stops at the first match, including model-specific selectors.
    vllm.lora.utils._all_lora_classes = tuple(dict.fromkeys((AscendLoRAValidation, *wrappers, *existing)))
