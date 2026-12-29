from typing import TYPE_CHECKING, cast

import torch
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearVariableSliceWithLoRA
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.lora.model_manager import LoRAModelManager


def _remove_excluded_lora_modules(model: nn.Module, manager: "LoRAModelManager") -> None:
    """Reject adapters for projections that consume base weights outside the LoRA forward path."""
    excluded = getattr(model, "excluded_lora_module_suffixes", ())
    if not excluded:
        return

    # Each pipeline stage validates the full checkpoint, even for projections on other stages.
    manager.supported_lora_modules = [suffix for suffix in manager.supported_lora_modules if suffix not in excluded]
    # vLLM registers only the canonical path but replaces every alias of a shared projection.
    for name, layer in model.named_modules(remove_duplicate=False):
        if isinstance(layer, BaseLayerWithLoRA) and name.rsplit(".", 1)[-1] in excluded:
            vllm.lora.utils.replace_submodule(model, name, layer.base_layer)
            manager.modules.pop(name, None)


def finalize_mla_lora(model: nn.Module, *, pp_group: "GroupCoordinator | None") -> None:
    """Bind MLA/SFA projections and register unsupported adapter paths before the first load."""
    from vllm_ascend.attention.projection_binding import rebind_mla_projections
    from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention

    manager = cast("LoRAModelManager", model.lora_manager)
    _remove_excluded_lora_modules(model, manager)

    # Adapter switches update the existing wrappers' weight slots in place.
    wrappers = {id(layer.base_layer): layer for layer in manager.modules.values() if hasattr(layer, "base_layer")}
    excluded_packed_modules = (
        getattr(model, "unsupported_fully_sharded_lora_modules", ()) if manager.lora_config.fully_sharded_loras else ()
    )
    unsupported_lora_module_names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, AscendMultiHeadLatentAttention):
            rebind_mla_projections(module.mla_attn.impl, wrappers)
        # Wrapped KV-B projections carry the marker on their original base layer.
        if getattr(module, "_ascend_mla_absorbed_kv_b", False) is True:
            unsupported_lora_module_names.add(name.removesuffix(".base_layer"))
        # Auto-discovery skips unsupported packed projections. Reject their checkpoint
        # paths, not bare suffixes shared with other layers (e.g. MLA q_proj).
        if excluded_packed_modules:
            prefix, _, suffix = name.rpartition(".")
            if suffix in excluded_packed_modules:
                unsupported_lora_module_names.update(
                    f"{prefix}.{child}" for child in manager.packed_modules_mapping[suffix]
                )

    # Match the fallback names in LoRAModelManager._get_lora_layer_weights.
    for path in tuple(unsupported_lora_module_names):
        if manager.is_pooling_model:
            unsupported_lora_module_names.add(path.removeprefix("model."))
        unsupported_lora_module_names.update(manager._get_text_lora_names(path))

    if pp_group is not None:
        # Even stages without local exclusions must reject the same payload
        # before any stage replaces an existing adapter in place.
        per_stage: list[set[str]] = [set() for _ in range(pp_group.world_size)]
        torch.distributed.all_gather_object(per_stage, unsupported_lora_module_names, group=pp_group.cpu_group)
        unsupported_lora_module_names.update(*per_stage)
    manager.unsupported_lora_modules.update(unsupported_lora_module_names)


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


def refresh_all_lora_classes():
    register_lora_wrappers(
        AscendVariableSliceWithLoRA,
        AscendUnshardedMergedSubclassWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Keep validation first and deduplicate vLLM's ordered wrapper dispatch."""
    existing = vllm.lora.utils._all_lora_classes
    # from_layer stops at the first match, including model-specific selectors.
    vllm.lora.utils._all_lora_classes = tuple(dict.fromkeys((AscendLoRAValidation, *wrappers, *existing)))
