from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import vllm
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
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    assert_moe_lora_dp1_supported,
)
from vllm_ascend.utils import oproj_tp_enable


def _safe_oproj_tp_enable() -> bool:
    """Return whether fine-grained o_proj TP is enabled, defaulting False if uninitialized."""
    try:
        return bool(oproj_tp_enable())
    except RuntimeError:
        return False


def _get_unsupported_lora_module_reason(
    source_layer: nn.Module,
    lora_config: LoRAConfig | None,
) -> str | None:
    """Return an explicit error reason when a linear projection must stay unwrapped."""
    explicit_reason = getattr(source_layer, "_ascend_lora_unsupported_reason", None)
    if explicit_reason:
        return str(explicit_reason)

    n_local_groups = getattr(source_layer, "_ascend_dsa_n_local_groups", None)
    if n_local_groups is not None:
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            return (
                "LoRA on wo_a does not support --fully-sharded-loras. "
                "Disable --fully-sharded-loras or drop wo_a from the adapter."
            )
        otp_enabled = _safe_oproj_tp_enable()
        if otp_enabled or n_local_groups != 1:
            return (
                "LoRA on wo_a requires a single local o_proj group per rank "
                f"(got n_local_groups={n_local_groups}, fine-grained o_proj TP={otp_enabled}). "
                "Use TP equal to o_groups, or drop wo_a from the adapter."
            )
    return None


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
    _ascend_unsupported_lora_guarded = True

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._lora_slots: set[int] = set()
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
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is not None:
            lora_slots.discard(index)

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
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is None:
            self._lora_slots = {index}
        else:
            lora_slots.add(index)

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


class _TransposedLoRABMixin(BaseLinearLayerWithLoRA):
    """Keep a contiguous [rank, output] B copy for the Triton expand kernel."""

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._lora_slots: set[int] = set()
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
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is not None:
            lora_slots.discard(index)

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
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is None:
            self._lora_slots = {index}
        else:
            lora_slots.add(index)

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class _SingleLinearLoRAWrapper(_TransposedLoRABMixin):
    _ascend_unsupported_lora_guarded = True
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
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        return lora_config.max_loras == 1 and type(source_layer) is maybe_get_oot_by_class(cls.base_layer_cls)


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    names = {name}
    get_text_names = getattr(adapter_manager, "_get_text_lora_names", None)
    if callable(get_text_names):
        names.update(get_text_names(name))
    # Upstream expands only the first language-model prefix.
    get_mm_mapping = getattr(model, "get_mm_mapping", None)
    if callable(get_mm_mapping):
        for mm_prefix in getattr(get_mm_mapping(), "language_model", ()) or ():
            prefix = f"{mm_prefix.rstrip('.')}." if mm_prefix else ""
            if prefix and name.startswith(prefix):
                names.add(name.removeprefix(prefix))
    return names | {key.removeprefix("model.") for key in names}


def _collect_skipped_dp_moe_prefixes(adapter_manager) -> tuple[int, tuple[str, ...]]:
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return 1, ()
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    moe_cls = maybe_get_oot_by_class(MoERunner)
    moe_types = (MoERunner,) if moe_cls is MoERunner else (MoERunner, moe_cls)

    max_dp_size = 1
    prefixes: set[str] = set()
    for name, module in model.named_modules():
        if not name or not isinstance(module, moe_types) or name in wrapped_modules:
            continue
        dp_size = getattr(getattr(module, "moe_config", None), "dp_size", 1)
        if dp_size <= 1:
            continue
        max_dp_size = max(max_dp_size, dp_size)
        prefixes.update(_expand_skipped_module_names(model, adapter_manager, name))
    return max_dp_size, tuple(sorted(prefixes))


def validate_dp_moe_lora_adapter(
    adapter_manager,
    lora_model,
    *,
    skipped_dp_info: tuple[int, tuple[str, ...]] | None = None,
) -> None:
    """Reject adapters targeting MoE expert layers skipped under DP > 1."""
    dp_size, prefixes = (
        skipped_dp_info if skipped_dp_info is not None else _collect_skipped_dp_moe_prefixes(adapter_manager)
    )
    if dp_size <= 1 or not prefixes:
        return
    loras = getattr(lora_model, "loras", None)
    if not isinstance(loras, dict) or not loras:
        return
    dot_prefixes = tuple(f"{prefix}." for prefix in prefixes)
    prefix_set = set(prefixes)
    matched = sorted(key for key in loras if key in prefix_set or key.startswith(dot_prefixes))
    if matched:
        assert_moe_lora_dp1_supported(dp_size, matched_keys=matched)


def _collect_skipped_unsupported_lora_modules(adapter_manager) -> dict[str, str]:
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return {}
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    lora_config = getattr(adapter_manager, "lora_config", None)

    prefix_reasons: dict[str, str] = {}
    logged_reasons: set[str] = set()
    for name, module in model.named_modules():
        if not name or name in wrapped_modules:
            continue
        reason = _get_unsupported_lora_module_reason(module, lora_config)
        if reason is None:
            continue
        if reason not in logged_reasons:
            logged_reasons.add(reason)
            logger.warning_once(
                "Ascend LoRA skipping wrapping unsupported projection '%s' and equivalent layers: %s",
                name,
                reason,
            )
        for candidate in _expand_skipped_module_names(model, adapter_manager, name):
            prefix_reasons.setdefault(candidate, reason)
    return prefix_reasons


def validate_unsupported_lora_adapter(
    adapter_manager,
    lora_model,
    *,
    skipped_unsupported_modules: dict[str, str] | None = None,
) -> None:
    """Reject adapters targeting unwrapped unsupported projections before cache write."""
    prefix_reasons = (
        skipped_unsupported_modules
        if skipped_unsupported_modules is not None
        else _collect_skipped_unsupported_lora_modules(adapter_manager)
    )
    if not prefix_reasons:
        return
    loras = getattr(lora_model, "loras", None)
    if not isinstance(loras, dict) or not loras:
        return
    ordered_prefixes = sorted(prefix_reasons)
    matched_by_reason: dict[str, list[str]] = {}
    for key in sorted(loras):
        reason = prefix_reasons.get(key)
        if reason is None:
            reason = next((prefix_reasons[p] for p in ordered_prefixes if key.startswith(f"{p}.")), None)
        if reason is not None:
            matched_by_reason.setdefault(reason, []).append(key)
    if matched_by_reason:
        # Sorted keys make the first inserted reason the first diagnostic.
        first_reason, matched_keys = next(iter(matched_by_reason.items()))
        raise NotImplementedError(f"{first_reason} Matched adapter key(s): {matched_keys[:3]}.")


@dataclass(eq=False, repr=False)
class _DPMoELoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject DP > 1 MoE and unsupported projection adapters."""

    orig_load_adapter: Callable
    adapter_manager: Any
    skipped_dp_info: tuple[int, tuple[str, ...]]
    skipped_unsupported_modules: dict[str, str] | None = None

    def __call__(self, lora_request):
        lora_model = self.orig_load_adapter(lora_request)
        validate_dp_moe_lora_adapter(
            self.adapter_manager,
            lora_model,
            skipped_dp_info=self.skipped_dp_info,
        )
        validate_unsupported_lora_adapter(
            self.adapter_manager,
            lora_model,
            skipped_unsupported_modules=self.skipped_unsupported_modules,
        )
        return lora_model


def install_dp_moe_lora_load_guard(lora_manager) -> None:
    """Guard _load_adapter when MoE experts or unsupported projections were left unwrapped."""
    adapter_manager = getattr(lora_manager, "_adapter_manager", None)
    orig_load_adapter = getattr(lora_manager, "_load_adapter", None)
    if adapter_manager is None or not callable(orig_load_adapter) or isinstance(orig_load_adapter, _DPMoELoadGuard):
        return
    dp_size, prefixes = _collect_skipped_dp_moe_prefixes(adapter_manager)
    skipped_unsupported_modules = _collect_skipped_unsupported_lora_modules(adapter_manager)
    if (dp_size <= 1 or not prefixes) and not skipped_unsupported_modules:
        return
    lora_manager._load_adapter = _DPMoELoadGuard(
        orig_load_adapter,
        adapter_manager,
        (dp_size, prefixes),
        skipped_unsupported_modules=skipped_unsupported_modules,
    )


def _guard_upstream_lora_class(cls: object) -> object:
    """Wrap upstream linear LoRA classes so unsupported projections stay unwrapped."""
    if not isinstance(cls, type) or not issubclass(cls, BaseLinearLayerWithLoRA):
        return cls
    if cls.__module__.startswith("vllm_ascend."):
        return cls
    if getattr(cls, "_ascend_unsupported_lora_guarded", False):
        return cls

    def can_replace_layer(
        sub_cls: type[BaseLinearLayerWithLoRA],
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
        **kwargs,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        # Delegate descriptor binding to Python, including the actual subclass.
        return bool(
            super(guarded_cls, sub_cls).can_replace_layer(  # type: ignore[arg-type]
                source_layer=source_layer,
                lora_config=lora_config,
                packed_modules_list=packed_modules_list,
                model_config=model_config,
                **kwargs,
            )
        )

    guarded_cls = type(
        f"_AscendGuarded{cls.__name__}",
        (cls,),
        {
            "__module__": __name__,
            "_ascend_unsupported_lora_guarded": True,
            "can_replace_layer": classmethod(can_replace_layer),
        },
    )
    return guarded_cls


def refresh_all_lora_classes():
    ascend_classes = (
        AscendReplicatedLinearWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )
    # Exclude GPU FusedMoE wrappers so skipping MoE wrapping on DP > 1 never falls back to GPU classes,
    # and wrap upstream linear fallback wrappers with guards for unsupported projections.
    excluded_classes = (*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA)
    existing_classes: list[object] = []
    seen: set[object] = set(excluded_classes)
    for cls in vllm.lora.utils._all_lora_classes:
        if cls in seen:
            continue
        mapped = _guard_upstream_lora_class(cls)
        if mapped in seen:
            continue
        seen.add(mapped)
        existing_classes.append(mapped)
    vllm.lora.utils._all_lora_classes = (
        *ascend_classes,
        *existing_classes,
    )


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Prepend wrappers to vLLM's ordered dispatch during model or Punica setup."""
    existing = vllm.lora.utils._all_lora_classes
    vllm.lora.utils._all_lora_classes = (*wrappers, *(cls for cls in existing if cls not in wrappers))
