import torch
import vllm
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.layers import (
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


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    candidates = {name, name.removeprefix("model.")}
    get_text_names = getattr(adapter_manager, "_get_text_lora_names", None)
    if callable(get_text_names):
        for text_name in get_text_names(name):
            candidates.add(text_name)
            candidates.add(text_name.removeprefix("model."))
    get_mm_mapping = getattr(model, "get_mm_mapping", None)
    if callable(get_mm_mapping):
        mm_mapping = get_mm_mapping()
        for mm_prefix in getattr(mm_mapping, "language_model", ()) or ():
            normalized_prefix = f"{mm_prefix.rstrip('.')}." if mm_prefix else ""
            if normalized_prefix and name.startswith(normalized_prefix):
                stripped = name[len(normalized_prefix) :]
                candidates.add(stripped)
                candidates.add(stripped.removeprefix("model."))
    return candidates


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
        moe_config = getattr(module, "moe_config", None)
        dp_size = getattr(moe_config, "dp_size", 1) if moe_config is not None else 1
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


class _DPMoELoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject DP > 1 MoE expert adapters."""

    def __init__(self, orig_load_adapter, adapter_manager, skipped_dp_info: tuple[int, tuple[str, ...]]) -> None:
        self._orig_load_adapter = orig_load_adapter
        self._adapter_manager = adapter_manager
        self._skipped_dp_info = skipped_dp_info

    def __call__(self, lora_request):
        lora_model = self._orig_load_adapter(lora_request)
        validate_dp_moe_lora_adapter(
            self._adapter_manager,
            lora_model,
            skipped_dp_info=self._skipped_dp_info,
        )
        return lora_model


def install_dp_moe_lora_load_guard(lora_manager) -> None:
    """Guard _load_adapter when MoE expert wrapping was skipped under DP > 1."""
    adapter_manager = getattr(lora_manager, "_adapter_manager", None)
    orig_load_adapter = getattr(lora_manager, "_load_adapter", None)
    if adapter_manager is None or not callable(orig_load_adapter) or isinstance(orig_load_adapter, _DPMoELoadGuard):
        return
    dp_size, prefixes = _collect_skipped_dp_moe_prefixes(adapter_manager)
    if dp_size <= 1 or not prefixes:
        return
    lora_manager._load_adapter = _DPMoELoadGuard(orig_load_adapter, adapter_manager, (dp_size, prefixes))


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
    # Exclude GPU FusedMoE wrappers so skipping MoE wrapping on DP > 1 never falls back to GPU classes.
    excluded_classes = (*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA)
    existing_classes = tuple(cls for cls in vllm.lora.utils._all_lora_classes if cls not in excluded_classes)
    vllm.lora.utils._all_lora_classes = (
        *ascend_classes,
        *existing_classes,
    )
