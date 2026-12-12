import torch
import vllm
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.layers import (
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


def _is_kimi_bf16_kda(layer: nn.Module) -> bool:
    return (
        getattr(layer, "replicated_shard_id", None) == 4
        and len(layer.output_sizes) == 6
        and getattr(layer, "padding_size", None) == 0
        and getattr(getattr(layer, "weight", None), "dtype", None) == torch.bfloat16
    )


def _single_slot_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    active: torch.Tensor,
    fallback: torch.Tensor,
) -> torch.Tensor:
    # Both terms are evaluated before the one rounding into the layer dtype.
    x_fp32 = x.float()
    corrected = torch.nn.functional.linear(x_fp32, weight.float()) + (x_fp32 @ a.float().T) @ b.float().T
    return torch.where(active & b.ne(0).any(), corrected.to(fallback.dtype), fallback)


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear

    def create_lora_weights(
        self, max_loras: int, lora_config: LoRAConfig, model_config: PretrainedConfig | None = None
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._use_precise_shared_down = (
            getattr(model_config, "model_type", None) == "kimi_k31"
            and self.base_layer.prefix.endswith("shared_experts.down_proj")
            and getattr(getattr(self.base_layer, "weight", None), "dtype", None) == torch.bfloat16
            and self.base_layer.bias is None
            and max_loras == 1
        )

    def _apply_lora_to_output(self, x, output):
        y = super()._apply_lora_to_output(x, output)
        if not self._use_precise_shared_down or x.dtype != torch.bfloat16:
            return y
        active = self.punica_wrapper._token_lora_indices[: x.numel() // x.size(-1)].eq(0).reshape(*x.shape[:-1], 1)
        return _single_slot_projection(
            x, self.base_layer.weight, self.lora_a_stacked[0][0, 0], self.lora_b_stacked[0][0, 0], active, y
        )


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendVariableSliceWithLoRA(MergedColumnParallelLinearVariableSliceWithLoRA):
    """Reuse upstream LoRA handling for KDA's ordinary TP projections."""

    def __init__(self, base_layer: MergedColumnParallelLinear) -> None:
        super().__init__(base_layer)
        # Remove only this compatibility initializer once paired vLLM includes
        # upstream 4c1ddc6d9f38. The OOT selection override remains independent.
        replicated = getattr(base_layer, "replicated_shard_ids", (getattr(base_layer, "replicated_shard_id", None),))
        self.output_ids = tuple(
            0 if i in replicated else shard_id
            for i, shard_id in enumerate(getattr(self, "output_ids", (self.tp_rank,) * self.n_slices))
        )

    def _apply_lora_to_output(self, x, output):
        y = super()._apply_lora_to_output(x, output)
        if (
            not _is_kimi_bf16_kda(self.base_layer)
            or self.lora_a_stacked[0].size(0) != 1
            or x.dtype != torch.bfloat16
            or self.base_layer.bias is not None
        ):
            return y
        active = self.punica_wrapper._token_lora_indices[: x.numel() // x.size(-1)].eq(0).reshape(*x.shape[:-1], 1)
        offset = sum(self.output_slices[:4])
        pieces = [y[..., :offset]]
        for i in (4, 5):
            end = offset + self.output_slices[i]
            pieces.append(
                _single_slot_projection(
                    x,
                    self.base_layer.weight[offset:end],
                    self.lora_a_stacked[i][0, 0],
                    self.lora_b_stacked[i][0, 0],
                    active,
                    y[..., offset:end],
                )
            )
            offset = end
        return torch.cat(pieces, dim=-1)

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
            and (getattr(source_layer, "replicated_shard_ids", None) is not None or _is_kimi_bf16_kda(source_layer))
            and len(packed_modules_list) > 2
            and len(packed_modules_list) == len(source_layer.output_sizes)
            and type(source_layer).forward is MergedColumnParallelLinear.forward
        )


class AscendUnshardedMergedSubclassWithLoRA(MergedColumnParallelLinearWithLoRA):
    """Reuse upstream execution for unsharded subclasses missed by OOT matching."""

    @classmethod
    @_not_fully_sharded_can_replace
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
        # replacement. Only unsharded layers can reuse the upstream execution.
        return (
            isinstance(source_layer, MergedColumnParallelLinear)
            and type(source_layer) is not MergedColumnParallelLinear
            and len(packed_modules_list) == 2
            and source_layer.tp_size == 1
        )


def refresh_all_lora_classes():
    ascend_classes = (
        AscendVariableSliceWithLoRA,
        AscendUnshardedMergedSubclassWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )
    existing_classes = tuple(cls for cls in vllm.lora.utils._all_lora_classes if cls not in ascend_classes)
    vllm.lora.utils._all_lora_classes = (
        *ascend_classes,
        *existing_classes,
    )
