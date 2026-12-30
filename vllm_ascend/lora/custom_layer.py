# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend LoRA wrappers for DeepSeek V4 projections."""

import typing

import torch
from vllm.config import LoRAConfig, ParallelConfig
from vllm.lora.layers import DeepseekV4GroupedWoAWithLoRA, ReplicatedLinearWithLoRA

from vllm_ascend.utils import oproj_tp_enable

if typing.TYPE_CHECKING:
    from transformers import PretrainedConfig

    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import AscendDeepseekV4GroupedWoA


class AscendCompressorLinearWithLoRA(ReplicatedLinearWithLoRA):
    def apply(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        output = self.base_layer(x)
        # The compressor accumulates its base projection in FP32, whereas
        # Punica expands in the adapter dtype. Add the two only after expand.
        # DSA serializes compressor adapters, so all layers can reuse this
        # scratch after adding it to their independently owned FP32 output.
        punica = typing.cast("PunicaWrapperNPU", self.punica_wrapper)
        delta = punica.get_lora_delta_buffer(
            output.shape[0], output.shape[1], self.lora_b_stacked[0].dtype, output.device
        )
        return output.add_(self._apply_lora_to_output(x, delta))

    @classmethod
    def can_replace_layer(cls, source_layer, lora_config, packed_modules_list, model_config=None) -> bool:
        from vllm_ascend.models.deepseek_v4.compressor import AscendCompressorLinear

        return type(source_layer) is AscendCompressorLinear


class AscendDeepseekV4GroupedWoAWithLoRA(DeepseekV4GroupedWoAWithLoRA):
    """Apply shared LoRA-A and group-local LoRA-B to inverse-rotated Ascend inputs."""

    lora_b_stacked: tuple[torch.Tensor, ...]

    @staticmethod
    def validate_parallel_config(parallel_config: ParallelConfig) -> None:
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
            or oproj_tp_enable()
        ):
            raise NotImplementedError(
                "DeepSeek-V4 LoRA requires prefill_context_parallel_size=1, "
                "decode_context_parallel_size=1 and oproj_tensor_parallel_size=1; "
                "these token exchanges do not exchange adapter mappings."
            )

    def create_lora_weights(
        self, max_loras: int, lora_config: LoRAConfig, model_config: "PretrainedConfig | None" = None
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        groups = typing.cast("AscendDeepseekV4GroupedWoA", self.base_layer).n_local_groups
        if groups > 1 and len(self.lora_b_stacked) == 1:
            # Upstream may allocate all groups in one zero-filled, slot-major B.
            # Reuse its storage before loading adapters so each NPU kernel gets
            # a contiguous group at a stable address across loads and graph replays.
            packed = self.lora_b_stacked[0]
            self.lora_b_stacked = packed.view(groups, max_loras, 1, -1, packed.shape[-1]).unbind(0)

    def reset_lora(self, index: int) -> None:
        self.lora_a_stacked[0][index].zero_()
        for group_b in self.lora_b_stacked:
            group_b[index].zero_()

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        assert isinstance(lora_a, torch.Tensor) and isinstance(lora_b, torch.Tensor)
        if self.tp_size > 1:
            lora_a = self.slice_lora_a(lora_a)
            lora_b = self.slice_lora_b(lora_b)
        self.reset_lora(index)
        self.lora_a_stacked[0][index, 0, : lora_a.shape[0], : lora_a.shape[1]].copy_(lora_a, non_blocking=True)
        group_width = self.lora_b_stacked[0].shape[2]
        for group, rows in enumerate(lora_b.split(group_width)):
            group_b = self.lora_b_stacked[group][index, 0]
            group_b[: rows.shape[0], : rows.shape[1]].copy_(rows, non_blocking=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The upstream grouped entry point also prepares the inverse RoPE.
        # Ascend DSA has already done that before dispatching this forward.
        output = self.base_layer.grouped_forward(x)
        # Reuse one pair of contiguous group buffers. Packing all groups at
        # once makes the temporary memory scale with the number of groups.
        single_group = len(self.lora_b_stacked) == 1
        if single_group:
            group_input = x[:, 0].contiguous()
            group_output = output[:, 0].contiguous()
        else:
            group_input = torch.empty((x.shape[0], x.shape[-1]), dtype=x.dtype, device=x.device)
            group_output = torch.empty((output.shape[0], output.shape[-1]), dtype=output.dtype, device=output.device)
        for group, lora_b in enumerate(self.lora_b_stacked):
            if not single_group:
                group_input.copy_(x[:, group])
                group_output.copy_(output[:, group])
            self.punica_wrapper.add_lora_linear(
                group_output,
                group_input,
                self.lora_a_stacked,
                (lora_b,),
                1.0,
                (group_output.shape[-1],),
            )
            output[:, group].copy_(group_output)
        return output

    @classmethod
    def can_replace_layer(cls, source_layer, lora_config, packed_modules_list, model_config=None) -> bool:
        from vllm_ascend.models.deepseek_v4.grouped_wo_a import AscendDeepseekV4GroupedWoA

        return type(source_layer) is AscendDeepseekV4GroupedWoA
