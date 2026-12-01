# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4 grouped output projection with an NPU module boundary."""

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.lora.layers import DeepseekV4GroupedWoAWithLoRA

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.linear import AscendColumnParallelLinear
from vllm_ascend.utils import is_internal_npu_format, oproj_tp_enable

# Larger single-group batches favor the grouped transpose matmul.
WO_A_SMALL_M_LIMIT = 128


def grouped_wo_a_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    n_local_groups: int,
    support_fp8_attention: bool,
) -> torch.Tensor:
    """Apply the grouped output projection and keep the token/group layout."""
    if support_fp8_attention and weight_scale is not None:
        quantized, act_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        return torch_npu.npu_transpose_quant_batchmatmul(
            quantized,
            weight,
            dtype=torch.bfloat16,
            bias=None,
            group_sizes=(0, 0, 32),
            x1_scale=act_scale.view(torch.float8_e8m0fnu),
            x2_scale=weight_scale.view(torch.float8_e8m0fnu),
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        )
    if (
        n_local_groups == 1
        and x.shape[0] <= WO_A_SMALL_M_LIMIT
        and weight_scale is None
        and not is_internal_npu_format(weight)
    ):
        # The plain matmul avoids the transpose kernel's fixed cost at decode
        # sizes. Removing the single group dimension is safe for ND weights.
        return torch.matmul(x.squeeze(1), weight.squeeze(0)).unsqueeze(1)
    return torch_npu.npu_transpose_batchmatmul(
        x,
        weight,
        bias=None,
        scale=None,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
        batch_split_factor=1,
    )


class AscendDeepseekV4GroupedWoA(AscendColumnParallelLinear):
    """Project already inverse-rotated attention groups independently.

    The parameter keeps the Ascend BMM layout ``[group, input, output]``.
    LoRA-A is shared across groups; LoRA-B follows the output-row TP shard.
    """

    def __init__(self, *args, **kwargs) -> None:
        config = get_current_vllm_config()
        parallel_config = config.parallel_config
        if config.lora_config is not None and (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
            or oproj_tp_enable()
        ):
            raise NotImplementedError(
                "DeepSeek-V4 LoRA requires prefill_context_parallel_size=1, "
                "decode_context_parallel_size=1 and oproj_tensor_parallel_size=1; "
                "these token exchanges do not exchange adapter mappings."
            )
        super().__init__(*args, **kwargs)
        self.support_fp8_attention = get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)

    def grouped_forward(self, x: torch.Tensor) -> torch.Tensor:
        return grouped_wo_a_projection(
            x,
            self.weight,
            getattr(self, "weight_scale", None),
            self.n_local_groups,
            self.support_fp8_attention,
        )


class AscendDeepseekV4GroupedWoAWithLoRA(DeepseekV4GroupedWoAWithLoRA):
    """Reuse upstream adapter loading with Ascend's already inverse-rotated input."""

    lora_b_stacked: tuple[torch.Tensor, ...]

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
        return type(source_layer) is AscendDeepseekV4GroupedWoA
