#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ascend W8A16_FP8 linear and fused MoE quantization methods."""

from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile

from ..base import AscendLinearScheme, QuantType
from ..registry import register_scheme
from .base import AscendWNA16FusedMoEMethod


@register_scheme("W8A16_FP8", "linear")
class AscendW8A16FP8LinearMethod(AscendLinearScheme):
    """Linear method for Ascend W8A16_FP8 (weight-only FP8 quantization).

    Key characteristics:
    - Weights are stored in torch.float8_e4m3fn, activations remain bf16/fp16.
    - Dequant is fused into npu_weight_quant_batchmatmul via antiquant_scale;
      E4M3 is symmetric around 0, so no antiquant_offset is passed.
    - Per-channel scales follow the ModelSlim checkpoint contract (the same
      layout as W8A16 int8): ``float32`` with shape ``[N, 1]``. They are
      converted to the activation dtype (bfloat16/float16) and flattened to
      ``[N]`` in :meth:`process_weights_after_loading`.
    """

    def __init__(self) -> None:
        if not get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
            raise NotImplementedError("W8A16_FP8 requires hardware with FP8 weight matmul support.")
        vllm_config = get_current_vllm_config()
        self.params_dtype = vllm_config.model_config.dtype

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn)}
        return params_dict

    def get_perchannel_param(
        self,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=torch.float32)
        return params_dict

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        output = torch_npu.npu_weight_quant_batchmatmul(
            x=x,
            weight=layer.weight,
            antiquant_scale=layer.weight_scale,
            bias=bias,
        )
        return output

    def process_weights_after_loading(self, layer):
        # FP8 weights stay in ND format: npu_weight_quant_batchmatmul consumes
        # the transposed ND weight directly (see AscendW8A8DynamicLinearMethod,
        # which skips the NZ cast for non-int8 weights).
        layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
        layer.weight_scale.data = torch.flatten(layer.weight_scale.data).to(self.params_dtype)


@register_scheme("W8A16_FP8", "moe")
class AscendW8A16FP8FusedMoEMethod(AscendWNA16FusedMoEMethod):
    """FusedMoE method for Ascend W8A16_FP8 (weight-only FP8 quantization).

    Key characteristics:
    - Weights are stored in torch.float8_e4m3fn, activations remain bf16/fp16.
    - Dequant is fused into npu_grouped_matmul via antiquant_scale; float
      formats are symmetric around 0, so no antiquant_offset is passed.
    - Per-channel scales follow the ModelSlim checkpoint contract (same
      layout as W8A16 int8): ``float32`` with shape ``[N, 1]`` per expert.
      They are converted to the activation dtype (bfloat16/float16) and
      squeezed to ``[num_experts, output_channels]`` in
      :meth:`process_weights_after_loading`.

    After :meth:`process_weights_after_loading`, ``apply`` consumes:

    - ``w13_weight``: ``torch.float8_e4m3fn``,
      ``[num_experts, hidden_sizes, 2 * moe_intermediate_size]``.
    - ``w2_weight``: ``torch.float8_e4m3fn``,
      ``[num_experts, moe_intermediate_size, hidden_sizes]``.
    - ``w13_weight_scale``: activation dtype,
      ``[num_experts, 2 * moe_intermediate_size]``.
    - ``w2_weight_scale``: activation dtype, ``[num_experts, hidden_sizes]``.
    """

    quant_type: QuantType = QuantType.W8A16FP

    def __init__(self) -> None:
        if not get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
            raise NotImplementedError("W8A16_FP8 requires hardware with FP8 weight matmul support.")
        vllm_config = get_current_vllm_config()
        if use_cann_megamoe(vllm_config):
            raise NotImplementedError(
                "W8A16_FP8 fused MoE does not support CANN MegaMoe. "
                "Set additional_config.enable_fused_mc2 to 0 to use the standard communication paths."
            )
        self.params_dtype = vllm_config.model_config.dtype

    def get_weight(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Create weight tensors for w13 (gate+up) and w2 (down) projections.

        W8A16FP uses native float8_e4m3fn with the full K dimension.
        """
        param_dict = {}
        param_dict["w13_weight"] = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_sizes,
            dtype=torch.float8_e4m3fn,
        )
        param_dict["w2_weight"] = torch.empty(
            num_experts,
            hidden_sizes,
            intermediate_size_per_partition,
            dtype=torch.float8_e4m3fn,
        )
        return param_dict

    def get_dynamic_quant_param(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Create per-channel weight scale tensors.

        ModelSlim checkpoints store the per-channel scale as ``float32``
        with shape ``[N, 1]`` per expert (the same layout as W8A16 int8),
        so the fused parameter keeps that contract: ``float32`` with shape
        ``[E, N, 1]``. The scale is converted to the activation dtype
        (bfloat16/float16) and squeezed to ``[E, N]`` in
        :meth:`process_weights_after_loading`.
        """
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            1,
            dtype=torch.float32,
        )
        param_dict["w2_weight_scale"] = torch.empty(
            num_experts,
            hidden_sizes,
            1,
            dtype=torch.float32,
        )
        return param_dict

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepare weights for NPU grouped matmul.

        Transpose weights for per-channel antiquant_scale alignment, and
        convert the ModelSlim ``float32 [E, N, 1]`` scales to the activation
        dtype with shape ``[E, N]``.
        """
        # Keep transposed strides: CANN infers transposeWeight=True from them for
        # BF16/FP16 activations with FP8 weights. A contiguous copy clears that
        # metadata and aclnnGroupedMatmulV5 rejects the weight-only FP8 call.
        # w13_weight: [E, 2N, K] -> [E, K, 2N]
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
        # w2_weight: [E, K, N] -> [E, N, K]
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)

        layer.w13_weight_scale.data = layer.w13_weight_scale.data.squeeze(-1).to(self.params_dtype).contiguous()
        layer.w2_weight_scale.data = layer.w2_weight_scale.data.squeeze(-1).to(self.params_dtype).contiguous()
