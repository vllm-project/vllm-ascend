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
"""Ascend W4A16_MXFP4 linear and fused MoE quantization methods."""

from typing import Any

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.utils.math_utils import cdiv

from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list
from vllm_ascend.quantization.nz import bf16_nz
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

from ..base import AscendLinearScheme, PreparedLinearInput, QuantType, require_mx_weight_format
from ..registry import register_scheme
from .base import AscendWNA16FusedMoEMethod


# Unpack the weights to FP4 and return them in float32 format
def unpack_uint8_to_fp4_return_float32(packed: torch.Tensor) -> torch.Tensor:
    low = packed & 0x0F
    high = packed // 16
    # The high 4 bits and low 4 bits are arranged alternately, with the low 4 bits in front.
    unpacked = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    # A 4-digit integer is mapped to mxfp4 based on its value.
    fp4_values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    return fp4_values[unpacked.to(torch.long)]


@register_scheme("W4A16_MXFP4", "linear")
class AscendW4A16MXFP4LinearMethod(AscendLinearScheme):
    """Linear method for Ascend W4A16_MXFP4 (weight-only MXFP4 quantization).

    The checkpoint stores packed FP4 weights (uint8, two E2M1 values per
    byte, low nibble first) and per-group E8M0 scales (uint8, exponent + 127
    biased). Weight processing mirrors the fused MoE scheme: unpack to
    float, transpose, cast to the int4pack-friendly format, and pack with
    npu_convert_weight_to_int4pack; scales stay uint8 E8M0 and are consumed
    by npu_weight_quant_batchmatmul as antiquant scales.
    """

    # Row-parallel shards may start halfway through a global MX group.
    supports_unaligned_tp_groups = True

    def __init__(self) -> None:
        require_mx_weight_format(WeightFormat.MXFP4)
        vllm_config = get_current_vllm_config()
        self.group_size = vllm_config.quant_config.quant_description.get("group_size", 32)

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}
        return params_dict

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, cdiv(input_size, self.group_size), dtype=torch.uint8)
        return params_dict

    def _pad_input(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        # Pad the activation at the same K positions where the weight was
        # padded to restore the global MX group phase; zero entries do not
        # change the GEMM result.
        prefix_padding, suffix_padding = vars(layer).get("mxfp4_tp_padding", (0, 0))
        if prefix_padding or suffix_padding:
            x = F.pad(x, (prefix_padding, suffix_padding), mode="constant", value=0)
        return x

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        if x.dim() != 2:
            return None
        padded_x = self._pad_input(layer, x)
        return PreparedLinearInput(padded_x, None, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        x = x.quantized if isinstance(x, PreparedLinearInput) else self._pad_input(layer, x)
        output = torch_npu.npu_weight_quant_batchmatmul(
            x=x,
            weight=layer.weight,
            antiquant_scale=layer.weight_scale,
            bias=bias,
            antiquant_group_size=self.group_size,
        )
        return output

    def process_weights_after_loading(self, layer):
        # Row parallelism may split K in the middle of a globally quantized MX
        # group. Prefix padding restores that group's original phase; suffix
        # padding completes the final group. Packed FP4 stores two logical K
        # values per byte, so logical padding is halved when applied to the
        # packed weight tensor.
        prefix_padding = suffix_padding = 0
        if isinstance(layer, RowParallelLinear):
            global_start = layer.tp_rank * layer.input_size_per_partition
            prefix_padding = global_start % self.group_size
            suffix_padding = -(prefix_padding + layer.input_size_per_partition) % self.group_size
            if prefix_padding % 2 != 0 or suffix_padding % 2 != 0:
                raise ValueError("MXFP4 packed weight padding must be divisible by 2")
            if prefix_padding or suffix_padding:
                layer.weight.data = F.pad(
                    layer.weight.data,
                    (prefix_padding // 2, suffix_padding // 2),
                    mode="constant",
                    value=0,
                )
        layer.mxfp4_tp_padding = (prefix_padding, suffix_padding)

        layer.weight.data = unpack_uint8_to_fp4_return_float32(layer.weight.data)
        layer.weight.data = layer.weight.data.transpose(0, 1)
        layer.weight.data = torch_npu.npu_format_cast(
            layer.weight.data, ACL_FORMAT_FRACTAL_NZ, customize_dtype=torch.bfloat16
        )
        layer.weight.data = torch_npu.npu_convert_weight_to_int4pack(layer.weight.data).contiguous()

        layer.weight_scale.data = layer.weight_scale.data.transpose(0, 1).contiguous()


@register_scheme("W4A16_MXFP4", "moe")
class AscendW4A16MXFP4FusedMoEMethod(AscendWNA16FusedMoEMethod):
    """FusedMoE method for Ascend W4A16_MXFP4."""

    quant_type: QuantType = QuantType.W4A16MXFP
    GMM_SPLIT_ITEM = 3

    def __init__(self) -> None:
        require_mx_weight_format(WeightFormat.MXFP4)
        vllm_config = get_current_vllm_config()
        self.group_size = vllm_config.quant_config.quant_description.get("group_size", 32)

    def get_weight(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight"] = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_sizes // 2,
            dtype=torch.uint8,
        )
        param_dict["w2_weight"] = torch.empty(
            num_experts,
            hidden_sizes,
            intermediate_size_per_partition // 2,
            dtype=torch.uint8,
        )
        return param_dict

    def get_dynamic_quant_param(
        self,
        num_experts: int,
        intermediate_size_per_partition: int,
        hidden_sizes: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, hidden_sizes // self.group_size, dtype=torch.uint8
        )

        param_dict["w2_weight_scale"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.uint8
        )
        return param_dict

    def get_fused_experts_input_kwargs(self, x: torch.Tensor) -> dict[str, Any]:
        return {
            "mxfp_act_quant_type": None,
            "mxfp_weight_quant_type": torch_npu.float4_e2m1fn_x2,
            "mxfp_scale_dtype": torch_npu.float8_e8m0fnu,
            "mxfp_per_token_scale_dtype": None,
            "mxfp_use_bf16": x.dtype == torch.bfloat16,
        }

    def process_weights_after_loading(self, layer):
        layer.w13_weight.data = unpack_uint8_to_fp4_return_float32(layer.w13_weight.data)
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
        layer.w13_weight.data = bf16_nz().cast(layer.w13_weight.data)
        layer.w13_weight.data = torch_npu.npu_convert_weight_to_int4pack(layer.w13_weight.data).contiguous()

        layer.w2_weight.data = unpack_uint8_to_fp4_return_float32(layer.w2_weight.data)
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
        layer.w2_weight.data = bf16_nz().cast(layer.w2_weight.data)
        layer.w2_weight.data = torch_npu.npu_convert_weight_to_int4pack(layer.w2_weight.data).contiguous()

        layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(1, 2).contiguous()
        layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(1, 2).contiguous()

    def get_gmm1_group_list_and_type(
        self, mlp_compute_input: MoEMlpComputeInput
    ) -> tuple[torch.Tensor, int | None]:
        group_list = cumsum_group_list(mlp_compute_input.group_list, mlp_compute_input.group_list_type, 0)
        return group_list, None
