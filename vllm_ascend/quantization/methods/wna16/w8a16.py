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

from typing import Any

import torch
import torch_npu
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from vllm_ascend.utils import maybe_trans_nz

from ..base import AscendLinearScheme
from ..registry import register_scheme

_INT8_VALUES_PER_INT32 = 4


def _packed_weight_shape_is_compatible(
    layer: torch.nn.Module,
    actual_shape: tuple[int, int],
    source_shape: tuple[int, ...],
) -> bool:
    """Check a packed checkpoint shard against the allocated linear weight."""
    if len(source_shape) != 2:
        return False
    partition_shape = (
        getattr(layer, "output_size_per_partition", None),
        getattr(layer, "input_size_per_partition", None),
    )
    if all(type(dim) is int and dim > 0 for dim in partition_shape):
        return actual_shape == partition_shape

    actual_output, actual_input = actual_shape
    source_output, source_input = int(source_shape[0]), int(source_shape[1])
    output_compatible = source_output % actual_output == 0 or actual_output % source_output == 0
    input_compatible = source_input % actual_input == 0 or actual_input % source_input == 0

    # Merged projections stack multiple source projections on one axis. Tensor
    # parallel shards the other axis. A local linear has the exact source shape.
    return (actual_input == source_input and output_compatible) or (actual_output == source_output and input_compatible)


@register_scheme("W8A16", "linear")
class AscendW8A16LinearMethod(AscendLinearScheme):
    """Linear method for Ascend W8A16.

    This scheme uses 8-bit quantized weights with 16-bit activations.
    """

    def __init__(self) -> None:
        self.quant_format = "int-quantized"

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        if self.quant_format == "pack-quantized":
            if input_size % _INT8_VALUES_PER_INT32:
                raise ValueError(
                    "Packed W8A16 requires the input dimension to be divisible by "
                    f"{_INT8_VALUES_PER_INT32}, got {input_size}."
                )
            return {
                "weight_packed": torch.empty(
                    output_size,
                    input_size // _INT8_VALUES_PER_INT32,
                    dtype=torch.int32,
                ),
                "weight_shape": torch.empty(2, dtype=torch.int64),
                "_packed_dim": 1,
                "_packed_factor": _INT8_VALUES_PER_INT32,
                "_packed_param_names": ("weight_packed",),
                "_parameter_attrs": {"weight_shape": {}},
            }

        return {"weight": torch.empty(output_size, input_size, dtype=torch.int8)}

    def get_perchannel_param(
        self,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=params_dtype)
        params_dict["weight_offset"] = torch.zeros(output_size, 1, dtype=params_dtype)
        return params_dict

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        weight = layer.weight_packed if self.quant_format == "pack-quantized" else layer.weight
        output = torch_npu.npu_weight_quant_batchmatmul(
            x=x,
            weight=weight,
            antiquant_scale=layer.weight_scale,
            antiquant_offset=layer.weight_offset,
            bias=bias,
        )
        return output

    def process_weights_after_loading(self, layer):
        weight_packed = getattr(layer, "weight_packed", None)
        if isinstance(weight_packed, torch.nn.Parameter):
            packed_shape = weight_packed.data.shape
            packed_weight = weight_packed.data
            unpacked_weight = unpack_from_int32(
                packed_weight,
                8,
                torch.Size(
                    (
                        packed_shape[0],
                        packed_shape[1] * _INT8_VALUES_PER_INT32,
                    )
                ),
            )
            if hasattr(layer, "weight_shape"):
                expected_shape = tuple(int(dim) for dim in layer.weight_shape.data.tolist())
                actual_shape = (unpacked_weight.shape[0], unpacked_weight.shape[1])
                if not _packed_weight_shape_is_compatible(layer, actual_shape, expected_shape):
                    raise ValueError(
                        f"Packed W8A16 weight_shape {expected_shape} is incompatible with "
                        f"weight_packed shape {actual_shape} for the local linear partition."
                    )
            layer.weight_packed.data = unpacked_weight.transpose(0, 1).contiguous()
            layer.weight_packed.data = maybe_trans_nz(layer.weight_packed.data)
        else:
            layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
            layer.weight.data = maybe_trans_nz(layer.weight.data)

        layer.weight_scale.data = torch.flatten(layer.weight_scale.data)
        layer.weight_offset.data = torch.flatten(layer.weight_offset.data)
