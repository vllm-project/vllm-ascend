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


def _positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _positive_int_sizes(values: Any) -> tuple[int, ...] | None:
    if not isinstance(values, (list, tuple)) or not values:
        return None
    if not all(type(dim) is int and dim > 0 for dim in values):
        return None
    return tuple(values)


def _checkpoint_output_sizes(layer: torch.nn.Module) -> tuple[int, ...] | None:
    """Return per-shard output sizes as stored in the checkpoint."""
    explicit_sizes = _positive_int_sizes(getattr(layer, "_checkpoint_output_sizes", None))
    if explicit_sizes is not None:
        return explicit_sizes

    output_sizes = _positive_int_sizes(getattr(layer, "output_sizes", None))
    if output_sizes is None:
        return None

    shard_ids = getattr(layer, "shard_ids", ())
    if isinstance(shard_ids, (list, tuple)) and len(shard_ids) >= 3 and tuple(shard_ids[:3]) == ("q", "k", "v"):
        total_num_heads = _positive_int(getattr(layer, "total_num_heads", None))
        total_num_kv_heads = _positive_int(getattr(layer, "total_num_kv_heads", None))
        head_size = _positive_int(getattr(layer, "head_size", None))
        v_head_size = _positive_int(getattr(layer, "v_head_size", head_size))
        if (
            total_num_heads is not None
            and total_num_kv_heads is not None
            and head_size is not None
            and v_head_size is not None
        ):
            qkv_sizes = (
                total_num_heads * head_size,
                total_num_kv_heads * head_size,
                total_num_kv_heads * v_head_size,
            )
            if len(shard_ids) == 3:
                return qkv_sizes
            if len(shard_ids) == 5 and tuple(shard_ids[3:]) == ("index_q", "index_k"):
                total_num_index_heads = _positive_int(getattr(layer, "total_num_index_heads", None))
                index_head_size = _positive_int(getattr(layer, "index_head_size", None))
                if total_num_index_heads is not None and index_head_size is not None:
                    return qkv_sizes + (total_num_index_heads * index_head_size, index_head_size)

    return output_sizes


def _packed_weight_shape_is_compatible(
    layer: torch.nn.Module,
    actual_shape: tuple[int, int],
    source_shape: tuple[int, ...],
) -> bool:
    """Check a packed checkpoint shard against the allocated linear weight."""
    if len(source_shape) != 2:
        return False

    actual_output, actual_input = actual_shape
    source_output, source_input = source_shape
    if not all(type(dim) is int and dim > 0 for dim in (actual_output, actual_input, source_output, source_input)):
        return False

    partition_shape = (
        getattr(layer, "output_size_per_partition", None),
        getattr(layer, "input_size_per_partition", None),
    )
    if all(type(dim) is int and dim > 0 for dim in partition_shape):
        if actual_shape != partition_shape:
            return False

    input_size = _positive_int(getattr(layer, "input_size", None))
    if input_size is not None and source_input not in (input_size, actual_input):
        return False

    output_partition_sizes = _positive_int_sizes(getattr(layer, "output_partition_sizes", None))
    if output_partition_sizes is not None and sum(output_partition_sizes) != actual_output:
        return False

    checkpoint_output_sizes = _checkpoint_output_sizes(layer)
    output_size = _positive_int(getattr(layer, "output_size", None))
    valid_output_sizes: set[int] | None = None
    if checkpoint_output_sizes is not None:
        valid_output_sizes = set(checkpoint_output_sizes)
        valid_output_sizes.add(sum(checkpoint_output_sizes))
        valid_output_sizes.add(actual_output)
        if output_partition_sizes is not None:
            valid_output_sizes.update(output_partition_sizes)
        if output_size is not None and len(checkpoint_output_sizes) == 1:
            valid_output_sizes.add(output_size)
    elif output_size is not None:
        valid_output_sizes = {output_size, actual_output}
        if output_partition_sizes is not None:
            valid_output_sizes.update(output_partition_sizes)

    if valid_output_sizes is not None:
        return source_output in valid_output_sizes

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
