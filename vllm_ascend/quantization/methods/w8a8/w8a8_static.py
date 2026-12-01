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
from vllm.config import get_current_vllm_config
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import (
    COMPRESSED_TENSORS_METHOD,
    maybe_trans_nz,
)

from ..base import AscendLinearScheme, PreparedLinearInput, WeightSwitchGatherSpec, WeightSwitchRepeatSpec
from ..registry import register_scheme


@register_scheme("W8A8", "linear")
class AscendW8A8LinearMethod(AscendLinearScheme):
    """Linear method for Ascend W8A8 static quantization.

    This scheme uses static per-tensor quantization for activations
    and per-channel quantization for weights.
    """

    def __init__(self) -> None:
        self.quant_method = get_current_vllm_config().quant_config.get_name()
        self.use_triton_quant = False
        self._full_input_width: int | None = None

    def prepare_layer_for_parallel_weight_load(self, layer: torch.nn.Module, config: Any, load_partition: Any):
        state = super().prepare_layer_for_parallel_weight_load(layer, config, load_partition)
        self._full_input_width = state.input_size_per_partition_before
        return state

    weight_switch_gather_specs = (WeightSwitchGatherSpec("weight"),)
    weight_switch_output_gather_specs = (
        WeightSwitchGatherSpec("weight", gather_dim=1),
        WeightSwitchGatherSpec("quant_bias"),
        WeightSwitchGatherSpec("deq_scale"),
        WeightSwitchGatherSpec("weight_scale"),
        WeightSwitchGatherSpec("weight_offset"),
    )
    supports_weight_switch = True
    weight_switch_repeat_specs = (
        WeightSwitchRepeatSpec("aclnn_input_scale"),
        WeightSwitchRepeatSpec("aclnn_input_scale_reciprocal"),
        WeightSwitchRepeatSpec("aclnn_input_offset"),
    )

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size, dtype=torch.int8)}
        return params_dict

    def get_pertensor_param(self, params_dtype: torch.dtype, **kwargs: Any) -> dict[str, Any]:
        params_dict = {}
        params_dict["input_scale"] = torch.empty(1, dtype=params_dtype)
        params_dict["input_offset"] = torch.empty(1, dtype=torch.int8)
        return params_dict

    def get_perchannel_param(
        self,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["quant_bias"] = torch.empty(output_size, dtype=torch.int32)
        if params_dtype == torch.bfloat16:
            params_dict["deq_scale"] = torch.empty(output_size, dtype=torch.float32)
        elif params_dtype == torch.float16:
            params_dict["deq_scale"] = torch.empty(output_size, dtype=torch.int64)
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=params_dtype)
        params_dict["weight_offset"] = torch.empty(output_size, 1, dtype=params_dtype)
        return params_dict

    def _quantize_input(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton_quant:
            return torch.ops.vllm.ascend_triton_projection_quantize(
                x, layer.aclnn_input_scale_reciprocal, layer.aclnn_input_offset
            )
        return torch.ops.vllm.quantize(
            x, layer.aclnn_input_scale, layer.aclnn_input_scale_reciprocal, layer.aclnn_input_offset
        )

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        if x.dim() != 2 or x.dtype == torch.int8:
            return None
        quantized_x = self._quantize_input(layer, x)
        return PreparedLinearInput(quantized_x, None, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        if isinstance(x, PreparedLinearInput):
            x = x.quantized
        elif x.dtype != torch.int8:
            x = self._quantize_input(layer, x)

        quant_bias = layer.quant_bias if tp_rank == 0 else None

        if self.quant_method == COMPRESSED_TENSORS_METHOD:
            quant_bias = bias

        output = torch_npu.npu_quant_matmul(
            x,
            layer.weight,
            layer.deq_scale,
            bias=quant_bias,
            output_dtype=layer.params_dtype,
        )
        return output

    def process_weights_after_loading(self, layer):
        prefix = getattr(layer, "prefix", "")
        if HAS_TRITON and isinstance(prefix, str) and prefix.endswith((".o_proj", ".indexer.wq_b")):
            config = get_ascend_config()
            self.use_triton_quant = (
                config.enable_oproj_triton_quant if prefix.endswith(".o_proj") else config.enable_indexer_q_triton_quant
            )
        expanding_factor = layer.weight.data.shape[1]
        layer.aclnn_input_scale = torch.nn.Parameter(
            layer.input_scale.data.repeat(expanding_factor), requires_grad=False
        )
        layer.aclnn_input_scale_reciprocal = 1 / torch.nn.Parameter(
            layer.input_scale.data.repeat(expanding_factor), requires_grad=False
        )
        layer.aclnn_input_offset = torch.nn.Parameter(
            layer.input_offset.data.repeat(expanding_factor), requires_grad=False
        ).to(layer.aclnn_input_scale.dtype)
        if self.use_triton_quant:
            from vllm_ascend.ops.triton.static_quantize import register_static_quantize_warmup

            register_static_quantize_warmup(dtype=layer.aclnn_input_scale.dtype, width=expanding_factor)
            if self._full_input_width is not None and self._full_input_width != expanding_factor:
                register_static_quantize_warmup(dtype=layer.aclnn_input_scale.dtype, width=self._full_input_width)

        layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
        layer.weight.data = maybe_trans_nz(layer.weight.data)
        layer.weight_scale.data = torch.flatten(layer.weight_scale.data)
        layer.weight_offset.data = torch.flatten(layer.weight_offset.data)
        if self.quant_method == COMPRESSED_TENSORS_METHOD:
            deq_scale = layer.input_scale.data * layer.weight_scale.data
            layer.deq_scale = torch.nn.Parameter(deq_scale, requires_grad=False)
        else:
            # Static ModelSlim checkpoints need not store weight_scale. The
            # regular quantized matmul uses deq_scale, but MLAPO consumes the
            # per-channel weight scale directly. Recover it from the loaded
            # activation/weight product instead of reading an empty parameter.
            deq_scale = layer.deq_scale.data
            if deq_scale.dtype == torch.int64:
                # FP16 quant_matmul scales encode FP32 bits in the low 32 bits.
                deq_scale = deq_scale.to(torch.int32).view(torch.float32)
            layer.weight_scale.data = deq_scale.float() / layer.input_scale.data.float()
