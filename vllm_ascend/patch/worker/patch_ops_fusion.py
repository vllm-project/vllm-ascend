#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Worker-side operator fusion registrations for Ascend.

Registers ``torch_npu.npu_swiglu_mx_quant`` in vLLM's upstream
``maybe_fused_act_quant`` registry for ``(SiluAndMul | AscendSiluAndMul,
kMxfp8Dynamic)``. Models calling ``maybe_fused_act_quant(act_fn, gate_up,
down_proj)`` (such as Qwen3/Qwen3.5 dense MLPs) automatically fuse activation
and MXFP8 quantization without monkey-patching model classes on MXFP8-capable
profiles (A5).
"""

from __future__ import annotations

import torch
import torch_npu
from vllm.logger import logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fusion import fused_act_quant as _vllm_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase, RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.activation import AscendSiluAndMul
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

_MXFP8_GROUP_SIZE = 32
_SWIGLU_GATE_UP_FACTOR = 2
# SwiGLU halves the trailing dimension; output width must align to MXFP8 group_size=32.
_SWIGLU_MXFP8_INPUT_ALIGNMENT = _MXFP8_GROUP_SIZE * _SWIGLU_GATE_UP_FACTOR
_SWIGLU_MODE_STANDARD = 0
_SUPPORTED_SCALE_ALG = 0
_REGISTERED_ACT_TYPES = (SiluAndMul, AscendSiluAndMul)
_FUSED_ACT_QUANT_REGISTRY_ATTRS = ("_FUSED_ACT_QUANT", "_FUSED_ACT_QUANT_SUPPORT")


def _silu_and_mul_mxfp8_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    if not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8):
        return False
    if not hasattr(torch_npu, "npu_swiglu_mx_quant"):
        logger.warning_once(
            "torch_npu.npu_swiglu_mx_quant is unavailable on this CANN build; falling back to unfused SiluAndMul."
        )
        return False
    if type(act_fn) not in _REGISTERED_ACT_TYPES:
        return False
    if not isinstance(linear, RowParallelLinear):
        return False
    if getattr(linear, "custom_op", None) is not None:
        return False
    if getattr(linear, "input_is_parallel", True) is not True:
        return False
    quant_method = getattr(linear, "quant_method", None)
    scheme = getattr(quant_method, "quant_method", quant_method)
    if type(scheme) is not AscendW8A8MXFP8DynamicLinearMethod or not getattr(scheme, "use_dense_decode", False):
        return False
    if getattr(scheme, "group_size", _MXFP8_GROUP_SIZE) != _MXFP8_GROUP_SIZE:
        return False
    if getattr(scheme, "dynamic_mx_quant_scale_alg", _SUPPORTED_SCALE_ALG) != _SUPPORTED_SCALE_ALG:
        return False
    if any(vars(linear).get("mxfp8_tp_padding", (0, 0))):
        return False
    input_size_per_partition = getattr(linear, "input_size_per_partition", None)
    if input_size_per_partition is not None and input_size_per_partition % _MXFP8_GROUP_SIZE != 0:
        return False
    return (
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and x.is_contiguous()
        and x.shape[-1] > 0
        and x.shape[-1] % _SWIGLU_MXFP8_INPUT_ALIGNMENT == 0
    )


def _silu_and_mul_mxfp8_dynamic(
    x: torch.Tensor,
    linear: LinearBase,
) -> QuantizedActivation:
    quantized, scale = torch_npu.npu_swiglu_mx_quant(
        x,
        activate_left=True,
        swiglu_mode=_SWIGLU_MODE_STANDARD,
        dst_type=torch.float8_e4m3fn,
        scale_alg=_SUPPORTED_SCALE_ALG,
    )
    return QuantizedActivation(
        data=quantized,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((x.shape[0], x.shape[-1] // _SWIGLU_GATE_UP_FACTOR)),
        quant_key=kMxfp8Dynamic,
    )


def register_swiglu_mx_quant_fusion() -> bool:
    """Register SwiGLU + MXFP8 producer in vLLM's ``maybe_fused_act_quant`` table.

    Registration and the runtime support predicate are gated to profiles with
    MXFP8 weight-format support (A5); the predicate also checks the operator,
    quantization scheme, and tensor-layout guards on each attempt.

    TODO: Replace the private ``_FUSED_ACT_QUANT`` / ``_FUSED_ACT_QUANT_SUPPORT``
    writes with a public upstream registration hook when vLLM exposes one, then
    remove this workaround.
    """
    if not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8):
        return False
    if not all(hasattr(_vllm_fused_act_quant, attr) for attr in _FUSED_ACT_QUANT_REGISTRY_ATTRS):
        logger.warning_once(
            "vLLM fused activation quantization registry is unavailable; "
            "SwiGLU + MXFP8 fusion will fall back to unfused SiluAndMul."
        )
        return False
    if not hasattr(torch_npu, "npu_swiglu_mx_quant"):
        return False
    producers = _vllm_fused_act_quant._FUSED_ACT_QUANT
    predicates = _vllm_fused_act_quant._FUSED_ACT_QUANT_SUPPORT
    keys = [(cls, kMxfp8Dynamic) for cls in _REGISTERED_ACT_TYPES]
    # Treat the producer and support predicate as a pair. Leave any upstream
    # registration intact, including partial entries from another plugin.
    for key in keys:
        if key in producers or key in predicates:
            if (
                producers.get(key) is not _silu_and_mul_mxfp8_dynamic
                or predicates.get(key) is not _silu_and_mul_mxfp8_supported
            ):
                return False
    for key in keys:
        producers[key] = _silu_and_mul_mxfp8_dynamic
        predicates[key] = _silu_and_mul_mxfp8_supported
    logger.info_once("Registered Ascend SwiGLU + MXFP8 activation quantization fusion.")
    return True


register_swiglu_mx_quant_fusion()
