from collections.abc import Callable

import torch
from vllm import envs
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kInt8StaticTensorSym,
    kInt8DynamicTokenSym,
)

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def _add_rms_norm_quant(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    linear: LinearBase,
    weight,
):
    output = torch.ops.npu.npu_add_rms_norm_quant(
        hidden_states,
        residual,
        weight,
        linear.aclnn_input_scale,
        linear.aclnn_input_offset,
        epsilon=norm.variance_epsilon,
        beta=getattr(norm, "bias", None),
    )
    quantized_output = output[0]
    out1 = output[2]
    return QuantizedActivation(
        data=quantized_output,
        scale=linear.aclnn_input_scale,
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=kInt8StaticTensorSym,
    ), out1


def _add_rms_norm_dynamic_quant(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    linear: LinearBase,
    weight,
):
    output = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
        hidden_states,
        residual,
        weight,
        epsilon=norm.variance_epsilon,
        output_mask=[True, False],
        beta=getattr(norm, "bias", None)
    )
    return QuantizedActivation(
        data=output[0],
        scale=output[3],
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=kInt8DynamicTokenSym,
    ), output[2]


def _add_rms_norm_dynamic_mx_quant(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    linear: LinearBase,
    weight,
):
    output = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
        hidden_states,
        residual,
        weight,
        epsilon=norm.variance_epsilon,
        dst_type=torch.float8_e4m3fn,
    )
    return QuantizedActivation(
        data=output[0],
        scale=output[2],
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=kMxfp8Dynamic,
    ), output[1]


_FUSED_NORM_QUANT: dict[tuple[str, QuantKey], Callable] = {}


if get_current_hardware_profile().supports(
    HardwareCapability.GRAPH_NORM_QUANT_FUSION
):
    _FUSED_NORM_QUANT[kInt8StaticTensorSym] = _add_rms_norm_quant
    _FUSED_NORM_QUANT[kInt8DynamicTokenSym] = _add_rms_norm_dynamic_quant
    if get_current_hardware_profile().supports(
        HardwareCapability.DYNAMIC_MX_QUANT_FUSION
    ):
        _FUSED_NORM_QUANT[kMxfp8Dynamic] = _add_rms_norm_dynamic_mx_quant


def fused_norm_quant(
    key: QuantKey,
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    linear: LinearBase,
) -> tuple[QuantizedActivation | torch.Tensor, torch.Tensor]:
    if key == kMxfp8Dynamic and getattr(norm, "bias", None) is not None:
        return norm(hidden_states, residual)
    
    RMSNorm_type = type(norm).__name__
    producer = _FUSED_NORM_QUANT.get(key)
    if producer is not None:
        if RMSNorm_type == "AscendGemmaRMSNorm":
            return producer(norm, hidden_states, residual, linear, 1+norm.weight)
        else:
            return producer(norm, hidden_states, residual, linear, norm.weight)
    return norm(hidden_states, residual)
