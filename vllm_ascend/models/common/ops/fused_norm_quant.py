from collections.abc import Callable
from functools import lru_cache
from types import MappingProxyType

import torch
from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
    kInt8StaticTensorSym,
    kMxfp8Dynamic,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm


def _add_rms_norm_quant(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    linear: LinearBase,
    weight: torch.Tensor,
):
    beta = getattr(norm, "bias", None) if getattr(norm, "bias_loaded", True) else None

    output = torch.ops.npu.npu_add_rms_norm_quant(
        hidden_states,
        residual,
        weight,
        linear.aclnn_input_scale,
        linear.aclnn_input_offset,
        epsilon=norm.variance_epsilon,
        beta=beta,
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
    weight: torch.Tensor,
):
    beta = getattr(norm, "bias", None) if getattr(norm, "bias_loaded", True) else None

    output = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
        hidden_states,
        residual,
        weight,
        epsilon=norm.variance_epsilon,
        output_mask=[True, False],
        beta=beta,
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
    weight: torch.Tensor,
):
    scheme = getattr(getattr(linear, "quant_method", None), "quant_method", None)
    assert scheme is not None
    scale_alg = getattr(scheme, "dynamic_mx_quant_scale_alg", None)

    if (
        scheme.group_size == 32
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[-1] % 64 == 0
        and not any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
        and (getattr(norm, "bias", None) is None or not getattr(norm, "bias_loaded", True))
    ):
        output = torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant(
            hidden_states,
            residual,
            weight,
            epsilon=norm.variance_epsilon,
            dst_type=torch.float8_e4m3fn,
            scale_alg=scale_alg,
        )
        return QuantizedActivation(
            data=output[0],
            scale=output[2],
            orig_dtype=hidden_states.dtype,
            orig_shape=hidden_states.shape,
            quant_key=kMxfp8Dynamic,
        ), output[1]
    else:
        return norm(hidden_states, residual)


@lru_cache(maxsize=1)
def _fused_add_norm_quant_producers():
    profile = get_current_hardware_profile()
    compilation_config = get_ascend_config().ascend_compilation_config

    producers: dict[QuantKey, Callable] = {}

    if (
        profile.supports(HardwareCapability.GRAPH_NORM_QUANT_FUSION)
        and compilation_config.fuse_norm_quant
        and not envs.VLLM_BATCH_INVARIANT
    ):
        producers[kInt8StaticTensorSym] = _add_rms_norm_quant
        producers[kInt8DynamicTokenSym] = _add_rms_norm_dynamic_quant
        if profile.supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION):
            producers[kMxfp8Dynamic] = _add_rms_norm_dynamic_mx_quant

    return MappingProxyType(producers)


def maybe_fused_add_norm_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm: torch.nn.Module,
    linear: LinearBase,
) -> tuple[QuantizedActivation | torch.Tensor, torch.Tensor]:
    key = get_ascend_input_quant_key(linear)
    if (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.ndim == 2
        and getattr(linear, "custom_op", None) is None
        and key is not None
    ):
        producer = _fused_add_norm_quant_producers().get(key)
        if producer is not None:
            if isinstance(norm, AscendGemmaRMSNorm):
                return producer(norm, hidden_states, residual, linear, 1.0 + norm.weight)
            return producer(norm, hidden_states, residual, linear, norm.weight)
    return norm(hidden_states, residual)


def get_ascend_input_quant_key(
    linear: LinearBase,
) -> QuantKey | None:
    if getattr(linear, "requires_unquantized_input", False):
        return None
    scheme = getattr(getattr(linear, "quant_method", None), "quant_method", None)
    key = getattr(scheme, "input_quant_key", None)
    return key() if callable(key) else key


def _rms_norm_dynamic_quant(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    linear: LinearBase,
) -> QuantizedActivation | None:
    if (
        hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != hidden_states.dtype
        or hidden_states.numel() == 0
    ):
        return None
    quantized, scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(hidden_states, weight, epsilon=epsilon)
    return QuantizedActivation(
        data=quantized,
        scale=scale,
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=kInt8DynamicTokenSym,
    )


def _rms_norm_dynamic_mx_quant(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    linear: LinearBase,
) -> QuantizedActivation | None:
    scheme = getattr(getattr(linear, "quant_method", None), "quant_method", None)
    if (
        getattr(scheme, "group_size", None) != 32
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype not in (hidden_states.dtype, torch.float32)
        or getattr(scheme, "dynamic_mx_quant_scale_alg", None) not in (0, 1)
        or any(getattr(linear, "mxfp8_tp_padding", (0, 0)))
    ):
        return None
    quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
        hidden_states,
        weight,
        epsilon=epsilon,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scheme.dynamic_mx_quant_scale_alg,
    )
    return QuantizedActivation(
        data=quantized,
        scale=scale,
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=kMxfp8Dynamic,
    )


@lru_cache(maxsize=1)
def _fused_norm_quant_producers():
    profile = get_current_hardware_profile()
    compilation_config = get_ascend_config().ascend_compilation_config

    producers: dict[QuantKey, Callable] = {}
    if (
        profile.supports(HardwareCapability.GRAPH_NORM_QUANT_FUSION)
        and compilation_config.fuse_norm_quant
        and not envs.VLLM_BATCH_INVARIANT
    ):
        if profile.supports(HardwareCapability.RMS_NORM_DYNAMIC_QUANT) and hasattr(
            torch.ops._C_ascend, "npu_rms_norm_dynamic_quant"
        ):
            producers[kInt8DynamicTokenSym] = _rms_norm_dynamic_quant
        if profile.supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION):
            producers[kMxfp8Dynamic] = _rms_norm_dynamic_mx_quant
    return MappingProxyType(producers)


def fused_norm_quant(
    key: QuantKey,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    linear: LinearBase,
) -> QuantizedActivation | None:
    producer = _fused_norm_quant_producers().get(key)
    if producer is None:
        return None

    return producer(hidden_states, weight, epsilon, linear)
