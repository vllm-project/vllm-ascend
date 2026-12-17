# SPDX-License-Identifier: Apache-2.0

"""Call-local sharing of compatible INT8 or MXFP8 QSA activation quantization."""

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ops.linear import AscendQKVParallelLinear, AscendReplicatedLinear
from vllm_ascend.ops.linear_op import CustomReplicatedOp
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


class QsaPreparedLinearInput(PreparedLinearInput):
    """QSA matrix packet compatible with upstream linear input dispatch."""

    @property
    def ndim(self) -> int:
        return self.quantized.ndim


def can_reuse_qsa_dynamic_quant(main, side) -> bool:
    # These wrappers pass the activation through to the quantization
    # scheme without partitioning, gathering, or changing streams.
    if (
        type(main) is not AscendQKVParallelLinear
        or type(side) is not AscendReplicatedLinear
        or main.custom_op is not None
        or (side.custom_op is not None and type(side.custom_op) is not CustomReplicatedOp)
        or not main.return_bias
        or not side.return_bias
        or main.bias is not None
        or side.bias is not None
    ):
        return False
    adapters = (main.quant_method, side.quant_method)
    if any(type(adapter) is not AscendLinearMethod for adapter in adapters):
        return False
    schemes = tuple(adapter.quant_method for adapter in adapters)
    if all(type(scheme) is AscendW8A8DynamicLinearMethod for scheme in schemes):
        return True
    if not all(type(scheme) is AscendW8A8MXFP8DynamicLinearMethod for scheme in schemes):
        return False
    # A padded input or a different microscale algorithm would quantize a
    # different activation. Never reuse those packets across projections.
    if any(tuple(vars(layer).get("mxfp8_tp_padding", (0, 0))) != (0, 0) for layer in (main, side)):
        return False
    return (
        schemes[0].group_size == schemes[1].group_size
        and schemes[0].dynamic_mx_quant_scale_alg == schemes[1].dynamic_mx_quant_scale_alg
    )


def can_fuse_qsa_bf16_qkv_indexer_projection(main, side) -> bool:
    """Allow stacked QKV + Indexer QK projection for unquantized BF16 QSA (MTP)."""
    if (
        type(main) is not AscendQKVParallelLinear
        or type(side) is not AscendReplicatedLinear
        or main.custom_op is not None
        or (side.custom_op is not None and type(side.custom_op) is not CustomReplicatedOp)
        or getattr(main, "gather_output", False)
        or not main.return_bias
        or not side.return_bias
        or main.bias is not None
        or side.bias is not None
    ):
        return False
    if not (
        isinstance(main.quant_method, UnquantizedLinearMethod)
        and isinstance(side.quant_method, UnquantizedLinearMethod)
    ):
        return False
    return main.params_dtype == torch.bfloat16 and side.params_dtype == torch.bfloat16


def can_fuse_qsa_qkv_indexer_projection(main, side) -> bool:
    """Check whether INT8 QKV and indexer projections can be merged."""
    return (
        can_reuse_qsa_dynamic_quant(main, side)
        and type(main.quant_method.quant_method) is AscendW8A8DynamicLinearMethod
    )


def can_fuse_qsa_mxfp8_qkv_indexer_projection(main, side) -> bool:
    """Check the load-time MXFP8 layout before replacing both projections.

    The merged column loader packs logical output rows for both weights and
    group scales, before the MXFP8 scheme performs its one-time NZ conversion.
    Already transformed tensors and unaligned partitions keep the dual path.
    """
    if not can_fuse_qsa_separate_projection_prepare(main, side):
        return False
    group_size = main.quant_method.quant_method.group_size
    # The validated QMM layout uses 32-column NZ tiles and 32-element MX groups.
    output_alignment = 32
    if group_size != 32:
        return False
    main_weight = getattr(main, "weight", None)
    side_weight = getattr(side, "weight", None)
    if not isinstance(main_weight, torch.Tensor) or not isinstance(side_weight, torch.Tensor):
        return False
    weights = (main_weight, side_weight)
    scales = tuple(getattr(layer, "weight_scale", None) for layer in (main, side))
    if any(weight.ndim != 2 for weight in weights):
        return False
    if any(weight.dtype != torch.float8_e4m3fn for weight in weights):
        return False
    input_size = weights[0].shape[1]
    if input_size == 0 or input_size % group_size or weights[1].shape[1] != input_size:
        return False
    for weight, scale in zip(weights, scales):
        if weight.shape[0] == 0 or weight.shape[0] % output_alignment:
            return False
        if (
            not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.uint8
            or scale.shape != (weight.shape[0], input_size // group_size)
        ):
            return False
    return True


def can_share_qsa_quant_input(hidden_states: torch.Tensor) -> bool:
    return (
        hidden_states.ndim == 2
        and hidden_states.numel() > 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )


def can_fuse_qsa_separate_projection_prepare(main, side) -> bool:
    """Keep the validated INT8 packed path; fuse MXFP post-projection work."""
    return (
        can_reuse_qsa_dynamic_quant(main, side)
        and type(main.quant_method.quant_method) is AscendW8A8MXFP8DynamicLinearMethod
    )


def prepare_qsa_dynamic_quant(main: AscendQKVParallelLinear, hidden_states: torch.Tensor) -> QsaPreparedLinearInput:
    scheme = main.quant_method.quant_method
    prepared = scheme.prepare_input_for_overlap(main, hidden_states)
    assert prepared is not None
    return QsaPreparedLinearInput(prepared.quantized, prepared.scale, prepared.output_dtype)


def qsa_dynamic_quant_prefix(prepared: PreparedLinearInput, rows: int) -> QsaPreparedLinearInput:
    assert prepared.scale is not None
    return QsaPreparedLinearInput(prepared.quantized[:rows], prepared.scale[:rows], prepared.output_dtype)
