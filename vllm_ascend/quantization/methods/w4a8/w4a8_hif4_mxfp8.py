#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#

from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.utils.math_utils import cdiv

from vllm_ascend.quantization.utils import (
    HIFLOAT4_SCALE_DTYPE,
    HIFLOAT4_X2_DTYPE,
    get_dynamic_mx_quant_scale_alg,
)

from ..base import (
    AscendLinearScheme,
    PreparedLinearInput,
    WeightSwitchGatherSpec,
)
from ..registry import register_scheme

# Shared attribute names used by veRL to discover reload state on model layers.
HIFP4_ORIGINAL_SHAPES_ATTR = "_hifp4_original_shapes"
HIFP4_TRANSFORMED_ATTR = "_hifp4_transformed"


WEIGHT_GROUP_SIZE = 64
ACT_SCALE_DTYPE = torch_npu.float8_e8m0fnu


def _require_symbols(feature: str, symbols: tuple[str, ...]) -> None:
    missing = [name for name in symbols if not hasattr(torch_npu, name)]
    if missing:
        raise RuntimeError(
            f"{feature} requires torch_npu symbols missing from this build: "
            f"{', '.join(missing)}. Please upgrade torch_npu."
        )


def ensure_w4a8_hif4_mxfp8_linear_available(feature: str) -> None:
    # The real path is npu_weight_quant_preprocess at load time (turns the
    # checkpoint HiFp4 weight into the Ascend affinity / FRACTAL_NZ form) and
    # npu_quant_matmul per forward (aclnnQuantMatmulWeightNz).
    _require_symbols(
        feature,
        (
            "hifloat4_x2",
            "hifloat4_scale",
            "npu_dynamic_mx_quant",
            "npu_weight_quant_preprocess",
            "npu_quant_matmul",
        ),
    )


# npu_weight_quant_preprocess takes the source/target dtypes positionally.
_HIF4_PREPROCESS_DTYPES = (torch.float8_e4m3fn, HIFLOAT4_X2_DTYPE, HIFLOAT4_SCALE_DTYPE)


def _preprocess_hif4_weight(weight: torch.Tensor, weight_scale: torch.Tensor):
    # npu_weight_quant_preprocess wants the K-major views -- (N,K/2) -> (K/2,N)
    # and (N,K/64,1) -> (K/64,N,1) -- and `k_group_size=-1` makes the
    # MXFP8 x HiFp4 data-flow judge derive the weight block itself (it rejects
    # the checkpoint's group_size of 64 here).
    k_major_weight = weight.transpose(0, 1)
    k_major_scale = weight_scale.reshape(*weight_scale.shape, 1).transpose(0, 1)
    return torch_npu.npu_weight_quant_preprocess(
        k_major_weight, k_major_scale, *_HIF4_PREPROCESS_DTYPES, x_scale_dtype=ACT_SCALE_DTYPE, k_group_size=-1
    )


# ---------------------------------------------------------------- linear ----
@register_scheme("W4A8_HIFP4_MXFP8", "linear")
@register_scheme("W4A8_HIF4_MXFP8", "linear")
@register_scheme("W4A8_HIF4", "linear")
class AscendW4A8HIF4MXFP8DynamicLinearMethod(AscendLinearScheme):
    """W4A8_HIF4_MXFP8 linear scheme.

    weight: HiFloat4, 2 codes/byte, float32 scale per 64 weights
    act   : MXFP8, e8m0 scale per 32 activations
    """

    rl_quant_type = "W4A8_HIFP4_MXFP8"

    model_dtype = None
    # After `process_weights_after_loading` the parameters keep the checkpoint's
    # natural orientation -- weight (N, K/2) and weight_scale (N, K/64, 1) -- so
    # the output (N) axis is dim 0 and the packed input (K) axis is dim 1. Keep
    # these in sync with the layout chosen there.
    weight_switch_gather_specs = (
        WeightSwitchGatherSpec("weight", gather_dim=1),
        WeightSwitchGatherSpec("weight_scale", gather_dim=1),
    )
    weight_switch_output_gather_specs = (WeightSwitchGatherSpec("weight"), WeightSwitchGatherSpec("weight_scale"))
    supports_weight_switch = True
    # Whether the forward has to rebuild the transposed (K/2, N) / (K/64, N, 1)
    # views the NZ matmul dispatch keys off. Set in
    # `process_weights_after_loading`; a per-layer constant afterwards.
    x2_trans: bool = False

    def __init__(self):
        ensure_w4a8_hif4_mxfp8_linear_available("W4A8_HIF4_MXFP8 linear quantization")
        vllm_config = get_current_vllm_config()
        # HiFloat4 quantizes weights in a fixed 64-element block regardless of
        # the checkpoint-wide "group_size": mixed checkpoints (combining MXFP8
        # and HiFloat4) carry the MXFP value (32) there.
        self.group_size = WEIGHT_GROUP_SIZE
        self.dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return {"weight": torch.empty(output_size, cdiv(input_size, 2), dtype=torch.uint8)}

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        return {"weight_scale": torch.empty(output_size, cdiv(input_size, self.group_size), dtype=torch.float32)}

    def apply(self, layer, x, bias=None, tp_rank=0):
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            pertoken_scale = x.scale
            original_shape = quantized_x.shape
            output_dtype = x.output_dtype
        elif isinstance(x, tuple):
            quantized_x, pertoken_scale = x
            original_shape = quantized_x.shape
            output_dtype = torch.bfloat16
        else:
            original_shape = x.shape
            if x.dim() > 2:
                x = x.view(-1, x.shape[-1])
            quantized_x, pertoken_scale = torch_npu.npu_dynamic_mx_quant(
                x,
                dst_type=torch.float8_e4m3fn,
                scale_alg=self.dynamic_mx_quant_scale_alg,
            )
            output_dtype = x.dtype

        # x1 is MXFP8 (M, K), x2/x2Scale are the npu_weight_quant_preprocess
        # outputs from process_weights_after_loading. They are stored in
        # their natural / contiguous orientation -- the NZ HiFp4 weight as
        # (N, K/2) and its float32 scale as (N, K/64, 1) -- because graph
        # mode needs the layer parameters contiguous. The (K/2, N) /
        # (K/64, N, 1) transposed views the NZ matmul dispatch
        # (aclnnQuantMatmulWeightNz) keys off are therefore rebuilt here,
        # inside the traced forward, which is what keeps the captured graph
        # equivalent to the eager call.
        #
        # `group_sizes` must stay unset for MXFP8 x HiFp4: the NZ dispatch
        # rejects it and pins groupSize to -1 (MXFP8 x MXFP4 instead passes
        # 32 here).
        weight = layer.weight
        weight_scale = layer.weight_scale
        if self.x2_trans:
            weight = weight.transpose(-2, -1)  # (N,K/2) -> (K/2,N)
            weight_scale = weight_scale.transpose(-3, -2)  # (N,K/64,1) -> (K/64,N,1)
        if bias is not None:
            # A8W4 requires a [1, N] bias whose dtype matches the output.
            bias = bias.to(output_dtype).view(1, -1)
        output = torch_npu.npu_quant_matmul(
            quantized_x,
            weight,
            weight_scale,
            scale_dtype=HIFLOAT4_SCALE_DTYPE,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=ACT_SCALE_DTYPE,
            bias=bias,
            offset=None,
            output_dtype=output_dtype,
            x2_dtype=HIFLOAT4_X2_DTYPE,
            y_scale=None,
        )
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)
        return output

    def process_weights_after_loading(self, layer):
        """Apply the upstream inference layout once per weight reload."""
        if getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        if not hasattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR):
            setattr(
                layer,
                HIFP4_ORIGINAL_SHAPES_ATTR,
                {
                    "weight": tuple(layer.weight.shape),
                    "weight_scale": tuple(layer.weight_scale.shape),
                },
            )
        # The checkpoint stores the packed HiFp4 weight as (N, K/2) uint8 and
        # its float32 scale as (N, K/64).
        # npu_weight_quant_preprocess returns the Ascend affinity
        # (FRACTAL_NZ) weight the NZ matmul dispatch
        # (aclnnQuantMatmulWeightNz) requires: C0 is 32 bytes, i.e. exactly
        # 64 HiFp4 codes.
        weight, weight_scale, _, _ = _preprocess_hif4_weight(layer.weight.data, layer.weight_scale.data)
        # Graph mode needs the layer parameters to be contiguous, so store
        # the preprocess outputs in their natural (N, K/2) / (N, K/64, 1)
        # orientation and let the forward rebuild the transposed views the
        # operator keys off (see `apply`, gated by `x2_trans`). The
        # FRACTAL_NZ storage descriptor rides on the storage, so both
        # transposes are pure view juggling and the matmul still sees the
        # exact (K/2, N) / (K/64, N, 1) pair it would otherwise get.
        self.x2_trans = not weight.is_contiguous()
        if self.x2_trans:
            weight = weight.transpose(-2, -1)  # (K/2,N) -> (N,K/2)
            weight_scale = weight_scale.transpose(-3, -2)  # (K/64,N,1) -> (N,K/64,1)
        layer.weight.data = weight
        layer.weight_scale.data = weight_scale
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)

    def restore_weights_for_rl_loading(self, layer):
        """Validate all restored tensors before publishing checkpoint layout."""
        restored = {}
        if not getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        restored["weight"] = torch_npu.npu_format_cast(layer.weight.data, 2)
        restored["weight_scale"] = layer.weight_scale.data.squeeze(-1)
        for name, shape in getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR).items():
            restored_tensor = restored.get(name)
            if restored_tensor is None or tuple(restored_tensor.shape) != shape:
                raise RuntimeError(f"HiFP4 reload shape mismatch for {name}: expected {shape}")
        for name, value in restored.items():
            getattr(layer, name).data = value
        self.x2_trans = False
        setattr(layer, HIFP4_TRANSFORMED_ATTR, False)
