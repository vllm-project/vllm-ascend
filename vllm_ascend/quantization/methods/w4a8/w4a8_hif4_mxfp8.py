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
    get_dynamic_mx_quant_scale_alg,
    get_hif4_scale_dtype,
    get_hif4_x2_dtype,
)

from ..base import AscendLinearScheme, WeightSwitchConfig, WeightSwitchGatherSpec, WeightSwitchRepeatSpec
from ..registry import register_scheme

# Marks a layer whose HiF4 parameters are already in the inference layout.
HIFP4_TRANSFORMED_ATTR = "_hifp4_transformed"
# Marks a layer whose forward must rebuild the K-major views from natural storage.
HIFP4_X2_TRANS_ATTR = "_hifp4_x2_trans"


WEIGHT_GROUP_SIZE = 64
ACT_SCALE_DTYPE = torch_npu.float8_e8m0fnu


def _preprocess_hif4_weight(weight: torch.Tensor, weight_scale: torch.Tensor):
    # npu_weight_quant_preprocess wants the K-major views -- (N,K/2) -> (K/2,N)
    # and (N,K/64,1) -> (K/64,N,1) -- and `k_group_size=-1` makes the
    # MXFP8 x HiFp4 data-flow judge derive the weight block itself (it rejects
    # the checkpoint's group_size of 64 here).
    k_major_weight = weight.transpose(0, 1)
    k_major_scale = weight_scale.reshape(*weight_scale.shape, 1).transpose(0, 1)
    x2_dtype = get_hif4_x2_dtype()
    scale_dtype = get_hif4_scale_dtype()
    # npu_weight_quant_preprocess takes the source/target dtypes positionally.
    return torch_npu.npu_weight_quant_preprocess(
        k_major_weight,
        k_major_scale,
        torch.float8_e4m3fn,
        x2_dtype,
        scale_dtype,
        x_scale_dtype=ACT_SCALE_DTYPE,
        k_group_size=-1,
    )


# ---------------------------------------------------------------- linear ----
@register_scheme("W4A8_HIFP4_MXFP8", "linear")
class AscendW4A8HIF4MXFP8DynamicLinearMethod(AscendLinearScheme):
    """W4A8 HiFloat4 (HiF4) linear scheme.

    Modelslim checkpoints spell this type ``W4A8_HIFP4_MXFP8``; scheme lookup
    uses that raw quant-description string, so only this spelling is registered.

    weight: HiFloat4, 2 codes/byte, float32 scale per 64 weights
    act   : MXFP8, e8m0 scale per 32 activations
    """

    model_dtype = None
    # Default (natural / checkpoint) orientation: weight (N, K/2) and
    # weight_scale (N, K/64, 1), so the output (N) axis is dim 0 and the packed
    # input (K) axis is dim 1. When `process_weights_after_loading` keeps a
    # contiguous k-major preprocess output, `_get_weight_switch_specs` swaps
    # the gather axes for the stored (K/2, N) / (K/64, N, 1) layout.
    weight_switch_gather_specs = (
        WeightSwitchGatherSpec("weight", gather_dim=1),
        WeightSwitchGatherSpec("weight_scale", gather_dim=1),
    )
    weight_switch_output_gather_specs = (WeightSwitchGatherSpec("weight"), WeightSwitchGatherSpec("weight_scale"))
    supports_weight_switch = True

    def _get_weight_switch_specs(
        self, layer: torch.nn.Module, config: WeightSwitchConfig
    ) -> tuple[tuple[WeightSwitchGatherSpec, ...], tuple[WeightSwitchRepeatSpec, ...], str]:
        gather_specs, repeat_specs, shard_axis = super()._get_weight_switch_specs(layer, config)
        # Default class specs describe the natural (N, K/2) orientation; a
        # contiguous k-major preprocess output stores (K/2, N), swapping the
        # sharded axes. Unprocessed layers still use the natural layout.
        if getattr(layer, HIFP4_X2_TRANS_ATTR, True):
            return gather_specs, repeat_specs, shard_axis
        gather_dim = 0 if shard_axis == "input" else 1
        return (
            (
                WeightSwitchGatherSpec("weight", gather_dim=gather_dim),
                WeightSwitchGatherSpec("weight_scale", gather_dim=gather_dim),
            ),
            repeat_specs,
            shard_axis,
        )

    def __init__(self):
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
        if bias is not None:
            raise NotImplementedError("W4A8 HiF4 linear does not support bias")
        original_shape = x.shape
        if x.dim() > 2:
            x = x.view(-1, x.shape[-1])
        quantized_x, pertoken_scale = torch_npu.npu_dynamic_mx_quant(
            x,
            dst_type=torch.float8_e4m3fn,
            scale_alg=self.dynamic_mx_quant_scale_alg,
        )
        output_dtype = x.dtype

        # x1 is MXFP8 (M, K); x2/x2_scale are the npu_weight_quant_preprocess
        # outputs from process_weights_after_loading. Layer parameters are
        # stored contiguous: a non-contiguous k-major preprocess output is
        # transposed back to natural (N, K/2) / (N, K/64, 1) for storage, so
        # `_hifp4_x2_trans` is True and the forward rebuilds the (K/2, N) /
        # (K/64, N, 1) views the NZ matmul dispatch
        # (aclnnQuantMatmulWeightNz) keys off; an already-contiguous k-major
        # output is stored as-is (`_hifp4_x2_trans` False) and passed through
        # here.
        # Graph mode needs the layer parameters contiguous. These transposes
        # are pure view metadata, and the FRACTAL_NZ descriptor rides on the
        # storage, so the operator sees the same (K/2, N) / (K/64, N, 1) pair
        # in both branches.
        #
        # `group_sizes` must stay unset for MXFP8 x HiFp4: the NZ dispatch
        # rejects it and pins groupSize to -1 (MXFP8 x MXFP4 instead passes
        # 32 here).
        weight = layer.weight
        weight_scale = layer.weight_scale
        if getattr(layer, HIFP4_X2_TRANS_ATTR, False):
            weight = weight.transpose(-2, -1)  # (N,K/2) -> (K/2,N)
            weight_scale = weight_scale.transpose(-3, -2)  # (N,K/64,1) -> (K/64,N,1)
        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()
        output = torch_npu.npu_quant_matmul(
            quantized_x,
            weight,
            weight_scale,
            scale_dtype=scale_dtype,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=ACT_SCALE_DTYPE,
            bias=None,
            offset=None,
            output_dtype=output_dtype,
            x2_dtype=x2_dtype,
            y_scale=None,
        )
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)
        return output

    def process_weights_after_loading(self, layer):
        """Apply the upstream inference layout once per loaded layer."""
        if getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        # The checkpoint stores the packed HiFp4 weight as (N, K/2) uint8 and
        # its float32 scale as (N, K/64).
        # npu_weight_quant_preprocess returns the Ascend affinity
        # (FRACTAL_NZ) weight the NZ matmul dispatch
        # (aclnnQuantMatmulWeightNz) requires: C0 is 32 bytes, i.e. exactly
        # 64 HiFp4 codes.
        weight, weight_scale, _, _ = _preprocess_hif4_weight(layer.weight.data, layer.weight_scale.data)
        # Graph mode needs the layer parameters to be contiguous. A
        # non-contiguous preprocess output is transposed back to natural
        # (N, K/2) / (N, K/64, 1) for storage, and the forward rebuilds the
        # k-major views (see `apply`, gated by `_hifp4_x2_trans`). An already
        # contiguous k-major output is stored as-is and passed through in the
        # forward. The FRACTAL_NZ storage descriptor rides on the storage, so
        # the transposes are pure view metadata and the matmul still sees the
        # exact (K/2, N) / (K/64, N, 1) pair it would otherwise get.
        # `is_contiguous()` distinguishes the two outputs for this 2-D weight:
        # a transposed (K/2, N) view of natural contiguous (N, K/2) storage is
        # non-contiguous, while a contiguous output is already stored K-major.
        x2_trans = not weight.is_contiguous()
        if x2_trans:
            weight = weight.transpose(-2, -1)  # (K/2,N) -> (N,K/2)
            weight_scale = weight_scale.transpose(-3, -2)  # (K/64,N,1) -> (N,K/64,1)
        layer.weight.data = weight
        layer.weight_scale.data = weight_scale
        setattr(layer, HIFP4_X2_TRANS_ATTR, x2_trans)
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)
