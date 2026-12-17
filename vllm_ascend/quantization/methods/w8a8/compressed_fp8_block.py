# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Read compressed-tensors block FP8 through the existing native Ascend schemes.

The tensors contain dequantization multipliers in both checkpoint formats;
compressed-tensors names them weight_scale, generic HF FP8 uses
weight_scale_inv. Adapt the loader-facing names before the existing native
post-processing. No checkpoint bytes or quantization config change.
"""

from vllm.model_executor.utils import move_parameter

from vllm_ascend.quantization.methods.base import AscendLinearScheme, AscendMoEScheme
from vllm_ascend.quantization.methods.w8a8.fp8_block import (
    AscendNativeFp8BlockFusedMoEMethod,
    AscendNativeFp8BlockLinearMethod,
)


def _checkpoint_names(parameters):
    return {
        name.removesuffix("_inv") if name.endswith("_scale_inv") else name: value for name, value in parameters.items()
    }


class _CompressedLinearScales(AscendLinearScheme):
    def get_pergroup_param(self, *args, **kwargs):
        return _checkpoint_names(super().get_pergroup_param(*args, **kwargs))

    def process_weights_after_loading(self, layer):
        move_parameter(layer, "weight_scale", "weight_scale_inv")
        super().process_weights_after_loading(layer)


class _CompressedExpertScales(AscendMoEScheme):
    def get_dynamic_quant_param(self, *args, **kwargs):
        return _checkpoint_names(super().get_dynamic_quant_param(*args, **kwargs))

    def process_weights_after_loading(self, layer):
        for name in ("w13_weight_scale", "w2_weight_scale"):
            move_parameter(layer, name, name + "_inv")
        super().process_weights_after_loading(layer)


class CompressedNativeFp8BlockLinear(_CompressedLinearScales, AscendNativeFp8BlockLinearMethod):
    """Compressed-tensors loader names with native block-FP8 execution."""


class CompressedNativeFp8BlockMoE(_CompressedExpertScales, AscendNativeFp8BlockFusedMoEMethod):
    """Compressed-tensors expert scales with native block-FP8 execution."""
