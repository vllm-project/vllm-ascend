# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-only weight preparation for the shared expert's first projection."""

import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.nz import mxfp8_nz
from vllm_ascend.utils import _should_trans_nz, maybe_trans_nz

_MXFP8_GROUP_SIZE = 32


class _KimiSharedGateUpMXFP8LinearMethod(AscendW8A8MXFP8DynamicLinearMethod):
    """Expose [K, N] views of physical [N, K] NZ weights to the inherited QMM."""

    def __init__(self, method: AscendW8A8MXFP8DynamicLinearMethod):
        # The original instance has already validated hardware and read config.
        self.__dict__.update(vars(method))

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_mxfp8_transformed", False):
            return

        weight = layer.weight.data
        layer._mxfp8_shared_nk_nz_layout = (
            self.group_size == _MXFP8_GROUP_SIZE
            and weight.shape[1] >= weight.shape[0]
            and not getattr(layer, "_single_group_gmm_nz", False)
            and not getattr(layer, "_fused_preprocess_managed", False)
            and not getattr(layer, "skip_weight_nz_conversion", False)
            and _should_trans_nz(weight)
        )
        if not layer._mxfp8_shared_nk_nz_layout:
            return super().process_weights_after_loading(layer)

        if not hasattr(layer, "_mxfp8_original_shapes"):
            layer._mxfp8_original_shapes = {
                "weight": tuple(weight.shape),
                "weight_scale": tuple(layer.weight_scale.shape),
            }
        # Installation is restricted to column-parallel gate/up projections.
        layer.mxfp8_tp_padding = (0, 0)
        scale = layer.weight_scale.data
        scale = F.pad(scale, (0, scale.shape[1] % 2)).reshape(weight.shape[0], -1, 2).contiguous()
        nz_weight = maybe_trans_nz(weight.contiguous(), **mxfp8_nz().cast_kwargs())
        if not hasattr(layer, "_mxfp8_weight_buf"):
            layer._mxfp8_weight_buf = nz_weight
            layer._mxfp8_scale_buf = scale
        else:
            # NZ-to-NZ copies retain the storage captured by ACL graphs.
            layer._mxfp8_weight_buf.copy_(nz_weight)
            layer._mxfp8_scale_buf.copy_(scale)
        # Do not materialize either transpose: CANN uses these strides to
        # select the NK NZ QMM path instead of the KN Stream-K layout.
        layer.weight.data = layer._mxfp8_weight_buf.transpose(0, 1)
        layer.weight_scale.data = layer._mxfp8_scale_buf.transpose(0, 1)
        layer._mxfp8_transformed = True

    def restore_weights_for_rl_loading(self, layer):
        if not getattr(layer, "_mxfp8_shared_nk_nz_layout", False):
            return super().restore_weights_for_rl_loading(layer)
        if not getattr(layer, "_mxfp8_transformed", False):
            return

        orig_scale_shape = layer._mxfp8_original_shapes["weight_scale"]
        # Give the loader separate ND storage; preserve captured NZ buffers.
        layer.weight.data = torch_npu.npu_format_cast(layer._mxfp8_weight_buf, 2, **mxfp8_nz().cast_kwargs())
        layer.weight_scale.data = layer._mxfp8_scale_buf.reshape(orig_scale_shape[0], -1)[
            :, : orig_scale_shape[1]
        ].clone()
        layer._mxfp8_shared_nk_nz_layout = False
        layer._mxfp8_transformed = False


def _configure_shared_expert_mxfp8(shared_expert):
    """Specialize only Kimi's shared gate/up, retaining its linear adapter."""
    if shared_expert is None:
        return
    if not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8):
        return
    layer = shared_expert.gate_up_proj
    if not isinstance(layer, ColumnParallelLinear) or not isinstance(layer.quant_method, AscendLinearMethod):
        return
    method = layer.quant_method.quant_method
    # Do not replace another model's specialized MXFP8 subclass.
    if type(method) is AscendW8A8MXFP8DynamicLinearMethod:
        layer.quant_method.quant_method = _KimiSharedGateUpMXFP8LinearMethod(method)
