# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp-scoped CANN WeightNzV2 GMM1 routing."""

import types

import torch
import torch_npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.fused_moe.moe_utils import enable_fusion_gmmswigluquant
from vllm_ascend.quantization.methods.w4a8.w4a8 import (
    ACL_FORMAT_FRACTAL_NZ_C0_16,
    AscendW4A8DynamicFusedMoEMethod,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, dispose_tensor


def _apply_cann_weight_nz_gmm1(self: AscendW4A8DynamicFusedMoEMethod, mlp_compute_input):
    w1, w1_scale = self._get_mlp_weights(mlp_compute_input.layer)[:2]
    group_list, group_list_type = self._maybe_convert_group_list(mlp_compute_input)
    if (
        mlp_compute_input.activation == MoEActivation.SITU
        or bool(mlp_compute_input.swiglu_limit)
        or group_list_type != 1
        or torch_npu.get_npu_format(w1[0]) not in (ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_FRACTAL_NZ_C0_16)
    ):
        return AscendW4A8DynamicFusedMoEMethod.apply_gmm1_act_quant(self, mlp_compute_input)
    hidden_states, x_scale = self._quant_hidden_states(mlp_compute_input.hidden_states, mlp_compute_input.dynamic_scale)
    w1_scale_bias = self._get_mlp_scale_bias(mlp_compute_input.layer)[0]
    output = torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz_v2_cann(
        x=hidden_states,
        weight=w1,
        weight_scale=w1_scale,
        weight_assist_matrix=w1_scale_bias,
        bias=None,
        x_scale=x_scale,
        smooth_scale=None,
        group_list=group_list.to(torch.int64),
        group_list_type=group_list_type,
    )
    dispose_tensor(mlp_compute_input.hidden_states)
    return output


def refresh_cann_weight_nz_gmm1_bindings(model: torch.nn.Module) -> int:
    method_cls = AscendW4A8DynamicFusedMoEMethod
    methods: list[AscendW4A8DynamicFusedMoEMethod] = []
    for module in model.modules():
        raw_method = getattr(module, "quant_method", None)
        quant_method = raw_method if isinstance(raw_method, method_cls) else getattr(raw_method, "quant_method", None)
        if isinstance(quant_method, method_cls):
            if getattr(quant_method.apply_gmm1_act_quant, "__func__", None) is _apply_cann_weight_nz_gmm1:
                del quant_method.__dict__["apply_gmm1_act_quant"]
            methods.append(quant_method)
    if not methods or not enable_fusion_gmmswigluquant():
        return 0
    cann_op = getattr(torch.ops._C_ascend, "grouped_matmul_swiglu_quant_weight_nz_v2_cann", None)
    probe_op = getattr(torch.ops._C_ascend, "is_cann_weight_nz_v2_available", None)
    if not (callable(cann_op) and callable(probe_op) and probe_op()):
        return 0
    bound = 0
    for quant_method in methods:
        if getattr(quant_method, "use_expert_weight_list", False):
            continue
        quant_method.apply_gmm1_act_quant = types.MethodType(  # type: ignore[method-assign]
            _apply_cann_weight_nz_gmm1,
            quant_method,
        )
        bound += 1
    return bound
