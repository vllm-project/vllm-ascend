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

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts  # noqa: F401
from vllm_ascend.quantization.utils import (
    get_hif4_scale_dtype,
    get_hif4_x2_dtype,
    hif4_dynamic_quant,
    hif4_swiglu_quant,
)
from vllm_ascend.utils import dispose_tensor

from ..base import (
    AscendLinearScheme,
    AscendMoEScheme,
    QuantType,
)
from ..registry import register_scheme

# Marks a layer whose HiF4 parameters are already in the inference layout.
HIFP4_TRANSFORMED_ATTR = "_hifp4_transformed"


# Activation quantization goes through the delivered ``cann_ops_nn`` op -- see
# ``hif4_dynamic_quant`` in quantization/utils.py. The torch_npu wrapper
# ``npu_dynamic_hi_f4_quant`` is NOT usable: it forwards straight to
# ``aclnnDynamicHiF4Quant``, whose OpDef declares hifloat4 / hifloat4_scale
# outputs that this torch build cannot allocate, so the call segfaults inside
# ``NnopbaseAddOutput`` before a single instruction runs.
# ``npu_dynamic_mx_quant(dst_type=hifloat4_x2)`` is no alternative either: its
# OpDef rejects hifloat4 as a destination type.


# The HiFloat4 SwiGLU op treats swiglu_limit <= 0 as "no clamp", but its
# clamp_limit parameter must stay positive and finite.
_HIF4_NO_CLAMP_LIMIT = 65504.0


# HiFloat4 quantizes in a fixed 64-element block (swiglu_hi_f4_quant and
# the HiF4 linear op). The checkpoint-wide "group_size" is not authoritative
# for these layers: a checkpoint that mixes HiFloat4 with MXFP layers carries
# the MXFP value there instead.
HIF4_BLOCK_SIZE = 64


@register_scheme("W4A4_HIF4", "linear")
@register_scheme("W4A4_HIFP4", "linear")
class AscendW4A4HiF4DynamicLinearMethod(AscendLinearScheme):
    """Linear method for Ascend W4A4_HIF4 (HiFloat4) quantization.

    Mirrors AscendW4A4MXFP4DynamicLinearMethod except for the scale: HiFloat4
    uses a float32 scale tagged `hifloat4_scale` with a trailing dim of 1,
    while MXFP4 uses float8_e8m0 stored as uint8 with an ALIGN dim of 2.
    """

    model_dtype = None

    def __init__(self):
        self.group_size = HIF4_BLOCK_SIZE

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}
        return params_dict

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        params_dict = {"weight_scale": torch.empty(output_size, input_size // self.group_size, dtype=torch.float32)}
        return params_dict

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        # Flatten leading dimensions before the per-token HiFloat4 quant.
        original_shape = x.shape
        if x.dim() > 2:
            x = x.view(-1, x.shape[-1])
        # Fixed 64-element block, matching the group_size weight scale; the
        # trailing-1 (..., ceil(k / 64), 1) float32 scale feeds npu_quant_matmul
        # directly (dedicated-op rationale at the top of this module).
        quantized_x, pertoken_scale = hif4_dynamic_quant(x, axis=-1)
        output_dtype = x.dtype
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)

        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()
        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=scale_dtype,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=scale_dtype,
            bias=bias,
            output_dtype=output_dtype,
            x1_dtype=x2_dtype,
            x2_dtype=x2_dtype,
            group_sizes=[1, 1, self.group_size],
        )
        # Restore the leading dimensions of the input.
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)

        return output

    def process_weights_after_loading(self, layer):
        """Process weights after loading for HiFloat4 inference.

        This method transforms weights for NPU HiFloat4 computation:
        - weight: (output_size, input_size // 2) -> (input_size // 2, output_size)
        - weight_scale: (n_dim, k_blocks) -> (k_blocks, n_dim, 1)

        Both results must stay transposed *views*. aclnnQuantMatmulV5 infers the
        logical output n from x2's last dim only when x2 is transposed (a
        contiguous x2 has its last dim read as packed bytes and doubled), and
        the host-side stride check requires the weight scale to carry the same
        transposed layout as x2. The HiFloat4 scale therefore keeps a trailing
        dim of 1 (like the gmm scale) instead of MXFP4's ALIGN dim of 2.
        """
        if getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return

        layer.weight.data = layer.weight.data.transpose(0, 1)
        layer.weight_scale.data = layer.weight_scale.data.transpose(0, 1).unsqueeze(-1)
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)


def _single_hif4_weight(tensor_or_list: torch.Tensor | list[torch.Tensor], *, name: str) -> torch.Tensor:
    """Unwrap the single packed tensor the HiFloat4 grouped matmul consumes.

    The MLP payload carries either the bare tensor or a single-element list
    (the expert-weight-list layout); the op rejects anything else.
    """
    if isinstance(tensor_or_list, list):
        if len(tensor_or_list) != 1:
            raise ValueError(f"{name} must be a tensor or a single-element list, but got {len(tensor_or_list)}.")
        return tensor_or_list[0]
    return tensor_or_list


def _hif4_output_dtype(input_dtype: torch.dtype, quant: MoEQuantParams) -> torch.dtype:
    """Float dtype the HiFloat4 grouped matmuls must write.

    Activations are quantized locally from the bf16/fp16 MLP input, so that
    float dtype is kept. Anything else falls back to the precision the quant
    params were built with rather than the packed storage dtype.
    """
    if input_dtype in (torch.bfloat16, torch.float16):
        return input_dtype
    mxfp = quant.mxfp
    use_bf16 = True if mxfp is None else mxfp.use_bf16
    return torch.bfloat16 if use_bf16 else torch.float16


@register_scheme("W4A4_HIF4", "moe")
@register_scheme("W4A4_HIFP4", "moe")
class AscendW4A4HiF4DynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoe method for Ascend W4A4_HIF4 (HiFloat4).

    HiFloat4 cannot use the fused npu_grouped_matmul_swiglu_quant_v2 (its
    dtype lists exclude hifloat4), so the MoE MLP runs as explicit steps —
    dynamic quant -> gmm1 -> swiglu_hi_f4_quant -> gmm2 — implemented by
    the gmm hooks below, which ``apply_moe_mlp`` drives.

    Both scheme spellings are registered on purpose: modelslim quant
    descriptions write "W4A4_HIFP4" while the framework-side convention is
    "W4A4_HIF4".
    """

    model_dtype = None
    quant_type: QuantType = QuantType.W4A4HIF4
    # HiFloat4 activates through the dedicated swiglu_hi_f4_quant op, so
    # silu must take the fused gmm1+activation+quant hook below.
    fused_activations = frozenset({"silu"})
    # swiglu_hi_f4_quant hardcodes a 64-element quant block, so the weight
    # group size must match or the gmm2 scale blocks would misalign.
    HIF4_MOE_GROUP_SIZE = 64

    def __init__(self):
        # swiglu_hi_f4_quant quantizes with a fixed 64 block, so the block
        # size is fixed by the format rather than taken from the checkpoint-wide
        # "group_size". A mixed checkpoint (HiFloat4 main model + MXFP MTP)
        # carries the MXFP value there and must not fail this layer.
        self.group_size = self.HIF4_MOE_GROUP_SIZE

    @staticmethod
    def get_weight(
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight"] = torch.empty(
            num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
        )
        param_dict["w2_weight"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
        )
        return param_dict

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_sizes // self.group_size,
            dtype=torch.float32,
        )
        param_dict["w2_weight_scale"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.float32
        )
        return param_dict

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        topk_weights = topk_weights.to(x.dtype)
        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                quant_type=self.quant_type,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
                mxfp_act_quant_type=x2_dtype,
                mxfp_weight_quant_type=x2_dtype,
                mxfp_scale_dtype=scale_dtype,
                mxfp_per_token_scale_dtype=scale_dtype,
                mxfp_use_bf16=(x.dtype == torch.bfloat16),
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
            ),
            quant_method=self,
        )

    def process_weights_after_loading(self, layer):
        """Transform MoE weights for the NPU HiFloat4 grouped-matmul path.

        HiFloat4 checkpoints store K-packed weights (E, N, K/2), where each byte
        packs two adjacent K elements. The scale encoding is direction-dependent,
        so a transpose+contiguous copy cannot convert it to the N-packed layout;
        keep the checkpoint bytes and expose weight and scale as transposed views:
        - w13_weight: (E, 2I, H/2) -> view (E, H/2, 2I)
        - w13_weight_scale: (E, 2I, H/64) -> view (E, H/64, 2I, 1)
        (same for w2).

        aclnnGroupedMatmulV4 derives a "transposed" flag from each operand's
        strides and rejects the pair when they disagree, so weight and scale must
        both stay transposed views. Unlike MXFP4, the float32 HiFloat4 scale
        carries a trailing dim of 1 rather than an ALIGN trailing dim of 2.
        """
        if getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
        layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(1, 2).unsqueeze(-1)
        layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(1, 2).unsqueeze(-1)
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """gate/up projection over the locally HiFloat4-quantized MLP input."""
        input_hidden_states = mlp_compute_input.hidden_states
        weights = mlp_compute_input.weights
        w1 = _single_hif4_weight(weights.w1, name="w1")
        w1_scale = _single_hif4_weight(weights.w1_scale, name="w1_scale")

        # Local dynamic quant by the delivered cann_ops_nn op (rationale in
        # hif4_dynamic_quant): fixed 64-element block, trailing-1 float32
        # (M, ceil(K / 64), 1) scale returned as is.
        hidden_states, pertoken_scale = hif4_dynamic_quant(input_hidden_states, axis=-1)
        compute_dtype = _hif4_output_dtype(input_hidden_states.dtype, mlp_compute_input.quant)
        # gmm1 no longer consumes the bf16 source, so release it before the
        # gmm1 output is allocated.
        dispose_tensor(input_hidden_states)

        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w1],
            scale=[w1_scale],
            per_token_scale=[pertoken_scale],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            output_dtype=compute_dtype,
            x_dtype=x2_dtype,
            weight_dtype=x2_dtype,
            scale_dtype=scale_dtype,
            per_token_scale_dtype=scale_dtype,
        )[0]

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput) -> tuple[torch.Tensor, torch.Tensor]:
        """gate/up projection + SwiGLU + requant, the pipeline HiFloat4 needs.

        The generic fused ``npu_grouped_matmul_swiglu_quant_v2`` cannot serve
        HiFloat4, so the activation is produced by the dedicated
        ``swiglu_hi_f4_quant`` op, which fuses SwiGLU with the requant to
        hifloat4 over a fixed 64-element block. Returns the requantized
        activations and their per-token scale, which ``apply_gmm2`` consumes.
        """
        hidden_states = self.apply_gmm1(mlp_compute_input)

        # w13 packs [gate; up] along the last dim, so the gate half is the left
        # one.
        # TODO(hif4): swiglu_mode=0 semantics (assumed silu) still need a
        # numeric comparison against the bf16 path.
        hidden_states, swiglu_out_scale = hif4_swiglu_quant(
            hidden_states,
            activate_dim=-1,
            activate_left=True,
            swiglu_mode=0,
            clamp_limit=(
                mlp_compute_input.swiglu_limit if mlp_compute_input.swiglu_limit > 0 else _HIF4_NO_CLAMP_LIMIT
            ),
            glu_alpha=1.702,
            glu_bias=1.0,
            axis=-1,
        )
        return hidden_states, swiglu_out_scale

    def apply_gmm2(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
        act_out_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """down projection (gmm2) over the requantized activations."""
        if act_out_scale is None:
            raise ValueError("W4A4_HIF4 gmm2 requires the swiglu requant scale.")
        weights = mlp_compute_input.weights
        w2 = _single_hif4_weight(weights.w2, name="w2")
        w2_scale = _single_hif4_weight(weights.w2_scale, name="w2_scale")

        # The activations are uint8-packed HiFloat4, so the output dtype comes
        # from the MLP input, never from the packed payload.
        compute_dtype = _hif4_output_dtype(mlp_compute_input.hidden_states.dtype, mlp_compute_input.quant)
        x2_dtype = get_hif4_x2_dtype()
        scale_dtype = get_hif4_scale_dtype()
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w2],
            scale=[w2_scale],
            bias=None,
            per_token_scale=[act_out_scale],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            output_dtype=compute_dtype,
            x_dtype=x2_dtype,
            weight_dtype=x2_dtype,
            scale_dtype=scale_dtype,
            per_token_scale_dtype=scale_dtype,
        )[0]
