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
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts  # noqa: F401
from vllm_ascend.quantization.utils import (
    HIFLOAT4_SCALE_DTYPE,
    HIFLOAT4_X2_DTYPE,
    hif4_dynamic_quant,
    hif4_swiglu_quant,
)
from vllm_ascend.utils import AscendDeviceType, dispose_tensor, get_ascend_device_type

from ..base import (
    AscendLinearScheme,
    AscendMoEScheme,
    QuantType,
)
from ..registry import register_scheme

# Shared attribute names used by veRL to discover reload state on model layers.
HIFP4_ORIGINAL_SHAPES_ATTR = "_hifp4_original_shapes"
HIFP4_TRANSFORMED_ATTR = "_hifp4_transformed"
HIFP4_MOE_KPACKED_ATTR = "_hifp4_moe_kpacked_transpose"


# Activation quantization goes through the delivered ``cann_ops_nn`` op -- see
# ``hif4_dynamic_quant`` in quantization/utils.py. The torch_npu wrapper
# ``npu_dynamic_hi_f4_quant`` is NOT usable: it forwards straight to
# ``aclnnDynamicHiF4Quant``, whose OpDef declares hifloat4 / hifloat4_scale
# outputs that this torch build cannot allocate, so the call segfaults inside
# ``NnopbaseAddOutput`` before a single instruction runs.
# ``npu_dynamic_mx_quant(dst_type=hifloat4_x2)`` is no alternative either: its
# OpDef rejects hifloat4 as a destination type.


# ``npu_swiglu_hi_f4_quant`` treats swiglu_limit <= 0 as "no clamp", but its
# clamp_limit parameter must stay positive and finite.
_HIF4_NO_CLAMP_LIMIT = 65504.0


def _ensure_symbols_available(feature: str, symbols: tuple[str, ...]) -> None:
    missing = [symbol for symbol in symbols if not hasattr(torch_npu, symbol)]
    if missing:
        raise RuntimeError(
            f"{feature} requires torch_npu symbols that are not available in this "
            f"torch_npu build: {', '.join(missing)}. Please upgrade torch_npu."
        )


def ensure_hif4_linear_available(feature: str) -> None:
    _ensure_symbols_available(feature, ("hifloat4_x2", "hifloat4_scale", "npu_quant_matmul"))


def ensure_hif4_moe_available(feature: str) -> None:
    # HiFloat4 cannot reuse npu_grouped_matmul_swiglu_quant_v2 (its scale dtypes
    # only accept float8_e8m0); the explicit-step pipeline is documented on the
    # scheme class below.
    _ensure_symbols_available(
        feature,
        ("hifloat4_x2", "hifloat4_scale", "npu_swiglu_hi_f4_quant", "npu_grouped_matmul"),
    )


# HiFloat4 quantizes in a fixed 64-element block (npu_swiglu_hi_f4_quant and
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

    rl_quant_type = "W4A4_HIFP4"

    model_dtype = None

    def __init__(self):
        ensure_hif4_linear_available("W4A4_HIF4 linear quantization")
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
        # reshape x for Qwen VL models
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

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=HIFLOAT4_SCALE_DTYPE,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=HIFLOAT4_SCALE_DTYPE,
            bias=bias,
            output_dtype=output_dtype,
            x1_dtype=HIFLOAT4_X2_DTYPE,
            x2_dtype=HIFLOAT4_X2_DTYPE,
            group_sizes=[1, 1, self.group_size],
        )
        # reshape output for Qwen VL models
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
        if not hasattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR):
            setattr(
                layer,
                HIFP4_ORIGINAL_SHAPES_ATTR,
                {
                    "weight": tuple(layer.weight.shape),
                    "weight_scale": tuple(layer.weight_scale.shape),
                },
            )

        layer.weight.data = layer.weight.data.transpose(0, 1)
        layer.weight_scale.data = layer.weight_scale.data.transpose(0, 1).unsqueeze(-1)
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)

    def restore_weights_for_rl_loading(self, layer):
        """Validate all restored tensors before publishing checkpoint layout."""
        restored = {}
        if not getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        restored["weight"] = layer.weight.data.transpose(0, 1)
        restored["weight_scale"] = layer.weight_scale.data.squeeze(-1).transpose(0, 1)
        for name, shape in getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR).items():
            restored_tensor = restored.get(name)
            if restored_tensor is None or tuple(restored_tensor.shape) != shape:
                raise RuntimeError(f"HiFP4 reload shape mismatch for {name}: expected {shape}")
        for name, value in restored.items():
            getattr(layer, name).data = value
        setattr(layer, HIFP4_TRANSFORMED_ATTR, False)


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

    A comm-quantizing dispatcher hands the packed activations over as uint8
    bytes; that storage dtype must never become the gmm output dtype, because
    aclnnGroupedMatmulV4 rejects a uint8 output for hifloat4 inputs. A float
    input keeps its own dtype, anything else falls back to the precision the
    quant params were built with.
    """
    if input_dtype in (torch.bfloat16, torch.float16):
        return input_dtype
    mxfp = quant.mxfp
    use_bf16 = True if mxfp is None else mxfp.use_bf16
    return torch.bfloat16 if use_bf16 else torch.float16


def _repack_hif4_moe_weight(weight: torch.Tensor) -> torch.Tensor:
    """Repack expert weights for the npu_grouped_matmul HiFloat4 layout.

    The checkpoint stores (E, N, K // 2): each byte packs two adjacent K
    elements. The grouped-matmul kernel instead expects (E, K, N // 2): the K
    dim holds one HiFloat4 code per byte and the N dim is packed (the kernel
    reads weight.shape[2] as bytes and derives the logical n as 2 * shape[2];
    see the official op-plugin hif4 test where weight (2, 80, 1756) yields an
    output of (111, 3512) with scale (2, 2, 3512, 1)).

    Repacking is a bit-level transpose of the packing axis: unpack K pairs
    (low nibble first), transpose to K-major, then pack adjacent N pairs.
    Done per expert to bound the transient unpacked buffer.
    """
    e_num, n_size, k_half = weight.shape
    k_size = k_half * 2
    repacked = torch.empty(e_num, k_size, n_size // 2, dtype=weight.dtype, device=weight.device)
    for e in range(e_num):
        w = weight[e]
        # (N, K/2) bytes -> (N, K) one code per byte, low nibble = even element
        # CANN 9.3.0 on this sim SoC has no aclnnLeftShifts; use the equivalent
        # nibble arithmetic (identical results for uint8 inputs).
        codes = torch.stack((w & 0x0F, (w.float() / 16).to(torch.uint8)), dim=-1).reshape(n_size, k_size)
        # (N, K) -> (K, N) -> pack adjacent N pairs into bytes
        codes = codes.transpose(0, 1)
        repacked[e] = codes[..., 0::2] | (codes[..., 1::2] * 16)
    return repacked


def _restore_hif4_moe_weight(weight: torch.Tensor) -> torch.Tensor:
    """Undo inference packing (E, K, N/2) to checkpoint layout (E, N, K/2)."""
    experts, k_size, n_half = weight.shape
    restored = torch.empty(experts, n_half * 2, k_size // 2, dtype=weight.dtype, device=weight.device)
    for expert in range(experts):
        packed = weight[expert]
        codes = torch.stack((packed & 0x0F, (packed.float() / 16).to(torch.uint8)), dim=-1).reshape(k_size, n_half * 2)
        codes = codes.transpose(0, 1)
        restored[expert] = codes[..., 0::2] | (codes[..., 1::2] * 16)
    return restored


@register_scheme("W4A4_HIF4", "moe")
@register_scheme("W4A4_HIFP4", "moe")
class AscendW4A4HiF4DynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoe method for Ascend W4A4_HIF4 (HiFloat4).

    HiFloat4 cannot use the fused npu_grouped_matmul_swiglu_quant_v2 (its
    dtype lists exclude hifloat4), so the MoE MLP runs as explicit steps —
    dynamic quant -> gmm1 -> npu_swiglu_hi_f4_quant -> gmm2 — implemented by
    the gmm hooks below, which ``apply_moe_mlp`` drives.

    Both scheme spellings are registered on purpose: modelslim quant
    descriptions write "W4A4_HIFP4" while the framework-side convention is
    "W4A4_HIF4".
    """

    rl_quant_type = "W4A4_HIFP4"

    model_dtype = None
    quant_type: QuantType = QuantType.W4A4HIF4
    # HiFloat4 activates through the dedicated npu_swiglu_hi_f4_quant op, so
    # silu must take the fused gmm1+activation+quant hook below.
    fused_activations = frozenset({"silu"})
    # npu_swiglu_hi_f4_quant hardcodes a 64-element quant block, so the weight
    # group size must match or the gmm2 scale blocks would misalign.
    HIF4_MOE_GROUP_SIZE = 64

    def __init__(self):
        ensure_hif4_moe_available("W4A4_HIF4 MoE quantization")

        # npu_swiglu_hi_f4_quant quantizes with a fixed 64 block, so the block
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
        if x.dtype not in [torch.uint8]:
            topk_weights = topk_weights.to(x.dtype)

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
                mxfp_act_quant_type=HIFLOAT4_X2_DTYPE,
                mxfp_weight_quant_type=HIFLOAT4_X2_DTYPE,
                mxfp_scale_dtype=HIFLOAT4_SCALE_DTYPE,
                mxfp_per_token_scale_dtype=HIFLOAT4_SCALE_DTYPE,
                mxfp_use_bf16=(x.dtype in [torch.bfloat16, torch.uint8]),
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
            ),
            quant_method=self,
        )

    def process_weights_after_loading(self, layer):
        """Transform MoE weights for the NPU HiFloat4 grouped-matmul path.

        A6 keeps weight and scale as transposed views of the original K-packed
        checkpoint. Its scale encoding cannot be converted by copying bytes
        into the legacy N-packed layout below.

        Legacy layout:
        - w13_weight: (E, 2I, H/2) -> (E, H, I) via _repack_hif4_moe_weight
        - w13_weight_scale: (E, 2I, H/64) -> (E, H/64, 2I, 1)
        (same for w2). The kernel reads the weight as (E, K, N/2) with one
        code per byte along K and the logical n equal to 2 * weight.shape[2],
        which the scale (K blocks, logical N, trailing 1) matches:
        scale.shape[2] == 2 * weight.shape[2]. Unlike MXFP4, the HiFloat4
        scale is float32 and carries no ALIGN trailing dim of 2.

        The scale is materialised contiguously on purpose.
        aclnnGroupedMatmulV4 derives a "transposed" flag from each operand's
        strides and rejects the pair when they disagree -- "The transposition of
        scale/weight should be equal, but actual transpositions are true/false".
        The repacked weight is a plain (E, K, N/2) tensor, so the scale has to be
        plain too; leaving it as the transposed (E, 2I, H/64) view made the two
        flags disagree. MXFP4 gets away with a transposed scale only because its
        weight is a transposed view as well.
        """
        if getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        if not hasattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR):
            setattr(
                layer,
                HIFP4_ORIGINAL_SHAPES_ATTR,
                {
                    "w13_weight": tuple(layer.w13_weight.shape),
                    "w2_weight": tuple(layer.w2_weight.shape),
                    "w13_weight_scale": tuple(layer.w13_weight_scale.shape),
                    "w2_weight_scale": tuple(layer.w2_weight_scale.shape),
                },
            )
        if get_ascend_device_type() == AscendDeviceType.A6:
            # HiFloat4_SCALE is direction-dependent packed storage. A plain
            # transpose+contiguous does not convert its encoding to axis=-2.
            # Preserve the checkpoint's K-packed data and both transposed
            # views: GMM then reads the matching axis=-1 scale encoding.
            layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2)
            layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2)
            layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(1, 2).unsqueeze(-1)
            layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(1, 2).unsqueeze(-1)
            setattr(layer, HIFP4_MOE_KPACKED_ATTR, True)
        else:
            layer.w13_weight.data = _repack_hif4_moe_weight(layer.w13_weight.data)
            layer.w2_weight.data = _repack_hif4_moe_weight(layer.w2_weight.data)
            layer.w13_weight_scale.data = layer.w13_weight_scale.data.transpose(1, 2).unsqueeze(-1).contiguous()
            layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(1, 2).unsqueeze(-1).contiguous()
            setattr(layer, HIFP4_MOE_KPACKED_ATTR, False)
        setattr(layer, HIFP4_TRANSFORMED_ATTR, True)

    def restore_weights_for_rl_loading(self, layer):
        """Validate all restored tensors before publishing checkpoint layout."""
        restored = {}
        if not getattr(layer, HIFP4_TRANSFORMED_ATTR, False):
            return
        if getattr(layer, HIFP4_MOE_KPACKED_ATTR, False):
            restored["w13_weight"] = layer.w13_weight.data.transpose(1, 2)
            restored["w2_weight"] = layer.w2_weight.data.transpose(1, 2)
        else:
            restored["w13_weight"] = _restore_hif4_moe_weight(layer.w13_weight.data)
            restored["w2_weight"] = _restore_hif4_moe_weight(layer.w2_weight.data)
        restored["w13_weight_scale"] = layer.w13_weight_scale.data.squeeze(-1).transpose(1, 2).contiguous()
        restored["w2_weight_scale"] = layer.w2_weight_scale.data.squeeze(-1).transpose(1, 2).contiguous()
        for name, shape in getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR).items():
            restored_tensor = restored.get(name)
            if restored_tensor is None or tuple(restored_tensor.shape) != shape:
                raise RuntimeError(f"HiFP4 reload shape mismatch for {name}: expected {shape}")
        for name, value in restored.items():
            getattr(layer, name).data = value
        setattr(layer, HIFP4_TRANSFORMED_ATTR, False)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """gate/up projection over the HiFloat4-quantized MLP input.

        Serves every activation that has no fused gmm1+act+quant op (SiTU:
        the delivered situ ops only write MXFP, never hifloat4), where the
        MLP stage activates the bf16 output generically and then calls
        ``apply_act_quant`` to requantize it for ``apply_gmm2``.
        """
        input_hidden_states = mlp_compute_input.hidden_states
        weights = mlp_compute_input.weights
        w1 = _single_hif4_weight(weights.w1, name="w1")
        w1_scale = _single_hif4_weight(weights.w1_scale, name="w1_scale")

        if mlp_compute_input.dynamic_scale is None:
            # Local dynamic quant by the delivered cann_ops_nn op (rationale in
            # hif4_dynamic_quant): fixed 64-element block, trailing-1 float32
            # (M, ceil(K / 64), 1) scale returned as is.
            hidden_states, pertoken_scale = hif4_dynamic_quant(input_hidden_states, axis=-1)
            # gmm1 no longer consumes the bf16 source, so release it before the
            # gmm1 output is allocated.
            dispose_tensor(input_hidden_states)
        else:
            # A comm-quantizing dispatcher already quantized: the MC2 dispatch
            # returns a 2D (M, Kb) float32 scale and All2AllV a 3D trailing-1
            # one, so normalize appends the trailing 1 the 2D form lacks.
            hidden_states = input_hidden_states
            pertoken_scale = DeviceOperator.maybe_normalize_mxfp_scale_layout(mlp_compute_input.dynamic_scale)

        compute_dtype = _hif4_output_dtype(input_hidden_states.dtype, mlp_compute_input.quant)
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
            x_dtype=HIFLOAT4_X2_DTYPE,
            weight_dtype=HIFLOAT4_X2_DTYPE,
            scale_dtype=HIFLOAT4_SCALE_DTYPE,
            per_token_scale_dtype=HIFLOAT4_SCALE_DTYPE,
        )[0]

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput) -> tuple[torch.Tensor, torch.Tensor]:
        """gate/up projection + SwiGLU + requant, the pipeline HiFloat4 needs.

        The generic fused ``npu_grouped_matmul_swiglu_quant_v2`` cannot serve
        HiFloat4, so the activation is produced by the dedicated
        ``npu_swiglu_hi_f4_quant`` op, which fuses SwiGLU with the requant to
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

    def apply_act_quant(
        self,
        mlp_compute_input: MoEMlpComputeInput,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Requantize the generically activated output to HiFloat4 for gmm2.

        Same 64-element block and trailing-1 float32 scale as the fused SwiGLU
        requant; the grouping must stay aligned with the w2 weight scale, so a
        width the block cannot divide fails here instead of inside gmm2.
        """
        last_dim = hidden_states.shape[-1]
        if last_dim % self.group_size != 0:
            raise ValueError(
                f"W4A4_HIF4 activation requant expects a width that is a multiple of "
                f"the {self.group_size}-element HiFloat4 block, but got {last_dim}."
            )
        return hif4_dynamic_quant(hidden_states, axis=-1)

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

        # inputs are uint8-packed after a comm-quantizing dispatch, so the
        # output dtype comes from the quant params, never from the payload.
        compute_dtype = _hif4_output_dtype(mlp_compute_input.hidden_states.dtype, mlp_compute_input.quant)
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
            x_dtype=HIFLOAT4_X2_DTYPE,
            weight_dtype=HIFLOAT4_X2_DTYPE,
            scale_dtype=HIFLOAT4_SCALE_DTYPE,
            per_token_scale_dtype=HIFLOAT4_SCALE_DTYPE,
        )[0]
