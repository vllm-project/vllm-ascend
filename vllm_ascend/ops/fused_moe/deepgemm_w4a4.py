# SPDX-License-Identifier: Apache-2.0
"""W4A4 MegaMoE using DeepGEMM-Ascend's fused kernel.

Requires the packed-input and CANN-compatible DeepGEMM-Ascend extension.
Routed Linear1 uses MXFP4 activations/weights; Linear2 uses MXFP8 activations
and MXFP4 weights. Packed FP4 inputs expand exactly inside the fused kernel.
Shared experts retain separate MXFP8 inputs and weights.
"""

import deep_gemm
import torch
import torch_npu

from vllm_ascend.distributed.parallel_state import get_mc2_group


def prepare_weights(layer):
    """Replace ND storage with fused-kernel storage, retaining one weight copy."""
    if hasattr(layer, "deepgemm_w4a4_w13_weight"):
        raise ValueError("deepgemm_w4a4 does not support runtime weight reload; restart the service")
    pairs = []
    for prefix in ("w13", "w2"):
        weight = getattr(layer, prefix + "_weight").data
        scale = getattr(layer, prefix + "_weight_scale").data
        if weight.dtype not in (torch.int8, torch.uint8) or weight.ndim != 3:
            raise ValueError("DeepGEMM W4A4 requires three-dimensional packed MXFP4 routed weights")
        if weight.shape[-1] * 2 % 64 or scale.numel() != weight.numel() // 16:
            raise ValueError("deepgemm_w4a4 requires paired MX scales and a reduction dimension divisible by 64")
        pairs.append(
            (
                weight.view(torch.int8),
                scale.contiguous().view(torch.uint8).reshape(*weight.shape[:2], -1).view(torch.int16),
            )
        )
    layer.deepgemm_w4a4_moe_shape = (pairs[0][0].shape[0], pairs[0][0].shape[2] * 2, pairs[1][0].shape[2] * 2)
    transformed = deep_gemm.transform_weights_for_mega_moe(*pairs)
    for prefix, (weight, scale) in zip(("w13", "w2"), transformed):
        parameter = getattr(layer, prefix + "_weight")
        scale_parameter = getattr(layer, prefix + "_weight_scale")
        parameter.data = weight.view(parameter.dtype).reshape(parameter.shape)
        scale_parameter.data = scale.view(torch.uint8).reshape(scale_parameter.shape)
        setattr(layer, "deepgemm_w4a4_" + prefix + "_weight", weight)
        setattr(layer, "deepgemm_w4a4_" + prefix + "_scale", scale)
        # The fused comm hook consumes the transformed tensors above. These
        # views preserve the quant-method payload ABI without allocating copies.
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_list", list(parameter.data.unbind()))
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_scale_list", list(scale_parameter.data.unbind()))


def _shared_weights(layer, weights):
    if getattr(weights, "shared_w1", None) is None:
        return None, None
    if not hasattr(layer, "deepgemm_w4a4_shared_weights"):

        def pair(weight, scale):
            if isinstance(weight, list):
                if len(weight) != 1:
                    raise ValueError("DeepGEMM W4A4 shared experts require one merged weight tensor")
                weight, scale = weight[0], scale[0]
            if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
                raise ValueError("DeepGEMM W4A4 shared experts require ND MXFP8 weights")
            return weight, scale.contiguous().view(torch.uint8).reshape(weight.shape[0], -1).view(torch.int16)

        layer.deepgemm_w4a4_shared_weights = deep_gemm.transform_weights_for_mega_moe(
            pair(weights.shared_w1, weights.shared_w1_scale),
            pair(weights.shared_w2, weights.shared_w2_scale),
        )
    return layer.deepgemm_w4a4_shared_weights


def run_megamoe(dispatcher, inp, weights):
    """Quantize input, then fuse dispatch, both GEMMs, SwiGLU and combine."""
    layer = inp.layer
    if getattr(inp, "dynamic_eplb", False) or getattr(inp.routing, "global_redundant_expert_num", 0):
        raise ValueError("DeepGEMM W4A4 fused W4A4 does not support dynamic EPLB or redundant experts")
    activation = getattr(inp.activation, "value", inp.activation)
    if activation != "silu" or inp.routing.apply_router_weight_on_input:
        raise ValueError("DeepGEMM W4A4 requires SwiGLU and output router weighting")
    if inp.hidden_states.dtype != torch.bfloat16:
        raise ValueError("DeepGEMM W4A4 requires BF16 hidden states")
    if not hasattr(layer, "deepgemm_w4a4_moe_shape"):
        raise ValueError("deepgemm_w4a4 requires prepared W4A4 MXFP4 routed weights")
    tokens = inp.hidden_states.shape[0]
    if tokens > dispatcher.max_num_tokens_per_rank:
        raise ValueError("deepgemm_w4a4 input exceeds the configured per-rank token capacity")
    local_experts, hidden, intermediate = layer.deepgemm_w4a4_moe_shape
    shared_w1, shared_w2 = _shared_weights(layer, weights)
    num_shared = 0 if shared_w1 is None else shared_w1[0].shape[0] * shared_w1[0].shape[1] // (2 * intermediate)
    capacity = dispatcher.max_num_tokens_per_rank
    shape = (
        local_experts * dispatcher.ep_world_size,
        capacity,
        inp.topk_ids.shape[1],
        hidden,
        intermediate,
        num_shared,
    )
    # The dispatcher belongs to the shared comm implementation, not each layer.
    # Capacity is rank-invariant. Reusing storage avoids 75 symmetric allocations.
    if not hasattr(dispatcher, "deepgemm_w4a4_symm_buffer"):
        dispatcher.deepgemm_w4a4_symm_buffer = deep_gemm.SymmBuffer(
            get_mc2_group().device_group, *shape[:5], num_shared_experts=num_shared, mma_type="fp4xfp4"
        )
        dispatcher.deepgemm_w4a4_buffer_shape = shape
    elif dispatcher.deepgemm_w4a4_buffer_shape != shape:
        raise ValueError("Sequential DeepGEMM W4A4 layers must use the same registered buffer configuration")
    buffer = dispatcher.deepgemm_w4a4_symm_buffer
    if tokens:
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            inp.hidden_states, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="rint"
        )
        buffer.x[:tokens].copy_(quantized.view(torch.int8))
        buffer.x_sf[:tokens].copy_(scale.contiguous().view(torch.uint8).reshape(tokens, -1).view(torch.int16))
        if num_shared:
            shared, shared_scale = torch_npu.npu_dynamic_mx_quant(
                inp.hidden_states, dst_type=torch.float8_e4m3fn, round_mode="rint"
            )
            buffer.shared_l1_acts[:tokens].copy_(shared)
            buffer.shared_l1_acts_sf[:tokens].copy_(
                shared_scale.contiguous().view(torch.uint8).reshape(tokens, -1).view(torch.int16)
            )
    buffer.topk_idx[:tokens].copy_(inp.topk_ids)
    probabilities = inp.topk_weights
    if num_shared:
        probabilities = probabilities * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
    buffer.topk_weights[:tokens].copy_(probabilities)
    output = torch.empty_like(inp.hidden_states)
    # Zero-token ranks still participate: peers may route experts to this rank.
    deep_gemm.fp8_fp4_mega_moe(
        output,
        (layer.deepgemm_w4a4_w13_weight, layer.deepgemm_w4a4_w13_scale),
        (layer.deepgemm_w4a4_w2_weight, layer.deepgemm_w4a4_w2_scale),
        buffer,
        shared_l1_weights=shared_w1,
        shared_l2_weights=shared_w2,
        cann_compatible=True,
    )
    return output, buffer.expert_recv_count.sum(dim=0, dtype=torch.int64)
