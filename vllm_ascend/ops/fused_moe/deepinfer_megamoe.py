# SPDX-License-Identifier: Apache-2.0
"""W8A8 MegaMoE using DeepInfer's fused Ascend kernel.

Requires the routed-FP8 and CANN-compatible epilogue extension in
DeepInfer/vendor/DeepGEMM-Ascend. Both expert GEMMs use FP8 activations.
"""

import deep_gemm
import torch
import torch_npu

from vllm_ascend.distributed.parallel_state import get_mc2_group


def prepare_weights(layer):
    """Replace ND storage with fused-kernel storage, retaining one weight copy."""
    pairs = []
    for prefix in ("w13", "w2"):
        weight = getattr(layer, prefix + "_weight").data
        scale = getattr(layer, prefix + "_weight_scale").data
        if weight.dtype != torch.float8_e4m3fn or weight.ndim != 3:
            raise ValueError("DeepInfer fused W8A8 requires three-dimensional MXFP8 routed weights")
        pairs.append((weight, scale.contiguous().view(torch.uint8).reshape(*weight.shape[:2], -1).view(torch.int16)))
    layer.deepinfer_moe_shape = (pairs[0][0].shape[0], pairs[0][0].shape[2], pairs[1][0].shape[2])
    transformed = deep_gemm.transform_weights_for_mega_moe(*pairs)
    for prefix, (weight, scale) in zip(("w13", "w2"), transformed):
        parameter = getattr(layer, prefix + "_weight")
        scale_parameter = getattr(layer, prefix + "_weight_scale")
        parameter.data = weight.reshape(parameter.shape)
        scale_parameter.data = scale.view(torch.uint8).reshape(scale_parameter.shape)
        setattr(layer, "deepinfer_" + prefix + "_weight", weight)
        setattr(layer, "deepinfer_" + prefix + "_scale", scale)
        # The fused comm hook consumes the transformed tensors above. These
        # views preserve the quant-method payload ABI without allocating copies.
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_list", list(parameter.data.unbind()))
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_scale_list", list(scale_parameter.data.unbind()))


def _shared_weights(layer, weights):
    if getattr(weights, "shared_w1", None) is None:
        return None, None
    if not hasattr(layer, "deepinfer_shared_weights"):

        def pair(weight, scale):
            if isinstance(weight, list):
                if len(weight) != 1:
                    raise ValueError("DeepInfer shared experts require one merged weight tensor")
                weight, scale = weight[0], scale[0]
            if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
                raise ValueError("DeepInfer shared experts require ND MXFP8 weights")
            return weight, scale.contiguous().view(torch.uint8).reshape(weight.shape[0], -1).view(torch.int16)

        layer.deepinfer_shared_weights = deep_gemm.transform_weights_for_mega_moe(
            pair(weights.shared_w1, weights.shared_w1_scale),
            pair(weights.shared_w2, weights.shared_w2_scale),
        )
    return layer.deepinfer_shared_weights


def run_megamoe(dispatcher, inp, weights):
    """Quantize input, then fuse dispatch, both GEMMs, SwiGLU and combine."""
    layer = inp.layer
    if getattr(inp, "dynamic_eplb", False):
        raise ValueError("DeepInfer fused W8A8 has not qualified dynamic EPLB")
    activation = getattr(inp.activation, "value", inp.activation)
    if activation != "silu" or inp.routing.apply_router_weight_on_input:
        raise ValueError("DeepInfer W8A8 requires SwiGLU and output router weighting")
    if inp.hidden_states.dtype != torch.bfloat16:
        raise ValueError("DeepInfer W8A8 requires BF16 hidden states")
    if not hasattr(layer, "deepinfer_moe_shape"):
        raise RuntimeError("DeepInfer W8A8 weights must be transformed before inference")
    local_experts, hidden, intermediate = layer.deepinfer_moe_shape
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
    if not hasattr(dispatcher, "deepinfer_symm_buffer"):
        dispatcher.deepinfer_symm_buffer = deep_gemm.SymmBuffer(
            get_mc2_group().device_group, *shape[:5], num_shared_experts=num_shared, mma_type="fp8xfp8"
        )
        dispatcher.deepinfer_buffer_shape = shape
    elif dispatcher.deepinfer_buffer_shape != shape:
        raise ValueError("Sequential DeepInfer layers must use the same registered buffer configuration")
    buffer = dispatcher.deepinfer_symm_buffer
    tokens = inp.hidden_states.shape[0]
    if tokens > capacity:
        raise ValueError(f"DeepInfer received {tokens} tokens; registered capacity is {capacity}")
    if tokens:
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            inp.hidden_states, dst_type=torch.float8_e4m3fn, round_mode="rint"
        )
        buffer.x[:tokens].copy_(quantized)
        buffer.x_sf[:tokens].copy_(scale.contiguous().view(torch.uint8).reshape(tokens, -1).view(torch.int16))
    buffer.topk_idx[:tokens].copy_(inp.topk_ids)
    probabilities = inp.topk_weights
    if num_shared:
        probabilities = probabilities * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
    buffer.topk_weights[:tokens].copy_(probabilities)
    output = torch.empty_like(inp.hidden_states)
    deep_gemm.fp8_fp4_mega_moe(
        output,
        (layer.deepinfer_w13_weight, layer.deepinfer_w13_scale),
        (layer.deepinfer_w2_weight, layer.deepinfer_w2_scale),
        buffer,
        shared_l1_weights=shared_w1,
        shared_l2_weights=shared_w2,
        cann_compatible=True,
    )
    return output, buffer.expert_recv_count.sum(dim=0, dtype=torch.int64)
