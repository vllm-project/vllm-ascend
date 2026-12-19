# SPDX-License-Identifier: Apache-2.0
"""W8A8 MegaMoE using DeepInfer's fused Ascend kernel.

The A5 build bundles the routed-FP8 and CANN-compatible epilogue extension.
Both expert GEMMs use FP8 activations.
"""

import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_mc2_group
from vllm_ascend.third_party.deepgemm import load_deepgemm_for_megamoe


def validate_w8a8_config(vllm_config) -> None:
    """Validate W8A8 MXFP8 DeepGEMM MegaMoE preconditions before packing weights."""
    if not get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
        raise ValueError("kernel_config.moe_backend='deep_gemm_mega_moe' requires Ascend 950 MXFP support.")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if parallel_config is not None:
        if not parallel_config.enable_expert_parallel or parallel_config.tensor_parallel_size != 1:
            raise ValueError("DeepGEMM W8A8 MegaMoE requires enable_expert_parallel=True and tensor_parallel_size=1.")
        if parallel_config.enable_eplb or parallel_config.expert_placement_strategy != "linear":
            raise ValueError("DeepGEMM W8A8 MegaMoE requires linear expert placement without EPLB.")
    if getattr(vllm_config, "lora_config", None) is not None:
        raise ValueError("DeepGEMM W8A8 MegaMoE does not support MoE LoRA.")
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer is not None and (
        kv_transfer.kv_role == "kv_consumer" or kv_transfer.kv_connector == "DecodeBenchConnector"
    ):
        raise ValueError("DeepGEMM W8A8 MegaMoE supports prefill or standalone nodes only, not decode consumers.")
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    architectures = getattr(model_config, "architectures", None) or getattr(hf_config, "architectures", None) or []
    glm_architectures = {"GlmMoeDsaForCausalLM", "Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"}
    glm_model_types = {"glm_moe_dsa", "glm5_next", "glm5_next_text"}
    if not glm_architectures.intersection(architectures) and not any(
        getattr(config, "model_type", None) in glm_model_types for config in (hf_config, hf_text_config)
    ):
        raise ValueError(
            "DeepGEMM W8A8 MegaMoE currently supports GLM-5.2/5.3 and GLM-5.3-Flash architectures only "
            f"({sorted(glm_architectures)})."
        )
    if getattr(model_config, "dtype", None) != torch.bfloat16:
        raise ValueError("DeepGEMM W8A8 MegaMoE requires BF16 model dtype.")
    if getattr(model_config, "enable_sleep_mode", False):
        raise ValueError("DeepGEMM W8A8 MegaMoE does not support sleep mode.")


def prepare_weights(layer, vllm_config=None):
    """Replace ND storage with fused-kernel storage, retaining one weight copy."""
    if vllm_config is not None:
        validate_w8a8_config(vllm_config)
    if hasattr(layer, "deepinfer_moe_shape"):
        return
    properties = torch.npu.get_device_properties(torch.npu.current_device())
    if getattr(properties, "cube_core_num", None) != 32:
        raise ValueError("DeepInfer W8A8 MegaMoE requires an Ascend 950 device with 32 Cube cores")
    pairs = []
    for prefix in ("w13", "w2"):
        weight = getattr(layer, prefix + "_weight").data
        scale = getattr(layer, prefix + "_weight_scale").data
        if weight.dtype != torch.float8_e4m3fn or weight.ndim != 3:
            raise ValueError("DeepInfer fused W8A8 requires three-dimensional MXFP8 routed weights")
        pairs.append((weight, scale.contiguous().view(torch.uint8).reshape(*weight.shape[:2], -1).view(torch.int16)))
    shape = (pairs[0][0].shape[0], pairs[0][0].shape[2], pairs[1][0].shape[2])
    if shape[1] % 256 or shape[2] % 256 or shape[2] < 512:
        raise ValueError("DeepInfer W8A8 requires 256-aligned hidden and intermediate sizes and intermediate >= 512")
    if pairs[0][0].shape[1] != 2 * shape[2] or pairs[1][0].shape[:2] != shape[:2]:
        raise ValueError("DeepInfer W8A8 routed GMM1/GMM2 dimensions do not match")
    transformed = load_deepgemm_for_megamoe().transform_weights_for_mega_moe(*pairs)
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
    layer.deepinfer_moe_shape = shape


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

        layer.deepinfer_shared_weights = load_deepgemm_for_megamoe().transform_weights_for_mega_moe(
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
    if not 0 < inp.topk_ids.shape[1] < 32:
        raise ValueError("DeepInfer W8A8 requires top-k between 1 and 31")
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
    deep_gemm = load_deepgemm_for_megamoe()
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
            inp.hidden_states, dst_type=torch.float8_e4m3fn, round_mode="rint", scale_alg=0
        )
        buffer.x[:tokens].copy_(quantized)
        buffer.x_sf[:tokens].copy_(scale.contiguous().view(torch.uint8).reshape(tokens, -1).view(torch.int16))
    buffer.topk_idx[:tokens].copy_(inp.topk_ids)
    probabilities = inp.topk_weights.to(torch.float32)
    if num_shared:
        probabilities = probabilities * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
    buffer.topk_weights[:tokens].copy_(probabilities)
    output = torch.empty_like(inp.hidden_states)
    # Empty local input still participates in EP dispatch/combine and can receive
    # remote tokens. The collective kernel also refreshes expert_recv_count.
    # Do not return early based only on this rank's token count.
    deep_gemm.fp8_fp4_mega_moe(
        output,
        (layer.deepinfer_w13_weight, layer.deepinfer_w13_scale),
        (layer.deepinfer_w2_weight, layer.deepinfer_w2_scale),
        buffer,
        shared_l1_weights=shared_w1,
        shared_l2_weights=shared_w2,
        activation_clamp=(getattr(layer, "mega_moe_activation_kwargs", None) or {}).get("activation_clamp"),
        cann_compatible=True,
    )
    return output, buffer.expert_recv_count.sum(dim=0, dtype=torch.int64)
