# SPDX-License-Identifier: Apache-2.0
"""Model-local MXFP4 activation policy for Qwen4 and Qwen3.8-Flash-Next."""

from copy import copy

import torch
from vllm.config import VllmConfig
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora.fused_moe import has_lora
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MX_GROUP_SIZE
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod

from .mxfp4 import quantize_qwen_mxfp4

# (hidden size, expert intermediate size), shared by the target and its MTP layers.
_QWEN4_35B_MOE_DIMS = (2048, 512)
_QWEN38_FLASH_NEXT_MOE_DIMS = (2560, 640)


def _supports_mxfp4_experts(config: VllmConfig) -> bool:
    text = config.model_config.hf_text_config
    if (
        text is None
        or config.model_config.dtype != torch.bfloat16
        or getattr(text, "hidden_act", "silu") != "silu"
        or config.quant_config.quant_description.get("group_size", MX_GROUP_SIZE) != MX_GROUP_SIZE
        or not get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE)
    ):
        return False

    dims = (getattr(text, "hidden_size", None), getattr(text, "moe_intermediate_size", None))
    parallel = config.parallel_config
    tp = parallel.tensor_parallel_size
    ep = parallel.enable_expert_parallel
    tp1_no_ep = tp == 1 and not ep
    cache_dtype = config.cache_config.cache_dtype
    if cache_dtype in ("auto", "bfloat16", "bf16"):
        # With BF16 compute, auto also selects BF16 KV.
        return dims == _QWEN4_35B_MOE_DIMS and tp1_no_ep
    if cache_dtype != "mxfp4":
        return False

    if dims == _QWEN4_35B_MOE_DIMS:
        return tp1_no_ep or (tp == 2 and ep)
    if dims == _QWEN38_FLASH_NEXT_MOE_DIMS:
        # EP can span TP, DP and PCP ranks. Check the actual expert TP in get_quant_method.
        return tp == 1 or ep
    return False


class Qwen4ModelSlimConfig(AscendModelSlimConfig):
    """Specialize only the routed expert scheme selected by ModelSlim."""

    def __init__(self, source: AscendModelSlimConfig):
        # Keep the checkpoint mapping and the draft model's remapped layer IDs.
        self.__dict__.update(vars(source))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        method = super().get_quant_method(layer, prefix)
        if (
            isinstance(method, AscendFusedMoEMethod)
            and type(method.quant_method) is AscendW4A4MXFP4DynamicFusedMoEMethod
            # Without EP, vLLM can fold DP and PCP into the expert TP group.
            and layer.moe_config.tp_size == 1
        ):
            method.quant_method = Qwen4ModelSlimMXFP4MoE()
            logger.info_once("Qwen routed experts selected CANN DynamicMxQuantV3 for MXFP4 activations.")
        return method


def with_qwen_moe_quantization(config: VllmConfig) -> VllmConfig:
    """Specialize the target or remapped draft without changing the caller's config."""
    if type(getattr(config, "quant_config", None)) is not AscendModelSlimConfig or not _supports_mxfp4_experts(config):
        return config
    local = copy(config)
    local.quant_config = Qwen4ModelSlimConfig(config.quant_config)
    return local


class Qwen4ModelSlimMXFP4MoE(AscendW4A4MXFP4DynamicFusedMoEMethod):
    # The fused GMM1/SwiGLU path cannot select the FP4 scale and rounding
    # policy. Use the standard staged MLP. MegaMoE owns its own activation.
    fused_activations: frozenset[str] = frozenset()

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        # AllGather can fuse MAX_EXPONENT quantization into routing for large batches.
        # Pack once per token before top-k expansion so batch size cannot change the policy.
        if (
            _EXTRA_CTX.moe_comm_type == MoECommType.ALLGATHER
            and layer.ascend_pertoken_scale is None
            and layer.ascend_expert_map is None
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and not layer.apply_router_weight_on_input
            and not has_lora(getattr(layer, "_ascend_moe_lora_context", None))
        ):
            x, layer.ascend_pertoken_scale = quantize_qwen_mxfp4(x)
            try:
                return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
            finally:
                layer.ascend_pertoken_scale = None
        return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    def _quant_hidden_states(self, hidden_states: torch.Tensor, dynamic_scale: torch.Tensor | None = None):
        if dynamic_scale is not None:
            # EP dispatch may already have packed the input and its scales.
            return super()._quant_hidden_states(hidden_states, dynamic_scale)
        return quantize_qwen_mxfp4(hidden_states)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return quantize_qwen_mxfp4(hidden_states)
