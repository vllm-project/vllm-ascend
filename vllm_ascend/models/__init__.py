import importlib
from types import ModuleType
from typing import TYPE_CHECKING

from vllm import ModelRegistry

if TYPE_CHECKING:
    from torch import nn
    from vllm.config import VllmConfig

# Adapter modules that own a model family's Ascend registration and
# capabilities. Each adapter declares the HF architectures it owns, so shared
# worker and attention code never matches model names itself. An adapter
# module provides ``ARCHITECTURES``, ``DECLARES_RECURRENT_LAYERS``,
# ``register_lazy_ops(config)`` and
# ``gated_attention_output_width(config, o_proj, num_heads, v_head_dim)``.
MODEL_ADAPTERS = ("vllm_ascend.models.bailing_moe_v3",)


def get_model_adapter(vllm_config: "VllmConfig") -> ModuleType | None:
    """Resolve the adapter that owns ``vllm_config``'s architectures."""
    model_config = getattr(vllm_config, "model_config", None)
    architectures = set(getattr(model_config, "architectures", None) or ())
    if not architectures:
        return None
    for module_name in MODEL_ADAPTERS:
        adapter = importlib.import_module(module_name)
        if architectures.intersection(adapter.ARCHITECTURES):
            return adapter
    return None


def register_lazy_model_ops(vllm_config: "VllmConfig") -> None:
    """Run the model adapter's operator registration after device selection.

    Some upstream model modules query the accelerator at import time, so the
    hook must run inside the worker once it selected its device.
    """
    adapter = get_model_adapter(vllm_config)
    if adapter is not None:
        adapter.register_lazy_ops(vllm_config)


def model_declares_recurrent_layers(vllm_config: "VllmConfig") -> bool:
    """Return True when the owning adapter declares recurrent attention layers."""
    adapter = get_model_adapter(vllm_config)
    return adapter is not None and adapter.DECLARES_RECURRENT_LAYERS


def gated_attention_output_width(
    vllm_config: "VllmConfig", o_proj: "nn.Module", num_heads: int, v_head_dim: int
) -> int | None:
    """Return the model-gated attention output width, or None for the default."""
    adapter = get_model_adapter(vllm_config)
    if adapter is None:
        return None
    return adapter.gated_attention_output_width(vllm_config, o_proj, num_heads, v_head_dim)


def register_model():
    # Both upstream HY4 architecture names need the Ascend cache/Engram adapter.
    # String registrations keep model imports lazy in non-worker processes.
    ModelRegistry.register_model(
        "HYV4FlashForCausalLM",
        "vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashForCausalLM",
    )
    ModelRegistry.register_model(
        "HYV4FlashVLForConditionalGeneration",
        "vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashVLForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Lfm2VlForConditionalGeneration",
        "vllm_ascend.models.lfm2_vl:AscendLfm2VLForConditionalGeneration",
    )
    # Ascend's DFly draft requires the target-specific Ascend speculator config.
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    target_configs = getattr(speculator_config, "_CONFIG_BY_TARGET_MODEL_TYPE", {}).get("dfly", {})
    if "hy_v4_flash" in target_configs:
        target_configs["hy_v4_flash"] = "vllm_ascend.models.hy_v4_flash.dfly_config.AscendFlashDFlyConfig"
    ModelRegistry.register_model(
        "Qwen4ExpForCausalLM",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForCausalLM",
    )
    ModelRegistry.register_model(
        "Qwen4ExpForConditionalGeneration",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen4ExpMTP",
        "vllm_ascend.models.qwen4_exp:AscendQwen4ExpMTP",
    )
    ModelRegistry.register_model(
        "Gemma4ForConditionalGeneration",
        "vllm_ascend.models.gemma4_mm:AscendGemma4ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "KimiLinearForCausalLM",
        "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM",
    )
    # Keep the release-branch text architecture as a compatibility alias for
    # checkpoints whose config predates vLLM's KimiLinear rename.
    ModelRegistry.register_model(
        "KimiK3ForCausalLM",
        "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM",
    )
    ModelRegistry.register_model(
        "KimiK3ForConditionalGeneration",
        "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "KimiK31ForConditionalGeneration",
        "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "KimiK3MTPModel",
        "vllm_ascend.models.kimi_k3.kimi_k3_mtp:AscendKimiK3MTP",
    )
    ModelRegistry.register_model(
        "K3DSparkModel",
        "vllm_ascend.models.kimi_k3.kimi_k3_dspark:AscendK3DSparkForCausalLM",
    )
    ModelRegistry.register_model(
        "DeepseekV4ForCausalLM", "vllm_ascend.models.deepseek_v4.model:AscendDeepseekV4ForCausalLM"
    )
    ModelRegistry.register_model(
        "DeepseekV4ForConditionalGeneration",
        "vllm_ascend.models.deepseek_v4.vl_model:AscendDeepseekV4ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "DeepseekV41ForCausalLM",
        "vllm_ascend.models.deepseek_v41.vl_model:AscendDeepseekV41ForCausalLM",
    )
    ModelRegistry.register_model(
        "MiniMaxM3SparseForCausalLM",
        "vllm_ascend.models.minimax_m3:MiniMaxM3SparseForCausalLM",
    )
    ModelRegistry.register_model(
        "MiniMaxM3SparseForConditionalGeneration",
        "vllm_ascend.models.minimax_m3:MiniMaxM3SparseForConditionalGeneration",
    )
    ModelRegistry.register_model("DeepSeekV4MTPModel", "vllm_ascend.models.deepseek_v4.mtp:DeepSeekV4MTP")
    ModelRegistry.register_model(
        "DSparkDraftModel",
        "vllm_ascend.models.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM",
    )
    ModelRegistry.register_model(
        "DeepseekV41DSparkModel",
        "vllm_ascend.models.deepseek_v41.dspark:DSparkDeepseekV41ForCausalLM",
    )
    ModelRegistry.register_model(
        "LlamaForCausalLMVwnEagle3", "vllm_ascend.models.llama_eagle3_vwn:Eagle3VwnLlamaForCausalLM"
    )
    ModelRegistry.register_model("Qwen3DSparkModel", "vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM")
    ModelRegistry.register_model(
        "DSparkMiniMaxDraftModel", "vllm_ascend.models.minimax_m3.minimax_m3_dspark:MiniMaxFlashDSparkForCausalLM"
    )
    ModelRegistry.register_model("Glm5DSparkForCausalLM", "vllm_ascend.models.glm5_dspark:Glm5DSparkForCausalLM")
    ModelRegistry.register_model(
        "Qwen3OmniDSparkModel",
        "vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM",
    )
    ModelRegistry.register_model(
        "DFlash2DraftModel",
        "vllm_ascend.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM",
    )
    ModelRegistry.register_model(
        "DSpineDraftModel",
        "vllm_ascend.models.qwen3_dspine:AscendDSpineQwen3ForCausalLM",
    )
    ModelRegistry.register_model("DeepSeekMTPModel", "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP")
    ModelRegistry.register_model("DeepseekV32MTPModel", "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP")
    ModelRegistry.register_model("GlmMoeDsaForCausalLM", "vllm_ascend.models.deepseek_mtp:AscendGlmMoeDsaForCausalLM")
    # Ascend Qwen3.5-VL: NPU-side image preprocessing (resize/patchify +
    # fused rescale/normalize); overwrites the upstream architecture mapping,
    # same pattern as AscendDeepseekV4ForConditionalGeneration (see PR #15457).
    ModelRegistry.register_model(
        "Qwen3_5ForConditionalGeneration",
        "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen3_5MoeForConditionalGeneration",
        "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5MoeForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "D3ForSequenceClassification",
        "vllm_ascend.models.d3:AscendD3ForSequenceClassification",
    )
    ModelRegistry.register_model(
        "ClefFlashForJointSchema",
        "vllm_ascend.models.clef_flash:AscendClefFlashForJointSchema",
    )
    ModelRegistry.register_model(
        "Eagle3LlamaForCausalLM", "vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM"
    )
    ModelRegistry.register_model(
        "Glm5NextForCausalLM",
        "vllm_ascend.models.glm5next.model:Glm5NextForCausalLM",
    )
    ModelRegistry.register_model(
        "Glm5NextForConditionalGeneration",
        "vllm_ascend.models.glm5next.model:Glm5NextForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Glm5NextMTPModel",
        "vllm_ascend.models.glm5next.mtp:Glm5NextMTP",
    )
    ModelRegistry.register_model(
        "LlamaForCausalLMEagle3", "vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM"
    )
    # Ascend Step5: MRV2 port reusing the vLLM 0.33 upstream skeleton (ring +
    # summary CSA state, MoE, weight loading) with the NPU compute kernels
    # proven in the MRV1 implementation; overwrites the upstream mappings.
    ModelRegistry.register_model(
        "Step5ForCausalLM",
        "vllm_ascend.models.step5.model:AscendStep5ForCausalLM",
    )
    ModelRegistry.register_model(
        "Step5ForConditionalGeneration",
        "vllm_ascend.models.step5.vl:AscendStep5ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Step5MTP",
        "vllm_ascend.models.step5.mtp:AscendStep5MTP",
    )
