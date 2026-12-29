from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_DEFAULT_BUILDER = "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"
_HY4_BUILDER = "vllm_ascend.models.hy_v4_flash.config.HY4FlashKVCacheConfigBuilder"
_QWEN4_EXP_BUILDER = "vllm_ascend.models.qwen4_exp.cache_config.Qwen4ExpKVCacheConfigBuilder"
_KIMI_K3_BUILDER = "vllm_ascend.models.kimi_k3.cache_config.KimiK3KVCacheConfigBuilder"
_KIMI_K31_BUILDER = "vllm_ascend.models.kimi_k3.paired_sfa_cache.KimiK31KVCacheConfigBuilder"
_DEEPSEEK_V4_BUILDER = "vllm_ascend.models.deepseek_v4.cache_config.DeepseekV4KVCacheConfigBuilder"
_DEEPSEEK_V41_BUILDER = "vllm_ascend.models.deepseek_v41.cache_config.DeepseekV41KVCacheConfigBuilder"
_MINIMAX_M3_BUILDER = "vllm_ascend.models.minimax_m3.cache_config.MiniMaxM3KVCacheConfigBuilder"
_GLM54_BUILDER = "vllm_ascend.models.glm54.cache_config.Glm54KVCacheConfigBuilder"
_GLM5_NEXT_BUILDER = "vllm_ascend.models.glm5next.cache_config.Glm5NextKVCacheConfigBuilder"
_STEP5_BUILDER = "vllm_ascend.models.step5.cache_config.Step5KVCacheConfigBuilder"

# Each architecture pairs a lazy ModelRegistry target with a planner qualname.
# Either can be None to keep the upstream model or the default Ascend planner.
_MODEL_REGISTRATIONS: MappingProxyType[str, tuple[str | None, str | None]] = MappingProxyType(
    {
        # Both upstream HY4 architecture names need the Ascend cache/Engram adapter.
        # String registrations keep model imports lazy in non-worker processes.
        "HYV4FlashForCausalLM": ("vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashForCausalLM", _HY4_BUILDER),
        "HYV4FlashVLForConditionalGeneration": (
            "vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashVLForConditionalGeneration",
            _HY4_BUILDER,
        ),
        "ErgoForCausalLM": ("vllm_ascend.models.ergo:AscendErgoForCausalLM", None),
        "Inkling2LoopForConditionalGeneration": (
            "vllm_ascend.models.inkling2.loop:AscendInkling2LoopForConditionalGeneration",
            None,
        ),
        "Lfm2VlForConditionalGeneration": ("vllm_ascend.models.lfm2_vl:AscendLfm2VLForConditionalGeneration", None),
        "Qwen4ExpForCausalLM": ("vllm_ascend.models.qwen4_exp:AscendQwen4ExpForCausalLM", _QWEN4_EXP_BUILDER),
        "Qwen4ExpForConditionalGeneration": (
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
            _QWEN4_EXP_BUILDER,
        ),
        "Qwen4MoeForConditionalGeneration": (
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
            _QWEN4_EXP_BUILDER,
        ),
        "Qwen4ExpMTP": ("vllm_ascend.models.qwen4_exp:AscendQwen4ExpMTP", _QWEN4_EXP_BUILDER),
        "Gemma4ForConditionalGeneration": ("vllm_ascend.models.gemma4_mm:AscendGemma4ForConditionalGeneration", None),
        "KimiLinearForCausalLM": ("vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM", _KIMI_K3_BUILDER),
        # Keep the release-branch text architecture as a compatibility alias for
        # checkpoints whose config predates vLLM's KimiLinear rename.
        "KimiK3ForCausalLM": ("vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM", _KIMI_K3_BUILDER),
        "KimiK3ForConditionalGeneration": (
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
            _KIMI_K3_BUILDER,
        ),
        "KimiK31ForConditionalGeneration": (
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
            _KIMI_K31_BUILDER,
        ),
        "KimiK3MTPModel": ("vllm_ascend.models.kimi_k3.kimi_k3_mtp:AscendKimiK3MTP", _KIMI_K3_BUILDER),
        "K3DSparkModel": ("vllm_ascend.models.kimi_k3.kimi_k3_dspark:AscendK3DSparkForCausalLM", None),
        "DeepseekV4ForCausalLM": (
            "vllm_ascend.models.deepseek_v4.model:AscendDeepseekV4ForCausalLM",
            _DEEPSEEK_V4_BUILDER,
        ),
        "DeepseekV4ForConditionalGeneration": (
            "vllm_ascend.models.deepseek_v4.vl_model:AscendDeepseekV4ForConditionalGeneration",
            _DEEPSEEK_V4_BUILDER,
        ),
        "DeepseekV41ForCausalLM": (
            "vllm_ascend.models.deepseek_v41.vl_model:AscendDeepseekV41ForCausalLM",
            _DEEPSEEK_V41_BUILDER,
        ),
        "MiniMaxM3SparseForCausalLM": ("vllm_ascend.models.minimax_m3:MiniMaxM3SparseForCausalLM", _MINIMAX_M3_BUILDER),
        "MiniMaxM3SparseForConditionalGeneration": (
            "vllm_ascend.models.minimax_m3:MiniMaxM3SparseForConditionalGeneration",
            _MINIMAX_M3_BUILDER,
        ),
        "DeepSeekV4MTPModel": ("vllm_ascend.models.deepseek_v4.mtp:DeepSeekV4MTP", _DEEPSEEK_V4_BUILDER),
        "DSparkDraftModel": ("vllm_ascend.models.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM", None),
        "DeepseekV41DSparkModel": ("vllm_ascend.models.deepseek_v41.dspark:DSparkDeepseekV41ForCausalLM", None),
        "LlamaForCausalLMVwnEagle3": ("vllm_ascend.models.llama_eagle3_vwn:Eagle3VwnLlamaForCausalLM", None),
        "Qwen3DSparkModel": ("vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM", None),
        "DSparkMiniMaxDraftModel": (
            "vllm_ascend.models.minimax_m3.minimax_m3_dspark:MiniMaxFlashDSparkForCausalLM",
            None,
        ),
        "Glm5DSparkForCausalLM": ("vllm_ascend.models.glm5_dspark:Glm5DSparkForCausalLM", None),
        "Qwen3OmniDSparkModel": ("vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM", None),
        "Qwen3XPressModel": ("vllm_ascend.models.qwen3_xpress:AscendQwen3XPressForCausalLM", None),
        "DFlashQwen3XPressModel": ("vllm_ascend.models.qwen3_xpress:AscendQwen3XPressForCausalLM", None),
        "DFlashDraftModel": ("vllm_ascend.models.qwen3_dflash:AscendDFlashQwen3ForCausalLM", None),
        "DFlash2DraftModel": ("vllm_ascend.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM", None),
        "DSpineDraftModel": ("vllm_ascend.models.qwen3_dspine:AscendDSpineQwen3ForCausalLM", None),
        "DeepSeekMTPModel": ("vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP", None),
        "DeepseekV32MTPModel": ("vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP", None),
        "GlmMoeDsaForCausalLM": ("vllm_ascend.models.deepseek_mtp:AscendGlmMoeDsaForCausalLM", None),
        "GlmLoopForCausalLM": ("vllm_ascend.models.glm54.model:Glm54ForCausalLM", _GLM54_BUILDER),
        "GlmLoopMTPModel": ("vllm_ascend.models.glm54.mtp:Glm54MTP", _GLM54_BUILDER),
        "GlmLoopForConditionalGeneration": (
            "vllm_ascend.models.glm54.multimodal:Glm54ForConditionalGeneration",
            _GLM54_BUILDER,
        ),
        # Ascend Qwen3.5-VL: NPU-side image preprocessing (resize/patchify +
        # fused rescale/normalize); overwrites the upstream architecture mapping,
        # same pattern as AscendDeepseekV4ForConditionalGeneration (see PR #15457).
        "Qwen3_5ForConditionalGeneration": (
            "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5ForConditionalGeneration",
            None,
        ),
        "Qwen3_5MoeForConditionalGeneration": (
            "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5MoeForConditionalGeneration",
            None,
        ),
        "D3ForSequenceClassification": ("vllm_ascend.models.d3:AscendD3ForSequenceClassification", None),
        "ClefFlashForJointSchema": ("vllm_ascend.models.clef_flash:AscendClefFlashForJointSchema", None),
        "Eagle3LlamaForCausalLM": ("vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM", None),
        "Glm5NextForCausalLM": ("vllm_ascend.models.glm5next.model:Glm5NextForCausalLM", _GLM5_NEXT_BUILDER),
        "Glm5NextForConditionalGeneration": (
            "vllm_ascend.models.glm5next.model:Glm5NextForConditionalGeneration",
            _GLM5_NEXT_BUILDER,
        ),
        "Glm5NextMTPModel": ("vllm_ascend.models.glm5next.mtp:Glm5NextMTP", _GLM5_NEXT_BUILDER),
        "LlamaForCausalLMEagle3": ("vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM", None),
        "MistralLarge4ForCausalLM": ("vllm_ascend.models.mistral_large4:AscendMistralLarge4ForCausalLM", None),
        "MistralLarge4DSparkModel": ("vllm_ascend.models.mistral_large4:AscendMistralLarge4DSparkForCausalLM", None),
        # Ascend Step5: MRV2 port reusing the vLLM 0.33 upstream skeleton (ring +
        # summary CSA state, MoE, weight loading) with the NPU compute kernels
        # proven in the MRV1 implementation; overwrites the upstream mappings.
        "Step5ForCausalLM": ("vllm_ascend.models.step5.model:AscendStep5ForCausalLM", _STEP5_BUILDER),
        "Step5ForConditionalGeneration": (
            "vllm_ascend.models.step5.vl:AscendStep5ForConditionalGeneration",
            _STEP5_BUILDER,
        ),
        "Step5MTP": ("vllm_ascend.models.step5.mtp:AscendStep5MTP", _STEP5_BUILDER),
    }
)


def get_kv_cache_config_builder_cls(vllm_config: "VllmConfig") -> str:
    """Resolve a cache planner without importing or registering any model."""
    model = getattr(vllm_config, "model_config", None)
    architecture = getattr(model, "architecture", None)
    if isinstance(architecture, str) and architecture:
        entry = _MODEL_REGISTRATIONS.get(architecture)
        return (entry[1] if entry is not None else None) or _DEFAULT_BUILDER

    # Early calls can precede ModelConfig's canonical architecture selection.
    architectures = getattr(model, "architectures", None)
    if not isinstance(architectures, (list, tuple)) or not architectures:
        architectures = getattr(getattr(model, "hf_config", None), "architectures", None)
    if isinstance(architectures, (list, tuple)):
        for name in architectures:
            if name in _MODEL_REGISTRATIONS:
                return _MODEL_REGISTRATIONS[name][1] or _DEFAULT_BUILDER
    return _DEFAULT_BUILDER


# Keep scheduler-side layout selection independent of the model's device code.
_KV_TRANSFER_ADAPTERS = {
    "MiniMaxM3SparseForCausalLM": ".minimax_m3.fp8_wire_cache",
    "MiniMaxM3SparseForConditionalGeneration": ".minimax_m3.fp8_wire_cache",
}


def configure_kv_transfer(config) -> None:
    """Select a model-specific producer through the standard connector factory."""
    if getattr(getattr(config, "kv_transfer_config", None), "kv_role", None) != "kv_producer":
        return
    model = getattr(config, "model_config", None)
    architectures = getattr(getattr(model, "hf_config", None), "architectures", None)
    if isinstance(architectures, (list, tuple)):
        for name in architectures:
            if module := _KV_TRANSFER_ADAPTERS.get(name):
                import_module(module, __name__).configure(config)
                return


def register_model():
    from vllm import ModelRegistry

    # Keep the plugin usable with vLLM pins predating vllm-project/vllm#75716.
    if "Mistral5ForCausalLM" in ModelRegistry.get_supported_archs():
        from .mistral5.config import register_mistral5_config

        register_mistral5_config()
        if "Mistral5MTP" in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model("Mistral5MTP", "vllm_ascend.models.mistral5.mtp:AscendMistral5NanoMTP")
        # The upstream Pixtral wrapper resolves its text decoder through ModelRegistry.
        ModelRegistry.register_model(
            "Mistral5ForCausalLM", "vllm_ascend.models.mistral5.model:AscendMistral5NanoForCausalLM"
        )

    for architecture, (model_cls, _) in _MODEL_REGISTRATIONS.items():
        if model_cls is not None:
            ModelRegistry.register_model(architecture, model_cls)

    # Ascend's DFly draft requires the target-specific Ascend speculator config.
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    target_configs = getattr(speculator_config, "_CONFIG_BY_TARGET_MODEL_TYPE", {}).get("dfly", {})
    if "hy_v4_flash" in target_configs:
        target_configs["hy_v4_flash"] = "vllm_ascend.models.hy_v4_flash.dfly_config.AscendFlashDFlyConfig"

    # The minimal HY4 target owns checkpoint/Engram loading. When both split
    # components are installed, select the native backend by default. Keeping
    # this registration last makes the selection independent of merge order.
    from importlib.util import find_spec

    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is not None:
        ModelRegistry.register_model(
            "HYV4FlashForCausalLM",
            "vllm_ascend.models.hy_v4_flash.native_model:AscendHYV4FlashForCausalLM",
        )
        ModelRegistry.register_model(
            "HYV4FlashVLForConditionalGeneration",
            "vllm_ascend.models.hy_v4_flash.vl_model:HYV4FlashVLForConditionalGeneration",
        )
