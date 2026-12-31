from functools import cache
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING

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


if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


@cache
def _dmtp_architectures() -> tuple[str, ...]:
    # Keep the plugin usable with vLLM revisions that predate DMTP.
    if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
        return ()
    from vllm.v1.worker.gpu.spec_decode.dmtp import config

    # Earlier DMTP revisions only had the singular DMTP_ARCHITECTURE and
    # lacked the native predictor API required by this adapter.
    return getattr(config, "DMTP_ARCHITECTURES", ())


QWEN4_DMTP_ARCHITECTURE = "DFlash2Qwen4DMTPDraftModel"


def is_dmtp_draft(spec: "SpeculativeConfig | None") -> bool:
    draft = getattr(spec, "draft_model_config", None)
    if draft is None or not _dmtp_architectures():
        return False
    architectures = draft.architectures or ()
    if any(arch in architectures for arch in (*_dmtp_architectures(), QWEN4_DMTP_ARCHITECTURE)):
        return True
    layout = getattr(getattr(draft, "hf_config", None), "dflash_config", None) or {}
    return "DFlash2DraftModel" in architectures and bool(layout.get("use_hc") and layout.get("mtp_t1_residual"))


def register_model():
    from vllm import ModelRegistry

    from vllm_ascend.utils import vllm_version_is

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
    ModelRegistry.register_model("ErgoForCausalLM", "vllm_ascend.models.ergo:AscendErgoForCausalLM")
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_ascend.models.inkling2.loop:AscendInkling2LoopForConditionalGeneration",
    )
    if not vllm_version_is("0.36.0"):
        ModelRegistry.register_model(
            "BailingMoeV3VLForConditionalGeneration",
            "vllm_ascend.models.bailing_moe_v3:AscendBailingMoeV3VLForConditionalGeneration",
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
    for architecture in ("Qwen3XPressModel", "DFlashQwen3XPressModel"):
        ModelRegistry.register_model(architecture, "vllm_ascend.models.qwen3_xpress:AscendQwen3XPressForCausalLM")
    ModelRegistry.register_model(
        "DFlashDraftModel",
        "vllm_ascend.models.qwen3_dflash:AscendDFlashQwen3ForCausalLM",
    )
    ModelRegistry.register_model(
        "DFlash2DraftModel",
        "vllm_ascend.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM",
    )
    if _dmtp_architectures():
        ModelRegistry.register_model(QWEN4_DMTP_ARCHITECTURE, "vllm_ascend.models.qwen4_exp.dmtp:Qwen4DMTPForCausalLM")
    for architecture in _dmtp_architectures():
        ModelRegistry.register_model(architecture, "vllm_ascend.models.qwen3_dmtp:Qwen3DMTPForCausalLM")
    ModelRegistry.register_model(
        "DSpineDraftModel",
        "vllm_ascend.models.qwen3_dspine:AscendDSpineQwen3ForCausalLM",
    )
    ModelRegistry.register_model("DeepSeekMTPModel", "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP")
    ModelRegistry.register_model("DeepseekV32MTPModel", "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP")
    ModelRegistry.register_model("GlmMoeDsaForCausalLM", "vllm_ascend.models.deepseek_mtp:AscendGlmMoeDsaForCausalLM")
    ModelRegistry.register_model("GlmLoopForCausalLM", "vllm_ascend.models.glm54.model:Glm54ForCausalLM")
    ModelRegistry.register_model("GlmLoopMTPModel", "vllm_ascend.models.glm54.mtp:Glm54MTP")
    ModelRegistry.register_model(
        "GlmLoopForConditionalGeneration", "vllm_ascend.models.glm54.multimodal:Glm54ForConditionalGeneration"
    )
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
    ModelRegistry.register_model(
        "MistralLarge4ForCausalLM",
        "vllm_ascend.models.mistral_large4:AscendMistralLarge4ForCausalLM",
    )
    ModelRegistry.register_model(
        "MistralLarge4DSparkModel",
        "vllm_ascend.models.mistral_large4:AscendMistralLarge4DSparkForCausalLM",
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
