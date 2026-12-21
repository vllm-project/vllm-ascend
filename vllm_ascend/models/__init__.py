from importlib import import_module
from importlib.util import find_spec
from types import MappingProxyType
from typing import NamedTuple

from vllm import ModelRegistry

_KV_TRANSFER_ADAPTERS = {
    "MiniMaxM3SparseForCausalLM": ".minimax_m3.fp8_wire_cache",
    "MiniMaxM3SparseForConditionalGeneration": ".minimax_m3.fp8_wire_cache",
}


def configure_kv_transfer(config) -> None:
    """Select the model-specific KV producer adapter before worker startup."""
    if getattr(getattr(config, "kv_transfer_config", None), "kv_role", None) != "kv_producer":
        return
    model = getattr(config, "model_config", None)
    architectures = getattr(getattr(model, "hf_config", None), "architectures", None)
    if isinstance(architectures, (list, tuple)):
        for name in architectures:
            if module := _KV_TRANSFER_ADAPTERS.get(name):
                import_module(module, __name__).configure(config)
                return


class LazyModelRegistration(NamedTuple):
    """Import-free requirements stored with an Ascend model's lazy target."""

    model_path: str
    requires_triton: bool = False
    alternate_model_path: str | None = None


# Keep requirements next to the lazy targets: registration and pre-import
# validation read the same immutable metadata without importing model modules.
MODEL_REGISTRATIONS = MappingProxyType(
    {
        "HYV4FlashForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashForCausalLM",
            requires_triton=True,
            alternate_model_path="vllm_ascend.models.hy_v4_flash.native_model:AscendHYV4FlashForCausalLM",
        ),
        "HYV4FlashVLForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.hy_v4_flash.model:AscendHYV4FlashVLForConditionalGeneration",
            requires_triton=True,
            alternate_model_path="vllm_ascend.models.hy_v4_flash.vl_model:HYV4FlashVLForConditionalGeneration",
        ),
        "Lfm2VlForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.lfm2_vl:AscendLfm2VLForConditionalGeneration",
        ),
        "Qwen4ExpForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForCausalLM",
            requires_triton=True,
        ),
        "Qwen4ExpForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
            requires_triton=True,
        ),
        "Qwen4MoeForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
            requires_triton=True,
        ),
        "Qwen4ExpMTP": LazyModelRegistration(
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpMTP",
            requires_triton=True,
        ),
        "Gemma4ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.gemma4_mm:AscendGemma4ForConditionalGeneration",
        ),
        "KimiLinearForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM",
        ),
        # Keep the release-branch text architecture as a compatibility alias for
        # checkpoints whose config predates vLLM's KimiLinear rename.
        "KimiK3ForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiLinearForCausalLM",
        ),
        "KimiK3ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
        ),
        "KimiK31ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3:AscendKimiK3ForConditionalGeneration",
        ),
        "KimiK3MTPModel": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3_mtp:AscendKimiK3MTP",
        ),
        "K3DSparkModel": LazyModelRegistration(
            "vllm_ascend.models.kimi_k3.kimi_k3_dspark:AscendK3DSparkForCausalLM",
        ),
        "DeepseekV4ForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v4.model:AscendDeepseekV4ForCausalLM",
        ),
        "DeepseekV4ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v4.vl_model:AscendDeepseekV4ForConditionalGeneration",
        ),
        "DeepseekV41ForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v41.vl_model:AscendDeepseekV41ForCausalLM",
            requires_triton=True,
        ),
        "MiniMaxM3SparseForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.minimax_m3:MiniMaxM3SparseForCausalLM",
            requires_triton=True,
        ),
        "MiniMaxM3SparseForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.minimax_m3:MiniMaxM3SparseForConditionalGeneration",
            requires_triton=True,
        ),
        "DeepSeekV4MTPModel": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v4.mtp:DeepSeekV4MTP",
        ),
        "DSparkDraftModel": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM",
        ),
        "DeepseekV41DSparkModel": LazyModelRegistration(
            "vllm_ascend.models.deepseek_v41.dspark:DSparkDeepseekV41ForCausalLM",
            requires_triton=True,
        ),
        "LlamaForCausalLMVwnEagle3": LazyModelRegistration(
            "vllm_ascend.models.llama_eagle3_vwn:Eagle3VwnLlamaForCausalLM",
        ),
        "Qwen3DSparkModel": LazyModelRegistration(
            "vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM",
        ),
        "DSparkMiniMaxDraftModel": LazyModelRegistration(
            "vllm_ascend.models.minimax_m3.minimax_m3_dspark:MiniMaxFlashDSparkForCausalLM",
            requires_triton=True,
        ),
        "Glm5DSparkForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.glm5_dspark:Glm5DSparkForCausalLM",
        ),
        "Qwen3OmniDSparkModel": LazyModelRegistration(
            "vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM",
        ),
        "DFlash2DraftModel": LazyModelRegistration(
            "vllm_ascend.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM",
        ),
        "DSpineDraftModel": LazyModelRegistration(
            "vllm_ascend.models.qwen3_dspine:AscendDSpineQwen3ForCausalLM",
        ),
        "DeepSeekMTPModel": LazyModelRegistration(
            "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP",
        ),
        "DeepseekV32MTPModel": LazyModelRegistration(
            "vllm_ascend.models.deepseek_mtp:AscendDeepSeekMTP",
        ),
        "GlmMoeDsaForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.deepseek_mtp:AscendGlmMoeDsaForCausalLM",
        ),
        # Ascend Qwen3.5-VL: NPU-side image preprocessing (resize/patchify +
        # fused rescale/normalize); overwrites the upstream architecture mapping,
        # same pattern as AscendDeepseekV4ForConditionalGeneration (see PR #15457).
        "Qwen3_5ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5ForConditionalGeneration",
        ),
        "Qwen3_5MoeForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.qwen3_5_vl:AscendQwen3_5MoeForConditionalGeneration",
        ),
        "D3ForSequenceClassification": LazyModelRegistration(
            "vllm_ascend.models.d3:AscendD3ForSequenceClassification",
        ),
        "ClefFlashForJointSchema": LazyModelRegistration(
            "vllm_ascend.models.clef_flash:AscendClefFlashForJointSchema",
        ),
        "Eagle3LlamaForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM",
        ),
        "Glm5NextForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.glm5next.model:Glm5NextForCausalLM",
            requires_triton=True,
        ),
        "Glm5NextForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.glm5next.model:Glm5NextForConditionalGeneration",
            requires_triton=True,
        ),
        "Glm5NextMTPModel": LazyModelRegistration(
            "vllm_ascend.models.glm5next.mtp:Glm5NextMTP",
            requires_triton=True,
        ),
        "LlamaForCausalLMEagle3": LazyModelRegistration(
            "vllm_ascend.models.llama_eagle3:AscendEagle3LlamaForCausalLM",
        ),
        # Ascend Step5: MRV2 port reusing the vLLM 0.33 upstream skeleton (ring +
        # summary CSA state, MoE, weight loading) with the NPU compute kernels
        # proven in the MRV1 implementation; overwrites the upstream mappings.
        "Step5ForCausalLM": LazyModelRegistration(
            "vllm_ascend.models.step5.model:AscendStep5ForCausalLM",
            requires_triton=True,
        ),
        "Step5ForConditionalGeneration": LazyModelRegistration(
            "vllm_ascend.models.step5.vl:AscendStep5ForConditionalGeneration",
            requires_triton=True,
        ),
        "Step5MTP": LazyModelRegistration(
            "vllm_ascend.models.step5.mtp:AscendStep5MTP",
            requires_triton=True,
        ),
    }
)


def register_model():
    # Circular dependency: the gate reads the import-free declarations above.
    from vllm_ascend.device.triton_gate import install_model_registry_gate

    # This entry point is also loaded in registry-inspection subprocesses.
    # Guard cold ModelConfig construction before any lazy model is imported.
    install_model_registry_gate(ModelRegistry)
    for architecture, registration in MODEL_REGISTRATIONS.items():
        ModelRegistry.register_model(architecture, registration.model_path)

    # Preserve upstream's target-specific DFly configuration without loading models.
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    target_configs = getattr(speculator_config, "_CONFIG_BY_TARGET_MODEL_TYPE", {}).get("dfly", {})
    if "hy_v4_flash" in target_configs:
        target_configs["hy_v4_flash"] = "vllm_ascend.models.hy_v4_flash.dfly_config.AscendFlashDFlyConfig"
    # The split HY4 backend takes precedence when installed, just as on main.
    if find_spec("vllm_ascend.models.hy_v4_flash.engram") is not None:
        for architecture, registration in MODEL_REGISTRATIONS.items():
            if registration.alternate_model_path is not None:
                ModelRegistry.register_model(architecture, registration.alternate_model_path)
