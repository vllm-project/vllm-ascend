from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING

from vllm import ModelRegistry

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Architecture -> module that owns the JIT warmup registration of that
# model. The module is imported on demand, so this registry stays importable
# without the Triton kernels of a model.
_MODEL_WARMUP_HOOK_MODULES = {
    "Qwen4ExpForCausalLM": "vllm_ascend.models.qwen4_exp.hc_warmup",
    "Qwen4ExpForConditionalGeneration": "vllm_ascend.models.qwen4_exp.hc_warmup",
}


def get_model_warmup_hook(architecture: str) -> Callable[["VllmConfig"], int] | None:
    """Return the JIT warmup hook of one architecture, if it owns one.

    Only an architecture that owns no hook returns ``None``. A mapped module
    that fails to import, or that does not expose the hook, is a defect rather
    than a reason to skip the warmup: the error propagates, because a silently
    skipped registration is what leaves the first request paying the compile.
    """
    module_name = _MODEL_WARMUP_HOOK_MODULES.get(architecture)
    if module_name is None:
        return None
    return import_module(module_name).register_jit_warmup_variants


def register_model():
    ModelRegistry.register_model(
        "Lfm2VlForConditionalGeneration",
        "vllm_ascend.models.lfm2_vl:AscendLfm2VLForConditionalGeneration",
    )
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
