# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Select a dense attention backend without importing optional kernels at startup."""

from __future__ import annotations

from importlib import util
from typing import TYPE_CHECKING

import torch

from vllm_ascend.device.hardware_profile import FlashAttentionNpu3Model, HardwareCapability, HardwareProfile
from vllm_ascend.models.config import _MINIMAX_M3_ARCHITECTURES

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm.v1.attention.selector import AttentionSelectorConfig

FLASH_DTYPES = (torch.float16, torch.bfloat16)
FLASH_KV_DTYPES = ("auto", "float16", "bfloat16")

FIA = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
CANN = "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"
FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"

QWEN_FA3_TARGETS = frozenset(
    {
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
)


def _is_supported_flash_attn_draft(spec: SpeculativeConfig, model_tag: str | None) -> bool:
    """Match supported target/draft pairs against the live loader tag."""
    # V2 keeps the target model_config while loading the draft. Match the live
    # loader tag so the target and other auxiliary models retain their backend.
    target = getattr(spec, "target_model_config", None)
    if spec.method == "dflash":
        target_text_config = getattr(target, "hf_text_config", None)
        return (
            model_tag == "dflash_head"
            and target_text_config is not None
            and target_text_config.model_type in ("glm_moe_dsa", "glm5_next_text", "qwen4_exp", "qwen4_exp_text")
            and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
        )
    if spec.method == "dspark":
        supported_target_architectures = _MINIMAX_M3_ARCHITECTURES | {"GlmMoeDsaForCausalLM"}
        target_config = getattr(target, "hf_config", None)
        target_architectures = getattr(target_config, "architectures", None) or ()
        supports_device_lengths = getattr(target_config, "supports_dspark_device_length_flash_attn", False) is True
        return (
            model_tag == "dspark_head"
            and (supports_device_lengths or not supported_target_architectures.isdisjoint(target_architectures))
            and "Qwen3DSparkModel" in (spec.draft_model_config.architectures or ())
        )
    return False


def _supports_device_lengths(selector: AttentionSelectorConfig) -> bool:
    return (
        selector.dtype in FLASH_DTYPES
        and (selector.kv_cache_dtype is None or selector.kv_cache_dtype in FLASH_KV_DTYPES)
        and not any(
            getattr(selector, flag, False)
            for flag in ("use_dcp", "use_mm_prefix", "use_rswa", "use_batch_invariant", "use_per_head_quant_scales")
        )
    )


def _supports_cann(config: VllmConfig, selector: AttentionSelectorConfig, tag: str | None) -> bool:
    from vllm.v1.attention.backend import AttentionType

    spec = config.speculative_config
    if tag == "backbone" and getattr(getattr(config, "quant_config", None), "enable_c8_quant", False):
        return False
    if tag == "dspark_head" and {"MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"}.intersection(
        spec.draft_model_config.architectures or ()
    ):
        parallel = config.parallel_config
        return (
            spec.method == "dspark"
            and spec.target_model_config.hf_text_config.model_type in ("minimax_m3_text", "minimax_m3_vl_text")
            and parallel.pipeline_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and selector.attn_type == AttentionType.DECODER
            and not getattr(spec, "enable_adaptive_verification", False)
            and not getattr(selector, "use_pcp", False)
            and not getattr(selector, "use_adaptive_verification", False)
        )
    if "Qwen3ForCausalLM" not in (
        config.model_config.hf_config.architectures or ()
    ) and not _is_supported_flash_attn_draft(spec, tag):
        return False
    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

    return selector.head_size in AscendFlashAttentionBackend.get_supported_head_sizes()


def _supports_fa3(
    config: VllmConfig, selector: AttentionSelectorConfig, tag: str | None, profile: HardwareProfile
) -> bool:
    from vllm.v1.attention.backend import AttentionType

    spec = config.speculative_config
    if (
        selector.attn_type != AttentionType.DECODER
        or getattr(selector, "has_sink", False)
        or getattr(selector, "use_adaptive_verification", False)
        or getattr(spec, "enable_adaptive_verification", False)
    ):
        return False

    target = getattr(getattr(spec, "target_model_config", None), "hf_config", None)
    if tag == "dspark_head" and getattr(target, "supports_dspark_device_length_flash_attn", False) is True:
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        if get_ascend_device_type() is AscendDeviceType.A3:
            # The local draft owns its floating-point cache even for a C8 target.
            return True
    if config.cache_config.cache_dtype not in FLASH_KV_DTYPES:
        return False
    if (
        spec.method == "dflash"
        and not getattr(selector, "use_pcp", False)
        and _is_supported_flash_attn_draft(spec, tag)
    ):
        return True
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or getattr(config.quant_config, "enable_c8_quant", False)
    ):
        return False

    models = profile.flash_attn_npu_3_models
    architectures = config.model_config.hf_config.architectures or ()
    if FlashAttentionNpu3Model.STEP5 in models and not {
        "Step5ForCausalLM",
        "Step5ForConditionalGeneration",
        "Step5MTP",
    }.isdisjoint(architectures):
        return True
    if FlashAttentionNpu3Model.QWEN3 in models and "Qwen3ForCausalLM" in architectures:
        return True
    if FlashAttentionNpu3Model.MINIMAX in models and spec.method == "dspark":
        drafts = {"DSparkMiniMaxDraftModel", "MiniMaxM31FlashA3DSparkModel", "Qwen3DSparkModel", "Qwen3OmniDSparkModel"}
        if not drafts.isdisjoint(architectures) and not _MINIMAX_M3_ARCHITECTURES.isdisjoint(
            getattr(target, "architectures", None) or ()
        ):
            return True
    return (
        FlashAttentionNpu3Model.QWEN in models
        and not QWEN_FA3_TARGETS.isdisjoint(architectures)
        and tag in ("backbone", "dflash_head")
        and spec.method == "dflash"
        and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
    )


def select_gqa_backend(selector: AttentionSelectorConfig, profile: HardwareProfile) -> str:
    """Keep the standard backend identity for FIA and its per-layer quantization methods."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    spec = config.speculative_config if config is not None else None
    if (
        spec is None
        or spec.draft_model_config is None
        or config.model_config is None
        or not _supports_device_lengths(selector)
    ):
        return FIA

    from vllm.compilation import backends

    tag = getattr(backends, "model_tag", None)
    if profile.supports(HardwareCapability.DEVICE_LENGTH_FLASH_ATTN) and _supports_cann(config, selector, tag):
        return CANN
    if (
        profile.supports(HardwareCapability.FLASH_ATTN_NPU_3)
        and _supports_fa3(config, selector, tag, profile)
        and util.find_spec("flash_attn_npu_3") is not None
    ):
        return FA3
    return FIA
