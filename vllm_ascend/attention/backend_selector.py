"""Ascend attention backend selection helpers."""

from __future__ import annotations

from importlib import import_module, util
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    FlashAttentionNpu3Model,
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.models.config import _MINIMAX_M3_ARCHITECTURES

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

_STEP3P5_ARCHITECTURES = frozenset(
    {
        "Step3p5ForCausalLM",
        "Step3p7ForConditionalGeneration",
        "Step3p5MTP",
    }
)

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
    target = spec.target_model_config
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


def _validate_flash_attn_backend(backend_key, selector) -> bool:
    """Select CANN FlashAttn for eligible A5 target/draft pairs."""
    # backend_key is (use_mla, use_sparse, use_compress).
    if backend_key != (False, False, False) or not get_current_hardware_profile().supports(
        HardwareCapability.DEVICE_LENGTH_FLASH_ATTN
    ):
        return False

    from vllm.compilation import backends
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    spec = config.speculative_config if config is not None else None
    if spec is None or spec.draft_model_config is None:
        return False
    model_tag = getattr(backends, "model_tag", None)
    if model_tag == "backbone" and getattr(getattr(config, "quant_config", None), "enable_c8_quant", False):
        return False
    if model_tag == "dspark_head" and {
        "MiniMaxM31FlashA3DSparkModel",
        "DSparkMiniMaxDraftModel",
    }.intersection(spec.draft_model_config.architectures or ()):
        return _validate_minimax_dspark_flash_attn(config, selector)
    if (
        "Qwen3ForCausalLM" not in (config.model_config.hf_config.architectures or ())
        and not _is_step3p5_architecture(config)
        and not _is_supported_flash_attn_draft(spec, model_tag)
    ):
        return False

    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

    return (
        selector.head_size in AscendFlashAttentionBackend.get_supported_head_sizes()
        # CANN FlashAttn requires FP16/BF16 Q and unquantized KV.
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        # These features require additional metadata or batch-invariance guarantees.
        and not (
            selector.use_dcp
            or selector.use_mm_prefix
            or selector.use_rswa
            or selector.use_batch_invariant
            or selector.use_per_head_quant_scales
        )
    )


def _is_step3p5_architecture(config) -> bool:
    """Match Step3.5/Step3.7 targets, inner text configs, and MTP drafts."""
    # TODO: Remove this function once attention_v1 can be safely removed.
    hf_config = config.model_config.hf_config
    architectures = set(getattr(hf_config, "architectures", None) or ())
    text_config = getattr(hf_config, "text_config", None)
    if text_config is not None:
        architectures.update(getattr(text_config, "architectures", None) or ())
    return not _STEP3P5_ARCHITECTURES.isdisjoint(architectures)


def _validate_minimax_dspark_flash_attn(config, selector) -> bool:
    """Keep the Flash checkpoint's eager-only guards separate from M3 drafts."""
    from vllm.v1.attention.backend import AttentionType

    spec = config.speculative_config
    if spec.method != "dspark":
        return False
    if spec.target_model_config.hf_text_config.model_type not in ("minimax_m3_text", "minimax_m3_vl_text"):
        return False
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not getattr(spec, "enable_adaptive_verification", False)
        and selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not (
            getattr(selector, "use_pcp", False)
            or selector.use_dcp
            or selector.use_mm_prefix
            or selector.use_per_head_quant_scales
            or selector.use_batch_invariant
            or getattr(selector, "use_rswa", False)
            or getattr(selector, "use_adaptive_verification", False)
        )
    )


def _validate_fa3_common_constraints(config, selector) -> bool:
    """Validate the selected layer's attention properties and FA3 availability."""
    from vllm.v1.attention.backend import AttentionType

    return (
        selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not any(
            getattr(selector, flag, False)
            for flag in (
                "has_sink",
                "use_dcp",
                "use_mm_prefix",
                "use_per_head_quant_scales",
                "use_batch_invariant",
                "use_adaptive_verification",
                "use_rswa",
            )
        )
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and util.find_spec("flash_attn_npu_3") is not None
    )


def _validate_fa3_global_constraints(config, *, allow_local_draft: bool) -> bool:
    """Validate target-global constraints unless a local draft explicitly owns FA3."""
    if allow_local_draft:
        return True
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not getattr(config.quant_config, "enable_c8_quant", False)
    )


def _validate_flash_attn_npu_3(backend_key, selector) -> bool:
    """Select the optional FA3 backend for compatible target and draft layers."""
    profile = get_current_hardware_profile()
    if backend_key != (False, False, False) or not profile.supports(HardwareCapability.FLASH_ATTN_NPU_3):
        return False

    # Model configuration imports platforms during initialization.
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return False
    spec = config.speculative_config
    if spec is None or spec.draft_model_config is None:
        return False
    from vllm.compilation import backends

    model_tag = getattr(backends, "model_tag", None)
    target_hf_config = getattr(getattr(spec, "target_model_config", None), "hf_config", None)
    if (
        model_tag == "dspark_head"
        and getattr(target_hf_config, "supports_dspark_device_length_flash_attn", False) is True
    ):
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        if get_ascend_device_type() is AscendDeviceType.A3:
            # Validate the draft layer independently of the target's C8 cache.
            return _validate_fa3_common_constraints(config, selector)

    local_glm_dflash = (
        spec.method == "dflash"
        and _is_supported_flash_attn_draft(spec, model_tag)
        and not getattr(selector, "use_pcp", False)
    )
    if not (local_glm_dflash or _uses_minimax_fa3(config) or _uses_step5_fa3(config) or _uses_qwen_fa3(config)):
        return False
    return (
        config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and _validate_fa3_common_constraints(config, selector)
        and _validate_fa3_global_constraints(config, allow_local_draft=local_glm_dflash)
    )


def _uses_step5_fa3(config) -> bool:
    """Select Step5 attention on hardware profiles that enable this model family."""
    architectures = config.model_config.hf_config.architectures or ()
    return FlashAttentionNpu3Model.STEP5 in get_current_hardware_profile().flash_attn_npu_3_models and bool(
        {"Step5ForCausalLM", "Step5ForConditionalGeneration", "Step5MTP"}.intersection(architectures)
    )


def _uses_minimax_fa3(config) -> bool:
    """Keep unrelated models and drafts on their configured attention backend."""
    architectures = config.model_config.hf_config.architectures or ()
    spec = config.speculative_config
    target = getattr(spec, "target_model_config", None)
    target_hf = getattr(target, "hf_config", None)
    draft_architectures = {
        "DSparkMiniMaxDraftModel",
        "MiniMaxM31FlashA3DSparkModel",
        "Qwen3DSparkModel",
        "Qwen3OmniDSparkModel",
    }
    return (
        FlashAttentionNpu3Model.MINIMAX in get_current_hardware_profile().flash_attn_npu_3_models
        and getattr(spec, "method", None) in ("dspark",)
        and bool(draft_architectures.intersection(architectures))
        and bool(_MINIMAX_M3_ARCHITECTURES.intersection(getattr(target_hf, "architectures", None) or ()))
    )


def _uses_qwen_fa3(config: VllmConfig) -> bool:
    from vllm.compilation import backends

    architectures = config.model_config.hf_config.architectures or ()
    models = get_current_hardware_profile().flash_attn_npu_3_models
    if FlashAttentionNpu3Model.QWEN3 in models and "Qwen3ForCausalLM" in architectures:
        return True
    if FlashAttentionNpu3Model.QWEN not in models or QWEN_FA3_TARGETS.isdisjoint(architectures):
        return False
    # DFlash keeps the target model config while loading the draft.
    spec = config.speculative_config
    return (
        backends.model_tag in ("backbone", "dflash_head")
        and spec.method == "dflash"
        and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
    )


def _want_large_head_paged_verify(attn_selector_config) -> bool:
    """Select the large-head paged-verify backend for the geometry it serves.

    Gemma4-style head_dim=512 MTP verify layers cannot be captured by the
    shared FA3/FA TND paths. Keep the selection narrow: static MTP, decoder
    self-attention, head_dim=512, no sliding window, no
    MLA/sparse/compress/PCP/DCP/KV-connector/sinks, and not Ascend 950.
    Dynamic speculative decoding is excluded because it captures verify widths
    below k+1.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backend import AttentionType

    from vllm_ascend.attention.utils import FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
    from vllm_ascend.utils import is_950

    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        # Backend selection can run without Ascend config init; the switch is
        # opt-in, so treat that as disabled.
        return False
    config = ascend_config.large_head_paged_verify_config
    if not config.enabled:
        return False

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False
    if not getattr(vllm_config, "use_v2_model_runner", False):
        # The expanded paged view only exists in the v2 model runner's metadata.
        # Without it the 512-dim MTP verify layers silently keep the shared FIA
        # TND path and fail later with 561002, so surface the misconfiguration
        # instead of returning silently.
        logger.warning_once(
            "large_head_paged_verify_config.enabled is ignored: this vLLM build does not "
            "expose use_v2_model_runner=True, so the head_dim=512 MTP verify layers keep "
            "the shared FIA TND path and will fail with 561002. Use a vLLM build with the "
            "v2 model runner, or leave the option disabled."
        )
        return False
    spec_config = vllm_config.speculative_config
    if spec_config is None:
        return False
    if getattr(spec_config, "uses_dynamic_speculative_decoding", lambda: False)():
        logger.warning_once(
            "large_head_paged_verify_config.enabled is ignored with dynamic speculative "
            "decoding: only the uniform k+1 verify width is supported."
        )
        return False

    if attn_selector_config.head_size != FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE:
        return False
    if attn_selector_config.has_sliding_window:
        return False
    if attn_selector_config.attn_type != AttentionType.DECODER:
        return False
    if (
        attn_selector_config.use_mla
        or attn_selector_config.use_sparse
        or getattr(attn_selector_config, "use_compress", False)
        or attn_selector_config.use_pcp
        or attn_selector_config.use_dcp
        or attn_selector_config.use_kv_connector
        or attn_selector_config.has_sink
        or attn_selector_config.use_non_causal
        or attn_selector_config.use_per_head_quant_scales
        or getattr(attn_selector_config, "use_adaptive_verification", False)
        or getattr(attn_selector_config, "use_rswa", False)
        or getattr(attn_selector_config, "use_hisparse", False)
    ):
        return False

    if config.backend == "fa4":
        from vllm_ascend.attention.utils import in_full_decode_only_cudagraph_mode

        if in_full_decode_only_cudagraph_mode(vllm_config):
            raise ValueError(
                "large_head_paged_verify_config.backend='fa4' is incompatible with "
                "compilation-config.cudagraph_mode='FULL_DECODE_ONLY': that mode captures "
                "and replays the head_dim=512 group through expanded PagedAttention. "
                "Use backend='auto' or 'pa'."
            )
        from vllm_ascend.attention.flash_attention_v4 import fa4_available

        if not fa4_available():
            raise RuntimeError(
                "large_head_paged_verify_config.backend='fa4' requires flash-attention-npu v4, "
                "but the 'flash_attn_npu_4' package is not importable."
            )
    return not is_950()


def _validate_fa3_backend(key, _attn_selector_config):
    rl_config = get_ascend_config().rl_config
    if not (rl_config.enabled and rl_config.enable_training_consistency):
        logger.info(
            "FA3 will not be enabled when rl_config.enable_training_consistency is false. "
            "Note that Ascend NPU will use its registered plugin backend instead."
        )
        return False
    if key != (False, False):
        raise ValueError("FA3 backend does not support MLA and SFA.")
    if util.find_spec("flash_attn_npu_v3") is None:
        raise ValueError(
            "flash_attn_npu_v3 is not installed but FA3 backend is requested. "
            "Please install flash_attn_npu_v3 to enable FA3."
        )
    mod = import_module("flash_attn_npu_v3")
    if not hasattr(mod, "flash_attn_with_kvcache"):
        raise ValueError(
            "flash_attn_npu_v3 is installed but does not provide "
            "flash_attn_with_kvcache. Please check flash_attn_npu_v3 "
            "whether it supports flash_attn_with_kvcache."
        )
    logger.info(
        "In training-inference consistency scenario, FA3 will be enabled, which may cause performance degradation."
    )
    return True


def _select_attn_backend_cls(attn_selector_config) -> str:
    use_compress = getattr(attn_selector_config, "use_compress", False)
    use_mla = attn_selector_config.use_mla
    use_sparse = attn_selector_config.use_sparse
    key = (use_mla, use_sparse)
    backend_key = (*key, use_compress)

    # 512-dim MTP verify layers need the dedicated hybrid paged-verify
    # backend; select it before the shared FA3/FA paths, which cannot
    # capture this geometry.
    if not attn_selector_config.use_pcp and _want_large_head_paged_verify(attn_selector_config):
        return "vllm_ascend.attention.attention_v2_large_head.AscendLargeHeadAttentionBackend"

    if not attn_selector_config.use_pcp and _validate_fa3_backend(key, attn_selector_config):
        return "vllm_ascend.attention.fa3_v1.AscendFABackend"

    if _validate_flash_attn_backend(backend_key, attn_selector_config):
        # vLLM resolves this import path to the backend class.
        return "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"

    if _validate_flash_attn_npu_3(backend_key, attn_selector_config):
        return "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"

    backend_map = {
        (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
        (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
        (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
    }
    compatibility_backend_map = {
        (
            False,
            False,
        ): "vllm_ascend._310p.attention.attention_v1.AscendAttentionBackend310",
        # TODO If MLA/SFA is supported in the future, consider implementing the logic described in these comments.
        # (True, False): "...AscendMLABackend310",
        # (True, True):  "...AscendSFABackend310",
    }

    if get_current_hardware_profile().attention_backend_family is AttentionBackendFamily.COMPATIBILITY:
        return compatibility_backend_map.get(key, compatibility_backend_map[(False, False)])

    if attn_selector_config.use_pcp:
        pcp_backend_map = {
            (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
            (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
            (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
        }
        pcp_backend = pcp_backend_map.get(backend_key)
        if pcp_backend is None:
            raise NotImplementedError(f"Ascend MRV2 PCP does not support attention backend {backend_key}.")
        return pcp_backend

    return backend_map[backend_key]
