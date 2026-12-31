"""Ascend attention backend selection helpers."""

from __future__ import annotations

from importlib import import_module, util
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.tree_attention.common_tree import tree_spec_enabled
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    FlashAttentionNpu3Model,
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.models.config import _MINIMAX_M3_ARCHITECTURES

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

    from vllm_ascend.attention.mla_v1 import AscendMLACommonBackend, MLADecodeKernels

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


def _validate_fa3_common_constraints(config, selector, *, allow_mm_prefix: bool = False) -> bool:
    """Validate the selected layer's attention properties and FA3 availability."""
    from vllm.v1.attention.backend import AttentionType

    disallowed_flags = (
        "has_sink",
        "use_dcp",
        *(("use_mm_prefix",) if not allow_mm_prefix else ()),
        "use_per_head_quant_scales",
        "use_batch_invariant",
        "use_adaptive_verification",
        "use_rswa",
    )
    return (
        selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not any(getattr(selector, flag, False) for flag in disallowed_flags)
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and util.find_spec("flash_attn_npu_3") is not None
    )


def _validate_fa3_global_constraints(config, *, allow_local_draft: bool, allow_pipeline_parallel: bool = False) -> bool:
    """Validate target-global constraints unless a local draft explicitly owns FA3."""
    if allow_local_draft:
        return True
    parallel = config.parallel_config
    return (
        (allow_pipeline_parallel or parallel.pipeline_parallel_size == 1)
        and parallel.decode_context_parallel_size == 1
        and not getattr(config.quant_config, "enable_c8_quant", False)
    )


# TODO(vllm-project/vllm#71940): [PATCH] Adopt check_spec_tree_support for FA3 and GDN. Keep the custom mask check.
def _resolve_tree_fa3_backend(backend: str, selector) -> str:
    """Require the mask-aware FA3 pair for both MegaTree decoder loaders."""
    # Model configuration imports platforms during initialization.
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backend import AttentionType

    config = get_current_vllm_config_or_none()
    if config is None or not tree_spec_enabled(config) or selector.attn_type != AttentionType.DECODER:
        return backend
    mask_error = "MegaTree requires a callable flash_attn_npu_3.custom_mask.fa3_custom_mask"
    if util.find_spec("flash_attn_npu_3") is None:
        raise ValueError(mask_error)
    dense_backends = (
        "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend",
    )
    if (
        backend not in dense_backends
        or not get_current_hardware_profile().supports(HardwareCapability.FLASH_ATTN_NPU_3)
        or selector.use_pcp
        or not _validate_fa3_common_constraints(config, selector)
        or not _validate_fa3_global_constraints(config, allow_local_draft=False)
    ):
        raise ValueError(f"MegaTree requires a compatible dense FA3 decoder, got {backend} with {selector}")
    try:
        from flash_attn_npu_3.custom_mask import fa3_custom_mask
    except ImportError as exc:
        raise ValueError(mask_error) from exc
    if not callable(fa3_custom_mask):
        raise ValueError(mask_error)
    return "vllm_ascend.attention.tree_attention.fa3_tree.AscendTreeDraftFA3AttentionBackend"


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
    if _uses_gemma4_fa3(config, selector):
        _require_gemma4_fa3(config, selector)
        return True
    # Step5 SWA can use FA3 without a speculative or draft model.
    if _uses_step5_fa3(config):
        return (
            config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
            and _validate_fa3_common_constraints(config, selector)
            and _validate_fa3_global_constraints(config, allow_local_draft=False, allow_pipeline_parallel=True)
        )

    spec = config.speculative_config
    if spec is None or spec.draft_model_config is None:
        return False

    draft_architectures = getattr(spec.draft_model_config, "architectures", None) or ()
    if (
        spec.method == "dflash"
        and FlashAttentionNpu3Model.DFLASH in profile.flash_attn_npu_3_models
        and "DFlashDraftModel" in draft_architectures
    ):
        return _validate_fa3_common_constraints(config, selector)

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
    if not (local_glm_dflash or _uses_minimax_fa3(config) or _uses_qwen_fa3(config)):
        return False
    return (
        config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and _validate_fa3_common_constraints(config, selector)
        and _validate_fa3_global_constraints(config, allow_local_draft=local_glm_dflash)
    )


def _uses_gemma4_fa3(config, selector) -> bool:
    """Select FA3 for A2/A3 Gemma 4 512-dim full-attention decoder layers."""
    from vllm.v1.attention.backend import AttentionType

    if FlashAttentionNpu3Model.GEMMA4 not in get_current_hardware_profile().flash_attn_npu_3_models:
        return False
    if (
        getattr(selector, "head_size", None) != 512
        or getattr(selector, "has_sliding_window", False)
        or getattr(selector, "attn_type", AttentionType.DECODER) != AttentionType.DECODER
    ):
        return False
    hf_text_config = getattr(config.model_config, "hf_text_config", None)
    return getattr(hf_text_config, "model_type", None) in {
        "gemma4",
        "gemma4_text",
        "gemma4_mtp",
        "gemma4_unified",
        "gemma4_unified_text",
    }


def _require_gemma4_fa3(config, selector) -> None:
    """Reject unsupported full-attention layers before binding the required FA3 backend."""
    # The inner HF config names Gemma4ForCausalLM. The resolved architecture
    # preserves SlotDecision even before it sets the document ranges on its layers.
    # TODO: Allow SlotDecision once FA3 consumes block-bidirectional document ranges.
    if getattr(config.model_config, "architecture", None) == "Gemma4ForSlotDecision":
        raise ValueError("A2/A3 Gemma 4 FA3 does not support the document masks required by Gemma4ForSlotDecision.")
    if getattr(selector, "use_non_causal", False):
        raise ValueError("A2/A3 Gemma 4 FA3 requires causal full attention (use_non_causal=False).")
    if util.find_spec("flash_attn_npu_3") is None:
        raise ValueError(
            "A2/A3 Gemma 4 512-dim full attention requires flash_attn_npu_3 (FA3), "
            "but flash_attn_npu_3 is not installed. Please install flash_attn_npu."
        )
    # Standard Gemma 4 applies the bidirectional vision mask only to sliding layers.
    # A query-only MTP layer may still inherit use_mm_prefix on a causal full layer.
    if not (
        config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and getattr(getattr(config, "attention_config", None), "hisparse_config", None) is None
        and _validate_fa3_common_constraints(config, selector, allow_mm_prefix=True)
        and _validate_fa3_global_constraints(
            config,
            allow_local_draft=False,
            allow_pipeline_parallel=config.speculative_config is None,
        )
    ):
        raise ValueError(
            "A2/A3 Gemma 4 512-dim full attention requires flash_attn_npu_3 (FA3) with FP16/BF16 KV cache "
            "and supported attention/parallelism settings."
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
    draft_architectures = {"DFlash2DraftModel", "LiLiCorrDraftModel"}
    return (
        backends.model_tag in ("backbone", "dflash_head")
        and spec.method == "dflash"
        and bool(draft_architectures.intersection(spec.draft_model_config.architectures or ()))
    )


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


def select_mla_decode_backend(
    config: VllmConfig,
    *,
    layer_name: str,
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    cache_config,
    quant_config,
    sliding_window: int | None,
    dflash_draft_window: bool,
) -> tuple[type[AscendMLACommonBackend] | None, MLADecodeKernels | None]:
    """Resolve dense MLA per layer, before attention grouping and KV allocation.

    The platform selector caches by attention shape. Equally shaped target and
    draft layers can have different loader tags, quantization and windows.
    """
    # Keep importing the platform independent of model and worker initialization.
    from vllm.model_executor.models.utils import extract_layer_index
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
    from vllm.v1.attention.selector import get_attn_backend

    from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
    from vllm_ascend.attention.mla_v1 import AscendFIAMLABackend, MLADecodeLayer, is_k3_dspark_draft
    from vllm_ascend.attention.utils import is_k3_target, is_pcp_enabled, is_replicated_draft_model_tag
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.quantization.utils import enable_fa_quant

    model = config.model_config
    device = get_ascend_device_type()
    a3 = device == AscendDeviceType.A3
    # Match the replicated draft scope used before the backend split.
    if a3:
        draft = is_replicated_draft_model_tag()
        if not draft:
            return None, None
        if not is_k3_target(config) and getattr(model.hf_config, "model_type", None) != "kimi_k31":
            return None, None
    elif device == AscendDeviceType.A5:
        draft = is_k3_dspark_draft(config)
    else:
        return None, None

    # Preserve platform overrides and the layer's effective KV dtype.
    cache_dtype = cache_config.cache_dtype if cache_config is not None else "auto"
    if cache_config is not None and cache_config.kv_cache_dtype_skip_layers:
        if str(extract_layer_index(layer_name)) in cache_config.kv_cache_dtype_skip_layers:
            cache_dtype = "auto"
    backend = get_attn_backend(
        kv_lora_rank + qk_rope_head_dim,
        torch.get_default_dtype(),
        cache_dtype,
        use_mla=True,
        num_heads=num_heads,
        has_sliding_window=sliding_window is not None,
    )
    if backend is not AscendFIAMLABackend:
        return None, None

    quant = enable_fa_quant(
        config, layer_name, draft_quant_config=quant_config if draft else None, kv_cache_dtype=cache_dtype
    )
    dtype = kv_cache_dtype_str_to_dtype(cache_dtype, model) if quant else model.dtype
    layer = MLADecodeLayer(
        config,
        num_heads,
        kv_lora_rank,
        qk_rope_head_dim,
        sliding_window,
        quant,
        dtype,
        is_pcp_enabled(config),
        supports_split_query_dcp=AscendMlaDCPImpl.supports_split_query_dcp,
    )
    if a3:
        from vllm_ascend.attention.flash_attention_v3_mla import AscendFlashAttnV3MLABackend

        kernels = AscendFlashAttnV3MLABackend.select_kernels(
            layer, draft=draft, dflash_draft_window=dflash_draft_window
        )
        if kernels is not None:
            return AscendFlashAttnV3MLABackend, kernels
    else:
        from vllm_ascend.attention.flashmla import AscendFlashMLABackend

        kernels = AscendFlashMLABackend.select_kernels(layer, dflash_draft_window=dflash_draft_window)
        if kernels is not None:
            return AscendFlashMLABackend, kernels

    if quant:
        raise ValueError("Quantized MLA layers require QuantFlashMLA. Quantized FIA fallback is unsupported.")
    return None, None


def _select_attn_backend_cls(attn_selector_config) -> str:
    use_compress = getattr(attn_selector_config, "use_compress", False)
    use_mla = attn_selector_config.use_mla
    use_sparse = attn_selector_config.use_sparse
    key = (use_mla, use_sparse)
    backend_key = (*key, use_compress)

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
