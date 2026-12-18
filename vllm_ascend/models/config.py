# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-specific helpers.

Ascend model config hooks, mirroring ``vllm/model_executor/models/config.py``.

Kimi K3.1 is the only family that needs a downstream override today: #66037's
``KimiK3ForConditionalGenerationConfig`` rewrites the KV-cache dtype to the
CUDA-only ``fp8_ds_mla``/``fp8_e4m3`` layouts and injects GPU draft defaults,
while Ascend selects both in ``NPUPlatform`` and its attention layers. The
override keeps explicit cache/backend settings and the inherited model-level
quantization hook. The model-level hook also validates the nested K3.1 DSA
schema and exposes the resolved index fields expected by the shared sparse path.

Registration is explicit (``register_model_config_hooks``), called from
``NPUPlatform.pre_register_and_update`` before ``VllmConfig.__post_init__``
dispatches the hooks; importing this module has no registry side effect.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.model_executor.models.config import (
    KimiK3ForConditionalGenerationConfig,
    VerifyAndUpdateConfig,
    register_model_config,
)

from vllm_ascend.attention.context_parallel.generic_dcp import is_pooled_pcp_producer
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.mistral5 import NANO_ARCHITECTURES
from vllm_ascend.utils import dsv4_skips_indexer_topk, get_dsv4_compress_ratio

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

    from vllm_ascend.ascend_config import AscendConfig

_MINIMAX_M3_ARCHITECTURES = frozenset(
    {
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    }
)


def _configure_minimax_m3_a5_mixed_kv_cache(vllm_config: VllmConfig) -> None:
    """Keep MiniMax-M3 GQA KV cache in BF16 on the A5 FP8 path."""
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    if (
        model_config is None
        or cache_config is None
        or cache_config.cache_dtype not in ("fp8", "fp8_e4m3")
        or not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    ):
        return

    # ModelConfig.architecture is populated later in vLLM initialization. Read
    # the source-of-truth HF architectures here because this hook runs early.
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    if not _MINIMAX_M3_ARCHITECTURES.intersection(architectures):
        return

    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        return
    num_hidden_layers = getattr(text_config, "num_hidden_layers", None)
    if not isinstance(num_hidden_layers, int):
        return

    sparse_config = getattr(text_config, "sparse_attention_config", None) or {}
    if sparse_config:
        sparse_freq = sparse_config.get("sparse_attention_freq") or []
        sparse_layer_ids = {layer_idx for layer_idx, freq in enumerate(sparse_freq) if freq != 0}
    else:
        layer_types = getattr(text_config, "layer_types", None) or ()
        sparse_layer_ids = {i for i, layer_type in enumerate(layer_types) if layer_type == "minimax_m3_sparse"}
    gqa_layer_ids = [str(layer_idx) for layer_idx in range(num_hidden_layers) if layer_idx not in sparse_layer_ids]
    if not gqa_layer_ids:
        return

    skip_layers = list(dict.fromkeys(str(layer) for layer in (cache_config.kv_cache_dtype_skip_layers or [])))
    known_skip_layers = set(skip_layers)
    skip_layers.extend(layer for layer in gqa_layer_ids if layer not in known_skip_layers)
    cache_config.kv_cache_dtype_skip_layers = skip_layers
    logger.info_once(
        "Using BF16 KV cache for MiniMax-M3 GQA layers %s on Ascend A5; other layers retain the configured %s policy.",
        ", ".join(gqa_layer_ids),
        cache_config.cache_dtype,
    )


def _validate_model_config(model_config: ModelConfig) -> None:
    # TODO(#20851): Replace model-specific hardware checks once each attention backend
    # can validate its own hardware requirements.
    is_mistral_large4 = model_config.architecture == "MistralLarge4ForCausalLM" or (
        model_config.architecture == "PixtralForConditionalGeneration"
        and getattr(model_config.hf_text_config, "model_type", None) == "mistral_large_4"
    )
    if is_mistral_large4 and not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        raise ValueError("Mistral Large 4 is currently supported only on Ascend 950 (A5).")

    config = model_config.hf_text_config
    if getattr(config, "model_type", None) != "mistral5":
        return

    if model_config.architecture not in NANO_ARCHITECTURES:
        return
    # The Nano ModelConfig hook normalizes index_topk before platform validation.
    nano_topk = getattr(config, "nano_topk", None)
    if nano_topk is None:
        raise ValueError("Mistral 5 Nano requires nano_topk from its model config hook.")

    # Dense MQA covers all causal keys within Nano's top-k budget.
    # TODO(#26873): Remove the A5 gate once backend selection validates Nano's
    # packed BF16 KV layout and required CANN operators before worker startup.
    if model_config.max_model_len > nano_topk and not is_950():
        raise ValueError("Sparse Mistral 5 Nano is currently supported only on Ascend 950 (A5).")


def _normalize_mistral_large4_kv_cache_dtype(vllm_config: VllmConfig) -> None:
    """Use Ascend's native FP8 SFA cache for the format selected by upstream Mistral Large 4."""
    # TODO: Upstream Mistral Large 4 should select "fp8" instead of
    # "fp8_ds_mla" when running on NPU. Remove this workaround once
    # upstream supports NPU-specific KV cache dtype selection.
    cache_config = vllm_config.cache_config
    if cache_config.cache_dtype != "fp8_ds_mla":
        return

    model_config = vllm_config.model_config
    if model_config.architecture == "MistralLarge4ForCausalLM" or (
        model_config.architecture == "PixtralForConditionalGeneration"
        and getattr(model_config.hf_text_config, "model_type", None) == "mistral_large_4"
    ):
        cache_config.cache_dtype = "fp8"


def _validate_engram_config(vllm_config: VllmConfig) -> None:
    """Check Ascend storage and topology constraints after vLLM resolves Engram."""
    engram_config = getattr(vllm_config, "engram_config", None)
    if engram_config is None:
        return
    model_config = vllm_config.model_config
    spec = vllm_config.speculative_config
    if spec is not None and model_config is spec.draft_model_config:
        model_config = spec.target_model_config
    if model_config is not None and model_config.architecture in (
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
    ):
        # HY4 validates and allocates its own TP-local Engram tables.
        # Preserve its resolved config; the DeepSeek-only admission below would
        # reject HY4 before its model-side layout and sharing checks can run.
        return
    if model_config is not None and model_config.architecture in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ):
        if engram_config.cpu_offload and (engram_config.embedding_across_dp or engram_config.use_thp):
            raise ValueError("Qwen PLE UVA offload requires ETP=TP without THP")
        return

    if model_config is None or model_config.architecture != "DeepseekV41ForCausalLM":
        raise ValueError("Ascend Engram requires DeepSeek V4.1.")
    parallel_config = vllm_config.parallel_config
    if engram_config.embedding_across_dp:
        if (
            engram_config.cpu_offload
            or parallel_config.tensor_parallel_size != 1
            or parallel_config.prefill_context_parallel_size != 1
        ):
            raise ValueError("Engram embedding_across_dp requires TP=1, PCP=1 and cpu_offload=False")
        if not get_current_hardware_profile().supports(HardwareCapability.CROSS_DP_HBM_ENGRAM):
            raise ValueError("Engram embedding_across_dp is supported on Ascend 950.")
    if parallel_config.enable_elastic_ep or parallel_config.tensor_parallel_size not in (1, 2, 4, 8):
        raise ValueError("Ascend Engram requires TP=1/2/4/8.")
    if parallel_config.decode_context_parallel_size > 1 and not is_pooled_pcp_producer(vllm_config):
        raise ValueError("Ascend Engram requires DCP=1 outside supported producer configurations.")
    load_format = vllm_config.load_config.load_format
    if load_format not in ("auto", "safetensors", "rfork", "dummy"):
        raise ValueError("Ascend Engram requires indexed safetensors (auto/safetensors/rfork), or dummy weights.")


def _get_deepseek_v4_variant(model_config: ModelConfig) -> str | None:
    hf_config = model_config.hf_config
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_types = {
        getattr(hf_config, "model_type", None),
        getattr(hf_text_config, "model_type", None),
    }

    if model_types & {
        "deepseek_v4.1",
        "deepseek_v4.1_text",
        "deepseek_v41",
        "deepseek_v41_text",
    }:
        return "V4.1"

    if "deepseek_v4" not in model_types:
        return None

    text_config = hf_text_config if getattr(hf_text_config, "model_type", None) == "deepseek_v4" else hf_config
    num_experts = getattr(text_config, "n_routed_experts", None)
    if num_experts == 256:
        return "V4 Flash"
    if num_experts == 384:
        return "V4 Pro"
    return None


def _validate_deepseek_v4_tp_config(vllm_config: VllmConfig) -> None:
    variant = _get_deepseek_v4_variant(vllm_config.model_config)
    if variant is None:
        return

    tp_size = vllm_config.parallel_config.tensor_parallel_size
    max_tp_size = 16 if variant == "V4 Pro" else 8
    if tp_size > max_tp_size:
        raise ValueError(f"DeepSeek {variant} supports at most TP{max_tp_size}. Got tp_size={tp_size}.")


def _validate_indexer_pp_config(vllm_config: VllmConfig) -> None:
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    if pp_size <= 1:
        return

    config = getattr(vllm_config.model_config, "hf_text_config", None)
    if config is None:
        return

    indexer_types = getattr(config, "indexer_types", None)
    use_index_cache = getattr(config, "use_index_cache", False)
    if indexer_types is None and not use_index_cache:
        return

    num_hidden_layers = getattr(config, "num_hidden_layers", None)
    if not isinstance(num_hidden_layers, int):
        return

    from vllm.distributed.utils import get_pp_indices

    for pp_rank in range(pp_size):
        start_layer, end_layer = get_pp_indices(
            num_hidden_layers,
            pp_rank,
            pp_size,
        )
        if start_layer >= end_layer:
            continue

        if use_index_cache and getattr(config, "compress_ratios", None) is not None:
            # V4 counts only c4 Indexers, not transformer layers. Dense
            # and c128 layers do not populate the shared Top-K buffer.
            has_topk = False
            for layer_id in range(start_layer, end_layer):
                if get_dsv4_compress_ratio(config, layer_id) != 4:
                    continue
                if dsv4_skips_indexer_topk(config, layer_id, start_layer):
                    if not has_topk:
                        raise ValueError(
                            "Index cache dependency crosses a pipeline-parallel stage boundary: "
                            f"PP rank {pp_rank}/{pp_size} owns layers [{start_layer}, {end_layer}), "
                            f"but layer {layer_id} skips Top-K computation without a preceding "
                            "Top-K recomputation in the same PP stage. "
                            "Cross-PP Top-K index propagation is not supported."
                        )
                else:
                    has_topk = True


def validate_model_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Check model-specific hardware and parallelism constraints before worker startup."""
    from transformers import DiffusionGemmaConfig

    if isinstance(vllm_config.model_config.hf_config, DiffusionGemmaConfig):
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError(
                "DiffusionGemma on Ascend does not support prefill context parallelism. "
                "Set --prefill-context-parallel-size to 1."
            )
        if ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 1:
            raise ValueError(
                "DiffusionGemma on Ascend does not support fine-grained LM-head tensor parallelism. "
                "Set finegrained_tp_config.lmhead_tensor_parallel_size to 1 or omit it."
            )
        if not is_950():
            raise ValueError("DiffusionGemma on Ascend requires an Ascend 950DT NPU.")


def _restore_deepseek_v4_compress_ratios(vllm_config: VllmConfig) -> None:
    # vLLM #61392 folds `compress_ratios` into `layer_types`/`compress_rates`.
    # Restore the legacy field before any runner/model/cache component reads
    # it (e.g. NPUModelRunner.__init__ setting `use_compress`).
    from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

    seen: set[int] = set()
    for config in (
        getattr(vllm_config.model_config, "hf_config", None),
        getattr(vllm_config.model_config, "hf_text_config", None),
    ):
        if config is None or id(config) in seen:
            continue
        seen.add(id(config))
        if getattr(config, "compress_ratios", None) is None:
            ratios = get_compress_ratios(config)
            if ratios:
                config.compress_ratios = list(ratios)


def prepare_model_prerequisites(vllm_config: VllmConfig) -> None:
    """Pre-init hook: prepare model-specific config prerequisites before ``init_ascend_config``."""
    _validate_model_config(vllm_config.model_config)
    _restore_deepseek_v4_compress_ratios(vllm_config)
    _normalize_mistral_large4_kv_cache_dtype(vllm_config)


def validate_model_constraints(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Validation hook: run read-only model-specific checks without mutating ``vllm_config``."""
    validate_model_config(vllm_config, ascend_config)
    _validate_indexer_pp_config(vllm_config)
    _validate_deepseek_v4_tp_config(vllm_config)
    _validate_engram_config(vllm_config)


def apply_model_overrides(vllm_config: VllmConfig) -> None:
    """Setup hook: apply model-specific config overrides after validation."""
    _configure_minimax_m3_a5_mixed_kv_cache(vllm_config)


# Architectures whose config hook Ascend overrides.
KIMI_MODEL_CONFIG_ARCHITECTURES = (
    "KimiK3ForConditionalGeneration",
    "KimiK3MTPModel",
    "KimiK31ForConditionalGeneration",
)


def _update_kimi_dsa_config(model_config: Any) -> None:
    """Validate Kimi K3.1 DSA settings and expose them to the sparse path.

    The previous config-registry patch performed this validation in
    ``KimiK31TextConfig``. Keep its scope as well: only a K3.1 config is
    validated and gets the top-level ``index_*`` fields. A Kimi K3 config that
    happens to carry the shared ``dsa_config`` schema is left unchanged.
    """
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is None and hf_config is not None:
        hf_text_config = getattr(hf_config, "text_config", hf_config)
    if hf_text_config is None:
        return

    is_kimi_k31 = (
        getattr(hf_config, "model_type", None) == "kimi_k31"
        or getattr(hf_text_config, "model_type", None) == "kimi_k31"
        or getattr(hf_config, "is_kimi_k31", False)
        or getattr(hf_text_config, "is_kimi_k31", False)
    )
    if not is_kimi_k31:
        return

    hf_text_config.is_kimi_k31 = True
    dsa_config = getattr(hf_text_config, "dsa_config", None)
    if dsa_config is None:
        return

    index_topk = dsa_config.index_topk
    index_head_dim = dsa_config.index_head_dim
    index_n_heads = dsa_config.index_num_heads
    index_rope_dim = dsa_config.index_rope_dim
    index_topk_freq = dsa_config.index_topk_freq
    index_skip_topk_offset = dsa_config.index_skip_topk_offset
    if dsa_config.index_k_norm_type != "layernorm":
        raise ValueError("Kimi K3.1 DSA requires a LayerNorm indexer key projection")
    if not 0 <= index_rope_dim <= index_head_dim:
        raise ValueError("DSA index_rope_dim must be within the indexer head dimension")

    dsa_layers = set(dsa_config.dsa_layers)
    num_hidden_layers = hf_text_config.num_hidden_layers
    if any(layer < 1 or layer > num_hidden_layers for layer in dsa_layers):
        raise ValueError("DSA layer indices are one-based and must be inside the backbone")
    linear_attn_config = getattr(hf_text_config, "linear_attn_config", None)
    if linear_attn_config is not None:
        if dsa_layers != set(linear_attn_config.get("full_attn_layers", ())):
            raise ValueError("Kimi K3.1 DSA layers must match the full attention layers")
        if dsa_layers.intersection(linear_attn_config.get("kda_layers", ())):
            raise ValueError("Kimi K3.1 KDA and DSA layers must be disjoint")

    hf_text_config.index_topk = index_topk
    hf_text_config.index_n_heads = index_n_heads
    hf_text_config.index_head_dim = index_head_dim
    hf_text_config.index_rope_dim = index_rope_dim
    hf_text_config.index_topk_freq = index_topk_freq
    hf_text_config.index_skip_topk_offset = index_skip_topk_offset


class AscendKimiModelConfig(KimiK3ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        # Keep upstream's native model-level quantization resolution, then
        # validate the nested K3.1 DSA schema before attention layers read it.
        KimiK3ForConditionalGenerationConfig.verify_and_update_model_config(model_config)
        _update_kimi_dsa_config(model_config)

    @classmethod
    def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # #66037's Kimi hook selects GPU sparse/dense MLA cache formats and
        # defaults MLA drafts to FLASHINFER_MLA + fp8, including on A2/A3.
        # Ascend owns backend/cache selection in NPUPlatform and its attention
        # layers. Keep explicit settings and the inherited quantization hook.
        VerifyAndUpdateConfig.verify_and_update_config(vllm_config)


def register_model_config_hooks() -> None:
    """Register Ascend's per-architecture model config hooks.

    ``register_model_config`` is the public registration API on all supported
    vLLM versions (main and v0.35.0). Safe to call more than once per process.
    """
    for architecture in KIMI_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiModelConfig)
