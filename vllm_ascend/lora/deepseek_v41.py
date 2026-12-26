# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4.1 LoRA adapter key mapping and startup configuration."""

from __future__ import annotations

import regex as re
from torch import nn
from vllm.model_executor.models.utils import WeightsMapper

DEEPSEEK_V41_LORA_SKIP_PREFIXES: tuple[str, ...] = ("vision.", "aligner.")
ENGRAM_WKV_LORA_UNSUPPORTED_REASON = (
    "LoRA on DeepSeek-V4.1 Engram wkv is not supported on Ascend. Drop engram.wkv from the adapter."
)
# HF text-backbone spellings -> Ascend module tree; unnumbered experts.w1/w2/w3 preserved for --enable-moe-shared-loras.
_HF_TO_ASCEND_REGEX: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\.experts)(?<!^experts)\.w1(?=\.|$)"), ".gate_proj"),
    (re.compile(r"(?<!\.experts)(?<!^experts)\.w2(?=\.|$)"), ".down_proj"),
    (re.compile(r"(?<!\.experts)(?<!^experts)\.w3(?=\.|$)"), ".up_proj"),
)
_HF_TO_ASCEND_SUBSTR: tuple[tuple[str, str], ...] = ((".attn.", ".self_attn."), (".ffn.", ".mlp."))
_HF_TO_VL_PREFIX: tuple[tuple[str, str], ...] = (
    ("model.layers.", "language_model.model.layers."),
    ("layers.", "language_model.model.layers."),
    ("lm_head.", "language_model.lm_head."),
)


def build_deepseek_v41_lora_weights_mapper() -> WeightsMapper:
    """Map HF DeepSeek-V4.1 adapter keys onto the VL wrapper's language model."""
    return WeightsMapper(
        orig_to_new_regex=dict(_HF_TO_ASCEND_REGEX),
        orig_to_new_substr=dict(_HF_TO_ASCEND_SUBSTR),
        orig_to_new_prefix=dict(_HF_TO_VL_PREFIX),
    )


def _tag_engram_wkv_unsupported(model: nn.Module) -> None:
    """Mark Engram wkv projections unsupported before LoRA wrapping without touching attention wkv."""
    if not isinstance(getattr(model, "_modules", None), dict):
        return
    engram_cls = None
    for module in model.modules():
        if not (hasattr(module, "wkv") and hasattr(module, "supports_packed_lookup")):
            continue
        if engram_cls is None:
            from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram

            engram_cls = AscendEngram
        wkv = getattr(module, "wkv", None)
        if isinstance(module, engram_cls) and wkv is not None:
            wkv._ascend_lora_unsupported_reason = ENGRAM_WKV_LORA_UNSUPPORTED_REASON


def configure_deepseek_v41_lora_model(model: nn.Module) -> None:
    """Attach DeepSeek-V4.1 VL LoRA mapper, skip prefixes, and Engram guards on LoRA init."""
    _tag_engram_wkv_unsupported(model)
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

    if not isinstance(model, AscendDeepseekV41ForCausalLM):
        return
    if getattr(model, "hf_to_vllm_mapper", None) is None:
        model.hf_to_vllm_mapper = build_deepseek_v41_lora_weights_mapper()
    prefixes = (
        *getattr(model, "lora_skip_prefixes", ()),
        *getattr(language_model, "lora_skip_prefixes", ()),
        *DEEPSEEK_V41_LORA_SKIP_PREFIXES,
    )
    model.lora_skip_prefixes = list(dict.fromkeys(prefixes))
