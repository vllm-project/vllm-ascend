# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi model-config hooks for Ascend.

Keep the base verifier so native MXFP4 checkpoints remain on Ascend's
compressed-tensors path and attention/cache selection stays with NPUPlatform.
The hook only validates the K3.1 DSA schema and mirrors its index fields.

This module imports vLLM's model-config registry, so it must be imported only
after ``current_platform`` has been resolved. ``NPUPlatform.pre_register_and_update``
imports it lazily for that reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import (
    VerifyAndUpdateConfig,
    register_model_config,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig


# Kimi generation architectures whose config hook Ascend overrides.
KIMI_MODEL_CONFIG_ARCHITECTURES = (
    "KimiK3ForConditionalGeneration",
    "KimiK3MTPModel",
    "KimiK31ForConditionalGeneration",
)

# Text-only architectures registered by Ascend that may load a kimi_k31 config.
KIMI_TEXT_MODEL_CONFIG_ARCHITECTURES = (
    "KimiLinearForCausalLM",
    "KimiK3ForCausalLM",
)


def _update_kimi_dsa_config(model_config: ModelConfig) -> None:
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


class AscendKimiModelConfig(VerifyAndUpdateConfig):
    """Keep the base verifier's defaults and validate the K3.1 DSA config."""

    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        # Do not call the Kimi upstream hook: it rewrites native MXFP4
        # compressed-tensors checkpoints to the standalone mxfp4 method, which
        # NPU quantization validation rejects.
        _update_kimi_dsa_config(model_config)


def register_model_config_hooks() -> None:
    """Register Ascend's per-architecture model config hooks.

    ``register_model_config`` is the public registration API on all supported
    vLLM versions (main and v0.35.0). Safe to call more than once per process.
    """
    for architecture in KIMI_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiModelConfig)
    for architecture in KIMI_TEXT_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiModelConfig)
