# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility patch for released Qwen4 MoE checkpoints on paired vLLM builds.

Registers ``qwen4_moe`` config loading, ``Qwen4MoeForConditionalGeneration``
config verification (including defaulting ``tokenizer_mode="auto"`` to
``"qwen4"``), breakable CUDA graph membership, and PLE Engram layer-field
mapping until all supported vLLM versions include upstream PR #71659.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from vllm.config import vllm as vllm_config
from vllm.logger import logger
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY

_QWEN4_EXP_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"
_QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
_QWEN4_FRONTEND_MODE = "qwen4"
_QWEN4_FRONTEND_MODULE = "vllm_ascend.patch.platform._qwen4_frontend"

try:
    from transformers import Qwen4ExpConfig as _Qwen4ExpConfig
except ImportError:
    _Qwen4ExpConfig = None

if _Qwen4ExpConfig is not None:

    class Qwen4MoeConfig(_Qwen4ExpConfig):  # type: ignore[misc, valid-type]
        model_type = "qwen4_moe"

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> Any:
            config = dict(config_dict, model_type="qwen4_exp")
            for section in ("text", "vision"):
                key = f"{section}_config"
                if isinstance(config.get(key), dict):
                    config[key] = dict(config[key], model_type=f"qwen4_exp_{section}")
            return _Qwen4ExpConfig.from_dict(config, **kwargs)


def _build_qwen4_moe_verifier(base_verifier: type[Any]) -> type[Any]:
    class Qwen4MoeModelConfig(base_verifier):  # type: ignore[misc, valid-type]
        @classmethod
        def verify_and_update_config(cls, vllm_cfg: Any) -> None:
            super().verify_and_update_config(vllm_cfg)
            model_cfg = getattr(vllm_cfg, "model_config", None)
            if model_cfg is not None and getattr(model_cfg, "tokenizer_mode", None) == "auto":
                model_cfg.tokenizer_mode = _QWEN4_FRONTEND_MODE
                logger.info(
                    "Defaulting to tokenizer_mode=%r for %s",
                    model_cfg.tokenizer_mode,
                    _QWEN4_MOE_ARCHITECTURE,
                )

    return Qwen4MoeModelConfig


def register_qwen4_frontend() -> None:
    """Lazily register Qwen4 frontend components unless upstream provides them."""
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    if _QWEN4_FRONTEND_MODE not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(
            _QWEN4_FRONTEND_MODE,
            "vllm.tokenizers.hf",
            "CachedHfTokenizer",
        )

    if _QWEN4_FRONTEND_MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(
            _QWEN4_FRONTEND_MODE,
            _QWEN4_FRONTEND_MODULE,
            "Qwen4Renderer",
        )

    if (
        _QWEN4_FRONTEND_MODE not in ReasoningParserManager.reasoning_parsers
        and _QWEN4_FRONTEND_MODE not in ReasoningParserManager.lazy_parsers
    ):
        ReasoningParserManager.register_lazy_module(
            _QWEN4_FRONTEND_MODE,
            _QWEN4_FRONTEND_MODULE,
            "Qwen4ParserReasoningAdapter",
        )

    if (
        _QWEN4_FRONTEND_MODE not in ToolParserManager.tool_parsers
        and _QWEN4_FRONTEND_MODE not in ToolParserManager.lazy_parsers
    ):
        ToolParserManager.register_lazy_module(
            _QWEN4_FRONTEND_MODE,
            _QWEN4_FRONTEND_MODULE,
            "Qwen4EngineToolParser",
        )


def apply_qwen4_config_patch() -> None:
    """Apply narrow Qwen4 MoE compatibility registrations without overriding upstream."""
    if _Qwen4ExpConfig is not None:
        _CONFIG_REGISTRY.setdefault("qwen4_moe", Qwen4MoeConfig)

    if _QWEN4_MOE_ARCHITECTURE not in MODELS_CONFIG_MAP:
        base_verifier = MODELS_CONFIG_MAP.get(_QWEN4_EXP_ARCHITECTURE, VerifyAndUpdateConfig)
        MODELS_CONFIG_MAP[_QWEN4_MOE_ARCHITECTURE] = _build_qwen4_moe_verifier(base_verifier)

    breakable_archs = getattr(vllm_config, "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES", None)
    if isinstance(breakable_archs, (set, frozenset)) and _QWEN4_EXP_ARCHITECTURE in breakable_archs:
        vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = breakable_archs | {_QWEN4_MOE_ARCHITECTURE}

    if importlib.util.find_spec("vllm.config.engram") is not None:
        from vllm.config import engram as vllm_engram

        ngram_layer_fields = getattr(vllm_engram, "_NGRAM_LAYER_FIELDS", None)
        if isinstance(ngram_layer_fields, dict):
            ngram_layer_fields.setdefault(_QWEN4_MOE_ARCHITECTURE, "ple_layer_ids")

    register_qwen4_frontend()


apply_qwen4_config_patch()
