# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Register Qwen4 frontend support (tokenizer, renderer, parsers) in vLLM.

Backports the Python frontend wiring from upstream vLLM PR #71659 so Qwen4 MoE
can use native chat encoding and ``qwen4`` reasoning/tool parsers before the
upstream PR lands in the paired vLLM release and main commits.
"""

from __future__ import annotations

import functools

from vllm.config.model import ModelConfig
from vllm.logger import logger
from vllm.reasoning import ReasoningParserManager
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.tool_parsers import ToolParserManager

_QWEN4_FRONTEND_MODE = "qwen4"
_QWEN4_FRONTEND_MODULE = "vllm_ascend.patch.platform._qwen4_frontend"
_QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


def _patch_model_config_tokenizer_mode() -> None:
    if getattr(ModelConfig.__post_init__, "_vllm_ascend_qwen4_frontend_patched", False):
        return

    orig_post_init = ModelConfig.__post_init__

    @functools.wraps(orig_post_init)
    def _qwen4_model_config_post_init(self: ModelConfig, *args, **kwargs) -> None:
        orig_post_init(self, *args, **kwargs)
        if self.tokenizer_mode == "auto" and getattr(self, "_architecture", None) == _QWEN4_MOE_ARCHITECTURE:
            self.tokenizer_mode = _QWEN4_FRONTEND_MODE
            logger.info(
                "Defaulting to tokenizer_mode=%r for %s",
                self.tokenizer_mode,
                self._architecture,
            )

    _qwen4_model_config_post_init._vllm_ascend_qwen4_frontend_patched = True  # type: ignore[attr-defined]
    ModelConfig.__post_init__ = _qwen4_model_config_post_init  # type: ignore[method-assign]


def apply_qwen4_frontend_patch() -> None:
    """Register Qwen4 frontend components unless upstream already provides them."""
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

    _patch_model_config_tokenizer_mode()


apply_qwen4_frontend_patch()
