# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 construction components (not yet a runnable model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def supports_input_embedding_host_vmm(model_config: ModelConfig) -> bool:
    """Check target model metadata before loading rank-local embedding tables."""
    return model_config.hf_text_config.model_type in ("deepseek_v41", "deepseek_v41_text")
