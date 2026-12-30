# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def supports_dense_decode_optimizations(vllm_config: VllmConfig | None, *, draft: bool | None = None) -> bool:
    """Resolve the model being built, or the explicit worker update target."""
    model = getattr(vllm_config, "model_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    draft_model = getattr(spec, "draft_model_config", None)
    if draft is None:
        # MRV2 may leave the target's VllmConfig active while loading a draft.
        from vllm_ascend.ascend_config import is_draft_config_context
        from vllm_ascend.ascend_forward_context import get_mrv2_draft_routing_config

        routing = get_mrv2_draft_routing_config()
        if routing is not None:
            model = getattr(routing, "model_config", None)
            draft = True
        elif is_draft_config_context():
            model = draft_model
            draft = True
        else:
            draft = model is draft_model
    elif draft:
        model = draft_model

    text = getattr(model, "hf_text_config", None)
    model_type = getattr(text, "model_type", None)
    if model_type == "qwen3_5_text":
        return True
    # vLLM rewrites both text-only dense and MoE configs to qwen3_5_mtp.
    # Only the dense draft architecture retains the text backbone's opt-in.
    return bool(draft and model_type == "qwen3_5_mtp" and getattr(text, "architectures", None) == ["Qwen3_5MTP"])
