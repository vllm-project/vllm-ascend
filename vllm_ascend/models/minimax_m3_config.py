# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""MiniMax configuration capabilities without importing model or NPU kernels.

Keep this outside the minimax_m3 package: its public exports load the model.
Backend selection needs these capabilities before model construction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig, SpeculativeConfig


def supports_minimax_dspark_device_lengths(model_config: ModelConfig, spec: SpeculativeConfig | None) -> bool:
    """Recognize the MiniMax text aliases and their device-length DSpark draft.

    This declares model support only. The platform must validate hardware and
    layout eligibility; the runner must check PP sync and every CPU consumer.
    The original Transformers configuration is never rewritten.
    """
    return (
        spec is not None
        and spec.method == "dspark"
        and spec.draft_model_config is not None
        and bool(
            {"MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"}.intersection(
                spec.draft_model_config.architectures or ()
            )
        )
        and model_config.hf_text_config.model_type in ("minimax_m3_text", "minimax_m3_vl_text")
    )
