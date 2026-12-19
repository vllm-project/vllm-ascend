# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Use execute-only batch queue steps on DeepSeek V4.1 cache-only producers."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from vllm.v1.engine.core import EngineCore

from vllm_ascend.models.deepseek_v41.encoder_only_prefill import is_dsv41_encoder_only_prefill_instance

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs


_original_step_with_batch_queue = EngineCore.step_with_batch_queue


@wraps(_original_step_with_batch_queue)
def _step_with_batch_queue(self: EngineCore) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
    if not is_dsv41_encoder_only_prefill_instance(self.vllm_config):
        return _original_step_with_batch_queue(self)

    # Reuse the queue's execute-only branch for the KV-ready result.
    was_pooling_model = self.is_pooling_model
    self.is_pooling_model = True
    try:
        return _original_step_with_batch_queue(self)
    finally:
        self.is_pooling_model = was_pooling_model


EngineCore.step_with_batch_queue = _step_with_batch_queue  # type: ignore[method-assign]
