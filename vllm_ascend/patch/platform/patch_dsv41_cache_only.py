# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Handle request admission and batch queue steps on DeepSeek V4.1 cache-only producers."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from vllm.exceptions import VLLMValidationError
from vllm.v1.engine.core import EngineCore

from vllm_ascend.models.deepseek_v41.encoder_only_prefill import is_dsv41_encoder_only_prefill_instance

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.request import Request


_original_preprocess_add_request = EngineCore.preprocess_add_request
_original_step_with_batch_queue = EngineCore.step_with_batch_queue


@wraps(_original_preprocess_add_request)
def _preprocess_add_request(self: EngineCore, request: EngineCoreRequest) -> tuple[Request, int]:
    sampling_params = request.sampling_params
    if sampling_params is not None and is_dsv41_encoder_only_prefill_instance(self.vllm_config):
        params = (sampling_params.extra_args or {}).get("kv_transfer_params")
        if not isinstance(params, dict) or params.get("do_remote_decode") is not True:
            raise VLLMValidationError(
                f"Request {request.request_id!r} sent to DeepSeek V4.1 encoder-only P "
                "requires kv_transfer_params.do_remote_decode=True. "
                "Route ordinary generation requests to a decode or regular generation instance."
            )
    return _original_preprocess_add_request(self, request)


@wraps(_original_step_with_batch_queue)
def _step_with_batch_queue(self: EngineCore) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
    if not is_dsv41_encoder_only_prefill_instance(self.vllm_config):
        return _original_step_with_batch_queue(self)

    if not hasattr(self, "is_pooling_model"):
        raise RuntimeError(
            "DeepSeek V4.1 encoder-only prefill requires EngineCore.is_pooling_model "
            "to skip sampling in step_with_batch_queue(). Check the installed vLLM version."
        )

    # Upstream uses is_pooling_model to take the execute_model() result directly
    # and skip sample_tokens(). Encoder-only P also returns its final output
    # from execute_model() once KV is ready, so reuse this branch for one step.
    was_pooling_model = self.is_pooling_model
    self.is_pooling_model = True
    try:
        return _original_step_with_batch_queue(self)
    finally:
        self.is_pooling_model = was_pooling_model


EngineCore.preprocess_add_request = _preprocess_add_request  # type: ignore[method-assign]
EngineCore.step_with_batch_queue = _step_with_batch_queue  # type: ignore[method-assign]
