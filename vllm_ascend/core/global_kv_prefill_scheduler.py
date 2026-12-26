# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Zero-output scheduler for Layer-Pruned Global-KV Prefill producers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput


class GlobalKVPrefillScheduler(Scheduler):
    """Complete global-KV prefill requests with zero generated tokens once KV is populated."""

    is_mm_encoder_only: bool

    def validate_add_request(self, request: Any) -> None:
        """Reject requests unsupported by a layer-pruned global-KV prefill producer."""
        sampling_params = getattr(request, "sampling_params", None)
        if sampling_params is None or getattr(request, "pooling_params", None) is not None:
            raise VLLMValidationError(
                "Layer-pruned global-KV prefill requires a generation request with sampling_params.",
                parameter="pooling_params",
            )
        if (
            getattr(request, "mm_features", None)
            or getattr(request, "prompt_embeds", None) is not None
            or getattr(request, "resumable", False)
        ):
            raise VLLMValidationError(
                "Layer-pruned global-KV prefill only supports plain token-ID text requests.",
                parameter="prompt",
            )
        if (
            getattr(sampling_params, "prompt_logprobs", None) is not None
            or getattr(sampling_params, "prompt_logprob_token_ids", None) is not None
        ):
            raise VLLMValidationError(
                "Layer-pruned global-KV prefill does not support prompt_logprobs.",
                parameter="prompt_logprobs",
            )
        # EngineCoreRequest carries kv_transfer_params inside sampling_params.extra_args;
        # Request.kv_transfer_params is only populated later inside preprocess_add_request.
        extra_args = getattr(sampling_params, "extra_args", None)
        kv_params = extra_args.get("kv_transfer_params") if isinstance(extra_args, Mapping) else None
        if (
            not isinstance(kv_params, Mapping)
            or kv_params.get("do_remote_decode") is not True
            or kv_params.get("cache_only") is not True
            or bool(kv_params.get("do_remote_prefill"))
            or bool(kv_params.get("do_virtual"))
        ):
            raise VLLMValidationError(
                "Layer-pruned global-KV prefill requires kv_transfer_params with "
                "do_remote_decode=True, cache_only=True, and do_remote_prefill/do_virtual unset.",
                parameter="kv_transfer_params",
            )

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        sampled_token_ids = model_runner_output.sampled_token_ids or ()
        if any(sampled_token_ids):
            raise RuntimeError(
                "GlobalKVPrefillScheduler expects zero sampled tokens per request, "
                f"got non-empty sampled_token_ids for {len(sampled_token_ids)} requests."
            )
        prev_mm_encoder_only = self.is_mm_encoder_only
        self.is_mm_encoder_only = True
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self.is_mm_encoder_only = prev_mm_encoder_only
