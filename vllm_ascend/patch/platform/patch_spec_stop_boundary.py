# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Stop speculative decode early before context-limit clipping breaks graph replay.

When speculative decoding runs under FULL_DECODE_ONLY with graph-only
fine-grained TP (e.g. mlp_tensor_parallel_size > 1), approaching
max_model_len causes Scheduler.schedule() to clamp num_new_tokens below
1 + num_spec_tokens. That breaks uniform_decode, falls back to eager
execution, and crashes DP-aligned graph execution.

Instead of rejecting requests at the renderer entry (PR #27480), wrap
Scheduler._update_request_with_output() to temporarily lower the
max_model_len seen by check_stop() so requests finish cleanly with
FINISHED_LENGTH_CAPPED before schedule() clips verification width.
"""

from functools import wraps

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.ascend_config import get_ascend_config


def _get_spec_stop_reserve(scheduler: Scheduler) -> int:
    cached = getattr(scheduler, "_ascend_spec_stop_reserve", None)
    if cached is not None:
        return cached

    reserve = 0
    num_spec = getattr(scheduler, "num_spec_tokens", 0)
    num_sampled = getattr(scheduler, "num_sampled_tokens_per_step", 1)
    vllm_config = getattr(scheduler, "vllm_config", None)
    cudagraph_mode = getattr(getattr(vllm_config, "compilation_config", None), "cudagraph_mode", None)

    if num_spec > 0 and num_sampled > 0 and cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
        try:
            ascend_config = get_ascend_config()
        except RuntimeError:
            ascend_config = None
        if ascend_config is not None and ascend_config.finegrained_tp_config.requires_graph(vllm_config):
            scheduler_config = getattr(scheduler, "scheduler_config", None)
            async_scheduling = bool(getattr(scheduler_config, "async_scheduling", False))
            if async_scheduling:
                # Steady-state async step has num_computed_tokens = num_tokens + num_spec.
                # Keep M - (num_tokens + num_spec) - num_sampled >= 1 + num_spec
                # => num_tokens <= M - (2 * num_spec + num_sampled) - 1.
                reserve = 2 * num_spec + num_sampled
            else:
                # Sync decode step has num_computed_tokens = num_tokens - 1.
                # Keep M - (num_tokens - 1) - num_sampled >= 1 + num_spec
                # => num_tokens <= M - (num_spec + num_sampled - 1) - 1.
                reserve = num_spec + num_sampled - 1

    scheduler._ascend_spec_stop_reserve = reserve
    return reserve


def _apply_patch() -> None:
    original_update = Scheduler._update_request_with_output
    if getattr(original_update, "_ascend_spec_stop_boundary", False):
        return

    @wraps(original_update)
    def update_request_with_output(self, request, new_token_ids, is_stale=False):
        reserve = _get_spec_stop_reserve(self)
        if reserve <= 0:
            return original_update(self, request, new_token_ids, is_stale=is_stale)

        orig_max_model_len = self.max_model_len
        self.max_model_len = max(1, orig_max_model_len - reserve)
        try:
            return original_update(self, request, new_token_ids, is_stale=is_stale)
        finally:
            self.max_model_len = orig_max_model_len

    update_request_with_output._ascend_spec_stop_boundary = True  # type: ignore[attr-defined]
    Scheduler._update_request_with_output = update_request_with_output


_apply_patch()
