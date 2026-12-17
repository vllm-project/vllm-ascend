# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from functools import cache, wraps


@cache
def install_huginn_validation():
    """Validate before scheduling. Platform.validate_request lacks model config."""
    from vllm.v1.engine.input_processor import InputProcessor

    from vllm_ascend.models.huginn_config import HuginnConfig

    original = InputProcessor.process_inputs

    @wraps(original)
    def process_inputs(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        config = self.model_config.hf_config
        if isinstance(config, HuginnConfig):
            steps = config.request_steps(request.sampling_params)
            continuous = config.continuous_compute(request.sampling_params)
            if continuous:
                # KV pages alone cannot restore a generated prefix's latent.
                request.sampling_params.skip_reading_prefix_cache = True
            request.cache_salt = json.dumps(["huginn", steps, continuous, request.cache_salt])
        return request

    InputProcessor.process_inputs = process_inputs
    install_replay_limit()


@cache
def install_replay_limit():
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_ascend.models.huginn_config import HuginnConfig

    # Main renamed the prefill boundary hook used by the release scheduler.
    hook = "_clip_prefill_chunk_end" if hasattr(Scheduler, "_clip_prefill_chunk_end") else "_reserve_prefill_lookahead"
    original = getattr(Scheduler, hook)

    @wraps(original)
    def reserve(self, request, num_computed_tokens, num_new_tokens):
        count = original(self, request, num_computed_tokens, num_new_tokens)
        if count > 1 and isinstance(self.vllm_config.model_config.hf_config, HuginnConfig):
            if HuginnConfig.continuous_compute(request.sampling_params):
                # Recompute after preemption ends the prompt first, then
                # replays generated tokens serially to rebuild the latent.
                return min(count, max(1, request.num_prompt_tokens - num_computed_tokens))
        return count

    setattr(Scheduler, hook, reserve)
