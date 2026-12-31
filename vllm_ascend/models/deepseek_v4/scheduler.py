# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep each image's bidirectional attention span in a single prefill chunk."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class ImageSpanScheduling:
    def _try_schedule_encoder_inputs(
        self, request, num_computed_tokens, num_new_tokens, encoder_compute_budget, shift_computed_tokens=0
    ):
        config = self.vllm_config.model_config
        if request.has_encoder_inputs and num_new_tokens and config.is_mm_prefix_lm:
            modulus = getattr(config.hf_text_config, "mm_prefix_span_leading_pad_modulus", 4)
            end = num_computed_tokens + num_new_tokens
            for feature in request.mm_features:
                if not modulus or feature.modality != "image":
                    continue
                pos = feature.mm_position
                first = pos.offset + modulus - 1 - pos.offset % modulus
                if num_computed_tokens <= first < end < pos.offset + pos.length:
                    num_new_tokens = first - num_computed_tokens
                    break
        return super()._try_schedule_encoder_inputs(
            request, num_computed_tokens, num_new_tokens, encoder_compute_budget, shift_computed_tokens
        )


class VisionScheduler(ImageSpanScheduling, Scheduler):
    pass


class VisionAsyncScheduler(ImageSpanScheduling, AsyncScheduler):
    pass
