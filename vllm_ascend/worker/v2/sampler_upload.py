# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.logprob import LogprobTokenIdsState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates

_SAMPLER_BUFFERS = {
    SamplingStates: ("temperature", "top_k", "top_p", "min_p", "seeds"),
    LogitBiasState: (
        "num_allowed_token_ids",
        "num_logit_bias",
        "min_lens",
        "num_stop_token_ids",
        "restore_when_all_masked",
    ),
    PenaltiesState: ("repetition_penalty", "frequency_penalty", "presence_penalty"),
    BadWordsState: ("num_bad_words",),
    LogprobTokenIdsState: ("num_token_ids",),
}


class _ReadOnlySamplerUpload:
    """Keep the last device view while the backing host values stay identical."""

    def __init__(self, buffer: UvaBackedTensor) -> None:
        self._buffer = buffer
        self._uploaded: bytes | None = None

    @property
    def np(self) -> np.ndarray:
        return self._buffer.np

    @property
    def gpu(self) -> torch.Tensor:
        return self._buffer.gpu

    def copy_to_uva(self) -> torch.Tensor:
        # Compare the exact representation, including signed zero and seeds.
        current = self.np.tobytes()
        if current != self._uploaded:
            # Changed values retain the upstream pool's rotation and lifetime.
            self._buffer.copy_to_uva()
            self._uploaded = current
        return self.gpu


def is_builtin_sampler(sampler: Sampler | None) -> bool:
    """Custom processors can make different decisions on individual TP ranks."""
    return (
        type(sampler) is Sampler
        and sampler.trace_replay_state is None
        and not sampler.return_sampling_mask
        and tuple(type(processor) for processor in sampler.logits_processors)
        == (LogitBiasState, PenaltiesState, BadWordsState)
    )


def enable_sampler_upload_reuse(sampler: Sampler | None) -> bool:
    """Wrap the built-in read-only scalar buffers for the standard GLM MRV2 path."""
    if sampler is None or not is_builtin_sampler(sampler):
        return False

    owners = (sampler.sampling_states, *sampler.logits_processors, sampler.logprob_token_ids_state)
    if any(type(owner) not in _SAMPLER_BUFFERS for owner in owners):
        return False
    buffers = [(owner, name, getattr(owner, name)) for owner in owners for name in _SAMPLER_BUFFERS[type(owner)]]
    if any(type(buffer) is not UvaBackedTensor for _, _, buffer in buffers):
        return False
    sampling_states = sampler.sampling_states
    # Older vLLM releases have no draft temperature. Preserve an alias only
    # when the upstream sampler actually installed one.
    draft_uses_temperature = getattr(sampling_states, "draft_temperature", None) is sampling_states.temperature
    for owner, name, buffer in buffers:
        setattr(owner, name, _ReadOnlySamplerUpload(buffer))
    if draft_uses_temperature:
        sampling_states.draft_temperature = sampling_states.temperature
    return True
