# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def sampler_upload():
    from vllm_ascend.worker.v2 import sampler_upload

    return sampler_upload


def test_sampler_upload_reuses_only_identical_bytes(sampler_upload):
    buffer = SimpleNamespace(np=np.array([0.0, 1.0], dtype=np.float32))

    def upload():
        buffer.gpu = torch.from_numpy(buffer.np.copy())
        return buffer.gpu

    buffer.copy_to_uva = Mock(side_effect=upload)
    cache = sampler_upload._ReadOnlySamplerUpload(buffer)
    first = cache.copy_to_uva()
    assert cache.copy_to_uva() is first
    buffer.copy_to_uva.assert_called_once_with()

    buffer.np[0] = -0.0
    changed = cache.copy_to_uva()
    assert torch.signbit(changed)[0]
    assert not torch.signbit(first)[0]
    assert buffer.copy_to_uva.call_count == 2
    assert cache.copy_to_uva() is changed


def test_sampler_upload_retries_a_failed_copy(sampler_upload):
    buffer = SimpleNamespace(np=np.array([1], dtype=np.int64), gpu=torch.tensor([0]))

    def upload():
        if buffer.copy_to_uva.call_count == 1:
            raise RuntimeError("copy failed")
        buffer.gpu = torch.from_numpy(buffer.np.copy())
        return buffer.gpu

    buffer.copy_to_uva = Mock(side_effect=upload)
    cache = sampler_upload._ReadOnlySamplerUpload(buffer)
    with pytest.raises(RuntimeError, match="copy failed"):
        cache.copy_to_uva()
    assert cache.copy_to_uva().tolist() == [1]
    assert buffer.copy_to_uva.call_count == 2


@pytest.mark.parametrize("draft", ["absent", "alias", "separate"])
def test_sampler_upload_reuse_validates_all_buffers_before_installing(sampler_upload, draft):
    sampler = sampler_upload.Sampler.__new__(sampler_upload.Sampler)
    sampler.trace_replay_state = None
    sampler.return_sampling_mask = False
    owners = {}
    for cls, names in sampler_upload._SAMPLER_BUFFERS.items():
        owner = cls.__new__(cls)
        for name in names:
            setattr(owner, name, sampler_upload.UvaBackedTensor.__new__(sampler_upload.UvaBackedTensor))
        owners[cls] = owner
    sampler.sampling_states = owners[sampler_upload.SamplingStates]
    sampler.logits_processors = [
        owners[cls]
        for cls in (sampler_upload.LogitBiasState, sampler_upload.PenaltiesState, sampler_upload.BadWordsState)
    ]
    sampler.logprob_token_ids_state = owners[sampler_upload.LogprobTokenIdsState]
    original_temperature = sampler.sampling_states.temperature
    if draft == "alias":
        sampler.sampling_states.draft_temperature = original_temperature
    elif draft == "separate":
        separate = object()
        sampler.sampling_states.draft_temperature = separate
    original_logprob_counts = sampler.logprob_token_ids_state.num_token_ids
    sampler.logprob_token_ids_state.num_token_ids = object()
    assert not sampler_upload.enable_sampler_upload_reuse(sampler)
    assert sampler.sampling_states.temperature is original_temperature

    sampler.logprob_token_ids_state.num_token_ids = original_logprob_counts
    assert sampler_upload.enable_sampler_upload_reuse(sampler)
    installed = sampler.sampling_states.temperature
    assert isinstance(installed, sampler_upload._ReadOnlySamplerUpload)
    if draft == "alias":
        assert sampler.sampling_states.draft_temperature is installed
    elif draft == "separate":
        assert sampler.sampling_states.draft_temperature is separate
    else:
        assert not hasattr(sampler.sampling_states, "draft_temperature")
    assert not sampler_upload.enable_sampler_upload_reuse(sampler)
    assert sampler.sampling_states.temperature is installed
