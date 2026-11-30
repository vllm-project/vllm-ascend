# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample.states import SamplingStates

from vllm_ascend.worker.v2.model_states import tree_mamba_hybrid
from vllm_ascend.worker.v2.spec_decode.tree import rejection_sampler as tree_sampler


def _backed_tensor(values, dtype):
    tensor = torch.tensor(values, dtype=dtype)
    return SimpleNamespace(np=tensor.numpy(), gpu=tensor)


def _sampling_states():
    states = SamplingStates.__new__(SamplingStates)
    states.vocab_size = 4
    states.temperature = _backed_tensor([0.0, 0.5, 2.0, 2.0], torch.float32)
    states.top_k = _backed_tensor([4, 1, 2, 4], torch.int32)
    states.top_p = _backed_tensor([1.0, 1.0, 0.7, 0.7], torch.float32)
    states.seeds = _backed_tensor([7, 11, 19, 37], torch.int64)

    def scale(logits, row_requests, request_indices):
        scale_by_row = states.temperature.gpu[row_requests]
        logits.div_(torch.where(scale_by_row == 0, 1.0, scale_by_row)[:, None])

    states.apply_temperature = Mock(side_effect=scale)
    return states


@pytest.fixture
def sampler():
    sampler = tree_sampler.TreeRejectionSampler.__new__(tree_sampler.TreeRejectionSampler)
    sampler.sampler = SimpleNamespace(sampling_states=_sampling_states(), use_fp64_gumbel=False)
    return sampler


def test_tree_filters_temperature_scaled_logits_per_request(monkeypatch, sampler):
    # Requests are in a different order from their state slots. Two pairs
    # are sibling rows, which share a logical position and request seed.
    batch = SimpleNamespace(
        idx_mapping_np=np.array([3, 1, 0, 2]),
        expanded_idx_mapping=torch.tensor([3, 3, 1, 0, 2, 2], dtype=torch.int32),
        positions=torch.tensor([90, 12, 12, 7, 2, 21, 21, 99]),
        logits_indices=torch.tensor([1, 2, 3, 4, 5, 6]),
    )
    logits = torch.tensor([[4, 3, 0, -4]] * 6, dtype=torch.bfloat16)
    expected = torch.tensor(
        [
            [2.0, 1.5, -torch.inf, -torch.inf],
            [2.0, 1.5, -torch.inf, -torch.inf],
            [8.0, -torch.inf, -torch.inf, -torch.inf],
            [4.0, 3.0, 0.0, -4.0],
            [2.0, 1.5, -torch.inf, -torch.inf],
            [2.0, 1.5, -torch.inf, -torch.inf],
        ]
    )

    def apply_filter(logits, top_k, top_p, *, has_topp_only_rows):
        assert has_topp_only_rows
        assert top_k.tolist() == [4, 4, 1, 4, 2, 2]
        torch.testing.assert_close(top_p, torch.tensor([0.7, 0.7, 1.0, 1.0, 0.7, 0.7]))
        return apply_top_k_top_p_pytorch(logits, top_k, top_p)

    monkeypatch.setattr(tree_sampler, "apply_top_k_top_p", apply_filter)
    draw = Mock(return_value=torch.arange(6))
    monkeypatch.setattr(tree_sampler, "categorical_sample", draw)

    assert sampler._sample_target_tokens(logits, batch).tolist() == list(range(6))
    (filtered, row_requests, temperatures, seeds, positions), options = draw.call_args
    torch.testing.assert_close(filtered, expected, rtol=0, atol=0)
    assert row_requests is batch.expanded_idx_mapping
    assert temperatures is sampler.sampler.sampling_states.temperature.gpu
    assert seeds is sampler.sampler.sampling_states.seeds.gpu
    assert positions.tolist() == [12, 12, 7, 2, 21, 21]
    assert options == {"apply_temperature": False, "is_drafting": False, "use_fp64": False}


@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_tree_defaults_keep_fast_sampling_paths(monkeypatch, sampler, temperature):
    states = sampler.sampler.sampling_states
    states.temperature = _backed_tensor([temperature], torch.float32)
    states.top_k = _backed_tensor([4], torch.int32)
    states.top_p = _backed_tensor([1.0], torch.float32)
    states.seeds = _backed_tensor([7], torch.int64)
    batch = SimpleNamespace(
        idx_mapping_np=np.array([0]),
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32),
        logits_indices=torch.tensor([0]),
        positions=torch.tensor([42]),
    )
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]], dtype=torch.bfloat16)
    apply_filter = Mock()
    draw = Mock(return_value=torch.tensor([1]))
    monkeypatch.setattr(tree_sampler, "apply_top_k_top_p", apply_filter)
    monkeypatch.setattr(tree_sampler, "categorical_sample", draw)

    assert sampler._sample_target_tokens(logits, batch).tolist() == [1]
    states.apply_temperature.assert_not_called()
    apply_filter.assert_not_called()
    if temperature == 0:
        draw.assert_not_called()
    else:
        assert draw.call_args.args[0] is logits
        assert draw.call_args.kwargs["apply_temperature"] is True


@pytest.mark.parametrize(
    ("params", "error"),
    [
        (SamplingParams(temperature=0.8, top_p=0.9, top_k=16), None),
        (SamplingParams(temperature=0.8, min_p=0.1), "min_p=0"),
        (SamplingParams(temperature=0.8, logprobs=1), "output logprobs"),
    ],
)
def test_tree_request_allows_top_k_top_p_only(monkeypatch, params, error):
    add_request = Mock()
    monkeypatch.setattr(tree_mamba_hybrid.AscendMambaHybridModelState, "add_request", add_request)
    state = tree_mamba_hybrid.AscendTreeMambaHybridModelState.__new__(tree_mamba_hybrid.AscendTreeMambaHybridModelState)
    request = SimpleNamespace(sampling_params=params)
    if error is None:
        state.add_request(0, request)
        add_request.assert_called_once_with(0, request)
    else:
        with pytest.raises(ValueError, match=error):
            state.add_request(0, request)
        add_request.assert_not_called()
