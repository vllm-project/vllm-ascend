# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.sample import sampler as upstream_sampler

from vllm_ascend.worker.v2.sample import logprob as ascend_logprob
from vllm_ascend.worker.v2.sample import sampler as ascend_sampler


def _make_sampler(
    temperatures: list[float],
    needs_processing: list[bool] | None = None,
    *,
    logprobs_dims: tuple[int, int] | None = None,
    compute_nans: bool = False,
    trace_replay_state: object | None = None,
    return_sampling_mask: bool = False,
    use_fp64_gumbel: bool = False,
    cls: type[upstream_sampler.Sampler] = upstream_sampler.Sampler,
) -> Any:
    n = len(temperatures)
    s: Any = object.__new__(cls)
    s.logprobs_mode = "raw_logprobs"
    s.compute_nans = compute_nans
    s.use_fp64_gumbel = use_fp64_gumbel
    s.trace_replay_state = trace_replay_state
    s.return_sampling_mask = return_sampling_mask
    s.needs_logits_processing = np.array(
        needs_processing if needs_processing is not None else [False] * n,
        dtype=bool,
    )
    s.sampling_states = SimpleNamespace(
        max_num_reqs=max(n, 8),
        temperature=SimpleNamespace(np=np.array(temperatures, dtype=np.float32)),
        top_k=SimpleNamespace(np=np.zeros(n, dtype=np.int32)),
    )
    s.req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.ones(n, dtype=torch.int32)))
    s.logprob_token_ids_state = MagicMock()
    s.get_logprobs_dims = MagicMock(return_value=logprobs_dims)
    return s


def _make_input_batch(
    num_reqs: int,
    *,
    has_prefill: bool = False,
    num_draft_tokens: int = 0,
    prefill_runs_as_decode_np: np.ndarray | None = None,
):
    idx: np.ndarray = np.arange(num_reqs, dtype=np.int32)
    return SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping=torch.from_numpy(idx),
        idx_mapping_np=idx,
        expanded_idx_mapping=torch.from_numpy(idx),
        expanded_local_pos=torch.zeros(num_reqs, dtype=torch.int32),
        cu_num_logits=torch.arange(num_reqs + 1, dtype=torch.int32),
        cu_num_logits_np=np.arange(num_reqs + 1, dtype=np.int32),
        logits_indices=torch.arange(num_reqs, dtype=torch.int64),
        positions=torch.arange(num_reqs, dtype=torch.int64),
        input_ids=torch.arange(num_reqs, dtype=torch.int64),
        seq_lens=torch.full((num_reqs,), 4, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 4, dtype=torch.int32),
        has_prefill=has_prefill,
        num_draft_tokens=num_draft_tokens,
        prefill_runs_as_decode_np=prefill_runs_as_decode_np,
    )


def test_patch_sampler_rebinds_upstream_methods():
    import vllm_ascend.patch.worker.patch_sampler  # noqa: F401

    assert upstream_sampler.Sampler.__call__ is ascend_sampler.ascend_sampler_call
    assert upstream_sampler.Sampler._sample_random is ascend_sampler.ascend_sample_random


def test_plain_greedy_pure_decode_uses_argmax_and_cached_counts():
    sampler = _make_sampler([0.0, 0.0])
    sampler.sample = MagicMock(side_effect=AssertionError("plain greedy should bypass sample()"))
    logits = torch.tensor([[0.1, 3.0, 0.2], [2.5, 2.5, -1.0]], dtype=torch.float32)
    input_batch = _make_input_batch(2, has_prefill=False, num_draft_tokens=0)

    with patch(
        "vllm_ascend.worker.v2.sample.sampler.get_num_sampled_and_rejected",
        side_effect=AssertionError("pure decode should reuse cached counts"),
    ):
        out1 = ascend_sampler.ascend_sampler_call(sampler, logits, input_batch)
        out2 = ascend_sampler.ascend_sampler_call(sampler, logits, input_batch)

    assert torch.equal(out1.sampled_token_ids, torch.tensor([[1], [0]], dtype=torch.int64))
    assert torch.equal(out1.num_sampled, torch.tensor([1, 1], dtype=torch.int32))
    assert torch.equal(out1.num_rejected, torch.tensor([0, 0], dtype=torch.int32))
    assert out1.num_sampled.data_ptr() == out2.num_sampled.data_ptr()
    assert out1.num_rejected.data_ptr() == out2.num_rejected.data_ptr()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"has_prefill": True},
        {"num_draft_tokens": 1},
        {"prefill_runs_as_decode_np": np.array([False, True], dtype=bool)},
    ],
)
def test_non_pure_decode_falls_back_to_get_num_sampled_and_rejected(kwargs):
    sampler = _make_sampler([0.0, 0.0])
    logits = torch.tensor([[0.1, 3.0], [4.0, 1.0]], dtype=torch.float32)
    input_batch = _make_input_batch(2, **kwargs)
    expected_sampled = torch.tensor([1, 0], dtype=torch.int32)
    expected_rejected = torch.tensor([0, 0], dtype=torch.int32)

    with patch(
        "vllm_ascend.worker.v2.sample.sampler.get_num_sampled_and_rejected",
        return_value=(expected_sampled, expected_rejected),
    ) as mock_counts:
        out = ascend_sampler.ascend_sampler_call(sampler, logits, input_batch)

    mock_counts.assert_called_once()
    assert torch.equal(out.sampled_token_ids, torch.tensor([[1], [0]], dtype=torch.int64))
    assert out.num_sampled is expected_sampled
    assert out.num_rejected is expected_rejected


def test_sampler_subclass_preserves_custom_sample_method():
    class CustomSampler(upstream_sampler.Sampler):
        pass

    sampler = _make_sampler([0.0, 0.0], cls=CustomSampler)
    custom_tokens = torch.tensor([2, 1], dtype=torch.int64)
    logits = torch.tensor([[0.1, 3.0, 0.2], [5.0, 0.2, 0.1]], dtype=torch.float32)
    sampler.sample = MagicMock(return_value=(custom_tokens, logits))
    input_batch = _make_input_batch(2, has_prefill=False, num_draft_tokens=0)

    out = ascend_sampler.ascend_sampler_call(sampler, logits, input_batch)

    sampler.sample.assert_called_once()
    assert torch.equal(out.sampled_token_ids, custom_tokens.view(-1, 1))


@pytest.mark.parametrize("has_topp_only_arg", [True, False])
def test_sample_random_all_greedy_supports_both_vllm_signatures(has_topp_only_arg):
    sampler = _make_sampler([0.0, 0.0])
    logits = torch.tensor([[0.1, 2.0, 1.0], [3.0, 3.0, 0.5]], dtype=torch.float32)
    idx_np = np.array([0, 1], dtype=np.int32)
    idx = torch.from_numpy(idx_np)
    pos = torch.zeros(2, dtype=torch.int64)
    extra_args = (True, False) if has_topp_only_arg else (False,)

    with (
        patch.object(ascend_sampler, "_HAS_TOPP_ONLY_ROWS_ARG", has_topp_only_arg),
        patch.object(upstream_sampler, "apply_top_k_top_p", side_effect=lambda x, *_a, **_k: x) as mock_topkp,
        patch.object(ascend_sampler, "_ORIG_SAMPLE_RANDOM", side_effect=AssertionError("should use argmax")),
    ):
        sampled, processed = ascend_sampler.ascend_sample_random(
            sampler, logits, idx, idx_np, pos, None, None, *extra_args
        )

    mock_topkp.assert_called_once()
    if has_topp_only_arg:
        assert mock_topkp.call_args.kwargs == {"has_topp_only_rows": True}
    else:
        assert mock_topkp.call_args.kwargs == {}
    assert torch.equal(sampled, torch.tensor([1, 0], dtype=torch.int64))
    assert processed is logits


@pytest.mark.parametrize("has_topp_only_arg", [True, False])
def test_sample_random_non_greedy_delegates_to_original(has_topp_only_arg):
    sampler = _make_sampler([0.0, 0.8])
    logits = torch.randn(2, 5)
    idx_np = np.array([0, 1], dtype=np.int32)
    idx = torch.from_numpy(idx_np)
    pos = torch.zeros(2, dtype=torch.int64)
    extra_args = (False, False) if has_topp_only_arg else (False,)
    sentinel = (torch.tensor([4, 2]), logits)

    with (
        patch.object(ascend_sampler, "_HAS_TOPP_ONLY_ROWS_ARG", has_topp_only_arg),
        patch.object(ascend_sampler, "_ORIG_SAMPLE_RANDOM", return_value=sentinel) as mock_orig,
    ):
        res = ascend_sampler.ascend_sample_random(sampler, logits, idx, idx_np, pos, None, None, *extra_args)

    assert res is sentinel
    mock_orig.assert_called_once_with(sampler, logits, idx, idx_np, pos, None, None, *extra_args)


def test_logprob_empty_batch_skips_kernel_launch():
    logits = torch.empty((0, 16), dtype=torch.float32)
    token_ids = torch.empty((0, 3), dtype=torch.int64)
    sampled = torch.empty((0,), dtype=torch.int64)

    with (
        patch.object(ascend_logprob, "_topk_log_softmax_kernel", side_effect=AssertionError("no 0-grid launch")),
        patch.object(ascend_logprob, "_ranks_kernel", side_effect=AssertionError("no 0-grid launch")),
    ):
        lp = ascend_logprob.compute_token_logprobs(logits, token_ids)
        assert lp.shape == (0, 3)
        assert lp.dtype == torch.float32

        zero_cols = ascend_logprob.compute_token_logprobs(
            torch.randn((2, 16), dtype=torch.float32),
            torch.empty((2, 0), dtype=torch.int64),
        )
        assert zero_cols.shape == (2, 0)

        out = ascend_logprob.compute_topk_scores(logits, 2, sampled)
        assert out.logprob_token_ids.shape == (0, 3)
        assert out.logprobs.shape == (0, 3)
        assert out.selected_token_ranks.shape == (0,)
