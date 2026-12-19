# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Request-owned RNG and shared MTP sampling contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_ascend._310p.worker.v2.rejection_sampler import RejectionSampler310V2
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler
from vllm_ascend._310p.worker.v2.spec_utils import _sample_from_probs_row, probabilistic_rejection_sample_cpu

pytestmark = pytest.mark.usefixtures("sampling_kernel_overrides")


def reference(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def test_mtp_reuses_shared_sampler_without_mutating_probability_view():
    source, expected = reference(42), reference(42)
    batch = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    before = batch.clone()
    for row in [0, 1, 0]:
        noise = torch.empty_like(batch[row]).exponential_(generator=expected)
        token = _sample_from_probs_row(batch[row], source)
        assert token == int((batch[row] / noise).argmax())
        assert torch.equal(source.get_state(), expected.get_state())
    torch.testing.assert_close(batch, before, rtol=0, atol=0)


def test_mtp_acceptance_and_bonus_advance_request_rng():
    source, expected = reference(42), reference(42)
    _, _, sampled, counts = probabilistic_rejection_sample_cpu(
        target_logits=torch.tensor([[0.0, -torch.inf, -torch.inf, -torch.inf], [0.0] * 4]),
        draft_sampled_cpu=torch.tensor([-1, 0], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 2]),
        num_speculative_steps=1,
        temperature_np=np.array([1.0]),
        idx_mapping_np=np.array([0]),
        source_generators={0: source},
    )
    torch.rand((1,), generator=expected)
    bonus = (1 / torch.empty(4).exponential_(generator=expected)).argmax()
    assert sampled.tolist() == [[0, int(bonus)]]
    assert counts.tolist() == [2]
    assert torch.equal(source.get_state(), expected.get_state())


def test_row_generators_keep_request_identity_and_skip_greedy():
    sampler = Ascend310PSampler(max_num_reqs=4, device="cpu", vocab_size=4)
    for slot, seed, temperature in [(0, 11, 0.0), (1, None, 1.0), (2, 22, 1.0)]:
        sampler.add_request(slot, SamplingParams(temperature=temperature, seed=seed))
    source = sampler._source_generators[2]
    assert sampler._build_row_generators(np.array([2, 0, 1, -1, 2])) == {0: source, 4: source}
    assert sampler._build_row_generators(np.array([0, 1])) == {}
    assert sampler._build_row_generators(np.array([2])) == {0: source}
    sampler.add_request(2, SamplingParams(temperature=1.0, seed=33))
    assert sampler._source_generators[2] is not source


@pytest.mark.parametrize("num_spec", [0, 1])
def test_chunked_prefill_preserves_request_rng_until_first_token(num_spec):
    # Request slot 2 is still prefilling, while slot 0 is decoding.
    sampler = Ascend310PSampler(max_num_reqs=3, device="cpu", vocab_size=8)
    for slot, seed in [(2, 42), (0, 17)]:
        sampler.add_request(slot, SamplingParams(temperature=1.0, seed=seed, logprobs=1))
    sampler.apply_staged_writes()
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=np.array([2, 0]),
        expanded_idx_mapping=torch.tensor([2, 0] + [0] * num_spec),
        cu_num_logits_np=np.array([0, 1, 2 + num_spec]),
        seq_lens_np=np.array([2, 3, 0], dtype=np.int32),
        prefill_len_np=np.array([4, 1], dtype=np.int32),
        seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        input_ids=torch.zeros(2 + num_spec, dtype=torch.int32),
        logits_indices=torch.arange(2 + num_spec),
    )
    logits = torch.zeros(2 + num_spec, 8)
    if num_spec:
        # Make the other request's draft token 0 certain to be accepted.
        logits[1, 1:] = -torch.inf
        rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
        rejection.sampler = sampler
        rejection.num_speculative_steps = num_spec
        rejection.sampled_tokens_cpu = torch.empty((2, 2), dtype=torch.int32)
        rejection.num_sampled_cpu = torch.empty(2, dtype=torch.int32)
        rejection.num_rejected_cpu = torch.empty(2, dtype=torch.int32)

    def step():
        return rejection(logits, batch, draft_logits=None) if num_spec else sampler(logits, batch)

    source = sampler._source_generators[2]
    expected = reference(42)
    decoding = reference(17)
    global_state = torch.random.get_rng_state()
    out = step()
    if num_spec:
        assert out.num_sampled.tolist() == [0, 2]
        assert out.num_rejected.tolist() == [0, 0]
        assert out.logprobs_tensors.cu_num_generated_tokens == [0, 0, 2]
        assert torch.equal(out.logprobs_tensors.logprob_token_ids[:, 0], out.sampled_token_ids[1])
        torch.rand((1,), generator=decoding)
    torch.empty(8).exponential_(generator=decoding)
    assert torch.equal(sampler._source_generators[0].get_state(), decoding.get_state())
    assert torch.equal(source.get_state(), expected.get_state())
    assert torch.equal(torch.random.get_rng_state(), global_state)

    # The final prefill chunk must sample even though it has no draft tokens.
    batch.seq_lens_np[0] = 4
    batch.seq_lens[0] = 4
    out = step()
    token = torch.empty(8).exponential_(generator=expected).argmin()
    assert out.sampled_token_ids[0, 0] == token
    assert out.logprobs_tensors.logprob_token_ids[0, 0] == token
    if num_spec:
        assert out.logprobs_tensors.cu_num_generated_tokens == [0, 1, 3]
    assert torch.equal(source.get_state(), expected.get_state())
