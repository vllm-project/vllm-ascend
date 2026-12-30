# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the 310P MRv2 sampler and its rejection-logprob helpers."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from vllm_ascend._310p.worker.v2.rejection_sampler import RejectionSampler310V2
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler

pytestmark = pytest.mark.usefixtures("sampling_kernel_overrides", "cpu_top_k_top_p")


def _add_request(sampler, req_idx, prompt_len, sampling_params):
    """Call ``Ascend310PSampler.add_request`` across vLLM versions.

    vLLM main (#56497) dropped the ``prompt_len`` argument.
    """
    sampler.add_request(req_idx, sampling_params)


@pytest.mark.parametrize("scale, expected", [(None, 0.8), (0.0, 0.0), (0.5, 0.4), (0.001, 0.01)])
def test_sampler_stages_draft_temperature(scale, expected):
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=4, draft_temperature_scale=scale)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0.0))
    _add_request(sampler, 1, 4, SamplingParams(temperature=0.8))
    sampler.apply_staged_writes()
    assert sampler.sampling_states.temperature.gpu.tolist() == pytest.approx([0.0, 0.8])
    assert sampler.sampling_states.draft_temperature.gpu.tolist() == pytest.approx([0.0, expected])


def test_sampler_accepts_temperature_min_p_penalties_allowed_bias_logprobs() -> None:
    sampler = Ascend310PSampler(max_num_reqs=4, device="cpu", vocab_size=16)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0))
    _add_request(sampler, 1, 4, SamplingParams(temperature=0.8, top_p=0.9, top_k=8, seed=7))
    _add_request(sampler, 2, 4, SamplingParams(temperature=0.9, min_p=0.1, seed=3))
    _add_request(
        sampler,
        3,
        4,
        SamplingParams(temperature=0, frequency_penalty=0.5, presence_penalty=0.1, repetition_penalty=1.2),
    )
    sampler.apply_staged_writes()
    assert sampler.sampling_states.temperature.gpu[1].item() == pytest.approx(0.8)
    assert sampler.sampling_states.top_p.gpu[1].item() == pytest.approx(0.9)
    assert int(sampler.sampling_states.top_k.gpu[1].item()) == 8
    assert sampler.sampling_states.min_p.gpu[2].item() == pytest.approx(0.1)
    assert sampler.sampling_states.frequency_penalty.gpu[3].item() == pytest.approx(0.5)
    assert sampler.sampling_states.presence_penalty.gpu[3].item() == pytest.approx(0.1)
    assert sampler.sampling_states.repetition_penalty.gpu[3].item() == pytest.approx(1.2)
    _add_request(sampler, 0, 4, SamplingParams(temperature=0, allowed_token_ids=[1, 2]))
    assert bool(sampler._use_allowed[0])
    _add_request(sampler, 1, 4, SamplingParams(temperature=0, logit_bias={3: 1.5}))
    assert bool(sampler._use_logit_bias[1])
    _add_request(sampler, 2, 4, SamplingParams(temperature=0, logprobs=5))
    assert int(sampler._num_logprobs[2]) == 5


def test_sampler_allowed_token_ids_restricts_argmax() -> None:
    """Only tokens in allowed_token_ids remain finite (MRV1 mask contract)."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, allowed_token_ids=[2]))
    sampler.apply_staged_writes()
    # Global argmax is token 1, but whitelist keeps only token 2.
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 2


def test_sampler_logit_bias_can_change_argmax() -> None:
    """Positive logit_bias must be able to override the raw argmax token."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logit_bias={0: 10.0}))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


@pytest.mark.parametrize(("num_generated", "expected"), [(0, 3), (1, 3), (2, 1)])
def test_sampler_min_tokens_masks_eos_and_stop_ids(num_generated, expected) -> None:
    req_states = _make_penalty_req_states(prompt_tokens=[0] * 4, output_tokens=[], vocab_size=4)
    sampler = Ascend310PSampler(1, "cpu", vocab_size=4, req_states=req_states)
    params = SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[2])
    params.update_from_generation_config({}, eos_token_id=1)
    sampler.add_request(0, params)
    sampler.apply_staged_writes()
    batch = _make_sampler_batch()
    # Prefix rows are not sampled; use the absolute position of the logits row.
    batch.positions = torch.tensor([0, 1, 3 + num_generated])
    batch.logits_indices = torch.tensor([2])
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]])
    output = sampler(logits.clone(), batch)
    assert output.sampled_token_ids.tolist() == [[expected]]
    torch.testing.assert_close(logits, torch.tensor([[0.0, 5.0, 4.0, 3.0]]))


def test_sampler_min_tokens_respects_slot_mapping_and_reuse() -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4, 0, 8], dtype=np.int32)))
    sampler = Ascend310PSampler(3, "cpu", vocab_size=4, req_states=req_states)
    sampler.add_request(0, SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[1]))
    sampler.add_request(2, SamplingParams(temperature=0, seed=2))
    sampler.apply_staged_writes()
    batch = SimpleNamespace(
        expanded_idx_mapping=torch.tensor([2, 0]),
        idx_mapping_np=np.array([2, 0], dtype=np.int32),
        num_reqs=2,
        seq_lens=torch.tensor([8, 4]),
        positions=torch.tensor([7, 3]),
        logits_indices=torch.tensor([0, 1]),
    )
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]]).repeat(2, 1)
    assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [2]]
    # Reusing a slot must replace its stop IDs and invalidate staged buffers.
    sampler.add_request(0, SamplingParams(temperature=0, seed=1, min_tokens=2, stop_token_ids=[2]))
    sampler.apply_staged_writes()
    assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [1]]
    sampler.add_request(0, SamplingParams(temperature=0, seed=1))
    sampler.apply_staged_writes()
    with patch.object(sampler.logit_bias_state, "apply") as apply:
        assert sampler(logits.clone(), batch).sampled_token_ids.tolist() == [[1], [1]]
    apply.assert_not_called()


def test_sampler_min_tokens_preserves_structured_stop_restore() -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4], dtype=np.int32)))
    sampler = Ascend310PSampler(1, "cpu", vocab_size=3, req_states=req_states)
    params = SamplingParams(
        temperature=0,
        seed=1,
        min_tokens=2,
        stop_token_ids=[1],
        structured_outputs=StructuredOutputsParams(choice=["stop"]),
    )
    sampler.add_request(0, params)
    sampler.apply_staged_writes()
    batch = _make_sampler_batch()
    batch.positions = torch.tensor([3])
    batch.logits_indices = torch.tensor([0])
    # The grammar has left only a stop token; preserve upstream restoration.
    output = sampler(torch.tensor([[-torch.inf, 5.0, -torch.inf]]), batch)
    assert output.sampled_token_ids.tolist() == [[1]]


@pytest.mark.parametrize("num_spec", [1, 2])
@pytest.mark.parametrize("temperature", [0, 1])
def test_mtp_min_tokens_crosses_boundary_per_logits_row(num_spec, temperature) -> None:
    req_states = SimpleNamespace(prompt_len=SimpleNamespace(np=np.array([4], dtype=np.int32)))
    sampler = Ascend310PSampler(1, "cpu", vocab_size=4, req_states=req_states)
    sampler.add_request(0, SamplingParams(temperature=temperature, seed=1, min_tokens=2, stop_token_ids=[1, 2]))
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = num_spec
    rejection.sampled_tokens_cpu = torch.empty((1, num_spec + 1), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=num_spec)
    rejection._copy_event = MagicMock()
    ids = torch.tensor([0, 0, 0, 0] + [3] * num_spec, dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.zeros(num_spec + 1, dtype=torch.int64),
        expanded_local_pos=torch.arange(num_spec + 1),
        input_ids=ids,
        input_ids_cpu=ids,
        positions=torch.arange(4 + num_spec),
        logits_indices=torch.arange(3, 4 + num_spec),
        logits_indices_np=np.arange(3, 4 + num_spec, dtype=np.int32),
        cu_num_logits_np=np.array([0, num_spec + 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, num_spec + 1], dtype=torch.int32),
        seq_lens_np=np.array([4 + num_spec], dtype=np.int32),
        prefill_len_np=np.array([4], dtype=np.int32),
    )
    logits = torch.tensor([[-torch.inf, 5.0, 4.0, 3.0]]).repeat(num_spec + 1, 1)
    if num_spec == 2:
        logits[-1] = torch.tensor([-torch.inf, 5.0, -torch.inf, -torch.inf])
    output = rejection(logits, batch, draft_logits=None)
    expected = [3, 3] if num_spec == 1 else [3, 3, 1]
    assert output.sampled_token_ids.tolist() == [expected]
    assert output.num_sampled.tolist() == [num_spec + 1]


def test_sampler_bad_words_bans_token() -> None:
    """Single-token bad_words_token_ids must mask that token to -inf."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    params = SamplingParams(temperature=0)
    params._bad_words_token_ids = [[1]]
    _add_request(sampler, 0, 1, params)
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 2


def test_sampler_logprobs_returns_sampled_and_topk() -> None:
    """raw_logprobs gather includes sampled token plus top-k (MRV1 layout)."""
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logprobs=2))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert out.logprobs_tensors is not None
    # Column 0 is the sampled token; remaining columns are top-k.
    assert out.logprobs_tensors.logprob_token_ids.shape == (1, 3)
    assert int(out.logprobs_tensors.logprob_token_ids[0, 0].item()) == 1
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1
    assert out.logprobs_tensors.logprobs.shape == (1, 3)


@pytest.mark.parametrize("requested", [None, 0, -1])
def test_sampler_full_vocab_logprobs_are_distinct_from_disabled(requested: int | None) -> None:
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu")
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, logprobs=requested))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.0]])
    output = sampler(logits, _make_sampler_batch())
    result = output.logprobs_tensors

    if requested is None:
        assert result is None
        return

    assert result is not None
    expected_ids = [1, 1, 2, 0, 3] if requested == -1 else [1]
    assert result.logprob_token_ids[0].tolist() == expected_ids
    torch.testing.assert_close(result.logprobs[0], logits.log_softmax(-1)[0, expected_ids])


def test_rejection_logprobs_include_full_vocab_in_mixed_batch() -> None:
    sampler = Ascend310PSampler(max_num_reqs=3, device="cpu", vocab_size=4)
    for req_idx, requested in enumerate((-1, 1, None)):
        _add_request(sampler, req_idx, 1, SamplingParams(temperature=0, logprobs=requested))
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.0, 2.0, 3.0, 1.0], [1.0, 2.0, 0.0, 3.0]])
    result = rejection._build_logprobs_tensors(
        logits=logits,
        sampled=torch.tensor([[0], [2], [3]], dtype=torch.int32),
        num_sampled=torch.tensor([1, 1, 1], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1, 2, 3], dtype=np.int32),
        idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
    )

    assert result is not None
    assert result.cu_num_generated_tokens == [0, 1, 2, 3]
    assert result.logprob_token_ids[0].tolist() == [0, 0, 1, 2, 3]
    torch.testing.assert_close(result.logprobs[0], logits.log_softmax(-1)[0, [0, 0, 1, 2, 3]])


def _init_packed_copy_buffers(
    rejection: RejectionSampler310V2,
    max_num_reqs: int,
    num_spec: int,
) -> None:
    """Set up the packed-D2H staging buffers skipped by ``__new__`` construction."""
    rejection._packed_width = num_spec + 3
    rejection._packed_dev = torch.empty(max_num_reqs * rejection._packed_width, dtype=torch.int32)
    rejection._packed_cpu = torch.empty_like(rejection._packed_dev)
    rejection._chunked_prefill_cpu = torch.empty(max_num_reqs, dtype=torch.bool)
    rejection._copy_pending = False
    rejection._pending_num_reqs = 0


def test_rejection_sampler_uses_processed_logits_and_raw_logprobs() -> None:
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, allowed_token_ids=[2], logprobs=1))
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = 1
    rejection.sampled_tokens_cpu = torch.empty((1, 2), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=1)
    rejection._copy_event = MagicMock()
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([0, 0]),
        input_ids=torch.tensor([0, 2], dtype=torch.int32),
        logits_indices=torch.tensor([0, 1]),
        cu_num_logits_np=np.array([0, 2], dtype=np.int32),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_np=np.array([2], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    logits = torch.tensor([[0.0, 5.0, 1.0], [0.0, 4.0, 2.0]])
    with patch.object(torch.npu, "current_stream"), patch.object(torch.npu, "stream"):
        out = rejection(logits.clone(), batch, draft_logits=None)

    # Both draft verification and the bonus token must respect the allowed IDs.
    assert out.sampled_token_ids.tolist() == [[2, 2]]
    assert out.num_sampled.tolist() == [2]
    assert out.num_rejected.tolist() == [0]
    assert out.logprobs_tensors is not None
    assert out.logprobs_tensors.logprob_token_ids[:, 0].tolist() == [2, 2]
    torch.testing.assert_close(out.logprobs_tensors.logprobs[:, 0], logits.log_softmax(-1)[:, 2])


@pytest.mark.parametrize("num_sampled", [[2, 1], [0, 1], [2, 0], [3, 1], [0, 0]])
def test_rejection_logprobs_follow_request_offsets(num_sampled: list[int]) -> None:
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=3)
    for req_idx in range(2):
        _add_request(sampler, req_idx, 1, SamplingParams(temperature=0, logprobs=0))
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 4.0], [2.0, 0.0, 1.0]])
    result = rejection._build_logprobs_tensors(
        logits=logits,
        sampled=torch.tensor([[0, 1, -1], [2, -1, -1]], dtype=torch.int32),
        num_sampled=torch.tensor(num_sampled, dtype=torch.int32),
        cu_num_logits_np=np.array([0, 2, 4], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
    )
    if num_sampled == [0, 0]:
        assert result is None
    else:
        first_count = min(num_sampled[0], 2)  # Stop at the placeholder, even if the count is larger.
        rows = list(range(first_count)) + ([2] if num_sampled[1] else [])
        tokens = [0, 1][:first_count] + ([2] if num_sampled[1] else [])
        assert result.logprob_token_ids[:, 0].tolist() == tokens
        torch.testing.assert_close(result.logprobs[:, 0], logits.log_softmax(-1)[rows, tokens])
        assert result.cu_num_generated_tokens == [0, first_count, len(tokens)]
        lists = result.tolists()
        assert lists.slice_request(0, first_count).logprob_token_ids[:, 0].tolist() == tokens[:first_count]
        assert lists.slice_request(1, num_sampled[1]).logprob_token_ids[:, 0].tolist() == tokens[first_count:]


def _make_penalty_req_states(
    *,
    prompt_tokens: list[int],
    output_tokens: list[int],
    vocab_size: int,
) -> SimpleNamespace:
    """Minimal req_states surface for MRV1-style penalty rebuilds."""
    total = prompt_tokens + output_tokens
    all_ids = torch.zeros((1, max(len(total), 1)), dtype=torch.int32)
    if total:
        all_ids[0, : len(total)] = torch.tensor(total, dtype=torch.int32)
    return SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=all_ids),
        prompt_len=SimpleNamespace(np=np.array([len(prompt_tokens)], dtype=np.int32)),
        total_len=SimpleNamespace(np=np.array([len(total)], dtype=np.int32)),
        vocab_size=vocab_size,
    )


@pytest.mark.parametrize("num_spec", [1, 2])
@pytest.mark.parametrize("processor", ["frequency", "bad_words"])
def test_mtp_history_uses_logits_input_rows(num_spec, processor):
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[], vocab_size=3)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3, req_states=req_states)
    params = SamplingParams(temperature=0, logprobs=1, frequency_penalty=2.0 if processor == "frequency" else 0.0)
    if processor == "bad_words":
        params._bad_words_token_ids = [[1, 1]]
    _add_request(sampler, 0, 1, params)
    sampler.apply_staged_writes()
    rejection = RejectionSampler310V2.__new__(RejectionSampler310V2)
    rejection.sampler = sampler
    rejection.device = torch.device("cpu")
    rejection.num_speculative_steps = num_spec
    rejection.sampled_tokens_cpu = torch.empty((1, num_spec + 1), dtype=torch.int32)
    rejection.num_sampled_cpu = torch.empty(1, dtype=torch.int32)
    rejection.num_rejected_cpu = torch.empty(1, dtype=torch.int32)
    _init_packed_copy_buffers(rejection, max_num_reqs=1, num_spec=num_spec)
    rejection._copy_event = MagicMock()
    # Prefix input tokens do not produce logits; they must not count as drafts.
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_idx_mapping=torch.zeros(num_spec + 1, dtype=torch.int64),
        expanded_local_pos=torch.arange(num_spec + 1),
        input_ids=torch.tensor([2, 2, 2, 0] + [1] * num_spec, dtype=torch.int32),
        logits_indices=torch.arange(3, 4 + num_spec),
        cu_num_logits_np=np.array([0, num_spec + 1], dtype=np.int32),
        cu_num_logits=torch.tensor([0, num_spec + 1], dtype=torch.int32),
        seq_lens_np=np.array([num_spec + 2], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    logits = torch.tensor([[0.0, 5.0, 2.0]]).repeat(num_spec + 1, 1)
    with (
        patch.object(torch.npu, "current_stream"),
        patch.object(torch.npu, "stream"),
    ):
        output = rejection(logits, batch, draft_logits=None)
    expected = ([1, 1] if num_spec == 1 else [1, 1, 2]) if processor == "frequency" else [1, 2]
    count = len(expected)
    assert output.sampled_token_ids[0, :count].tolist() == expected
    assert output.num_sampled.tolist() == [count]
    assert output.logprobs_tensors.cu_num_generated_tokens == [0, count]
    assert output.logprobs_tensors.tolists().slice_request(0, count).logprob_token_ids[:, 0].tolist() == expected
    torch.testing.assert_close(output.logprobs_tensors.logprobs[:, 0], logits.log_softmax(-1)[range(count), expected])


def test_sampler_presence_penalty_lowers_seen_output_token() -> None:
    """Presence penalty subtracts from logits of tokens seen in the output."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[1], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, presence_penalty=2.0))
    sampler.apply_staged_writes()
    logits = torch.tensor([[1.0, 3.0, 0.5, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    # Token 1 was in output; after -2.0 presence penalty it should lose to token 0.
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


def test_sampler_frequency_penalty_scales_with_output_count() -> None:
    """Frequency penalty subtracts count * penalty from repeated output tokens."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[0], output_tokens=[2, 2, 2], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, frequency_penalty=1.0))
    sampler.apply_staged_writes()
    # raw argmax would be token 2 (logit 5); after -3.0 it should fall below token 1.
    logits = torch.tensor([[0.0, 2.5, 5.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def test_sampler_repetition_penalty_penalizes_prompt_token() -> None:
    """Repetition penalty shrinks positive logits for tokens in the prompt."""
    vocab_size = 4
    req_states = _make_penalty_req_states(prompt_tokens=[1], output_tokens=[], vocab_size=vocab_size)
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=vocab_size, req_states=req_states)
    _add_request(sampler, 0, 1, SamplingParams(temperature=0, repetition_penalty=2.0))
    sampler.apply_staged_writes()
    # Token 1 starts higher but is in the prompt → divide by 2.0 → loses to token 0.
    logits = torch.tensor([[1.6, 2.0, 0.0, 0.0]], dtype=torch.float32)
    out = sampler(logits.clone(), _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


def test_sampler_min_p_masks_low_probability_tokens() -> None:
    """Align with MRV1 MinPLogitsProcessor: keep tokens with p >= min_p * max_p."""
    from vllm_ascend._310p.worker.v2.sample.min_p import apply_min_p

    # Softmax([5, 1, 0]) ≈ [0.96, 0.018, 0.006]; min_p=0.1 keeps only idx0.
    logits = torch.tensor([[5.0, 1.0, 0.0]], dtype=torch.float32)
    expanded = torch.tensor([0], dtype=torch.int64)
    min_p = torch.tensor([0.1], dtype=torch.float32)
    apply_min_p(logits, expanded, min_p)
    assert torch.isfinite(logits[0, 0])
    assert not torch.isfinite(logits[0, 1])
    assert not torch.isfinite(logits[0, 2])


def test_sampler_min_p_restricts_softmax_mass() -> None:
    """With temp>0, min_p must zero discarded tokens before sampling."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=3)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, min_p=0.1, seed=7))
    sampler.apply_staged_writes()
    logits = torch.tensor([[5.0, 1.0, 0.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[0].item() == pytest.approx(1.0, abs=1e-5)
    assert probs[1:].sum().item() == pytest.approx(0.0, abs=1e-6)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0


@pytest.mark.skipif(not hasattr(SamplingParams, "for_sampler_warmup"), reason="requires vLLM sampler warmup")
def test_sampler_accepts_warmup_params_with_empty_history() -> None:
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.zeros((1, 4), dtype=torch.int32)),
        prompt_len=SimpleNamespace(np=np.zeros(1, dtype=np.int32)),
        total_len=SimpleNamespace(np=np.zeros(1, dtype=np.int32)),
    )
    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=64, req_states=req_states)
    warmup_params = SamplingParams.for_sampler_warmup()
    _add_request(sampler, 0, 0, warmup_params)
    sampler.apply_staged_writes()

    assert sampler.sampling_states.temperature.gpu[0].item() == pytest.approx(0.9)
    assert sampler.sampling_states.min_p.gpu[0].item() == pytest.approx(0.1)
    # Mock the NPU sampler to exercise the sampler on CPU.
    with patch(
        "vllm_ascend._310p.worker.v2.sampler.random_sample",
        side_effect=lambda probs, generators: probs.argmax(dim=-1),
    ) as random_sample:
        output = sampler(torch.zeros((1, 64), dtype=torch.float32), _make_sampler_batch())
    random_sample.assert_called_once()
    assert output.sampled_token_ids.shape == (1, 1)
    assert output.logprobs_tensors is not None


def test_sampler_temperature_scales_logits_before_argmax() -> None:
    """Non-1 temperature must change relative logits before greedy/top paths."""
    from vllm_ascend._310p.worker.v2.sample.temperature import apply_temperature

    logits = torch.tensor([[2.0, 4.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    expanded = torch.tensor([0, 1], dtype=torch.int64)
    temperature = torch.tensor([0.5, 1.0], dtype=torch.float32)
    apply_temperature(logits, expanded, temperature)
    torch.testing.assert_close(logits[0], torch.tensor([4.0, 8.0, 0.0]))
    torch.testing.assert_close(logits[1], torch.tensor([1.0, 1.0, 1.0]))


def test_sampler_greedy_call_returns_argmax() -> None:
    sampler = Ascend310PSampler(max_num_reqs=2, device="cpu", vocab_size=4)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0))
    logits = torch.tensor([[0.1, 3.0, 0.2, 0.0]], dtype=torch.float32)
    input_batch = SimpleNamespace(
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=np.array([0], dtype=np.int32),
        num_reqs=1,
        seq_lens=torch.ones(1, dtype=torch.int32),
    )
    out = sampler(logits, input_batch)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def _make_sampler_batch(req_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        expanded_idx_mapping=torch.tensor([req_idx], dtype=torch.int32),
        idx_mapping_np=np.array([req_idx], dtype=np.int32),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        num_reqs=1,
        seq_lens=torch.ones(1, dtype=torch.int32),
    )


def test_sampler_top_k_restricts_softmax_mass() -> None:
    """With temp>0, top-k must zero-out discarded tokens before sampling.

    vLLM clears top_k/top_p when temperature==0, so exercise the random path
    with ``random_sample`` mocked.
    """
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, top_k=2, top_p=1.0, seed=7))
    sampler.apply_staged_writes()
    # max at idx1, second at idx2; top_k=2 must keep only {1,2}
    logits = torch.tensor([[1.0, 5.0, 4.0, 0.0, -2.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[3:].sum().item() == pytest.approx(0.0, abs=1e-6)
    assert probs[0].item() == pytest.approx(0.0, abs=1e-6)
    assert probs[1:3].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 1


def test_sampler_top_k_one_matches_argmax_with_temperature() -> None:
    """top_k=1 leaves one candidate; sampled token equals global argmax."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.9, top_k=1, top_p=1.0, seed=3))
    sampler.apply_staged_writes()
    logits = torch.tensor([[0.2, 0.1, 3.0, 1.5, -1.0]], dtype=torch.float32)

    def _argmax_sample(probs: torch.Tensor, generators):
        del generators
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_argmax_sample):
        out = sampler(logits, _make_sampler_batch())
    assert int(out.sampled_token_ids.view(-1)[0].item()) == int(logits.argmax(dim=-1).item())


def test_sampler_top_p_restricts_softmax_mass() -> None:
    """top_p must drop the long tail before sampling (MRV1-style mask contract)."""
    import vllm_ascend._310p.worker.v2.sampler as sampler_mod

    sampler = Ascend310PSampler(max_num_reqs=1, device="cpu", vocab_size=5)
    _add_request(sampler, 0, 2, SamplingParams(temperature=0.8, top_k=-1, top_p=0.5, seed=11))
    sampler.apply_staged_writes()
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -1.0]], dtype=torch.float32)
    captured: dict[str, torch.Tensor] = {}

    def _capture_and_argmax(probs: torch.Tensor, generators):
        del generators
        captured["probs"] = probs.detach().cpu().clone()
        return probs.argmax(dim=-1)

    with patch.object(sampler_mod, "random_sample", side_effect=_capture_and_argmax):
        out = sampler(logits, _make_sampler_batch())

    probs = captured["probs"][0]
    assert probs[0].item() == pytest.approx(1.0, abs=1e-5) or probs[:2].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert probs[2:].sum().item() == pytest.approx(0.0, abs=1e-5)
    assert int(out.sampled_token_ids.view(-1)[0].item()) == 0
