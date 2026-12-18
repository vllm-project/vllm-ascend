# SPDX-License-Identifier: Apache-2.0
"""CPU tests for greedy target-argmax verification on Ascend."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm_ascend.models.qwen4_exp import model as qwen4_model
from vllm_ascend.worker.v2 import model_runner
from vllm_ascend.worker.v2.model_runner import (
    NPUModelRunner,
    _can_use_greedy_target_argmax_verify,
)
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as utils


class _FakeKernel:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            self.fn(grid, *args, **kwargs)

        return launch


# ---------------------------------------------------------------------------
# Gate and dispatch
# ---------------------------------------------------------------------------


def _base_gate_kwargs():
    sampling_states = SimpleNamespace(all_greedy=lambda idx_mapping: True)
    sampler = SimpleNamespace(
        sampling_states=sampling_states,
        needs_logits_processing=np.zeros(4, dtype=bool),
        may_mask_logits=np.zeros(4, dtype=bool),
        get_logprobs_dims=lambda idx_mapping: None,
        compute_nans=False,
        return_sampling_mask=False,
        use_fp64_gumbel=False,
        trace_replay_state=None,
    )
    speculator = SimpleNamespace(draft_logits=None, enable_adaptive_verification=False)
    rejection_sampler = SimpleNamespace(
        sampler=sampler,
        enable_adaptive_verification=False,
        use_block_verification=False,
        synthetic_conditional_rates=None,
        watermark_key=None,
        fly_window_size=0,
        num_speculative_steps=2,
    )
    model = SimpleNamespace(
        get_top_tokens=lambda hidden_states: hidden_states.argmax(dim=-1).to(torch.int64)
    )
    input_batch = SimpleNamespace(
        num_draft_tokens=2,
        num_reqs=2,
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        logits_indices=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64),
    )
    return {
        "input_batch": input_batch,
        "grammar_output": None,
        "sampler": sampler,
        "speculator": speculator,
        "rejection_sampler": rejection_sampler,
        "model": model,
    }


def test_gate_accepts_strict_greedy_setup():
    assert _can_use_greedy_target_argmax_verify(**_base_gate_kwargs())


def test_gate_accepts_temperature_state_without_all_greedy():
    # vLLM main exposes SamplingStates.temperature.np, not all_greedy().
    kwargs = _base_gate_kwargs()
    temperature = SimpleNamespace(np=np.zeros(4, dtype=np.float32))
    kwargs["sampler"].sampling_states = SimpleNamespace(temperature=temperature)
    assert _can_use_greedy_target_argmax_verify(**kwargs)

    temperature = SimpleNamespace(np=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    kwargs["sampler"].sampling_states = SimpleNamespace(temperature=temperature)
    assert not _can_use_greedy_target_argmax_verify(**kwargs)


def test_gate_allows_missing_may_mask_attribute():
    kwargs = _base_gate_kwargs()
    delattr(kwargs["sampler"], "may_mask_logits")
    assert _can_use_greedy_target_argmax_verify(**kwargs)


def test_gate_env_rollback(monkeypatch):
    monkeypatch.setattr(model_runner, "_TARGET_ARGMAX_VERIFY_DISABLED", True)
    assert not _can_use_greedy_target_argmax_verify(**_base_gate_kwargs())


@pytest.mark.parametrize(
    "case",
    [
        "grammar",
        "no_draft_tokens",
        "missing_rejection_sampler",
        "missing_speculator",
        "missing_sampler",
        "wrong_rejection_sampler",
        "draft_logits",
        "adaptive_runner",
        "adaptive_speculator",
        "adaptive_rejection",
        "batch_sharder",
        "pcp_manager",
        "block_verification",
        "synthetic_rates",
        "watermark",
        "fly_window_size",
        "fp64_gumbel",
        "trace_replay",
        "no_get_top_tokens",
        "non_callable_get_top_tokens",
        "empty_logits",
        "zero_reqs",
        "empty_idx_mapping",
        "no_sampling_states",
        "not_all_greedy",
        "needs_logits_processing",
        "missing_needs_logits_processing",
        "logprobs_dims",
        "compute_nans",
        "return_sampling_mask",
        "may_mask_logits",
        "masked_token_ids",
    ],
)
def test_gate_rejects_unsupported_configuration(case):
    kwargs = _base_gate_kwargs()
    if case == "grammar":
        kwargs["grammar_output"] = object()
    elif case == "masked_token_ids":
        kwargs["masked_token_ids"] = torch.tensor([1])
    elif case == "no_draft_tokens":
        kwargs["input_batch"].num_draft_tokens = 0
    elif case == "missing_rejection_sampler":
        kwargs["rejection_sampler"] = None
    elif case == "missing_speculator":
        kwargs["speculator"] = None
    elif case == "missing_sampler":
        kwargs["sampler"] = None
    elif case == "wrong_rejection_sampler":
        kwargs["rejection_sampler"].sampler = object()
    elif case == "draft_logits":
        kwargs["speculator"].draft_logits = object()
    elif case == "adaptive_runner":
        kwargs["adaptive_verification"] = object()
    elif case == "adaptive_speculator":
        kwargs["speculator"].enable_adaptive_verification = True
    elif case == "adaptive_rejection":
        kwargs["rejection_sampler"].enable_adaptive_verification = True
    elif case == "batch_sharder":
        kwargs["batch_sharder"] = object()
    elif case == "pcp_manager":
        kwargs["pcp_manager"] = object()
    elif case == "block_verification":
        kwargs["rejection_sampler"].use_block_verification = True
    elif case == "synthetic_rates":
        kwargs["rejection_sampler"].synthetic_conditional_rates = torch.ones(1)
    elif case == "watermark":
        kwargs["rejection_sampler"].watermark_key = 7
    elif case == "fly_window_size":
        kwargs["rejection_sampler"].fly_window_size = 4
    elif case == "fp64_gumbel":
        kwargs["sampler"].use_fp64_gumbel = True
    elif case == "trace_replay":
        kwargs["sampler"].trace_replay_state = object()
    elif case == "no_get_top_tokens":
        kwargs["model"] = SimpleNamespace()
    elif case == "non_callable_get_top_tokens":
        kwargs["model"] = SimpleNamespace(get_top_tokens=42)
    elif case == "empty_logits":
        kwargs["input_batch"].logits_indices = torch.empty(0, dtype=torch.int64)
    elif case == "zero_reqs":
        kwargs["input_batch"].num_reqs = 0
    elif case == "empty_idx_mapping":
        kwargs["input_batch"].idx_mapping_np = np.zeros(0, dtype=np.intp)
    elif case == "no_sampling_states":
        kwargs["sampler"].sampling_states = None
    elif case == "not_all_greedy":
        kwargs["sampler"].sampling_states.all_greedy = lambda idx_mapping: False
    elif case == "needs_logits_processing":
        kwargs["sampler"].needs_logits_processing[1] = True
    elif case == "missing_needs_logits_processing":
        delattr(kwargs["sampler"], "needs_logits_processing")
    elif case == "logprobs_dims":
        kwargs["sampler"].get_logprobs_dims = lambda idx_mapping: (1, 0)
    elif case == "compute_nans":
        kwargs["sampler"].compute_nans = True
    elif case == "return_sampling_mask":
        kwargs["sampler"].return_sampling_mask = True
    elif case == "may_mask_logits":
        kwargs["sampler"].may_mask_logits[0] = True
    else:  # pragma: no cover - guards the parametrization
        raise AssertionError(case)
    assert not _can_use_greedy_target_argmax_verify(**kwargs)


def test_qwen4_exp_target_wrappers_expose_get_top_tokens():
    hidden_states = torch.randn(3, 4)
    lm_head = object()
    logits_processor = MagicMock()
    causal = SimpleNamespace(
        language_model=None,
        lm_head=lm_head,
        logits_processor=logits_processor,
    )
    out = qwen4_model.AscendQwen4ExpForCausalLM.get_top_tokens(causal, hidden_states)
    assert out is logits_processor.get_top_tokens.return_value
    logits_processor.get_top_tokens.assert_called_once_with(lm_head, hidden_states)

    logits_processor.reset_mock()
    language_model = SimpleNamespace(lm_head=lm_head, logits_processor=logits_processor)
    conditional = SimpleNamespace(language_model=language_model)
    out = qwen4_model.AscendQwen4ExpForConditionalGeneration.get_top_tokens(conditional, hidden_states)
    assert out is logits_processor.get_top_tokens.return_value
    logits_processor.get_top_tokens.assert_called_once_with(lm_head, hidden_states)


def _make_sample_runner():
    kwargs = _base_gate_kwargs()
    runner = object.__new__(NPUModelRunner)
    runner.model = SimpleNamespace(
        get_top_tokens=MagicMock(return_value=torch.arange(6, dtype=torch.int64)),
        compute_logits=MagicMock(side_effect=AssertionError("full logits path must not run")),
    )
    runner.sampler = kwargs["sampler"]
    runner.rejection_sampler = kwargs["rejection_sampler"]
    runner.speculator = kwargs["speculator"]
    runner.adaptive_verification = None
    runner.batch_sharder = None
    runner.pcp_manager = None
    return runner, kwargs


def test_sample_dispatches_to_target_argmax_without_compute_logits(monkeypatch):
    runner, kwargs = _make_sample_runner()
    input_batch = kwargs["input_batch"]
    hidden_states = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    sampler_output = SimpleNamespace(
        num_sampled=torch.tensor([1, 2], dtype=torch.int32),
        num_rejected=torch.tensor([2, 1], dtype=torch.int32),
    )
    verify = MagicMock(return_value=sampler_output)
    monkeypatch.setattr(model_runner, "verify_greedy_from_target_tokens", verify)
    super_sample = MagicMock(side_effect=AssertionError("fallback must not run"))

    with (
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
        patch.object(NPUModelRunner.__bases__[0], "sample", super_sample),
    ):
        result = runner.sample(hidden_states, input_batch, None)

    get_top_call = runner.model.get_top_tokens.call_args
    assert get_top_call is not None
    torch.testing.assert_close(get_top_call.args[0], hidden_states[input_batch.logits_indices])
    verify.assert_called_once_with(
        runner.model.get_top_tokens.return_value,
        input_batch,
        runner.sampler,
        2,
    )
    assert result[0] is sampler_output
    assert result[1] is sampler_output.num_sampled
    assert result[2] is sampler_output.num_rejected
    runner.model.compute_logits.assert_not_called()
    super_sample.assert_not_called()


def test_sample_keeps_original_path_when_gate_rejects(monkeypatch):
    runner, kwargs = _make_sample_runner()
    input_batch = kwargs["input_batch"]
    hidden_states = torch.randn(10, 3)
    verify = MagicMock(side_effect=AssertionError("fast path must not run"))
    monkeypatch.setattr(model_runner, "verify_greedy_from_target_tokens", verify)
    super_result = ("sampler-output", torch.tensor([1]), torch.tensor([0]))
    super_sample = MagicMock(return_value=super_result)

    grammar_output = object()
    with (
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
        patch.object(NPUModelRunner.__bases__[0], "sample", super_sample),
    ):
        result = runner.sample(hidden_states, input_batch, grammar_output)

    assert result is super_result
    super_sample.assert_called_once_with(hidden_states, input_batch, grammar_output)
    verify.assert_not_called()
    runner.model.get_top_tokens.assert_not_called()


# ---------------------------------------------------------------------------
# Fused greedy verification kernel (CPU emulation)
# ---------------------------------------------------------------------------


def _cpu_gather_sampled(
    input_ids,
    positions,
    logits_indices,
    expanded_idx_mapping,
    expanded_local_pos,
    prefill_len,
):
    token_id = input_ids[logits_indices]
    pos = positions[logits_indices]
    req_state = expanded_idx_mapping
    local_pos = expanded_local_pos
    prefill = prefill_len[req_state]
    placeholder = (local_pos > 0) & (pos - local_pos < prefill)
    draft_sampled = torch.where(placeholder, torch.full_like(token_id, -1), token_id)
    return draft_sampled, pos


def _cpu_select(
    grid,
    sampled,
    sampled_stride,
    num_sampled,
    target_top,
    draft_sampled,
    cu_num_logits,
    *,
    MAX_SPEC_STEPS,
):
    cu = cu_num_logits.tolist()
    for req_idx in range(grid[0]):
        start = int(cu[req_idx])
        end = int(cu[req_idx + 1])
        num_tokens = end - start
        accepted = True
        accepted_steps = 0
        for i in range(MAX_SPEC_STEPS + 1):
            if i < num_tokens:
                row = start + i
                token = int(target_top[row])
                sampled[req_idx, i] = token
                is_verify = i < num_tokens - 1
                draft_idx = row + 1 if is_verify else start
                draft_token = int(draft_sampled[draft_idx])
                accepted = accepted and is_verify and token == draft_token
                if accepted:
                    accepted_steps = i + 1
        num_sampled[req_idx] = accepted_steps + 1


def _cpu_num_sampled(
    num_sampled,
    seq_lens,
    cu_num_logits,
    idx_mapping,
    prefill_len,
):
    rejected = torch.zeros_like(num_sampled)
    for req in range(num_sampled.shape[0]):
        state = int(idx_mapping[req])
        chunked = int(seq_lens[req]) < int(prefill_len[state])
        num_logits = int(cu_num_logits[req + 1]) - int(cu_num_logits[req])
        if chunked:
            num_sampled[req] = 0
            rejected[req] = 0
        else:
            rejected[req] = num_logits - int(num_sampled[req])
    return num_sampled, rejected


def _cpu_fused_verify(
    grid,
    sampled,
    sampled_stride,
    num_sampled,
    num_rejected,
    target_top,
    input_ids,
    positions,
    logits_indices,
    expanded_idx_mapping,
    expanded_local_pos,
    cu_num_logits,
    seq_lens,
    idx_mapping,
    prefill_len,
    *,
    MAX_SPEC_STEPS,
):
    cu = cu_num_logits.tolist()
    for req_idx in range(grid[0]):
        start = int(cu[req_idx])
        end = int(cu[req_idx + 1])
        num_tokens = end - start
        accepted = True
        accepted_steps = 0
        for i in range(MAX_SPEC_STEPS + 1):
            if i < num_tokens:
                row = start + i
                token = int(target_top[row])
                sampled[req_idx, i] = token
                is_verify = i < num_tokens - 1
                draft_row = row + 1 if is_verify else start
                token_idx = int(logits_indices[draft_row])
                token_id = int(input_ids[token_idx])
                position = int(positions[token_idx])
                draft_state = int(expanded_idx_mapping[draft_row])
                local_pos = int(expanded_local_pos[draft_row])
                draft_prefill = int(prefill_len[draft_state])
                placeholder = local_pos > 0 and position - local_pos < draft_prefill
                draft_token = -1 if placeholder else token_id
                accepted = accepted and is_verify and token == draft_token
                if accepted:
                    accepted_steps = i + 1
        state = int(idx_mapping[req_idx])
        chunked = int(seq_lens[req_idx]) < int(prefill_len[state])
        if chunked:
            num_sampled[req_idx] = 0
            num_rejected[req_idx] = 0
        else:
            num_sampled[req_idx] = accepted_steps + 1
            num_rejected[req_idx] = num_tokens - (accepted_steps + 1)


def _make_fused_batch():
    # req0: normal 3-draft decode, accepted prefix 2; req1: draft placeholders;
    # req2: chunked prefill request whose counts must be zeroed.
    tokens = [100, 11, 12, 13, 200, 21, 22, 23, 300, 31]
    input_ids = torch.tensor(tokens, dtype=torch.int64)
    positions = torch.tensor([10, 11, 12, 13, 10, 11, 12, 13, 2, 3], dtype=torch.int32)
    logits_indices = torch.arange(len(tokens), dtype=torch.int64)
    expanded_idx = torch.tensor([10, 10, 10, 10, 20, 20, 20, 20, 30, 30], dtype=torch.int64)
    expanded_local_pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=torch.int32)
    cu_num_logits = torch.tensor([0, 4, 8, 10], dtype=torch.int32)
    idx_mapping = torch.tensor([10, 20, 30], dtype=torch.int64)
    seq_lens = torch.tensor([20, 20, 2], dtype=torch.int32)
    prefill_len = torch.zeros(40, dtype=torch.int32)
    prefill_len[10] = 0
    prefill_len[20] = 11  # step start pos - local_pos = 10 < 11 -> drafts are placeholders
    prefill_len[30] = 5  # seq_len 2 < 5 -> chunked prefill
    # Draft tokens: req0 row1..3 = 11,12,13; req1 row5..7 = 21,22,23 (masked to -1).
    target_top = torch.tensor([11, 12, 999, 44, 21, 55, 66, 77, 301, 302], dtype=torch.int64)
    batch = SimpleNamespace(
        input_ids=input_ids,
        positions=positions,
        logits_indices=logits_indices,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        cu_num_logits=cu_num_logits,
        seq_lens=seq_lens,
        idx_mapping=idx_mapping,
    )
    sampler = SimpleNamespace(req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=prefill_len)))
    return batch, target_top, sampler


def test_fused_greedy_verify_matches_legacy_path(monkeypatch):
    batch, target_top, sampler = _make_fused_batch()

    # Legacy path result.
    monkeypatch.setattr(utils, "_GREEDY_VERIFY_FUSION_DISABLED", True)
    gather_calls = []

    def fake_gather(*args):
        gather_calls.append(args)
        return _cpu_gather_sampled(*args)

    monkeypatch.setattr(utils, "gather_draft_sampled", fake_gather)
    select_kernel = _FakeKernel(_cpu_select)
    monkeypatch.setattr(utils, "_greedy_select_from_argmax_kernel", select_kernel)
    monkeypatch.setattr(utils, "get_num_sampled_and_rejected", _cpu_num_sampled)
    legacy = utils.verify_greedy_from_target_tokens(target_top, batch, sampler, 3)
    assert len(gather_calls) == 1
    assert len(select_kernel.calls) == 1

    # Fused path result, with fresh caller-visible outputs across calls.
    monkeypatch.setattr(utils, "_GREEDY_VERIFY_FUSION_DISABLED", False)
    fused_kernel = _FakeKernel(_cpu_fused_verify)
    monkeypatch.setattr(utils, "_greedy_verify_from_argmax_kernel", fused_kernel)
    out1 = utils.verify_greedy_from_target_tokens(target_top, batch, sampler, 3)
    out2 = utils.verify_greedy_from_target_tokens(target_top, batch, sampler, 3)

    for field in ("num_sampled", "num_rejected"):
        assert torch.equal(getattr(out1, field), getattr(legacy, field))
        assert torch.equal(getattr(out2, field), getattr(legacy, field))
    for row, num_tokens in ((0, 4), (1, 4), (2, 2)):
        assert torch.equal(out1.sampled_token_ids[row, :num_tokens], legacy.sampled_token_ids[row, :num_tokens])
        assert torch.equal(out2.sampled_token_ids[row, :num_tokens], legacy.sampled_token_ids[row, :num_tokens])
    assert out1.sampled_token_ids is not out2.sampled_token_ids
    assert out1.num_sampled is not out2.num_sampled
    assert out1.num_rejected is not out2.num_rejected
    assert out1.num_sampled.tolist() == [3, 1, 0]
    assert out1.num_rejected.tolist() == [1, 3, 0]
    assert out1.sampled_token_ids[0].tolist() == [11, 12, 999, 44]
    assert out1.sampled_token_ids[1].tolist() == [21, 55, 66, 77]
    assert out1.sampled_token_ids[2, :2].tolist() == [301, 302]
    # Fused path never materializes gathered draft tokens.
    assert len(gather_calls) == 1
    assert len(select_kernel.calls) == 1
    assert len(fused_kernel.calls) == 2
    args = fused_kernel.calls[0][1]
    assert args[0] is out1.sampled_token_ids
    assert args[2] is out1.num_sampled
    assert args[3] is out1.num_rejected
    assert args[4] is target_top
    assert args[5] is batch.input_ids
    assert args[13] is sampler.req_states.prefill_len.gpu
    assert fused_kernel.calls[0][2] == {"MAX_SPEC_STEPS": 3}

    # Rollback flag restores the legacy launch path.
    monkeypatch.setattr(utils, "_GREEDY_VERIFY_FUSION_DISABLED", True)
    legacy2 = utils.verify_greedy_from_target_tokens(target_top, batch, sampler, 3)
    assert len(gather_calls) == 2
    assert len(select_kernel.calls) == 2
    assert len(fused_kernel.calls) == 2
    assert torch.equal(legacy2.num_sampled, legacy.num_sampled)
    assert torch.equal(legacy2.num_rejected, legacy.num_rejected)


def test_verify_greedy_zero_logits_returns_safe_empty_output(monkeypatch):
    monkeypatch.setattr(utils, "_GREEDY_VERIFY_FUSION_DISABLED", False)
    fused_kernel = _FakeKernel(_cpu_fused_verify)
    monkeypatch.setattr(utils, "_greedy_verify_from_argmax_kernel", fused_kernel)
    batch = SimpleNamespace(
        cu_num_logits=torch.tensor([0, 0], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int64),
    )
    sampler = SimpleNamespace(req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(1))))

    out = utils.verify_greedy_from_target_tokens(
        torch.empty(0, dtype=torch.int64), batch, sampler, 2
    )

    assert out.sampled_token_ids.shape == (1, 3)
    assert torch.equal(out.sampled_token_ids, torch.zeros(1, 3, dtype=torch.int64))
    assert out.num_sampled.tolist() == [0]
    assert out.num_rejected.tolist() == [0]
    assert fused_kernel.calls == []
