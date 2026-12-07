from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import (
    _has_active_logits_processors,
    verify_with_fused_target_sampling,
)


@pytest.mark.parametrize("min_p", [0.0, 0.1])
def test_fused_target_verify_parameters(min_p):
    states = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([0.0, 0.7]), gpu=torch.tensor([0.0, 0.7])),
        min_p=SimpleNamespace(np=np.array([min_p, min_p])),
        seeds=SimpleNamespace(gpu=torch.tensor([7, 9])),
        top_p=SimpleNamespace(np=np.array([0.8, 0.9]), gpu=torch.tensor([0.8, 0.9])),
        top_k=SimpleNamespace(np=np.array([11, 5]), gpu=torch.tensor([11, 5], dtype=torch.int64)),
        get_top_k_top_p=MagicMock(return_value=(None, None)),
    )
    sampler = SimpleNamespace(
        sampling_states=states,
        needs_logits_processing=np.array([False, False]),
        may_mask_logits=np.array([False, True]),
        trace_replay_state=MagicMock(),
        apply_sampling_params=MagicMock(return_value=torch.ones(3, 11)),
        use_fp64_gumbel=False,
    )
    self = SimpleNamespace(
        sampler=sampler,
        watermark_key=None,
        num_speculative_steps=2,
        synthetic_conditional_rates=None,
        use_block_verification=False,
        fly_window_size=0,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
        _watermarking_kwargs=MagicMock(return_value={}),
    )
    logits = torch.randn(3, 11, dtype=torch.bfloat16)
    ids = torch.tensor([0, 1, 1])
    processed = torch.ones_like(logits)
    fused = MagicMock(return_value=processed)
    reject = MagicMock(return_value=(torch.tensor([[1, 2, 3]]), torch.tensor([3])))
    with (
        patch("vllm_ascend.envs.VLLM_ASCEND_FUSED_TARGET_SAMPLING", True),
        patch.dict(
            "sys.modules",
            {
                "vllm_ascend.worker.v2.sample.target_sampling_deepinfer": SimpleNamespace(fused_target_logits=fused),
            },
        ),
        patch("vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils.rejection_sample", reject),
    ):
        result = verify_with_fused_target_sampling(
            self,
            logits,
            None,
            ids,
            ids,
            torch.tensor([0, 3]),
            torch.tensor([1]),
            np.array([1]),
            ids,
            ids,
            np.array([10]),
        )
    assert result[0] is processed
    assert fused.call_args.args[1] is (None if min_p else states.temperature.gpu)
    assert fused.call_args.kwargs["row_to_request"] is ids
    assert fused.call_args.args[2] is states.top_p.gpu
    assert fused.call_args.args[3] is states.top_k.gpu
    if not min_p:
        assert fused.call_args.args[0] is logits
    states.get_top_k_top_p.assert_not_called()
    assert reject.call_args.args[0] is processed
    assert reject.call_args.args[8] is states.temperature.gpu
    assert reject.call_args.args[2] is ids
    assert reject.call_args.kwargs["skip_masked_vocab_blocks"]
    assert reject.call_args.kwargs["fly_window_size"] == 0
    replay = sampler.trace_replay_state.apply_trace_to_verified
    replay.assert_called_once()
    assert replay.call_args.args[0] is reject.return_value[0]
    assert replay.call_args.args[1] is reject.return_value[1]
    assert replay.call_args.args[2] is ids
    torch.testing.assert_close(replay.call_args.args[3], torch.tensor([0, 3]))
    torch.testing.assert_close(replay.call_args.args[4], torch.tensor([1]))
    assert sampler.apply_sampling_params.called == bool(min_p)


@pytest.mark.parametrize(
    ("enabled", "temperature", "watermark_key"),
    [(False, 0.7, None), (True, 0.0, None), (True, 0.7, 7)],
)
def test_fused_target_verify_disabled_delegates(enabled, temperature, watermark_key):
    original = MagicMock(return_value=("legacy", "sampled", "counts"))
    states = SimpleNamespace(temperature=SimpleNamespace(np=np.array([temperature])))
    self = SimpleNamespace(sampler=SimpleNamespace(sampling_states=states), watermark_key=watermark_key)
    arguments = [None] * 10
    arguments[6] = np.array([0])
    with (
        patch("vllm_ascend.envs.VLLM_ASCEND_FUSED_TARGET_SAMPLING", enabled),
        patch("vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils._ORIGINAL_VERIFY", original),
    ):
        result = verify_with_fused_target_sampling(self, *arguments)
    assert result == original.return_value
    original.assert_called_once()
    assert original.call_args.args[0] is self
    assert all(actual is expected for actual, expected in zip(original.call_args.args[1:], arguments))


def test_inactive_processors_do_not_require_fp32_logits_copy():
    bias = object.__new__(LogitBiasState)
    bias.use_logit_bias = np.array([False, False])
    penalties = object.__new__(PenaltiesState)
    penalties.use_penalty = np.array([False, False])
    bad_words = object.__new__(BadWordsState)
    bad_words.num_bad_words = SimpleNamespace(np=np.array([0, 0]))
    sampler = SimpleNamespace(
        logits_processors=[bias, penalties, bad_words],
        thinking_budget_state=SimpleNamespace(enabled=False),
    )
    selected = np.array([1])
    assert not _has_active_logits_processors(sampler, selected)
    penalties.use_penalty[0] = True
    assert not _has_active_logits_processors(sampler, selected)
    penalties.use_penalty[1] = True
    assert _has_active_logits_processors(sampler, selected)
    penalties.use_penalty[:] = False
    sampler.logits_processors.append(SimpleNamespace())
    assert _has_active_logits_processors(sampler, selected)


@pytest.mark.parametrize(
    ("temperatures", "min_p", "expect_transform"),
    [
        ([1.0, 1.0], 0.0, False),
        ([0.0, 1.0], 0.0, False),
        ([1.0, 0.7], 0.0, True),
        ([1.0, 0.7], 0.1, False),
    ],
)
def test_unfiltered_target_skips_identity_transform(temperatures, min_p, expect_transform):
    # Request 0 has filters enabled but is not part of this batch.
    temperatures = np.array([0.5, *temperatures])
    states = SimpleNamespace(
        temperature=SimpleNamespace(np=temperatures, gpu=torch.tensor(temperatures, dtype=torch.float32)),
        min_p=SimpleNamespace(np=np.full(3, min_p)),
        top_p=SimpleNamespace(np=np.array([0.8, 1.0, 1.0]), gpu=torch.tensor([0.8, 1.0, 1.0])),
        top_k=SimpleNamespace(np=np.array([3, 11, -1]), gpu=torch.tensor([3, 11, -1])),
        seeds=SimpleNamespace(gpu=torch.tensor([1, 2, 3])),
    )
    logits = torch.randn(3, 11, dtype=torch.bfloat16)
    sampler = SimpleNamespace(
        sampling_states=states,
        needs_logits_processing=np.array([False, False, False]),
        may_mask_logits=np.array([True, False, False]),
        trace_replay_state=None,
        apply_sampling_params=MagicMock(return_value=logits.float()),
        use_fp64_gumbel=False,
    )
    self = SimpleNamespace(
        sampler=sampler,
        watermark_key=None,
        num_speculative_steps=2,
        synthetic_conditional_rates=None,
        use_block_verification=False,
        fly_window_size=0,
        fly_entropy_threshold=0.3,
        fly_entropy_top_k=3,
        _watermarking_kwargs=MagicMock(return_value={}),
    )
    mapping = torch.tensor([1, 2, 2])
    fused = MagicMock(return_value=logits.float())
    reject = MagicMock(return_value=(torch.tensor([[1, 2]]), torch.tensor([2])))
    with (
        patch("vllm_ascend.envs.VLLM_ASCEND_FUSED_TARGET_SAMPLING", True),
        patch.dict(
            "sys.modules",
            {
                "vllm_ascend.worker.v2.sample.target_sampling_deepinfer": SimpleNamespace(fused_target_logits=fused),
            },
        ),
        patch("vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils.rejection_sample", reject),
    ):
        result = verify_with_fused_target_sampling(
            self,
            logits,
            None,
            mapping,
            mapping,
            torch.tensor([0, 3]),
            torch.tensor([1, 2]),
            np.array([1, 2]),
            mapping,
            mapping,
            np.array([10, 10]),
        )
    if expect_transform:
        fused.assert_called_once()
        assert fused.call_args.args[1] is states.temperature.gpu
        assert fused.call_args.args[2:] == (None, None)
    else:
        fused.assert_not_called()
        assert result[0] is (sampler.apply_sampling_params.return_value if min_p else logits)
    assert reject.call_args.args[0] is result[0]
    assert reject.call_args.args[8] is states.temperature.gpu
