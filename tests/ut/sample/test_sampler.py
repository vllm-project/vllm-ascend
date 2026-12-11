from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.sampler import Sampler

from tests.ut.base import TestBase
from vllm_ascend.sample.sampler import (
    AscendSampler,
    AscendTopKTopPSampler,
    _apply_top_k_top_p_pytorch,
    random_sample,
)


@contextmanager
def _cpu_safe_npu_sample():
    with (
        patch("vllm_ascend.sample.sampler.npu_stream_switch", return_value=nullcontext()),
        patch("vllm_ascend.sample.sampler.global_stream", return_value=MagicMock()),
        patch("vllm_ascend.sample.sampler.torch.npu.current_stream", return_value=MagicMock()),
        patch.object(torch.Tensor, "record_stream", lambda self, _stream: None),
    ):
        yield


class TestAscendSampler(TestBase):
    def test_init_with_raw_logprobs(self):
        sampler = AscendSampler(logprobs_mode="raw_logprobs")
        self.assertEqual(sampler.logprobs_mode, "raw_logprobs")
        self.assertTrue(hasattr(sampler, "topk_topp_sampler"))
        self.assertIsInstance(sampler.topk_topp_sampler, AscendTopKTopPSampler)


def test_penalties_greedy_prepare_and_random_sample():
    logits = torch.tensor([[0.1, 0.8, 0.1], [0.4, 0.1, 0.5]])
    fallback_logits = logits.clone()

    with (
        patch("vllm_ascend.sample.sampler.HAS_TRITON", False),
        patch.object(Sampler, "apply_penalties", return_value=fallback_logits) as fallback,
    ):
        assert AscendSampler.apply_penalties(logits, SimpleNamespace(), []) is fallback_logits
        fallback.assert_called_once()

    no_penalty_meta = SimpleNamespace(no_penalties=True, prompt_token_ids=None)
    with patch("vllm_ascend.sample.sampler.HAS_TRITON", True):
        assert AscendSampler.apply_penalties(logits, no_penalty_meta, [[]]) is logits

    penalty_meta = SimpleNamespace(
        no_penalties=False,
        prompt_token_ids=torch.tensor([[1, 2]]),
        presence_penalties=torch.zeros(2),
        frequency_penalties=torch.zeros(2),
        repetition_penalties=torch.ones(2),
    )
    with (
        patch("vllm_ascend.sample.sampler.HAS_TRITON", True),
        patch("vllm_ascend.sample.sampler.apply_all_penalties", return_value=fallback_logits) as apply_penalties,
    ):
        assert AscendSampler.apply_penalties(logits, penalty_meta, [[3], [4]]) is fallback_logits
        apply_penalties.assert_called_once()

    greedy = AscendSampler.greedy_sample(logits)
    assert greedy.tolist() == [1, 2]

    probs = torch.tensor([[0.2, 0.8], [0.7, 0.3]], dtype=torch.float32)
    generators = {0: torch.Generator().manual_seed(0)}
    with _cpu_safe_npu_sample():
        partial = random_sample(probs.clone(), generators)
        full = random_sample(
            probs.clone(),
            {0: torch.Generator().manual_seed(1), 1: torch.Generator().manual_seed(2)},
        )
        empty = random_sample(probs.clone(), {})
    assert partial.shape == full.shape == empty.shape == (2,)


def test_topk_topp_forward_and_apply_helpers():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
    k = torch.tensor([1, 4])
    p = torch.tensor([0.9, 1.0])
    sampler = AscendTopKTopPSampler(logprobs_mode="raw_logprobs")

    with (
        patch("vllm_ascend.sample.sampler.envs.VLLM_BATCH_INVARIANT", True),
        patch.object(TopKTopPSampler, "forward_native", return_value=("fallback", None)) as native,
    ):
        assert sampler.forward_native(logits, {}, k, p) == ("fallback", None)
        native.assert_called_once()

    def identity_apply(values, _k, _p):
        return values

    sampler.apply_top_k_top_p = identity_apply
    with _cpu_safe_npu_sample():
        for mode in ("processed_logits", "processed_logprobs", "raw_logprobs"):
            sampler.logprobs_mode = mode
            tokens, processed = sampler.forward_native(logits, {}, k, p)
            assert tokens.shape == (2,)
            if mode == "raw_logprobs":
                assert processed is None
            else:
                assert processed.shape == logits.shape

    unchanged = _apply_top_k_top_p_pytorch(logits.clone(), None, None)
    assert unchanged.shape == logits.shape
    filtered = _apply_top_k_top_p_pytorch(logits.clone(), k, p)
    assert filtered.shape == logits.shape
    assert torch.isfinite(filtered).any()
    top_k_only = _apply_top_k_top_p_pytorch(logits.clone(), torch.tensor([1, 1]), None)
    assert top_k_only.shape == logits.shape


def test_seeded_positions_use_mrv2_sampler_and_preserve_unseeded_rows():
    sampler = AscendTopKTopPSampler(logprobs_mode="processed_logits")
    sampler.seeded_positions = torch.tensor([31, 63, 511])
    logits = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    top_p = torch.tensor([0.7, 1.0, 0.9])
    generators = {2: torch.Generator().manual_seed(-1), 0: torch.Generator().manual_seed(17)}

    with (
        patch("vllm_ascend.sample.sampler.PIN_MEMORY", False),
        patch("vllm_ascend.sample.sampler.envs.VLLM_BATCH_INVARIANT", False),
        patch(
            "vllm_ascend.sample.sampler.apply_mrv2_top_k_top_p", side_effect=lambda logits, k, p: logits + 10
        ) as mask,
        patch("vllm_ascend.sample.sampler.categorical_sample", return_value=torch.tensor([1, 0])) as seeded,
        patch("vllm_ascend.sample.sampler.random_sample", return_value=torch.tensor([1, 1, 0])) as unseeded,
    ):
        sampled, processed = sampler.forward_native(logits, generators, None, top_p)

    assert sampled.tolist() == [0, 1, 1]
    assert processed[:, 1].tolist() == [12.0, 4.0, 16.0]
    torch.testing.assert_close(mask.call_args.args[2], top_p[[2, 0]])
    _, mapping, _, seeds, positions = seeded.call_args.args
    assert mapping.tolist() == [0, 1]
    assert seeds.tolist() == [-1, 17]
    assert positions.tolist() == [511, 31]
    assert unseeded.call_args.args[1] == {}


def test_fully_seeded_batch_restores_row_order_without_drawing_unseeded_tokens():
    sampler = AscendTopKTopPSampler(logprobs_mode="processed_logits")
    sampler.seeded_positions = torch.tensor([17, 63])
    logits = torch.tensor([[2.0, 1.0], [6.0, 7.0]])
    top_k = torch.tensor([1, 2])
    generators = {1: torch.Generator().manual_seed(-1), 0: torch.Generator().manual_seed(9)}

    with (
        patch("vllm_ascend.sample.sampler.PIN_MEMORY", False),
        patch("vllm_ascend.sample.sampler.envs.VLLM_BATCH_INVARIANT", False),
        patch("vllm_ascend.sample.sampler.apply_mrv2_top_k_top_p", side_effect=lambda x, k, p: x + k[:, None]),
        patch("vllm_ascend.sample.sampler.categorical_sample", return_value=torch.tensor([1, 0])) as draw,
        patch("vllm_ascend.sample.sampler.random_sample") as unseeded,
    ):
        sampled, processed = sampler.forward_native(logits, generators, top_k, None)

    assert sampled.tolist() == [0, 1]
    assert processed.tolist() == [[3.0, 2.0], [8.0, 9.0]]
    assert draw.call_args.args[3].tolist() == [-1, 9]
    assert draw.call_args.args[4].tolist() == [63, 17]
    unseeded.assert_not_called()


def test_seeded_positions_are_cleared_when_sampling_raises():
    sampler = AscendSampler()
    positions = torch.tensor([11])

    def fail_during_sample(*_args):
        assert sampler.topk_topp_sampler.seeded_positions is positions
        raise ValueError("invalid sampling input")

    with (
        patch.object(sampler, "forward", side_effect=fail_during_sample),
        pytest.raises(ValueError, match="invalid sampling input"),
    ):
        sampler.sample_with_positions(torch.zeros(1, 8), MagicMock(), positions)

    assert sampler.topk_topp_sampler.seeded_positions is None
