# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for sharded draft-logits validation, stale masking, and resample guards."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import resample as resample_module
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as utils


@pytest.fixture
def base_inputs():
    return dict(
        target_logits=torch.zeros(4, 8),
        draft_sampled=torch.tensor([99, 2, 99, 6], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32),
        pos=torch.arange(4, dtype=torch.int32),
        idx_mapping=torch.tensor([0, 2], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0, 2, 2], dtype=torch.int32),
        expanded_local_pos=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
        temperature=torch.ones(4),
        seed=torch.zeros(4, dtype=torch.int64),
        num_speculative_steps=1,
        use_entropy_verify=False,
    )


@pytest.fixture
def launches(monkeypatch):
    monkeypatch.setattr(
        utils,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    )
    mocks = {}
    for name in (
        "_compute_block_stats_kernel",
        "_entropy_partials_kernel",
        "_compute_cumulative_log_p_kernel",
        "_compute_local_residual_mass_kernel",
        "_probabilistic_rejection_kernel",
    ):
        kernel = MagicMock()
        monkeypatch.setattr(utils, name, kernel)
        mocks[name] = kernel.__getitem__.return_value
    mocks["resample"] = MagicMock()
    monkeypatch.setattr(utils, "resample", mocks["resample"])
    return mocks


@pytest.mark.parametrize(
    "bad_mapping,match",
    [
        (torch.zeros((4, 1), dtype=torch.int32), "must be 1D"),
        (torch.zeros(4, dtype=torch.float32), "int32 or int64"),
        (torch.arange(8, dtype=torch.int32)[::2], "must be contiguous"),
        (torch.zeros(3, dtype=torch.int32), "must cover request slots"),
    ],
)
def test_row_mapping_validation_runs_before_stale_and_stats_kernel(base_inputs, launches, bad_mapping, match):
    stale_called = MagicMock(return_value=torch.zeros(4, dtype=torch.bool))
    cache = SimpleNamespace(
        values=torch.zeros(2, 1, 8),
        row_mapping=bad_mapping,
        stale_drafts=stale_called,
    )

    with pytest.raises(ValueError, match=match):
        utils.rejection_sample(**base_inputs, draft_logits_cache=cache)

    stale_called.assert_not_called()
    for mock in launches.values():
        mock.assert_not_called()


def test_sharded_cache_without_stale_drafts_raises_runtime_error(base_inputs, launches):
    cache = SimpleNamespace(
        values=torch.zeros(2, 1, 8),
        row_mapping=torch.tensor([0, -1, 1, -1], dtype=torch.int32),
    )
    with pytest.raises(RuntimeError, match="stale_drafts"):
        utils.rejection_sample(**base_inputs, draft_logits_cache=cache)
    for mock in launches.values():
        mock.assert_not_called()


def test_sharded_cache_stale_drafts_returning_none_raises_runtime_error(base_inputs, launches):
    class _BrokenCache:
        def __init__(self):
            self.values = torch.zeros(2, 1, 8)
            self.row_mapping = torch.tensor([0, -1, 1, -1], dtype=torch.int32)

        def stale_drafts(self, expanded_idx_mapping, expanded_local_pos):
            return None

    with pytest.raises(RuntimeError, match="returned None"):
        utils.rejection_sample(**base_inputs, draft_logits_cache=_BrokenCache())
    for mock in launches.values():
        mock.assert_not_called()


@pytest.mark.parametrize("arity", [1, 2])
def test_stale_drafts_supports_pre_and_post_pr70479_signatures_and_rebinds_all_four_calls(base_inputs, launches, arity):
    received_args = []

    if arity == 1:

        class _Pre70479Cache:
            def __init__(self):
                self.values = torch.zeros(2, 1, 5)
                self.row_mapping = torch.tensor([0, -1, 1, -1], dtype=torch.int32)

            def stale_drafts(self, input_batch):
                received_args.append((input_batch.expanded_idx_mapping, input_batch.expanded_local_pos))
                # Mark req 0's draft token (index 1) as stale.
                return torch.tensor([False, True, False, False], dtype=torch.bool)

        cache = _Pre70479Cache()
    else:

        class _Post70479Cache:
            def __init__(self):
                self.values = torch.zeros(2, 1, 5)
                self.row_mapping = torch.tensor([0, -1, 1, -1], dtype=torch.int32)

            def stale_drafts(self, expanded_idx_mapping, expanded_local_pos):
                received_args.append((expanded_idx_mapping, expanded_local_pos))
                return torch.tensor([False, True, False, False], dtype=torch.bool)

        cache = _Post70479Cache()

    original_drafts = base_inputs["draft_sampled"].clone()
    utils.rejection_sample(
        **base_inputs,
        draft_logits_cache=cache,
        use_block_verification=True,
    )

    # Caller's draft_sampled tensor must never be mutated in place.
    torch.testing.assert_close(base_inputs["draft_sampled"], original_drafts)
    assert len(received_args) == 1

    # Position 0 and 2 are local_pos == 0 anchors (untouched = 99); position 1 is
    # masked by stale_drafts; position 3 has token 6 >= draft_vocab_size (5).
    expected_verify = torch.tensor([99, -1, 99, -1], dtype=torch.int64)

    cum_drafts = launches["_compute_cumulative_log_p_kernel"].call_args.args[7]
    residual_drafts = launches["_compute_local_residual_mass_kernel"].call_args.args[18]
    reject_drafts = launches["_probabilistic_rejection_kernel"].call_args.args[13]
    resample_drafts = launches["resample"].call_args.args[8]

    for observed in (cum_drafts, residual_drafts, reject_drafts, resample_drafts):
        torch.testing.assert_close(observed, expected_verify)
    assert launches["resample"].call_args.kwargs["draft_logits_row_mapping"] is cache.row_mapping


def test_raw_tensor_narrow_draft_masks_oob_without_stale_and_none_passes_through(base_inputs, launches):
    original_drafts = base_inputs["draft_sampled"].clone()

    # 1. None cache: pass through untouched.
    utils.rejection_sample(**base_inputs, draft_logits_cache=None)
    torch.testing.assert_close(launches["_probabilistic_rejection_kernel"].call_args.args[13], original_drafts)
    torch.testing.assert_close(launches["resample"].call_args.args[8], original_drafts)
    assert launches["resample"].call_args.kwargs["draft_logits_row_mapping"] is None

    # 2. Raw Tensor with narrower vocab (5 < 8): no stale_drafts lookup, still
    # masks local_pos > 0 draft id 6 -> -1 while keeping local_pos == 0 anchors.
    for mock in launches.values():
        mock.reset_mock()
    raw_narrow = torch.zeros(4, 1, 5)
    utils.rejection_sample(**base_inputs, draft_logits_cache=raw_narrow)
    expected = torch.tensor([99, 2, 99, -1], dtype=torch.int64)
    torch.testing.assert_close(base_inputs["draft_sampled"], original_drafts)
    torch.testing.assert_close(launches["_probabilistic_rejection_kernel"].call_args.args[13], expected)
    torch.testing.assert_close(launches["resample"].call_args.args[8], expected)
    assert launches["resample"].call_args.kwargs["draft_logits_row_mapping"] is None


@pytest.mark.parametrize(
    "has_draft_logits,bad_mapping,match",
    [
        (False, torch.zeros(2, dtype=torch.int32), "requires has_draft_logits=True"),
        (True, torch.zeros((2, 1), dtype=torch.int32), "must be 1D"),
        (True, torch.zeros(2, dtype=torch.float32), "int32 or int64"),
        (True, torch.arange(4, dtype=torch.int32)[::2], "must be contiguous"),
        (True, torch.zeros(1, dtype=torch.int32), "must cover request slots"),
    ],
)
def test_resample_validates_draft_logits_row_mapping(has_draft_logits, bad_mapping, match):
    with pytest.raises(ValueError, match=match):
        resample_module.resample(
            sampled=torch.full((1, 2), -1, dtype=torch.int64),
            num_sampled=torch.zeros(1, dtype=torch.int32),
            target_logits=torch.zeros(2, 8),
            target_rejected_logsumexp=torch.zeros(1),
            draft_logits=torch.zeros(1, 1, 8) if has_draft_logits else None,
            draft_rejected_logsumexp=torch.zeros(1),
            cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
            expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
            draft_sampled=torch.tensor([0, 1], dtype=torch.int64),
            temperature=torch.ones(2),
            seed=torch.zeros(2, dtype=torch.int64),
            pos=torch.arange(2, dtype=torch.int32),
            has_draft_logits=has_draft_logits,
            draft_logits_row_mapping=bad_mapping,
        )
