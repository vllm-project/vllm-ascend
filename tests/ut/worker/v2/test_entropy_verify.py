# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ascend_config import RejectionSamplerConfig
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as utils


@pytest.fixture
def inputs():
    return dict(
        target_logits=torch.zeros(2, 3),
        draft_logits_cache=None,
        draft_sampled=torch.zeros(2, dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        pos=torch.arange(2, dtype=torch.int32),
        idx_mapping=torch.zeros(1, dtype=torch.int32),
        expanded_idx_mapping=torch.zeros(2, dtype=torch.int32),
        expanded_local_pos=torch.arange(2, dtype=torch.int32),
        temperature=torch.ones(1),
        seed=torch.zeros(1, dtype=torch.int64),
        num_speculative_steps=1,
    )


def test_dice_ragged_prefixes():
    # Full match, second-token mismatch, placeholder, bonus only.
    target = torch.tensor([7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 42])
    draft = torch.tensor([-1, 7, 8, 9, 10, -1, 1, 0, 3, -1, -1, 6, -1])
    cu = torch.tensor([0, 5, 9, 12, 13], dtype=torch.int32)
    tokens, counts = utils._match_dice_prefix(target, draft, cu, 4)
    assert counts.dtype == torch.int32
    assert counts.tolist() == [5, 2, 1, 1]
    assert tokens.tolist() == [
        [7, 8, 9, 10, 11],
        [1, 2, -1, -1, -1],
        [5, -1, -1, -1, -1],
        [42, -1, -1, -1, -1],
    ]


def test_dice_uses_processed_target_once(monkeypatch, inputs):
    draw = MagicMock(return_value=torch.tensor([2, 1]))
    monkeypatch.setattr(utils, "gumbel_sample", draw)
    inputs["draft_sampled"][1] = 2
    tokens, counts = utils.rejection_sample(
        **inputs, use_dice=True, draft_temperature=torch.tensor([0.5]), use_entropy_verify=False
    )
    draw.assert_called_once_with(
        inputs["target_logits"],
        inputs["expanded_idx_mapping"],
        inputs["temperature"],
        inputs["seed"],
        inputs["pos"],
        apply_temperature=False,
        is_drafting=False,
    )
    assert tokens.tolist() == [[2, 1]]
    assert counts.tolist() == [2]


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_entropy_verify": True},
        {"use_block_verification": True},
        {"synthetic_conditional_rates": torch.ones(1)},
        {"draft_logits_cache": torch.zeros(1, 1, 3)},
    ],
)
def test_dice_rejects_incompatible_verification(inputs, overrides):
    options = {**inputs, "use_entropy_verify": False, **overrides}
    with pytest.raises(ValueError, match="DICE"):
        utils.rejection_sample(**options, use_dice=True)


@pytest.fixture
def launches(monkeypatch):
    """Exercise host dispatch on CPU; numerical kernels have separate NPU tests."""
    # The CPU Triton placeholder does not provide next_power_of_2.
    monkeypatch.setattr(
        utils,
        "triton",
        SimpleNamespace(cdiv=utils.triton.cdiv, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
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


def set_config(monkeypatch, **kwargs):
    config = RejectionSamplerConfig(**kwargs)
    getter = MagicMock(return_value=SimpleNamespace(rejection_sampler_config=config))
    monkeypatch.setattr(utils, "get_ascend_config", getter)
    return getter


def test_worker_config_is_resolved_per_call(monkeypatch, inputs, launches):
    # Reinitializing worker configuration must not reuse the previous thresholds.
    for enabled, threshold, alpha in ((True, 0.6, 0.0), (False, 0.95, 0.4), (True, 0.8, 1.2)):
        getter = set_config(
            monkeypatch, enable_entropy_verify=enabled, posterior_threshold=threshold, posterior_alpha=alpha
        )
        for mock in launches.values():
            mock.reset_mock()
        utils.rejection_sample(**inputs)
        getter.assert_called_once_with()
        kwargs = launches["_probabilistic_rejection_kernel"].call_args.kwargs
        assert kwargs["USE_ENTROPY_VERIFY"] is enabled
        assert launches["_entropy_partials_kernel"].called is (enabled and alpha > 0)
        if enabled and alpha > 0:
            assert launches["_entropy_partials_kernel"].call_args.args[0] is inputs["target_logits"]
        assert kwargs["POSTERIOR_THRESHOLD"] == (threshold if enabled else 1.0)
        assert kwargs["POSTERIOR_ALPHA"] == (alpha if enabled else 0.0)
        assert launches["resample"].call_args.kwargs["use_block_verification"] is False


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_override_does_not_read_worker_config(monkeypatch, inputs, launches, enabled):
    getter = set_config(monkeypatch, enable_entropy_verify=not enabled)
    utils.rejection_sample(**inputs, use_entropy_verify=enabled, posterior_threshold=0.7, posterior_alpha=0)
    getter.assert_not_called()
    assert launches["_probabilistic_rejection_kernel"].call_args.kwargs["USE_ENTROPY_VERIFY"] is enabled
    kwargs = launches["_probabilistic_rejection_kernel"].call_args.kwargs
    assert kwargs["POSTERIOR_THRESHOLD"] == (0.7 if enabled else 1.0)
    assert kwargs["POSTERIOR_ALPHA"] == 0.0
    launches["_entropy_partials_kernel"].assert_not_called()


@pytest.mark.parametrize("enabled,alpha,synthetic", [(False, 0.4, False), (True, 0.0, False), (True, 0.4, True)])
def test_unused_entropy_skips_allocations(monkeypatch, inputs, launches, enabled, alpha, synthetic):
    set_config(monkeypatch, enable_entropy_verify=enabled, posterior_alpha=alpha)
    empty_like = MagicMock(side_effect=AssertionError("Unexpected entropy allocation"))
    monkeypatch.setattr(utils.torch, "empty_like", empty_like)
    utils.rejection_sample(**inputs, synthetic_conditional_rates=torch.ones(1) if synthetic else None)
    launches["_entropy_partials_kernel"].assert_not_called()
    kwargs = launches["_probabilistic_rejection_kernel"].call_args.kwargs
    assert kwargs["SYNTHETIC_MODE"] is synthetic
    assert kwargs["USE_ENTROPY_VERIFY"] is (enabled and not synthetic)
    assert kwargs["POSTERIOR_ALPHA"] == 0.0


@pytest.mark.parametrize(
    "threshold,alpha", [(0, 0.4), (1.01, 0.4), (0.95, -0.1), (float("nan"), 0.4), (0.95, float("nan"))]
)
def test_invalid_entropy_parameters_fail_before_launch(inputs, launches, threshold, alpha):
    with pytest.raises(ValueError, match="posterior_threshold"):
        utils.rejection_sample(**inputs, use_entropy_verify=True, posterior_threshold=threshold, posterior_alpha=alpha)
    for mock in launches.values():
        mock.assert_not_called()


@pytest.mark.parametrize("skip_masked_vocab_blocks", [False, True])
def test_masked_vocab_hint_preserves_npu_resample(monkeypatch, inputs, launches, skip_masked_vocab_blocks):
    set_config(monkeypatch)
    sampled, num_sampled = utils.rejection_sample(**inputs, skip_masked_vocab_blocks=skip_masked_vocab_blocks)
    launches["_compute_block_stats_kernel"].assert_called_once()
    launches["_probabilistic_rejection_kernel"].assert_called_once()
    launches["resample"].assert_called_once()
    args = launches["resample"].call_args.args
    assert args[0] is sampled
    assert args[1] is num_sampled
    assert args[2] is inputs["target_logits"]


@pytest.mark.parametrize("enabled,alpha", [(False, 0.4), (True, 0.0), (True, 0.4)])
def test_block_verification_with_optional_entropy(monkeypatch, inputs, launches, enabled, alpha):
    set_config(monkeypatch, enable_entropy_verify=enabled, posterior_alpha=alpha)
    utils.rejection_sample(**inputs, use_block_verification=True)
    launches["_compute_cumulative_log_p_kernel"].assert_called_once()
    assert launches["_entropy_partials_kernel"].called is (enabled and alpha > 0)
    kwargs = launches["_probabilistic_rejection_kernel"].call_args.kwargs
    assert kwargs["USE_BLOCK_VERIFICATION"] is True
    assert kwargs["USE_ENTROPY_VERIFY"] is enabled
    assert launches["resample"].call_args.kwargs["use_block_verification"] is True


# Upstream's draft slot name must bind keyword calls. The unpacking
# block and the sharding guard below it split the slot's values into
# four shapes: None, raw tensor, sharded cache, unsharded cache. The
# three tests below cover the last three, in code order. None needs no
# dedicated test: the fixture defaults to it, so every test above
# already runs it.
def test_raw_draft_tensor_flows_to_kernels(inputs, launches):
    draft = torch.zeros(1, 1, 3)
    inputs["draft_logits_cache"] = draft
    utils.rejection_sample(**inputs, use_entropy_verify=False)
    call = launches["_compute_block_stats_kernel"].call_args
    assert call.args[12] is draft
    assert call.args[15 if vllm_version_is("0.35.0") else 16] is None
    assert call.kwargs["HAS_DRAFT_LOGITS"] is True


def test_sharded_draft_logits_cache_rejected_before_launch(inputs, launches):
    inputs["draft_logits_cache"] = SimpleNamespace(values=torch.zeros(1, 1, 3), row_mapping=torch.zeros(1))
    with pytest.raises(NotImplementedError, match="Batch-sharded"):
        utils.rejection_sample(**inputs, use_entropy_verify=False)
    launches["_compute_block_stats_kernel"].assert_not_called()


def test_unsharded_draft_logits_cache_values_flow_to_kernels(inputs, launches):
    draft = torch.zeros(1, 1, 3)
    inputs["draft_logits_cache"] = SimpleNamespace(values=draft, row_mapping=None)
    utils.rejection_sample(**inputs, use_entropy_verify=False)
    call = launches["_compute_block_stats_kernel"].call_args
    assert call.args[12] is draft
    assert call.args[15 if vllm_version_is("0.35.0") else 16] is None


def test_narrower_draft_vocab_launches_match_upstream_lane(inputs, launches):
    inputs["draft_logits_cache"] = torch.zeros(1, 1, 2)
    utils.rejection_sample(**inputs, use_block_verification=True, use_entropy_verify=False)

    for name, draft_width_index in (
        ("_compute_block_stats_kernel", 15),
        ("_compute_cumulative_log_p_kernel", 11),
        ("_compute_local_residual_mass_kernel", 12),
    ):
        launches[name].assert_called_once()
        args = launches[name].call_args.args
        if vllm_version_is("0.35.0"):
            assert args[draft_width_index] is None
        else:
            assert args[draft_width_index] == 2
            assert args[draft_width_index + 1] is None
    stats_args = launches["_compute_block_stats_kernel"].call_args.args
    assert stats_args[-2] == (2 if vllm_version_is("0.35.0") else 3)
