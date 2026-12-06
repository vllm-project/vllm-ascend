# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the DP ``skip_drafts`` agreement.

Upstream vLLM agrees on ``skip_drafts`` across the DP group inside
``sync_cudagraph_and_dp_padding``: the flag travels in the same tensor that
carries the padding metadata, and the all-reduce over that tensor turns a
per-rank value into a group-wide one. vLLM Ascend skips that all-reduce on
the MC2 paths (``skip_dp_coordination()``), so every rank keeps its own value
and two DP ranks can disagree.

The disagreement is fatal for speculative decoding: the rank that finished its
last decode step reports ``skip_drafts=True`` and skips the ``K - 1`` drafter
passes, while a peer that is still decoding runs all ``K`` of them. Every
drafter pass enqueues one EP/MC2 collective per drafter layer on a group that
spans the DP ranks, so the ranks leave a different number of collectives
behind and the engine deadlocks at the next synchronization point.

The DP dispatch wrapper agrees the vote over the DP group instead, which keeps
upstream's rule: the group skips the drafter only when every rank can skip it.
A drafter without expert layers keeps its rank-local K=0 fast path.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_ascend.patch.worker import patch_model_runner


class _FakeCudaGraphManager:
    """Stands in for the upstream ``CudaGraphManager``."""

    def __init__(self, vllm_config: Any) -> None:
        self.vllm_config = vllm_config


class _FakeDPGroup:
    """Stands in for the DP group coordinator.

    ``cpu_all_reduce_`` sums the votes of every rank in the group, so the fake
    needs the group-wide total rather than the local vote.
    """

    def __init__(self, world_size: int, total_votes: int) -> None:
        self.world_size = world_size
        self.total_votes = total_votes
        self.calls = 0

    def cpu_all_reduce_(self, tensor: Any) -> Any:
        self.calls += 1
        tensor[0] = self.total_votes
        return tensor


def _fake_vllm_config(
    *,
    method: str = "mtp",
    num_speculative_tokens: int = 3,
    draft_model_config: Any = None,
) -> Any:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pcp_shard_decode_requests=False,
            prefill_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode="full"),
        speculative_config=SimpleNamespace(
            method=method,
            num_speculative_tokens=num_speculative_tokens,
            draft_model_config=draft_model_config,
        ),
    )


@pytest.fixture
def forwarded(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture what the wrapper hands to the upstream dispatch."""
    calls: list[dict[str, Any]] = []

    def fake_upstream(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return "batch_desc", None

    monkeypatch.setattr(patch_model_runner, "_dispatch_cg_and_sync_dp", fake_upstream)
    return calls


def _skip_dp_sync(monkeypatch: pytest.MonkeyPatch, value: bool) -> None:
    monkeypatch.setattr(patch_model_runner, "should_skip_dp_coordination", lambda: value)


def _expert_drafter(monkeypatch: pytest.MonkeyPatch, value: bool) -> None:
    monkeypatch.setattr(patch_model_runner, "_drafter_needs_matching_collectives", lambda _cfg: value)


def test_skip_drafts_is_agreed_across_the_dp_group(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """A drafter with cross-rank collectives must not keep a rank-local flag."""
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, True)
    dp_group = _FakeDPGroup(world_size=2, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=2,
        dp_rank=0,
        allow_skip_drafts=True,
    )

    # One rank votes to skip, the other does not: the group runs the drafter.
    assert dp_group.calls == 1
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is False


def test_the_skip_optimization_survives_when_every_rank_can_skip(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """All ranks vote to skip: the group skips the drafter, as upstream does."""
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, True)
    dp_group = _FakeDPGroup(world_size=2, total_votes=2)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=2,
        dp_rank=0,
        allow_skip_drafts=True,
    )

    assert dp_group.calls == 1
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is True


def test_skip_drafts_is_kept_when_the_dp_sync_is_not_skipped(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """With the all-reduce in place, upstream agrees on the flag by itself."""
    _skip_dp_sync(monkeypatch, False)
    _expert_drafter(monkeypatch, True)
    dp_group = _FakeDPGroup(world_size=2, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=2,
        dp_rank=0,
        allow_skip_drafts=True,
    )

    assert dp_group.calls == 0
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is True


def test_skip_drafts_is_kept_for_a_drafter_without_expert_layers(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """A drafter that runs no expert layer keeps the rank-local K=0 fast path."""
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, False)
    dp_group = _FakeDPGroup(world_size=2, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=2,
        dp_rank=0,
        allow_skip_drafts=True,
    )

    assert dp_group.calls == 0
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is True


def test_no_vote_is_taken_without_other_dp_ranks(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """A single DP rank has nobody to agree with."""
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, True)
    dp_group = _FakeDPGroup(world_size=1, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        allow_skip_drafts=True,
    )

    assert dp_group.calls == 0
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is True


def test_no_vote_is_taken_when_the_agreement_is_reused(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """A dispatch that reuses an agreement already carries the group decision."""
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, True)
    dp_group = _FakeDPGroup(world_size=2, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    patch_model_runner.dispatch_cg_and_sync_dp(
        _FakeCudaGraphManager(_fake_vllm_config()),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=None,
        dp_size=2,
        dp_rank=0,
        allow_skip_drafts=True,
        dp_sync_state=object(),
    )

    assert dp_group.calls == 0
    assert forwarded[0]["kwargs"]["allow_skip_drafts"] is True


def test_every_dp_rank_agrees_on_running_the_drafter(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: list[dict[str, Any]],
) -> None:
    """The reported deadlock: one rank skips the drafter, the peer does not.

    Rank 0 finished its last decode step (``skip_drafts=True``) while rank 1
    is still decoding (``skip_drafts=False``). Without the fix the ranks run a
    different number of drafter passes and leave unmatched EP/MC2 collectives
    behind; with it, both ranks run the drafter.
    """
    _skip_dp_sync(monkeypatch, True)
    _expert_drafter(monkeypatch, True)

    # What the wrapper hands over per rank, with the rank-local values of the
    # reported scenario. The group total is one vote out of two ranks.
    per_rank_allow = [True, False]
    dp_group = _FakeDPGroup(world_size=2, total_votes=1)
    monkeypatch.setattr(patch_model_runner, "get_dp_group", lambda: dp_group)

    for allow in per_rank_allow:
        patch_model_runner.dispatch_cg_and_sync_dp(
            _FakeCudaGraphManager(_fake_vllm_config()),
            num_reqs=1,
            num_tokens=8,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=allow,
        )

    forwarded_values = [call["kwargs"]["allow_skip_drafts"] for call in forwarded]
    assert forwarded_values == [False, False]

    # Every rank now runs the drafter, so the number of drafter passes (and
    # with it the number of EP/MC2 collectives) is the same on both ranks.
    assert len(set(forwarded_values)) == 1


@pytest.mark.parametrize(
    ("method", "num_speculative_tokens", "draft_model_config", "target_is_moe", "expected"),
    [
        # MTP runs the target's modules, so it inherits the target's expert
        # collectives.
        ("mtp", 3, None, True, True),
        ("mtp", 3, None, False, False),
        # A dense EAGLE3 draft model dispatches no experts.
        ("eagle3", 3, object(), False, False),
        ("eagle3", 3, object(), True, True),
        # The host-side ngram proposer has no drafter forward at all.
        ("ngram", 3, None, True, False),
        # No speculative decoding: nothing can mismatch.
        ("mtp", 0, None, True, False),
    ],
)
def test_drafter_needs_matching_collectives(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    num_speculative_tokens: int,
    draft_model_config: Any,
    target_is_moe: bool,
    expected: bool,
) -> None:
    """Only a drafter that dispatches experts needs matching pass counts."""
    monkeypatch.setattr(patch_model_runner, "is_moe_model", lambda _cfg: target_is_moe)
    monkeypatch.setattr(patch_model_runner, "is_drafter_moe_model", lambda _cfg: target_is_moe)

    config = _fake_vllm_config(
        method=method,
        num_speculative_tokens=num_speculative_tokens,
        draft_model_config=draft_model_config,
    )

    assert patch_model_runner._drafter_needs_matching_collectives(config) is expected


def test_no_speculative_config_means_no_matching_needed() -> None:
    """Without speculative decoding there is no drafter to mismatch."""
    config = _fake_vllm_config()
    config.speculative_config = None

    assert patch_model_runner._drafter_needs_matching_collectives(config) is False
