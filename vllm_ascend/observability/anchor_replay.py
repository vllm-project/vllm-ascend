# SPDX-License-Identifier: Apache-2.0
"""Rebuild speculative branches from the native MRV2 response on Ascend."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReplayBranch:
    """One verification round. All positions are zero-based and include the prompt."""

    anchor: int
    proposal_ids: tuple[int, ...]
    accepted_count: int
    verified_count: int

    @property
    def first_rejected_token_id(self) -> int | None:
        if self.accepted_count < self.verified_count:
            return self.proposal_ids[self.accepted_count]
        return None

    def scoring_input_ids(self, token_ids: Sequence[int]) -> list[int]:
        """Build one teacher-forced branch, excluding the target correction or bonus."""
        if not 0 <= self.anchor < len(token_ids):
            raise ValueError("Replay anchor is outside the supplied trajectory")
        prefix_len = self.anchor + 1
        accepted = tuple(token_ids[prefix_len : prefix_len + self.accepted_count])
        # A final stop or length limit may have truncated the committed prefix.
        if accepted != self.proposal_ids[: len(accepted)]:
            raise ValueError("Accepted draft tokens disagree with the supplied trajectory")
        return [*token_ids[:prefix_len], *self.proposal_ids]


def iter_anchor_replay(metrics: Mapping) -> Iterator[ReplayBranch]:
    """Read metrics.speculative_decoding or CompletionOutput.spec_decode_metrics.to_dict()."""
    steps = metrics["num_spec_steps"]
    if not steps:
        return
    if metrics.get("per_step_draft_token_ids") is None:
        raise ValueError("Enable --per-request-spec-decode-metrics replay on the engine")
    rows = (
        metrics["per_step_anchor"],
        metrics["per_step_draft_token_ids"],
        metrics["per_step_drafted"],
        metrics["per_step_accepted"],
        metrics["per_step_verified"],
    )
    if any(row is None or len(row) != steps for row in rows):
        raise ValueError("Incomplete anchor replay metadata")
    previous = -1
    for anchor, ids, drafted, accepted, verified in zip(*rows, strict=True):
        if not (anchor > previous and 0 <= accepted <= verified <= drafted == len(ids)) or any(i < 0 for i in ids):
            raise ValueError("Invalid anchor replay metadata")
        previous = anchor
        if drafted:
            yield ReplayBranch(anchor, tuple(ids), accepted, verified)
