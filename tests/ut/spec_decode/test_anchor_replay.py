# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm_ascend.observability.anchor_replay import iter_anchor_replay


def test_replay_keeps_rejected_and_unverified_tokens_out_of_the_next_prefix():
    metrics = {
        "num_spec_steps": 3,
        "per_step_anchor": [1, 3, 4],
        "per_step_draft_token_ids": [[1, 2, 3], [4], [5, 6, 7]],
        "per_step_drafted": [3, 1, 3],
        "per_step_verified": [2, 1, 2],
        "per_step_accepted": [1, 0, 2],
    }
    trajectory = [90, 91, 1, 9, 8, 5, 6, 10]
    branches = list(iter_anchor_replay(metrics))
    assert [b.first_rejected_token_id for b in branches] == [2, 4, None]
    assert [b.scoring_input_ids(trajectory) for b in branches] == [
        [90, 91, 1, 2, 3],
        [90, 91, 1, 9, 4],
        [90, 91, 1, 9, 8, 5, 6, 7],
    ]
    with pytest.raises(ValueError, match="disagree"):
        branches[0].scoring_input_ids([90, 91, 77])
    metrics["per_step_verified"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        list(iter_anchor_replay(metrics))


def test_empty_result_and_missing_proposals_are_distinct():
    assert list(iter_anchor_replay({"num_spec_steps": 0})) == []
    with pytest.raises(ValueError, match="--per-request-spec-decode-metrics replay"):
        list(iter_anchor_replay({"num_spec_steps": 1}))
