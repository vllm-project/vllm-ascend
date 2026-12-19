# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import namedtuple
from typing import NamedTuple

import numpy as np
import pytest

from vllm_ascend.worker.v2.utils import prepare_attention_batch_req_state, prepare_cp_batch_req_state


class BatchReqState(NamedTuple):
    req_ids: list[str]
    num_scheduled_tokens: np.ndarray
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None
    idx_mapping_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    is_prefilling_np: np.ndarray
    has_prefill: bool
    max_seq_len_np: np.ndarray | None
    prefill_runs_as_decode_np: np.ndarray | None
    decode_graph_eligible: bool


def _batch(prompt_lens, computed, prompt_tokens, draft_tokens=None, override=None, graph_eligible=False):
    prompt_lens = np.asarray(prompt_lens, dtype=np.int32)
    computed = np.asarray(computed, dtype=np.int32)
    counts = np.asarray(prompt_tokens, dtype=np.int32)
    drafts = None if draft_tokens is None else np.asarray(draft_tokens, dtype=np.int32)
    if drafts is not None:
        counts = counts + drafts
    phases = computed < prompt_lens
    return BatchReqState(
        req_ids=[f"req-{i}" for i in range(len(counts))],
        num_scheduled_tokens=counts,
        num_tokens=int(counts.sum()),
        num_draft_tokens_np=drafts,
        idx_mapping_np=np.arange(len(counts), dtype=np.intp) + 10,
        prefill_len_np=prompt_lens,
        num_computed_prefill_tokens_np=computed,
        is_prefilling_np=phases,
        has_prefill=bool(phases.any()),
        max_seq_len_np=np.arange(len(counts), dtype=np.int32) + 1000,
        prefill_runs_as_decode_np=None if override is None else np.asarray(override, dtype=np.bool_),
        decode_graph_eligible=graph_eligible,
    )


@pytest.mark.parametrize("draft_count", [0, 3, 5])
def test_cp_routes_only_eligible_single_prompt_tokens(draft_count):
    batch = _batch(
        [1, 4097, 1024, 32, 4098, 2, 128],
        [0, 4096, 128, 0, 4096, 0, 128],
        [1, 1, 1, 1, 2, 2, 1],
        [draft_count] * 7 if draft_count else None,
    )
    phases = batch.is_prefilling_np.copy()
    scheduled = batch.num_scheduled_tokens.copy()
    classified = prepare_cp_batch_req_state(batch)

    np.testing.assert_array_equal(classified.prefill_runs_as_decode_np, [True, True, True, False, False, False, False])
    np.testing.assert_array_equal(batch.is_prefilling_np, phases)
    np.testing.assert_array_equal(batch.num_scheduled_tokens, scheduled)
    assert batch.prefill_runs_as_decode_np is None
    assert classified.has_prefill
    assert not classified.decode_graph_eligible
    assert classified.num_tokens == batch.num_tokens


def test_cp_merges_existing_execution_overrides_without_mutating_them():
    batch = _batch([32, 1, 128], [0, 0, 128], [1, 1, 1], override=[True, False, False])
    classified = prepare_cp_batch_req_state(batch)

    np.testing.assert_array_equal(classified.prefill_runs_as_decode_np, [True, True, False])
    np.testing.assert_array_equal(batch.prefill_runs_as_decode_np, [True, False, False])
    np.testing.assert_array_equal(classified.is_prefilling_np, [True, True, False])
    assert classified.decode_graph_eligible
    assert prepare_cp_batch_req_state(classified) is classified


@pytest.mark.parametrize("graph_eligible", [False, True])
def test_existing_override_keeps_upstream_graph_restriction(graph_eligible):
    # All eligible rows were already classified upstream. A second pass must
    # preserve an independent graph restriction instead of enabling replay.
    batch = _batch([1, 128], [0, 128], [1, 1], override=[True, False], graph_eligible=graph_eligible)

    assert prepare_cp_batch_req_state(batch) is batch
    assert batch.decode_graph_eligible is graph_eligible


@pytest.mark.parametrize(
    "batch",
    [
        None,
        _batch([], [], []),
        _batch([128], [128], [1], graph_eligible=True),
        _batch([32], [0], [1]),
        _batch([2], [0], [2]),
    ],
    ids=["dummy", "empty", "decode", "first-chunk", "multi-token-prompt"],
)
def test_cp_preserves_batches_without_new_execution_overrides(batch):
    assert prepare_cp_batch_req_state(batch) is batch


def test_phase_order_preserves_request_array_alignment_and_lifecycle():
    original = _batch([32, 4097, 128, 1], [0, 4096, 128, 0], [3, 1, 1, 1], [0, 3, 3, 0])
    classified = prepare_cp_batch_req_state(original)
    ordered, uniform = prepare_attention_batch_req_state(classified, 4)
    order = np.array([1, 2, 3, 0])

    assert ordered.req_ids == ["req-1", "req-2", "req-3", "req-0"]
    for field in (
        "num_scheduled_tokens",
        "idx_mapping_np",
        "prefill_len_np",
        "num_computed_prefill_tokens_np",
        "is_prefilling_np",
        "num_draft_tokens_np",
        "prefill_runs_as_decode_np",
        "max_seq_len_np",
    ):
        np.testing.assert_array_equal(getattr(ordered, field), getattr(classified, field)[order])
    np.testing.assert_array_equal(original.is_prefilling_np, [True, True, False, True])
    assert original.req_ids == ["req-0", "req-1", "req-2", "req-3"]
    assert original.prefill_runs_as_decode_np is None
    assert ordered.num_tokens == original.num_tokens
    assert ordered.has_prefill
    assert not ordered.decode_graph_eligible
    assert uniform is None


@pytest.mark.parametrize("optional_values", [False, True])
def test_phase_order_accepts_missing_or_none_release_fields(optional_values):
    batch = _batch([32, 128], [0, 128], [3, 1])
    if optional_values:
        batch = batch._replace(max_seq_len_np=None)
    else:
        LegacyBatchReqState = namedtuple(
            "LegacyBatchReqState",
            [
                "req_ids",
                "num_scheduled_tokens",
                "num_tokens",
                "idx_mapping_np",
                "prefill_len_np",
                "num_computed_prefill_tokens_np",
                "is_prefilling_np",
                "has_prefill",
            ],
        )
        batch = LegacyBatchReqState._make(getattr(batch, field) for field in LegacyBatchReqState._fields)

    ordered, uniform = prepare_attention_batch_req_state(batch, 1)

    assert ordered.req_ids == ["req-1", "req-0"]
    np.testing.assert_array_equal(ordered.num_scheduled_tokens, [1, 3])
    assert uniform is None
    if optional_values:
        assert ordered.num_draft_tokens_np is None
        assert ordered.prefill_runs_as_decode_np is None
        assert ordered.max_seq_len_np is None


@pytest.mark.parametrize(
    "batch,upstream_uniform,expected_uniform",
    [
        (_batch([128, 64], [128, 64], [4, 4], graph_eligible=True), 4, 4),
        (_batch([128, 64], [128, 64], [4, 4], graph_eligible=False), 4, None),
        (_batch([128, 32], [128, 0], [1, 3]), 1, None),
        (_batch([32, 64], [0, 0], [3, 5]), None, None),
        (_batch([], [], [], graph_eligible=True), None, None),
        (_batch([1, 128], [0, 128], [1, 1], override=[True, False], graph_eligible=True), 1, 1),
    ],
    ids=["decode", "restricted-decode", "mixed", "prefill", "empty", "effective-decode"],
)
def test_ordered_batches_keep_original_object_and_arrays(batch, upstream_uniform, expected_uniform):
    ordered, uniform = prepare_attention_batch_req_state(batch, upstream_uniform)

    assert ordered is batch
    assert uniform == expected_uniform


def test_real_prefill_disables_graph_replay_even_when_already_ordered():
    batch = _batch([128, 32], [128, 0], [1, 1], graph_eligible=True)
    ordered, uniform = prepare_attention_batch_req_state(batch, 1)

    assert ordered.req_ids is batch.req_ids
    assert ordered.num_scheduled_tokens is batch.num_scheduled_tokens
    assert not ordered.decode_graph_eligible
    assert uniform is None
    assert batch.decode_graph_eligible
