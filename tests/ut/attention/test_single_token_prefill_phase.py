# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_runner import BatchReqState

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.attention.flashmla import split_flashmla_requests
from vllm_ascend.attention.utils import (
    apply_prefill_as_decode_mask,
    has_initial_prefill,
    has_requests_to_run_as_prefill,
    split_decodes_and_prefills,
)
from vllm_ascend.worker.v2.batch_req_state import prepare_attention_batch_req_state, prepare_cp_batch_req_state


def _batch(prompt_lens, computed, prompt_tokens, draft_tokens, override=None):
    prompt_lens = np.asarray(prompt_lens, dtype=np.int32)
    computed = np.asarray(computed, dtype=np.int32)
    counts = np.asarray(prompt_tokens, dtype=np.int32) + draft_tokens
    phases = computed < prompt_lens
    return BatchReqState(
        req_ids=[f"req-{i}" for i in range(len(prompt_lens))],
        num_scheduled_tokens=counts,
        num_tokens=int(counts.sum()),
        num_draft_tokens_np=np.full(len(prompt_lens), draft_tokens, dtype=np.int32) if draft_tokens else None,
        idx_mapping_np=np.arange(len(prompt_lens), dtype=np.intp),
        prefill_len_np=prompt_lens,
        num_computed_prefill_tokens_np=computed,
        is_prefilling_np=phases,
        has_prefill=bool(phases.any()),
        max_seq_len_np=None,
        prefill_runs_as_decode_np=override,
        decode_graph_eligible=not bool(phases.any()),
    )


def _metadata(batch):
    starts = np.concatenate(([0], batch.num_scheduled_tokens.cumsum())).astype(np.int32)
    return SimpleNamespace(
        num_reqs=len(batch.req_ids),
        num_actual_tokens=batch.num_tokens,
        max_query_len=int(batch.num_scheduled_tokens.max()),
        query_start_loc_cpu=torch.from_numpy(starts),
        is_prefilling=torch.from_numpy(
            apply_prefill_as_decode_mask(batch.is_prefilling_np, batch.prefill_runs_as_decode_np)
        ),
    )


def _split(consumer, common, threshold):
    if consumer == "gqa_pcp":
        builder = AscendAttentionMetadataBuilder.__new__(AscendAttentionMetadataBuilder)
        builder.use_pcp = True
        builder.decode_threshold = threshold
        return builder._split_decodes_and_prefills(common)
    if consumer == "flashmla":
        return split_flashmla_requests(common)
    return split_decodes_and_prefills(common, threshold, treat_short_extends_as_decodes=False)


@pytest.mark.parametrize("consumer", ["gqa_pcp", "flashmla", "strict_common"])
@pytest.mark.parametrize("draft_tokens", [0, 3, 5])
@pytest.mark.parametrize(
    "prompt_len,computed,new_tokens,expected_decode,expected_initial",
    [
        pytest.param(1, 0, 1, True, True, id="fresh-single-token"),
        pytest.param(4097, 4096, 1, True, False, id="cached-single-token-tail"),
        pytest.param(1024, 128, 1, True, False, id="cached-single-token-middle-chunk"),
        pytest.param(32, 0, 1, False, True, id="uncached-long-first-chunk"),
        pytest.param(4098, 4096, 2, False, False, id="cached-two-token-tail"),
        pytest.param(2, 0, 2, False, True, id="fresh-two-token-prompt"),
        pytest.param(128, 128, 1, True, False, id="ordinary-decode"),
    ],
)
def test_shared_prompt_phase_reaches_metadata_consumers(
    consumer, draft_tokens, prompt_len, computed, new_tokens, expected_decode, expected_initial
):
    original = _batch([prompt_len], [computed], [new_tokens], draft_tokens)
    original_phase = original.is_prefilling_np.copy()
    classified = prepare_cp_batch_req_state(original)

    assert has_initial_prefill(classified) is expected_initial
    assert has_requests_to_run_as_prefill(classified) is not expected_decode
    np.testing.assert_array_equal(original.is_prefilling_np, original_phase)
    assert original.prefill_runs_as_decode_np is None
    common = _metadata(classified)
    query_len = new_tokens + draft_tokens
    with patch("vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled", return_value=False):
        actual = _split(consumer, common, 1 + draft_tokens)
    expected = (1, 0, query_len, 0) if expected_decode else (0, 1, 0, query_len)
    assert actual == expected


@pytest.mark.parametrize("consumer", ["gqa_pcp", "flashmla", "strict_common"])
@pytest.mark.parametrize("draft_tokens", [0, 3, 5])
def test_shared_phase_keeps_fresh_and_cached_decode_rows_before_real_prefill(consumer, draft_tokens):
    original = _batch([32, 1, 4097, 128], [0, 0, 4096, 128], [1] * 4, draft_tokens)
    classified = prepare_cp_batch_req_state(original)
    ordered, uniform = prepare_attention_batch_req_state(classified, None)

    assert ordered.req_ids == ["req-1", "req-2", "req-3", "req-0"]
    assert ordered.num_computed_prefill_tokens_np.tolist() == [0, 4096, 128, 0]
    assert ordered.prefill_runs_as_decode_np.tolist() == [True, True, False, False]
    assert original.is_prefilling_np.tolist() == [True, True, True, False]
    assert original.prefill_runs_as_decode_np is None
    assert not ordered.decode_graph_eligible
    assert uniform is None
    assert has_initial_prefill(ordered)
    query_len = 1 + draft_tokens
    with patch("vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled", return_value=False):
        assert _split(consumer, _metadata(ordered), query_len) == (3, 1, 3 * query_len, query_len)


def test_shared_classification_retains_an_upstream_execution_override():
    override = np.array([True, False])
    original = _batch([32, 1], [0, 0], [1, 1], 0, override)
    classified = prepare_cp_batch_req_state(original)

    assert classified.prefill_runs_as_decode_np.tolist() == [True, True]
    assert original.prefill_runs_as_decode_np.tolist() == [True, False]
    assert classified.decode_graph_eligible
    assert not has_requests_to_run_as_prefill(classified)
    assert has_initial_prefill(classified)


@pytest.mark.parametrize("cpu_tensor", [False, True])
@pytest.mark.parametrize(
    "phases,computed,expected",
    [
        ([True, True, False], [0, 4096, 0], True),
        ([True, False], [4096, 0], False),
        ([False], [0], False),
        ([], [], False),
    ],
)
def test_initial_prefill_uses_lifecycle_and_computed_context(phases, computed, expected, cpu_tensor):
    phases = np.asarray(phases, dtype=np.bool_)
    computed = np.asarray(computed, dtype=np.int32)
    batch = SimpleNamespace(
        is_prefilling_np=torch.from_numpy(phases) if cpu_tensor else phases,
        num_computed_prefill_tokens_np=torch.from_numpy(computed) if cpu_tensor else computed,
        # Attention routing must not erase the original initial-prefill phase.
        prefill_runs_as_decode_np=np.ones(len(phases), dtype=np.bool_),
    )

    assert has_initial_prefill(batch) is expected
    np.testing.assert_array_equal(batch.is_prefilling_np, phases)
    np.testing.assert_array_equal(batch.num_computed_prefill_tokens_np, computed)
