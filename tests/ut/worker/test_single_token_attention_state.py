# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import build_attn_state


@pytest.mark.parametrize(
    "seq_lens,queries,phases,override,expected",
    [
        ([1], [1], [True], [True], AscendAttentionState.DecodeOnly),
        ([4097], [1], [True], [True], AscendAttentionState.DecodeOnly),
        ([1, 129], [1, 1], [True, False], [True, False], AscendAttentionState.DecodeOnly),
        ([1], [1], [True], None, AscendAttentionState.PrefillNoCache),
        ([1], [1], [True], [False], AscendAttentionState.PrefillNoCache),
        ([1, 1], [1, 1], [True, True], [True, False], AscendAttentionState.PrefillNoCache),
        ([4], [4], [True], [True], AscendAttentionState.PrefillNoCache),
        ([4100], [4], [True], [True], AscendAttentionState.ChunkedPrefill),
        ([6], [6], [True], [True], AscendAttentionState.PrefillNoCache),
        ([4102], [6], [True], [True], AscendAttentionState.ChunkedPrefill),
    ],
)
def test_explicit_single_query_phase_selects_decode_state(seq_lens, queries, phases, override, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(runner_type="generate"),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
    )
    scheduled = np.asarray(queries)
    assert (
        build_attn_state(
            config,
            np.asarray(seq_lens),
            len(queries),
            scheduled,
            np.ones(len(queries), dtype=np.int32),
            is_prefilling=np.asarray(phases),
            prefill_runs_as_decode=None if override is None else np.asarray(override),
        )
        is expected
    )


def test_single_query_override_preserves_pooling_attention_state():
    config = SimpleNamespace(model_config=SimpleNamespace(runner_type="pooling"))
    assert (
        build_attn_state(
            config,
            np.asarray([1]),
            1,
            np.asarray([1]),
            np.asarray([1]),
            kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
            is_prefilling=np.asarray([True]),
            prefill_runs_as_decode=np.asarray([True]),
        )
        is AscendAttentionState.PrefillNoCache
    )
