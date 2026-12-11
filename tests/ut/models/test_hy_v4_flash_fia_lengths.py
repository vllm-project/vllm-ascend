# SPDX-License-Identifier: Apache-2.0
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from vllm_ascend.models.hy_v4_flash.attention_metadata import FIALengthProvider


def metadata(lengths, queries=6):
    return SimpleNamespace(
        seq_lens=tuple(lengths), query_start_loc=tuple(range(0, (len(lengths) + 1) * queries, queries))
    )


@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("seq_len", [6, 127, 128, 129, 2044, 2048, 2049, 2050, 2054, 131072])
def test_lengths_match_candidate_sets(seq_len, window):
    provider = FIALengthProvider("attn", 0, 6, 2048, window)
    expected = []
    selected: Sequence[int]
    for visible in range(seq_len - 6, seq_len):
        if window is not None:
            selected = range(max(0, visible - window + 1), visible + 1)
        elif visible // 4 > 511:
            selected = list(range(511 * 4)) + list(range(visible // 4 * 4, visible + 1))
        else:
            selected = range(visible + 1)
        expected.append(len(selected))
    assert provider.resolve(metadata([seq_len]))["actual_seq_kvlen"] == expected


def test_replay_lengths_follow_current_requests_and_padding():
    provider = FIALengthProvider("attn", 0, 18, 2048, None, graph_queries=6)
    captured = provider.resolve({"attn": metadata([2054, 2054, 2054])})
    replay = provider.resolve({"attn": metadata([2055, 6])})
    assert captured != replay
    assert replay["actual_seq_kvlen"] == [2046, 2047, 2048, 2045, 2046, 2047, 1, 2, 3, 4, 5, 6] + [1] * 6


def test_request_slice_and_provider_identity():
    a = FIALengthProvider("attn", 6, 6, 128, 128)
    b = FIALengthProvider("attn", 6, 6, 128, 128)
    assert a != b  # Repeated layer invocations each register one task/provider.
    assert a.resolve(metadata([1000, 6]))["actual_seq_kvlen"] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("window", [None, 128])
def test_ragged_slice_skips_empty_requests_and_preserves_trailing_padding(window):
    batch = SimpleNamespace(query_start_loc=(0, 0, 2, 2, 3), seq_lens=(0, 12, 0, 27))
    provider = FIALengthProvider("layer", 1, 4, 2048, window)
    assert provider.resolve({"layer": batch})["actual_seq_kvlen"] == [12, 27, 1, 1]
    empty = SimpleNamespace(query_start_loc=(0,), seq_lens=())
    assert provider.resolve(empty)["actual_seq_kvlen"] == [1] * 4
