# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 suffix finalize NPU tests adapted from vLLM #60339."""

import numpy as np
import pytest

from .suffix_test_utils import (
    _finish,
    _local_draft,
    _make,
    _propose,
    _set,
)


@pytest.mark.parametrize("vocab", [4, 16, 1000])
def test_local_matches_reference(vocab):
    k, depth, max_reqs, max_len = 6, 8, 8, 300
    rng = np.random.default_rng(vocab)
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0)
    for _ in range(4):
        hists = []
        for s in range(max_reqs):
            plen, olen = int(rng.integers(1, 60)), int(rng.integers(1, 200))
            toks = rng.integers(0, vocab, plen + olen)
            _set(rs, s, toks[:plen], toks[plen:])
            hists.append(toks)
        drafts, num_valid = _propose(spec, rs, list(range(max_reqs)))
        for s, hist in enumerate(hists):
            ref = _local_draft(hist, k, depth)
            assert num_valid[s] == len(ref)
            assert drafts[s, : len(ref)].tolist() == ref
            # Filler slots carry the last sampled token.
            assert (drafts[s, len(ref) :] == hist[-1]).all()


@pytest.mark.parametrize(
    "local_prefix,expected",
    [([4], [70, 71, 72]), ([1, 2, 3, 4], [99, 98, 97])],
    ids=["longer-corpus", "equal-length-prefers-local"],
)
def test_corpus_match_must_be_longer_to_win(local_prefix, expected):
    k, depth, max_reqs, max_len = 3, 8, 2, 128
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=1024)
    _set(rs, 0, [], [1, 2, 3, 4, 70, 71, 72])
    _finish(spec, rs, {"done": 0})
    _set(rs, 1, local_prefix + [99, 98, 97], [1, 2, 3, 4])
    drafts, num_valid = _propose(spec, rs, [1])
    assert num_valid[0] == 3
    assert drafts[0].tolist() == expected


def test_no_draft_without_sampled_token():
    k, depth, max_reqs, max_len = 3, 8, 2, 64
    spec, rs = _make(k, depth, max_reqs, max_len, corpus_tokens=0)
    _set(rs, 0, [], [1, 2, 3, 1, 2])
    # A partial prefill samples no token and must not draft.
    drafts, num_valid = _propose(spec, rs, [0], num_sampled=[0])
    assert num_valid[0] == 0
    drafts, num_valid = _propose(spec, rs, [0])
    assert drafts[0].tolist() == [3, 1, 2]


@pytest.mark.parametrize("length", [1, 2, 3])
def test_short_history_does_not_match_clamped_addresses(length):
    spec, rs = _make(3, 24, 4, 128, corpus_tokens=1024)
    _set(rs, 0, [], [5, 6, 7, 8])
    _finish(spec, rs, {"done": 0})
    history = [5, 6, 7][:length]
    _set(rs, 3, [], history)
    drafts, valid = _propose(spec, rs, [3])
    expected = [] if length == 1 else [7, 8] if length == 2 else [8]
    assert valid.tolist() == [len(expected)]
    assert drafts[0].tolist() == expected + [history[-1]] * (3 - len(expected))


@pytest.mark.parametrize("max_len,k", [(32, 1), (257, 3), (8192, 8)])
def test_sparse_slots_at_context_limit(max_len, k):
    spec, rs = _make(k, 24, 8, max_len, corpus_tokens=0)
    history = list(range(100, 100 + max_len))
    history[4:8] = [1, 2, 3, 4]
    history[-4:] = [1, 2, 3, 4]
    _set(rs, 6, [], history)
    _set(rs, 1, [], [7])
    drafts, valid = _propose(spec, rs, [6, 1])
    assert drafts[0].tolist() == _local_draft(history, k, 24)
    assert valid.tolist() == [k, 0]
    assert drafts[1].tolist() == [7] * k


@pytest.mark.parametrize(
    "k,depth,max_len,corpus_enabled,adaptive",
    [
        (1, 1, 300, False, False),
        # A5 regression: corpus voting with K=1 needs an internal width of two.
        (1, 2, 300, True, False),
        (1, 2, 300, True, True),
        (3, 8, 300, False, True),
        (8, 24, 2048, True, True),
    ],
)
def test_kernel_feature_combinations(k, depth, max_len, corpus_enabled, adaptive):
    """Compile each feature path and check local, corpus and fallback outputs."""
    spec, rs = _make(k, depth, 8, max_len, 4096 if corpus_enabled else 0, adaptive=adaptive)
    key = list(range(100, 100 + depth))
    continuation = list(range(300, 300 + k))
    if corpus_enabled:
        _set(rs, 7, [], key + continuation)
        _finish(spec, rs, {"done": 7})

    # Three sparse slots exercise padded request reductions; histories use
    # both partial and full scan blocks, and K=3 requires padded draft lanes.
    local = list(range(1000, 1000 + max_len - 2 * depth - 1)) + key + [700] + key
    corpus_query = list(range(5000, 5000 + max_len - depth)) + key
    histories = [local, corpus_query, [991]]
    slots = [6, 1, 4]
    for slot, history in zip(slots, histories):
        _set(rs, slot, [], history)
    expected = [_local_draft(local, k, depth), continuation if corpus_enabled and depth >= 2 else [], []]
    drafts, valid = _propose(spec, rs, slots)
    for batch_idx, (history, reference) in enumerate(zip(histories, expected)):
        assert valid[batch_idx] == len(reference)
        assert drafts[batch_idx].tolist() == reference + [history[-1]] * (k - len(reference))
        if adaptive:
            confidence = spec.draft_token_confidence_probs[batch_idx].tolist()
            assert confidence == pytest.approx([0.5] * len(reference) + [0.0] * (k - len(reference)))
