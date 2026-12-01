from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.e2e.common import prefix_cache


@pytest.fixture
def server():
    return SimpleNamespace(url_for=lambda *parts: "http://localhost/" + "/".join(parts))


@pytest.mark.parametrize(
    ("hits", "cold_token", "min_ratio", "expected_error"),
    [
        ([0, 64, 64, 0], 123, 0.0, None),
        ([0, 61, 61, 0], 123, 0.95, None),
        ([0, 60], 123, 0.95, "Expected reuse of 61 to 64 shared prefix tokens, got 60"),
        ([0, 0], 123, 0.0, "Expected reuse"),
        ([0, None], 123, 0.0, "Missing APC token details"),
        ([0, 64, 32], 123, 0.0, "Repeat regressed"),
        ([0, 64, 64, 0], 456, 0.0, "Greedy output changed"),
    ],
)
def test_local_prefix_cache_checks_hits(monkeypatch, server, hits, cold_token, min_ratio, expected_error):
    hit_counts = iter(hits)
    requests = []

    def post(url, *, json, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        requests.append(json)
        cached = next(hit_counts)
        token = cold_token if len(requests) == 4 else 123
        return Mock(
            **{
                "json.return_value": {
                    "choices": [{"token_ids": [token] * json["max_tokens"], "text": "response"}],
                    "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
                }
            }
        )

    monkeypatch.setattr(prefix_cache.requests, "post", post)
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, min_cache_hit_ratio=min_ratio)
        return

    prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, min_cache_hit_ratio=min_ratio)
    primer, warm, repeat, reference = requests
    assert primer["prompt"][:64] == warm["prompt"][:64]
    assert primer["prompt"][64:] != warm["prompt"][64:]
    assert warm["prompt"] == repeat["prompt"] == reference["prompt"]
    assert primer["cache_salt"] == warm["cache_salt"] == repeat["cache_salt"] != reference["cache_salt"]


@pytest.mark.parametrize(
    ("cold_wrong", "warm_wrong", "expected_error"),
    [
        (0, 0, None),
        (1, 1, None),
        (0, 1, "APC warm accuracy lost"),
        (0, 6, "APC accuracy below"),
        (6, 6, "APC accuracy below"),
    ],
)
def test_local_prefix_cache_scores_paired_answers(monkeypatch, server, cold_wrong, warm_wrong, expected_error):
    expected_answers = ("5", "9", "8", "6", "7", "13")
    initial_hits = iter((0, 64, 64, 0))
    accuracy_requests: list[dict[str, Any]] = []
    primer_salt = None

    def post(url, *, json, **kwargs):
        nonlocal primer_salt
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        if json["max_tokens"] == 4:
            index, warm = divmod(len(accuracy_requests), 2)
            wrong_answers = warm_wrong if warm else cold_wrong
            text = "!!!!" if index < wrong_answers else f" {expected_answers[index]}\nNext"
            hits = 64 if warm else 0
            accuracy_requests.append(json)
        else:
            if primer_salt is None:
                primer_salt = json["cache_salt"]
            text = "response"
            hits = next(initial_hits)
        return Mock(
            **{
                "json.return_value": {
                    "choices": [{"token_ids": [123] * json["max_tokens"], "text": text}],
                    "usage": {"prompt_tokens_details": {"cached_tokens": hits}},
                }
            }
        )

    monkeypatch.setattr(prefix_cache.requests, "post", post)
    run_probe = partial(
        prefix_cache.check_local_prefix_cache,
        server,
        "test-model",
        prefix_tokens=64,
        min_cache_hit_ratio=0.95,
        accuracy_min_correct=5,
        accuracy_max_warm_drop=0,
    )
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            run_probe()
        return

    run_probe()
    cold_requests, warm_requests = accuracy_requests[::2], accuracy_requests[1::2]
    assert len(cold_requests) == len(warm_requests) == len(expected_answers)
    assert all(cold["prompt"] == warm["prompt"] for cold, warm in zip(cold_requests, warm_requests))
    assert {warm["cache_salt"] for warm in warm_requests} == {primer_salt}
    cold_salts = {cold["cache_salt"] for cold in cold_requests}
    assert len(cold_salts) == len(cold_requests) and primer_salt not in cold_salts


def test_probe_requires_speculative_acceptance_on_warm_request(monkeypatch, server):
    hits = iter((0, 64))

    def post(url, *, json, headers=None, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        assert headers == {"X-data-parallel-rank": "0"}
        return Mock(
            **{
                "json.return_value": {
                    "choices": [{"token_ids": [123] * json["max_tokens"], "text": "response"}],
                    "usage": {"prompt_tokens_details": {"cached_tokens": next(hits)}},
                }
            }
        )

    metrics = iter(
        (
            "",
            "# TYPE vllm:spec_decode_num_drafts_total counter\nvllm:spec_decode_num_drafts_total 3\n",
        )
    )
    monkeypatch.setattr(prefix_cache.requests, "post", post)
    monkeypatch.setattr(prefix_cache, "fetch_metrics", lambda _: next(metrics))
    with pytest.raises(AssertionError, match="did not accept any speculative tokens"):
        prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, spec_tokens=3, dp_rank=0)
