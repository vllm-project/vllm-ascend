from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.e2e.common import prefix_cache


@pytest.fixture
def server():
    return SimpleNamespace(url_for=lambda *parts: "http://localhost/" + "/".join(parts))


@pytest.mark.parametrize(
    ("hits", "cold_token", "expected_error"),
    [
        ([0, 64, 64, 0], 123, None),
        ([0, 0], 123, "Expected reuse"),
        ([0, None], 123, "Missing APC token details"),
        ([0, 64, 32], 123, "Repeat regressed"),
        ([0, 64, 64, 0], 456, "Greedy output changed"),
    ],
)
def test_local_prefix_cache_checks_hits(monkeypatch, server, hits, cold_token, expected_error):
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
                    "choices": [{"token_ids": [token] * json["max_tokens"]}],
                    "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
                }
            }
        )

    monkeypatch.setattr(prefix_cache.requests, "post", post)
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64)
        return

    prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64)
    primer, warm, repeat, reference = requests
    assert primer["prompt"][:64] == warm["prompt"][:64]
    assert primer["prompt"][64:] != warm["prompt"][64:]
    assert warm["prompt"] == repeat["prompt"] == reference["prompt"]
    assert primer["cache_salt"] == warm["cache_salt"] == repeat["cache_salt"] != reference["cache_salt"]


def test_probe_requires_speculative_acceptance_on_warm_request(monkeypatch, server):
    hits = iter((0, 64))

    def post(url, *, json, headers=None, timeout=None):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        assert headers == {"X-data-parallel-rank": "0"}
        return Mock(
            **{
                "json.return_value": {
                    "choices": [{"token_ids": [123] * json["max_tokens"]}],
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
