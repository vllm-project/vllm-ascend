from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.e2e.common import prefix_cache
from tests.e2e.common.single_node.single_node_config import SingleNodeConfigLoader


@pytest.fixture
def server():
    return SimpleNamespace(url_for=lambda *parts: "http://localhost/" + "/".join(parts))


def _mock_completion_response(token: int, max_tokens: int, cached: int | None, text: str = "response") -> Mock:
    return Mock(
        **{
            "json.return_value": {
                "choices": [{"token_ids": [token] * max_tokens, "text": text}],
                "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
            }
        }
    )


@pytest.mark.parametrize(
    ("hits", "cold_token", "min_ratio", "expected_error"),
    [
        ([0, 64, 64, 0], 123, 0.0, None),
        ([0, 61, 61, 0], 123, 0.95, None),
        ([0, 60], 123, 0.95, "Expected reuse of 61 to 64 shared prefix tokens, got 60"),
        ([0, 65], 123, 0.0, "Expected reuse of 1 to 64 shared prefix tokens, got 65"),
        ([1], 123, 0.0, "Isolated prefix unexpectedly hit 1 cached tokens"),
        ([0, 0], 123, 0.0, "Expected reuse"),
        ([0, None], 123, 0.0, "Missing APC token details"),
        ([0, 64, 32], 123, 0.0, "Repeat regressed"),
        ([0, 64, 64, 1], 123, 0.0, "Cold reference unexpectedly hit 1 cached tokens"),
        ([0, 64, 64, 0], 456, 0.0, "Greedy output changed"),
    ],
)
def test_local_prefix_cache_checks_hits(monkeypatch, server, hits, cold_token, min_ratio, expected_error):
    hit_counts = iter(hits)
    completions: list[dict[str, Any]] = []

    def post(self, url, *, json, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        completions.append(json)
        cached = next(hit_counts)
        token = cold_token if len(completions) == 4 else 123
        return _mock_completion_response(token, json["max_tokens"], cached)

    monkeypatch.setattr(prefix_cache.requests.Session, "post", post)
    if expected_error:
        with pytest.raises(AssertionError, match=expected_error):
            prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, min_cache_hit_ratio=min_ratio)
        return

    prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, min_cache_hit_ratio=min_ratio)
    primer, warm, repeat, reference = completions
    assert primer["prompt"][:64] == warm["prompt"][:64]
    assert primer["prompt"][64:] != warm["prompt"][64:]
    assert warm["prompt"] == repeat["prompt"] == reference["prompt"]
    assert primer["cache_salt"] == warm["cache_salt"] == repeat["cache_salt"] != reference["cache_salt"]


@pytest.mark.parametrize(
    ("cold_wrong", "warm_wrong", "expected_error"),
    [
        (0, 0, None),
        (1, 1, None),
        (0, 1, r"APC warm accuracy lost.*2\+3=5"),
        (0, 6, r"APC accuracy below.*2\+3=5"),
        (6, 6, r"APC accuracy below.*2\+3=5"),
    ],
)
def test_local_prefix_cache_scores_paired_answers(monkeypatch, server, cold_wrong, warm_wrong, expected_error):
    expected_answers = ("5.", "9,\nNext", "8\nNext", "6", "7.", "13")
    initial_hits = iter((0, 64, 64, 0))
    completions: list[dict[str, Any]] = []
    primer_salt = None

    def post(self, url, *, json, **kwargs):
        nonlocal primer_salt
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        call_index = len(completions)
        completions.append(json)
        if call_index < 4:
            if primer_salt is None:
                primer_salt = json["cache_salt"]
            text = "response"
            hits = next(initial_hits)
        else:
            # Paired accuracy sends warm first to refresh LRU, then cold.
            index, is_cold = divmod(call_index - 4, 2)
            wrong_answers = cold_wrong if is_cold else warm_wrong
            text = "!!!!" if index < wrong_answers else f" {expected_answers[index]}"
            hits = 0 if is_cold else 64
        return _mock_completion_response(123, json["max_tokens"], hits, text=text)

    monkeypatch.setattr(prefix_cache.requests.Session, "post", post)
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
    accuracy_requests = completions[4:]
    warm_requests, cold_requests = accuracy_requests[::2], accuracy_requests[1::2]
    assert len(cold_requests) == len(warm_requests) == len(expected_answers)
    assert all(cold["prompt"] == warm["prompt"] for cold, warm in zip(cold_requests, warm_requests))
    assert {warm["cache_salt"] for warm in warm_requests} == {primer_salt}
    cold_salts = {cold["cache_salt"] for cold in cold_requests}
    assert len(cold_salts) == len(cold_requests) and primer_salt not in cold_salts


def test_paired_accuracy_rejects_cold_cache_hit(monkeypatch, server):
    hits = iter((0, 64, 64, 0, 64, 32))

    def post(self, url, *, json, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        return _mock_completion_response(123, json["max_tokens"], next(hits), text=" 5")

    monkeypatch.setattr(prefix_cache.requests.Session, "post", post)
    with pytest.raises(AssertionError, match="Cold accuracy request unexpectedly hit 32 cached tokens"):
        prefix_cache.check_local_prefix_cache(
            server,
            "test-model",
            prefix_tokens=64,
            min_cache_hit_ratio=0.95,
            accuracy_min_correct=5,
        )


def test_probe_speculative_decoding_happy_path(monkeypatch, server):
    hits = iter((0, 64, 64, 0))
    completions: list[dict[str, Any]] = []

    def post(self, url, *, json, headers=None, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        assert headers == {"X-data-parallel-rank": "0"}
        completions.append(json)
        return _mock_completion_response(123, json["max_tokens"], next(hits))

    metrics = iter(
        (
            "# TYPE vllm:spec_decode_num_drafts_total counter\n"
            "vllm:spec_decode_num_drafts_total 2\n"
            "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n"
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 1\n',
            "# TYPE vllm:spec_decode_num_drafts_total counter\n"
            "vllm:spec_decode_num_drafts_total 7\n"
            "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n"
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 5\n',
        )
    )
    monkeypatch.setattr(prefix_cache.requests.Session, "post", post)
    monkeypatch.setattr(prefix_cache, "fetch_metrics", lambda _: next(metrics))

    prefix_cache.check_local_prefix_cache(
        server,
        "test-model",
        prefix_tokens=64,
        spec_tokens=3,
        dp_rank=0,
        min_cache_hit_ratio=0.95,
    )
    assert [req["max_tokens"] for req in completions] == [1, 32, 8, 8]


@pytest.mark.parametrize(
    ("after_metrics", "expected_error"),
    [
        (
            "",
            r"did not produce any speculative drafts \(before=0, after=0\)",
        ),
        (
            "# TYPE vllm:spec_decode_num_drafts_total counter\nvllm:spec_decode_num_drafts_total 3\n",
            r"did not accept any speculative tokens \(before=0, after=0, drafts_delta=3\)",
        ),
    ],
)
def test_probe_requires_speculative_drafts_and_acceptance(monkeypatch, server, after_metrics, expected_error):
    hits = iter((0, 64))

    def post(self, url, *, json, headers=None, **kwargs):
        if url.endswith("/tokenize"):
            return Mock(**{"json.return_value": {"tokens": [len(json["prompt"])]}})
        assert headers == {"X-data-parallel-rank": "0"}
        return _mock_completion_response(123, json["max_tokens"], next(hits))

    metrics = iter(("", after_metrics))
    monkeypatch.setattr(prefix_cache.requests.Session, "post", post)
    monkeypatch.setattr(prefix_cache, "fetch_metrics", lambda _: next(metrics))
    with pytest.raises(AssertionError, match=expected_error):
        prefix_cache.check_local_prefix_cache(server, "test-model", prefix_tokens=64, spec_tokens=3, dp_rank=0)


@pytest.mark.parametrize(
    ("args", "expected_exc", "expected_error"),
    [
        ("not-a-dict", TypeError, "prefix_cache_args must be a mapping"),
        ({"min_hit_ratio": 0.95}, ValueError, "Unknown prefix_cache_args keys"),
        ({"prefix_tokens": 0}, ValueError, "prefix_tokens must be a positive integer"),
        ({"prefix_tokens": True}, ValueError, "prefix_tokens must be a positive integer"),
        ({"spec_tokens": -1}, ValueError, "spec_tokens must be a nonnegative integer"),
        ({"dp_rank": -1}, ValueError, "dp_rank must be a nonnegative integer"),
        ({"min_cache_hit_ratio": 1.5}, ValueError, "min_cache_hit_ratio must be between 0 and 1"),
        ({"accuracy_min_correct": 7}, ValueError, "accuracy_min_correct must be between 1 and 6"),
        ({"accuracy_max_warm_drop": -1}, ValueError, "accuracy_max_warm_drop must be a nonnegative integer"),
    ],
)
def test_validate_prefix_cache_args_rejects_invalid_inputs(args, expected_exc, expected_error):
    with pytest.raises(expected_exc, match=expected_error):
        prefix_cache.validate_prefix_cache_args(args)


def test_single_node_config_loader_validates_prefix_cache_args():
    base_case = {
        "name": "apc-case",
        "model": "test-model",
        "envs": {},
        "server_cmd": ["--enable-prefix-caching"],
        "test_content": ["prefix_cache"],
        "prefix_cache_args": {"prefix_tokens": 64, "min_cache_hit_ratio": 0.95},
    }
    SingleNodeConfigLoader._validate_para([base_case])

    bad_key_case = {**base_case, "prefix_cache_args": {"min_hit_ratio": 0.95}}
    with pytest.raises(ValueError, match="Unknown prefix_cache_args keys"):
        SingleNodeConfigLoader._validate_para([bad_key_case])

    pd_case = {
        "name": "pd-apc-case",
        "model": "test-model",
        "envs": {},
        "service_mode": "pd",
        "pd_server_cmds": [["test-model", "--port", "8000"]],
        "test_content": ["prefix_cache"],
    }
    with pytest.raises(ValueError, match="prefix_cache test requires service_mode='openai'"):
        SingleNodeConfigLoader._validate_para([pd_case])


def test_run_single_node_prefix_cache_test_rejects_non_openai_service_mode(server):
    config = SimpleNamespace(service_mode="pd", model="test-model", extra_config={})
    with pytest.raises(AssertionError, match="Local APC probe requires a single OpenAI service"):
        prefix_cache.run_single_node_prefix_cache_test(config, server)
