# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.e2e.common import prefix_cache_probe as prefix_cache


@pytest.fixture
def server():
    return SimpleNamespace(url_for=lambda *parts: "http://localhost/" + "/".join(parts))


def test_effective_geometry_and_explicit_switch(server):
    session = Mock()
    session.get.return_value.text = (
        'vllm:cache_config_info{block_size="128",mamba_block_size="384",'
        'prefix_match_unit="64",enable_prefix_caching="True"} 1\n'
    )
    assert prefix_cache.cache_geometry(server, session) == prefix_cache.CacheGeometry(True, 384, 64)
    session.get.return_value.text = "vllm:some_other_metric 1\n"
    with pytest.raises(AssertionError, match="Missing or inconsistent"):
        prefix_cache.cache_geometry(server, session)

    args = ["--tensor-parallel-size", "8", "--enable-prefix-caching", "--enable-prompt-tokens-details"]
    assert prefix_cache.set_prefix_caching(args, False) == [
        "--tensor-parallel-size",
        "8",
        "--no-enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    assert args[2] == "--enable-prefix-caching"


@pytest.mark.parametrize("details", [None, {}, {"cached_tokens": True}, {"cached_tokens": 2}])
def test_completion_requires_valid_cache_statistic(server, details):
    session = Mock()
    session.post.return_value.json.return_value = {
        "choices": [{"token_ids": [12], "text": "x"}],
        "usage": {"prompt_tokens_details": details},
    }
    client = prefix_cache.APCProbeClient(server, "test-model", session)
    with pytest.raises(AssertionError, match="Missing or invalid APC token details"):
        client.complete([1], "probe", 1)


def test_completion_passes_pd_metadata_and_preserves_zero(server):
    transfer = {"do_remote_prefill": True, "remote_block_ids": [[7]]}
    session = Mock()
    session.post.return_value.json.return_value = {
        "choices": [{"token_ids": [12], "text": "x"}],
        "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
        "kv_transfer_params": transfer,
    }
    client = prefix_cache.APCProbeClient(server, "test-model", session, dp_rank=0)
    result = client.complete([1], "probe", 1, extra_body={"kv_transfer_params": transfer})
    assert result == prefix_cache.CompletionResult(0, [12], "x", transfer)
    call = session.post.call_args.kwargs
    assert call["headers"] == {"X-data-parallel-rank": "0"}
    assert call["json"]["kv_transfer_params"] == transfer
    assert call["json"]["return_token_ids"] is True
    assert call["json"]["stream"] is False
    assert call["json"]["add_special_tokens"] is False


def _test_workload():
    client = Mock()
    client.tokenize.side_effect = lambda prompt: [ord(char) for char in prompt.strip()]
    geometry = prefix_cache.CacheGeometry(enabled=True, block_size=128, hit_unit=128)
    return prefix_cache.local_probe_workload(client, geometry, max_model_len=512, chunk_limit=256)


def test_workload_exercises_chunking_boundary_and_mixed_requests():
    workload = _test_workload()
    (chunked,), (primer,), (hot,), (repeat,) = workload[:4]
    assert len(chunked.prompt) == 257 and chunked.expected_hit == 0
    assert primer.prompt[:128] == hot.prompt[:128]
    assert primer.prompt[128] != hot.prompt[128]
    assert len(hot.prompt) - hot.expected_hit > 256
    assert (hot.prompt, hot.group) == (repeat.prompt, repeat.group)
    boundary_repeats = [phase[0] for phase in workload[4:-1] if phase[0].name.endswith("-repeat")]
    assert [(len(req.prompt), req.expected_hit) for req in boundary_repeats] == [(127, 0), (128, 0), (129, 128)]
    mixed_hot, mixed_cold = workload[-1]
    assert mixed_hot.prompt == mixed_cold.prompt == hot.prompt
    assert mixed_hot.group == hot.group != mixed_cold.group
    assert mixed_hot.expected_hit > 0 and mixed_cold.expected_hit == 0


@pytest.mark.parametrize("unit,prompt_length,expected_hit", [(1536, 3585, 3072), (3072, 4088, 3072)])
def test_workload_does_not_require_rounding_up_to_an_extra_block(unit, prompt_length, expected_hit):
    client = Mock()
    client.tokenize.side_effect = lambda prompt: [ord(char) for char in prompt.strip()]
    geometry = prefix_cache.CacheGeometry(enabled=True, block_size=unit, hit_unit=unit)
    workload = prefix_cache.local_probe_workload(client, geometry, max_model_len=4096, chunk_limit=2048)
    (chunked,), _, _, (repeat,) = workload[:4]
    assert len(chunked.prompt) == 2049
    assert len(repeat.prompt) == prompt_length
    assert repeat.expected_hit == expected_hit


def test_chunked_probe_checks_processed_tokens(server, monkeypatch, tmp_path):
    workload = _test_workload()

    def metrics(count, tokens):
        return Mock(
            text=(
                "# TYPE vllm:request_prefill_kv_computed_tokens histogram\n"
                f"vllm:request_prefill_kv_computed_tokens_count {count}\n"
                f"vllm:request_prefill_kv_computed_tokens_sum {tokens}\n"
            )
        )

    observations = iter((metrics(2, 50), metrics(3, 306)))
    monkeypatch.setattr(prefix_cache.requests.Session, "get", lambda self, *a, **kw: next(observations))
    monkeypatch.setattr(
        prefix_cache.APCProbeClient, "complete", lambda *a: prefix_cache.CompletionResult(0, [42], "answer", None)
    )
    with pytest.raises(AssertionError, match="chunked-cold"):
        prefix_cache.run_local_probe(server, "test-model", [workload[0]], enabled=False, output_dir=tmp_path)
    evidence = json.loads((tmp_path / "apc-function-off.json").read_text(encoding="utf-8"))
    assert evidence["chunked-cold"]["new_prefill_tokens"] == 256


def test_correct_cache_hits_cannot_hide_a_wrong_answer(server, monkeypatch, tmp_path):
    request = prefix_cache.PrefixCacheRequest("shared-hot", (1, 2), "shared", 1, 1, "24193")
    monkeypatch.setattr(
        prefix_cache.APCProbeClient, "complete", lambda *a: prefix_cache.CompletionResult(1, [42], " 24913", None)
    )
    with pytest.raises(AssertionError, match="24193"):
        prefix_cache.run_local_probe(server, "test-model", [(request,)], enabled=True, output_dir=tmp_path)


def test_local_probe_rejects_lower_hits_and_changes_from_off(server, monkeypatch, tmp_path):
    workload = _test_workload()
    mixed = Barrier(2)

    def send(self, prompt, salt, output_tokens):
        result_hit = 0
        if salt.endswith("-shared") and len(prompt) > 128 and output_tokens > 1:
            mixed.wait(timeout=2)
            result_hit = 128
        return prefix_cache.CompletionResult(result_hit, [42] * output_tokens, "answer", None)

    # Use just the mixed phase so both requests must make progress in parallel.
    def concurrent_send(self, prompt, salt, output_tokens):
        if salt.endswith("-cold"):
            mixed.wait(timeout=2)
        return send(self, prompt, salt, output_tokens)

    monkeypatch.setattr(prefix_cache.APCProbeClient, "complete", concurrent_send)
    with pytest.raises(AssertionError, match="mixed-hot"):
        prefix_cache.run_local_probe(server, "test-model", [workload[-1]], enabled=True, output_dir=tmp_path)
    evidence = json.loads((tmp_path / "apc-function-on.json").read_text(encoding="utf-8"))
    assert evidence["mixed-hot"]["cached_tokens"] == 128
    assert evidence["mixed-cold"]["cached_tokens"] == 0
    with pytest.raises(AssertionError, match="differs from APC OFF"):
        prefix_cache.assert_same_output(
            prefix_cache.CompletionResult(128, [42], "answer", None),
            prefix_cache.CompletionResult(0, [43], "changed", None),
        )
