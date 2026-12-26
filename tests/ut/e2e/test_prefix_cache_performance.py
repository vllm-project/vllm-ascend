# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import copy
import json

import httpx
import pytest

from tests.e2e.common import prefix_cache
from tests.e2e.common import prefix_cache_performance as perf

_CALIBRATION = {
    "mode": "calibrate",
    "input_tokens": 24,
    "prefix_tokens": 16,
    "output_tokens": 4,
    "request_count": 20,
    "concurrency": 2,
}


def test_workload_has_equal_lengths_and_distinct_cold_first_blocks():
    pool = list(range(20))
    workload = perf._make_workload(pool, _CALIBRATION)
    assert workload == perf._make_workload(pool, _CALIBRATION)
    all_prompts = workload["prewarm"] + workload["cold"] + workload["hot"]
    assert all(len(prompt) == 24 for prompt in all_prompts)
    assert len(workload["prime"][0]) == 17
    cold = [tuple(prompt[:8]) for prompt in workload["prewarm"] + workload["cold"]]
    assert len(set(cold)) == len(cold)
    hot = workload["prime"] + workload["hot"]
    assert len({tuple(prompt[:16]) for prompt in hot}) == 1
    assert len({tuple(prompt[16:]) for prompt in hot}) == len(hot)
    assert tuple(hot[0][:8]) not in cold


def test_truncated_prefill_requires_two_primer_suffix_tokens():
    options = {**_CALIBRATION, "input_tokens": 17, "prefill_truncates_last_token": True}
    with pytest.raises(AssertionError, match="primer"):
        perf._make_workload(list(range(64)), options)


def test_metric_parsing_distinguishes_missing_measurements_and_counter_resets():
    with pytest.raises(AssertionError, match="Missing APC counters"):
        prefix_cache.parse_apc_counters("vllm:prefix_cache_hits_total 0\n", prefix_cache.LOCAL_CACHE_METRICS)
    with pytest.raises(AssertionError, match="Counter reset"):
        prefix_cache.counter_deltas(
            {"engine": {perf._REQUESTS: 5}}, {"engine": {perf._REQUESTS: 1}}, ("engine",), (perf._REQUESTS,)
        )


class _SSE(httpx.AsyncByteStream):
    def __init__(self, frames):
        self.frames = frames

    async def __aiter__(self):
        for frame in self.frames:
            await asyncio.sleep(0)
            yield f"data: {frame}\n\n".encode()


def test_stream_latency_uses_token_ids_and_rejects_partial_stream(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        assert payload["stream_options"] == {"include_usage": True}
        prompt = payload["prompt"]
        usage: dict[str, object] = {"prompt_tokens": len(prompt), "completion_tokens": 4}
        if request.url.path != "/missing-cache":
            usage["prompt_tokens_details"] = {"cached_tokens": 1}
        stream = [
            {"id": "response", "choices": [{"token_ids": [], "prompt_token_ids": prompt}]},
            {"id": "response", "choices": [{"token_ids": [15]}]},
            {"id": "response", "choices": [{"token_ids": [16, 17, 18], "finish_reason": "length"}]},
            {"id": "response", "choices": [], "usage": usage},
        ]
        frames = [json.dumps(frame) for frame in stream]
        if request.url.path != "/truncated":
            frames.append("[DONE]")
        return httpx.Response(200, stream=_SSE(frames))

    # Token timings are sampled at recv, after the prompt-only frame.
    readings = iter([0.0, 0.001, 0.1, 0.13, 0.18] * 3)
    monkeypatch.setattr(perf, "perf_counter", lambda: next(readings))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await perf._stream_request(client, "http://serving/complete", "kimi", [1, 2], 4)
            assert result["ttft_ms"] == pytest.approx(100.0)
            assert result["tpot_ms"] == pytest.approx(10.0)
            assert result["cached_tokens"] == 1
            with pytest.raises(AssertionError, match="incomplete or length-mismatched"):
                await perf._stream_request(client, "http://serving/truncated", "kimi", [1, 2], 4)
            with pytest.raises(AssertionError, match="missing or invalid streaming cached_tokens"):
                await perf._stream_request(client, "http://serving/missing-cache", "kimi", [1, 2], 4)

    asyncio.run(run())


def test_calibration_records_both_roles_and_gate_rejects_regression(monkeypatch, tmp_path):
    real_client = httpx.AsyncClient

    def run_arm(enabled, first_hot_hits=None):
        seen = set()
        requests = queries = hits = external = 0

        def handle(request):
            nonlocal requests, queries, hits, external, first_hot_hits
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"tokens": list(range(20)), "max_model_len": 512})
            if request.url.path == "/metrics":
                counters = {perf._REQUESTS: requests}
                if request.url.host == "p":
                    counters.update(zip(prefix_cache.LOCAL_CACHE_METRICS, (queries, hits)))
                else:
                    counters.update(zip(prefix_cache.EXTERNAL_CACHE_METRICS, (external, external)))
                return httpx.Response(200, text="".join(f"{key} {value}\n" for key, value in counters.items()))
            payload = json.loads(request.content)
            prefix = tuple(payload["prompt"][:16])
            requests += 1
            external += len(payload["prompt"])
            queries += enabled * len(payload["prompt"])
            cached = enabled * (prefix in seen) * len(prefix)
            if cached and first_hot_hits is not None:
                cached, first_hot_hits = first_hot_hits, None
            hits += cached
            seen.add(prefix)
            completion_tokens = payload["max_tokens"]
            choices = [{"token_ids": [1], "prompt_token_ids": payload["prompt"]}]
            if completion_tokens == 1:
                choices[0]["finish_reason"] = "length"
            frames = [json.dumps({"id": "completion", "choices": choices})]
            if completion_tokens > 1:
                choices = [{"token_ids": [2] * (completion_tokens - 1), "finish_reason": "length"}]
                frames.append(json.dumps({"id": "completion", "choices": choices}))
            frames.append(
                json.dumps(
                    {
                        "id": "completion",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(payload["prompt"]),
                            "completion_tokens": completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    }
                )
            )
            return httpx.Response(200, stream=_SSE([*frames, "[DONE]"]))

        monkeypatch.setattr(
            perf.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handle), **kwargs)
        )
        return asyncio.run(
            perf.run_apc_performance_round(
                {**_CALIBRATION, "apc_enabled": enabled, "expected_warm_cache_min": 16},
                model="kimi",
                server_url="http://proxy",
                tokenize_url="http://p",
                local_metrics_urls=["http://p"],
                external_metrics_urls=["http://d"],
                output_dir=tmp_path,
            )
        )

    off, on = run_arm(False), run_arm(True)
    calibrated = perf.validate_apc_performance_pair(off, on, _CALIBRATION, output_dir=tmp_path)
    assert calibrated["windows"]["on_hot"]["local"]["hit_ratio"] == pytest.approx(16 / 24)
    assert calibrated["windows"]["on_hot"]["request_hit_ratio"] == 1
    assert calibrated["windows"]["on_hot"]["cached_token_fraction"] == pytest.approx(16 / 24)
    assert calibrated["windows"]["on_cold"]["local"]["hit_tokens"] == 0
    assert calibrated["windows"]["off_hot"]["request_hit_ratio"] == 0
    assert calibrated["windows"]["off_cold"]["local"]["hit_ratio"] is None
    assert calibrated["windows"]["off_cold"]["external"]["hit_tokens"] == 20 * 24
    assert calibrated["usage_cache_source"] == "prefill"
    assert len(on["windows"]["hot"]["requests"]) == 20
    assert sorted(path.name for path in tmp_path.glob("apc-perf-*.json")) == [
        "apc-perf-off.json",
        "apc-perf-on.json",
        "apc-perf-pair.json",
    ]

    off["mode"] = on["mode"] = "gate"
    with pytest.raises(AssertionError, match="requires calibrated thresholds"):
        perf.validate_apc_performance_pair(off, on, {"mode": "gate"}, output_dir=tmp_path)
    thresholds = {
        name: {
            "ttft_p90_ms_max": row["ttft_p90_ms"] * 1.1,
            "tpot_p90_ms_max": row["tpot_p90_ms"] * 1.1,
            "output_tps_min": row["output_tps"] * 0.9,
        }
        for name, row in calibrated["windows"].items()
    }
    thresholds["on_hot"]["local_hit_ratio_min"] = 0.6
    thresholds.update(
        {
            "hot_ttft_on_off_ratio_max": calibrated["ratios"]["hot_ttft_on_off_ratio"] * 1.1,
            "cold_ttft_on_off_ratio_max": calibrated["ratios"]["cold_ttft_on_off_ratio"] * 1.1,
            "cold_tpot_on_off_ratio_max": calibrated["ratios"]["cold_tpot_on_off_ratio"] * 1.1,
            "cold_output_tps_on_off_ratio_min": calibrated["ratios"]["cold_output_tps_on_off_ratio"] * 0.9,
        }
    )
    options = {"mode": "gate", "thresholds": thresholds}
    assert not perf.validate_apc_performance_pair(off, on, options, output_dir=tmp_path)["gate_failures"]
    slow_on = copy.deepcopy(on)
    slow_on["windows"]["hot"]["ttft_p90_ms"] *= 2
    with pytest.raises(AssertionError, match=r"on_hot.ttft_p90_ms_max"):
        perf.validate_apc_performance_pair(off, slow_on, options, output_dir=tmp_path)
    artifact = json.loads((tmp_path / "apc-perf-pair.json").read_text(encoding="utf-8"))
    assert len(artifact["gate_failures"]) == 2
    on["workload"]["corpus_sha256"] = "mismatch"
    with pytest.raises(AssertionError, match="arms differ in workload"):
        perf.validate_apc_performance_pair(off, on, options, output_dir=tmp_path)
    for hits in (0, 8):
        with pytest.raises(AssertionError, match="expected at least 16 cached tokens per request"):
            run_arm(True, first_hot_hits=hits)
