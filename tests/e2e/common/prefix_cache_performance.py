# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure a matched APC OFF/ON workload against already running services."""

import asyncio
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from prometheus_client.parser import text_string_to_metric_families

_TOKEN_SOURCE = (
    "A writer documents an experiment in which the same long passage precedes "
    "different short questions. The notes describe apples, mountains, harbors, "
    "clocks, wooden bicycles, silver maps, quiet gardens, rain, coffee, and the "
    "numbers 0 1 2 3 4 5 6 7 8 9. Each question has a separate answer."
)
_REQUESTS = "vllm:request_success_total"
_LOCAL_METRICS = ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total")
_EXTERNAL_METRICS = ("vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total")
_WINDOW_LIMITS = {"ttft_p90_ms_max": "ttft_p90_ms", "tpot_p90_ms_max": "tpot_p90_ms", "output_tps_min": "output_tps"}
_PAIR_LIMITS = (
    "hot_ttft_on_off_ratio_max",
    "cold_ttft_on_off_ratio_max",
    "cold_tpot_on_off_ratio_max",
    "cold_output_tps_on_off_ratio_min",
)


def _write_report(output_dir: Path, name: str, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _positive(value: object, name: str) -> float:
    assert (type(value) is int or type(value) is float) and math.isfinite(value) and value > 0, (
        f"APC performance requires a finite positive {name}, got {value!r}"
    )
    return float(value)


def _limits(options: dict) -> dict | None:
    mode = options.get("mode")
    assert mode in ("calibrate", "gate"), "APC performance mode must be explicitly calibrate or gate"
    if mode == "calibrate":
        return None
    limits = options.get("thresholds")
    assert isinstance(limits, dict), "APC performance gate requires calibrated thresholds"
    for arm in ("off", "on"):
        for phase in ("cold", "hot"):
            name = f"{arm}_{phase}"
            window_limits = limits.get(name)
            assert isinstance(window_limits, dict), f"APC performance gate requires thresholds for {name}"
            for key in _WINDOW_LIMITS:
                _positive(window_limits.get(key), f"{name}.{key}")
    hit_min = _positive(limits["on_hot"].get("local_hit_ratio_min"), "on_hot.local_hit_ratio_min")
    assert hit_min <= 1, "on_hot.local_hit_ratio_min must be in (0, 1]"
    for key in _PAIR_LIMITS:
        _positive(limits.get(key), key)
    return limits


def _make_workload(pool: list[int], options: dict) -> dict[str, list[list[int]]]:
    """Build a fixed token corpus. An ordinal in the first few tokens prevents accidental matches."""
    sizes = {}
    for name in ("input_tokens", "prefix_tokens", "output_tokens", "concurrency", "request_count"):
        value = options.get(name)
        assert type(value) is int and value > 0, f"APC performance requires a positive integer {name}"
        sizes[name] = value
    input_tokens = sizes["input_tokens"]
    suffix_tokens = input_tokens - sizes["prefix_tokens"]
    # Leave one token after the checkpoint for logits on Prefill, plus
    # the token handed to Decode when the connector truncates the prompt.
    truncate = options.get("prefill_truncates_last_token", False)
    assert type(truncate) is bool, "prefill_truncates_last_token must be a boolean"
    primer_suffix = 2 if truncate else 1
    assert suffix_tokens >= primer_suffix, f"APC primer requires at least {primer_suffix} suffix tokens"
    concurrency = sizes["concurrency"]
    count = sizes["request_count"]
    assert sizes["output_tokens"] >= 2, "APC performance needs at least two output tokens for TPOT"
    assert count >= max(concurrency, 20), "APC performance needs at least 20 requests and a full concurrency wave"
    assert len(pool) >= 2, "The model tokenizer must supply distinct ordinary tokens for the corpus"

    # Reserve disjoint ordinals for engine prewarm, cold, the shared prefix,
    # and hot suffixes (including the prime request).
    num_ordinals = concurrency + 2 * count + 2
    width = 1
    while len(pool) ** width < num_ordinals:
        width += 1
    assert min(suffix_tokens, sizes["prefix_tokens"]) >= width, "APC performance token lengths cannot encode the corpus"
    rng = random.Random(options.get("seed", 42))

    def span(ordinal: int, size: int) -> list[int]:
        marker = [pool[ordinal // len(pool) ** pos % len(pool)] for pos in range(width)]
        return marker + rng.choices(pool, k=size - width)

    cold_start = concurrency
    prefix = span(cold_start + count, sizes["prefix_tokens"])
    hot = [prefix + span(cold_start + count + 1 + i, suffix_tokens) for i in range(count + 1)]
    return {
        "prewarm": [span(i, input_tokens) for i in range(concurrency)],
        "cold": [span(cold_start + i, input_tokens) for i in range(count)],
        "prime": [hot[0][: sizes["prefix_tokens"] + primer_suffix]],
        "hot": hot[1:],
    }


async def _stream_request(
    client: httpx.AsyncClient, url: str, model: str, prompt: list[int], output_tokens: int
) -> dict:
    request_id = f"apc-perf-{uuid4().hex}"
    payload = {
        "model": model,
        "prompt": prompt,
        "add_special_tokens": False,
        "temperature": 0,
        "ignore_eos": True,
        "min_tokens": output_tokens,
        "max_tokens": output_tokens,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    first = last = None
    generated = 0
    prompt_seen = done = False
    stream_id = None
    finish_reason = None
    usage = None
    start = perf_counter()
    async with client.stream("POST", url, json=payload, headers={"X-Request-Id": request_id}) as response:
        if response.is_error:
            await response.aread()
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            frame_time = perf_counter()
            frame = json.loads(data)
            assert "error" not in frame, f"{request_id}: server streamed an error: {frame['error']}"
            stream_id = stream_id or frame.get("id")
            assert stream_id and stream_id == frame.get("id"), f"{request_id}: completion ID changed during stream"
            if frame.get("usage") is not None:
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                ids = choice.get("token_ids")
                assert isinstance(ids, list), f"{request_id}: streamed token IDs are required"
                if (prompt_ids := choice.get("prompt_token_ids")) is not None:
                    assert prompt_ids == prompt, f"{request_id}: serving prompt tokens differ from the fixture"
                    prompt_seen = True
                if ids:
                    if first is None:
                        first = frame_time
                    last = frame_time
                    generated += len(ids)
                finish_reason = choice.get("finish_reason") or finish_reason
    assert done and prompt_seen and finish_reason == "length" and generated == output_tokens, (
        f"{request_id}: incomplete or length-mismatched stream (DONE={done}, prompt={prompt_seen}, "
        f"finish_reason={finish_reason}, output={generated}/{output_tokens})"
    )
    assert first is not None and last is not None, f"{request_id}: no streamed output tokens"
    assert generated == 1 or last > first, f"{request_id}: response buffered all generated tokens into one frame"
    assert usage and usage.get("prompt_tokens") == len(prompt) and usage.get("completion_tokens") == generated, (
        f"{request_id}: missing or incorrect final streaming usage: {usage}"
    )
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    assert type(cached) is int and 0 <= cached <= len(prompt), (
        f"{request_id}: missing or invalid streaming cached_tokens: {cached!r}"
    )
    return {
        "request_id": request_id,
        "response_id": stream_id,
        "prompt_tokens": len(prompt),
        "output_tokens": generated,
        "cached_tokens": cached,
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (last - first) * 1000 / (generated - 1) if generated > 1 else None,
    }


async def _burst(
    client: httpx.AsyncClient, url: str, model: str, prompts: list[list[int]], options: dict, output_tokens: int
) -> tuple[list[dict], float]:
    limit = asyncio.Semaphore(options["concurrency"])

    async def submit(prompt: list[int]) -> dict:
        async with limit:
            return await _stream_request(client, url, model, prompt, output_tokens)

    start = perf_counter()
    # Finish and close every request before letting a failed workload tear down
    # its service, even if an individual completion returned an error.
    results = await asyncio.gather(*(submit(prompt) for prompt in prompts), return_exceptions=True)
    elapsed = perf_counter() - start
    failures = [failure for failure in results if isinstance(failure, BaseException)]
    if failures:
        raise AssertionError(f"{len(failures)}/{len(prompts)} APC performance requests failed") from failures[0]
    return [result for result in results if not isinstance(result, BaseException)], elapsed


def _parse_counters(content: str, names: tuple[str, ...]) -> dict[str, float]:
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(content):
        for sample in family.samples:
            if sample.name in names:
                assert math.isfinite(sample.value) and sample.value >= 0, f"Invalid metric {sample.name}"
                values[sample.name] = values.get(sample.name, 0.0) + sample.value
    assert all(name in values for name in names), f"Missing APC counters: {sorted(set(names) - values.keys())}"
    return values


async def _metrics(client: httpx.AsyncClient, urls: dict[str, tuple[str, ...]]) -> dict[str, dict[str, float]]:
    async def collect(url: str, names: tuple[str, ...]) -> dict[str, float]:
        response = await client.get(f"{url}/metrics")
        response.raise_for_status()
        return _parse_counters(response.text, names)

    values = await asyncio.gather(*(collect(url, names) for url, names in urls.items()))
    return dict(zip(urls, values))


def _counter_deltas(before: dict, after: dict, urls: tuple[str, ...], names: tuple[str, ...]) -> dict[str, float]:
    deltas = dict.fromkeys(names, 0.0)
    for url in urls:
        for name in names:
            change = after[url][name] - before[url][name]
            assert change >= 0, f"Counter reset at {url}: {name}"
            deltas[name] += change
    return deltas


async def _wait_for_scrape(client: httpx.AsyncClient, endpoints: dict, roles: list, before: dict, count: int) -> dict:
    deadline = perf_counter() + 15
    while True:
        after = await _metrics(client, endpoints)
        finished = [_counter_deltas(before, after, urls, (_REQUESTS,))[_REQUESTS] for urls in roles]
        assert all(actual <= count for actual in finished), (
            f"APC performance observed other traffic/retries in the measurement window: {finished}, expected {count}"
        )
        if all(actual == count for actual in finished):
            return after
        assert perf_counter() < deadline, f"APC completion counters did not reach {count}: {finished}"
        await asyncio.sleep(0.1)


def _p90(values: list[float]) -> float:
    ordered = sorted(values)
    index = 0.9 * (len(ordered) - 1)
    low = math.floor(index)
    high = math.ceil(index)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def _hit_stats(deltas: dict[str, float], names: tuple[str, str]) -> dict:
    queried, hit = (deltas[name] for name in names)
    assert 0 <= hit <= queried, f"Invalid hit/query delta: {deltas}"
    return {"queried_tokens": queried, "hit_tokens": hit, "hit_ratio": hit / queried if queried else None}


async def run_apc_performance_round(
    options: dict,
    *,
    model: str,
    server_url: str,
    tokenize_url: str,
    local_metrics_urls: list[str],
    output_dir: Path,
    external_metrics_urls: tuple[str, ...] | list[str] = (),
) -> dict:
    """Run all workload windows on one arm and retain raw request timings and counter deltas."""
    _limits(options)
    enabled = options.get("apc_enabled")
    assert type(enabled) is bool, "An APC performance arm must declare apc_enabled"
    local_urls = tuple(url.rstrip("/") for url in local_metrics_urls)
    external_urls = tuple(url.rstrip("/") for url in external_metrics_urls)
    all_urls = local_urls + external_urls
    assert local_urls and len(set(all_urls)) == len(all_urls), "APC metric endpoints must be distinct per engine"
    endpoints: dict[str, tuple[str, ...]] = {url: (_REQUESTS, *_LOCAL_METRICS) for url in local_urls}
    endpoints.update({url: (_REQUESTS, *_EXTERNAL_METRICS) for url in external_urls})
    roles = [urls for urls in (local_urls, external_urls) if urls]
    report = {"mode": options["mode"], "apc_enabled": enabled, "model": model, "windows": {}}
    artifact_name = f"apc-perf-{'on' if enabled else 'off'}.json"
    request_url = f"{server_url.rstrip('/')}/v1/completions"
    try:
        timeout = _positive(options.get("timeout_s", 180), "timeout_s")
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{tokenize_url.rstrip('/')}/tokenize",
                json={"model": model, "prompt": _TOKEN_SOURCE, "add_special_tokens": False},
            )
            response.raise_for_status()
            tokenizer_info = response.json()
            pool = list(dict.fromkeys(tokenizer_info["tokens"]))
            corpus = _make_workload(pool, options)
            output_tokens = options["output_tokens"]
            assert options["input_tokens"] + output_tokens <= tokenizer_info["max_model_len"], (
                "Input and output lengths exceed the running server's context limit"
            )
            hot_minimum = options.get("expected_warm_cache_min", 1)
            assert type(hot_minimum) is int and 0 < hot_minimum <= options["prefix_tokens"], (
                f"Expected hot checkpoint {hot_minimum!r} is outside the shared prefix"
            )
            workload = {
                key: options[key]
                for key in ("input_tokens", "prefix_tokens", "output_tokens", "request_count", "concurrency")
            }
            workload.update(
                seed=options.get("seed", 42),
                engine_warmup_requests=len(corpus["prewarm"]),
                hot_prime_requests=len(corpus["prime"]),
                model_max_len=tokenizer_info["max_model_len"],
            )
            workload["corpus_sha256"] = hashlib.sha256(json.dumps(corpus).encode()).hexdigest()
            report["workload"] = workload
            report["has_external_metrics"] = bool(external_urls)
            report["usage_cache_source"] = "prefill" if external_urls else "local"
            before = await _metrics(client, endpoints)
            for phase, prompts in corpus.items():
                tokens = 1 if phase == "prime" else output_tokens
                requests, elapsed = await _burst(client, request_url, model, prompts, options, tokens)
                after = await _wait_for_scrape(client, endpoints, roles, before, len(prompts))
                local = _hit_stats(_counter_deltas(before, after, local_urls, _LOCAL_METRICS), _LOCAL_METRICS)
                external = (
                    _hit_stats(_counter_deltas(before, after, external_urls, _EXTERNAL_METRICS), _EXTERNAL_METRICS)
                    if external_urls
                    else None
                )
                before = after
                report["windows"][phase] = {
                    "completed_requests": len(requests),
                    "duration_s": elapsed,
                    "output_tps": sum(request["output_tokens"] for request in requests) / elapsed,
                    "ttft_p90_ms": _p90([request["ttft_ms"] for request in requests]),
                    "tpot_p90_ms": (_p90([request["tpot_ms"] for request in requests]) if tokens > 1 else None),
                    "request_hit_ratio": sum(request["cached_tokens"] > 0 for request in requests) / len(requests),
                    "cached_token_fraction": (
                        sum(request["cached_tokens"] for request in requests)
                        / sum(request["prompt_tokens"] for request in requests)
                    ),
                    "local": local,
                    "external": external,
                    "requests": requests,
                }
                if phase in ("cold", "hot"):
                    should_hit = enabled and phase == "hot"
                    assert bool(local["hit_tokens"]) == should_hit, (
                        f"APC {'ON' if enabled else 'OFF'} {phase} unexpected local cache delta: {local}"
                    )
                    bad_hits = [
                        (request["request_id"], request["cached_tokens"])
                        for request in requests
                        if (request["cached_tokens"] < hot_minimum if should_hit else request["cached_tokens"] != 0)
                    ]
                    expectation = f"at least {hot_minimum}" if should_hit else "zero"
                    assert not bad_hits, (
                        f"APC {'ON' if enabled else 'OFF'} {phase} expected "
                        f"{expectation} cached tokens per request: {bad_hits}"
                    )
                    if enabled:
                        assert local["queried_tokens"] > 0, f"APC ON {phase}: no local cache queries"
                    if external is not None:
                        assert external["hit_tokens"] > 0, f"PD {phase}: no external KV hits on D"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        _write_report(output_dir, artifact_name, report)
    return report


def validate_apc_performance_pair(off: dict, on: dict, options: dict, *, output_dir: Path) -> dict:
    """Require matched fixtures and enforce calibrated absolute and paired limits in gate mode."""
    limits = _limits(options)
    assert off["apc_enabled"] is False and on["apc_enabled"] is True, "Expected OFF and ON APC arms"
    for field in ("model", "mode", "workload", "has_external_metrics", "usage_cache_source"):
        assert off[field] == on[field], f"APC performance arms differ in {field}"
    assert off["mode"] == options["mode"], "APC performance arms differ from the requested comparison mode"
    windows = {
        f"{arm}_{phase}": result["windows"][phase]
        for arm, result in (("off", off), ("on", on))
        for phase in ("hot", "cold")
    }
    for name, window in windows.items():
        for metric in _WINDOW_LIMITS.values():
            _positive(window.get(metric), f"{name}.{metric}")
    ratios = {
        "hot_ttft_on_off_ratio": windows["on_hot"]["ttft_p90_ms"] / windows["off_hot"]["ttft_p90_ms"],
        "cold_ttft_on_off_ratio": windows["on_cold"]["ttft_p90_ms"] / windows["off_cold"]["ttft_p90_ms"],
        "cold_tpot_on_off_ratio": windows["on_cold"]["tpot_p90_ms"] / windows["off_cold"]["tpot_p90_ms"],
        "cold_output_tps_on_off_ratio": windows["on_cold"]["output_tps"] / windows["off_cold"]["output_tps"],
    }
    failures = []

    def check(name: str, actual: float, limit: float) -> None:
        if actual > limit if name.endswith("_max") else actual < limit:
            failures.append(f"{name}: {actual:.6g} vs calibrated limit {limit:.6g}")

    if limits is not None:
        for name, window in windows.items():
            for key, metric in _WINDOW_LIMITS.items():
                check(f"{name}.{key}", window[metric], limits[name][key])
        check(
            "on_hot.local_hit_ratio_min",
            windows["on_hot"]["local"]["hit_ratio"],
            limits["on_hot"]["local_hit_ratio_min"],
        )
        for key in _PAIR_LIMITS:
            check(key, ratios[key.rsplit("_", 1)[0]], limits[key])
    report = {
        "mode": options["mode"],
        "model": on["model"],
        "workload": on["workload"],
        "usage_cache_source": on["usage_cache_source"],
        "windows": {
            name: {key: value for key, value in row.items() if key != "requests"} for name, row in windows.items()
        },
        "ratios": ratios,
        "thresholds": limits,
        "gate_failures": failures,
    }
    _write_report(output_dir, "apc-perf-pair.json", report)
    assert not failures, "APC performance regression:\n" + "\n".join(failures)
    return report
