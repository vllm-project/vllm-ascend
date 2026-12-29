# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Proxy-based KV pool hit watch for two-node 1P1D external-DP cases.

The topology disables the local prefix cache on both legs, so a repeated prompt
can only be served from the pool. The proxy owns rank selection; pool counters
are summed over all prefill ranks.

Rounds:
  R1  cold write through the proxy, secret answer checked;
  R2  same prompt -> pool hit;
  R3  same prompt -> pool hit again (repeatable);
  R4  a disjoint prompt must report zero pool hits (key isolation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests

HITS_METRIC = "vllm:external_prefix_cache_hits"
QUERIES_METRIC = "vllm:external_prefix_cache_queries"
LOAD_KEYS_METRIC = "vllm:ascend_store_load_get_keys"

_METRIC_FIELDS = {
    HITS_METRIC: "hits",
    QUERIES_METRIC: "queries",
    LOAD_KEYS_METRIC: "load_keys",
}


@dataclass(frozen=True)
class PoolCounters:
    hits: float = 0.0
    queries: float = 0.0
    load_keys: float = 0.0

    def __add__(self, other: PoolCounters) -> PoolCounters:
        return PoolCounters(
            hits=self.hits + other.hits,
            queries=self.queries + other.queries,
            load_keys=self.load_keys + other.load_keys,
        )

    def __sub__(self, other: PoolCounters) -> PoolCounters:
        return PoolCounters(
            hits=self.hits - other.hits,
            queries=self.queries - other.queries,
            load_keys=self.load_keys - other.load_keys,
        )


def _parse_metrics(text: str) -> PoolCounters:
    values = {"hits": 0.0, "queries": 0.0, "load_keys": 0.0}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or " " not in line:
            continue
        name, value = line.rsplit(" ", 1)
        # Drop labels and the Prometheus _total suffix.
        name = name.split("{", 1)[0].removesuffix("_total")
        field = _METRIC_FIELDS.get(name)
        if field is None:
            continue
        try:
            values[field] += float(value)
        except ValueError:
            continue
    return PoolCounters(**values)


def _snapshot(base_urls: list[str]) -> PoolCounters:
    total = PoolCounters()
    for base_url in base_urls:
        response = requests.get(f"{base_url}/metrics", timeout=60)
        response.raise_for_status()
        total = total + _parse_metrics(response.text)
    return total


def _complete(proxy_url: str, model: str, prompt: list[int], max_tokens: int) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    response = requests.post(f"{proxy_url}/v1/completions", json=payload, timeout=3600)
    response.raise_for_status()
    choices = response.json().get("choices") or []
    if not choices:
        raise AssertionError(f"kv_pool_hit: empty completion response from {proxy_url}")
    return str(choices[0].get("text", ""))


def expected_hit_tokens(prompt_tokens: int, block_size: int, lcm_block_size: int) -> int:
    """Whole blocks below the last lcm boundary; the tail never hits."""
    block_hits = (prompt_tokens // block_size) * block_size
    lcm_hits = (prompt_tokens // lcm_block_size) * lcm_block_size
    return min(block_hits, lcm_hits)


def _build_prompts(model: str, plan: Any) -> tuple[list[int], list[int]]:
    from transformers import AutoTokenizer

    from tests.e2e.pull_request.kv_pool_watch import (
        build_pool_accuracy_prompt,
        build_pool_prompts,
        resolve_model_path,
    )

    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(model), trust_remote_code=True)
    prompt = build_pool_accuracy_prompt(
        tokenizer,
        plan.prompt_tokens,
        plan.prompt_tokens + 1024,
        secret=plan.secret,
    )
    _, disjoint = build_pool_prompts(len(prompt))
    return prompt, disjoint


def _assert_secret(text: str, plan: Any, tag: str) -> None:
    from tests.e2e.pull_request.kv_pool_watch import extract_pool_answer

    answer = extract_pool_answer(text)
    assert answer == plan.secret, f"kv_pool_hit {tag}: expected {plan.secret}, got {answer!r} from {text!r}"


def _measure_round(
    *,
    proxy_url: str,
    model: str,
    prefill_urls: list[str],
    prompt: list[int],
    plan: Any,
    tag: str,
) -> tuple[str, PoolCounters]:
    # Let the previous round's counters settle before opening this window.
    time.sleep(2)
    before = _snapshot(prefill_urls)
    text = _complete(proxy_url, model, prompt, plan.max_tokens)
    # Counters reach the metrics endpoint with a short delay.
    time.sleep(3)
    after = _snapshot(prefill_urls)
    delta = after - before
    print(
        f"[kv_pool_hit] {tag} hits={delta.hits:.0f} "
        f"queries={delta.queries:.0f} load_keys={delta.load_keys:.0f}",
        flush=True,
    )
    return text, delta


def _hit_round(
    *,
    proxy_url: str,
    model: str,
    prefill_urls: list[str],
    prompt: list[int],
    plan: Any,
    expected: int,
    tag: str,
    attempts: int = 4,
) -> str:
    last = PoolCounters()
    for attempt in range(attempts):
        text, delta = _measure_round(
            proxy_url=proxy_url,
            model=model,
            prefill_urls=prefill_urls,
            prompt=prompt,
            plan=plan,
            tag=f"{tag} attempt={attempt}",
        )
        if delta.hits >= expected:
            return text
        last = delta
        time.sleep(3)
    raise AssertionError(
        f"kv_pool_hit {tag}: expected >= {expected} pool hits, "
        f"last hits={last.hits:.0f} queries={last.queries:.0f}"
    )


def run_pool_hit_watch(config: Any, ranks: list[Any]) -> None:
    """Run R1-R4 against the proxy; master node only."""
    plan = config.kv_pool_hit
    if plan is None:
        return
    prefill_urls = [f"http://{rank.host}:{rank.port}" for rank in ranks if rank.role == "prefiller"]
    if not prefill_urls:
        raise AssertionError("kv_pool_hit: no prefiller endpoints in the external-DP topology")
    proxy_url = f"http://{config.routing.proxy_host}:{config.routing.proxy_port}"
    model = config.model
    api_model = plan.api_model or model

    prompt, disjoint = _build_prompts(model, plan)
    expected = expected_hit_tokens(len(prompt), plan.block_size, plan.lcm_block_size)
    print(
        f"[kv_pool_hit] prompt_tokens={len(prompt)} expected_hits={expected} "
        f"prefill_ranks={len(prefill_urls)}",
        flush=True,
    )

    # R1: cold write.
    first = _complete(proxy_url, api_model, prompt, plan.max_tokens)
    _assert_secret(first, plan, "R1")
    print(f"[kv_pool_hit] R1 cold write ok secret={plan.secret}", flush=True)

    # R2/R3: local prefix caching is off, so every repeat must be a pool hit.
    second = _hit_round(
        proxy_url=proxy_url,
        model=api_model,
        prefill_urls=prefill_urls,
        prompt=prompt,
        plan=plan,
        expected=expected,
        tag="R2",
    )
    _assert_secret(second, plan, "R2")
    third = _hit_round(
        proxy_url=proxy_url,
        model=api_model,
        prefill_urls=prefill_urls,
        prompt=prompt,
        plan=plan,
        expected=expected,
        tag="R3",
    )
    _assert_secret(third, plan, "R3")

    # R4: a disjoint prompt must not hit any pooled block.
    r4_text, r4_delta = _measure_round(
        proxy_url=proxy_url,
        model=api_model,
        prefill_urls=prefill_urls,
        prompt=disjoint,
        plan=plan,
        tag="R4 isolation",
    )
    assert r4_delta.hits == 0, (
        f"kv_pool_hit R4: disjoint prompt reported {r4_delta.hits:.0f} pool hits "
        f"(queries={r4_delta.queries:.0f}); key isolation is broken"
    )
    assert r4_text.strip(), "kv_pool_hit R4: empty output for the disjoint prompt"
