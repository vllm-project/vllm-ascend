# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-counted service probes for APC OFF/ON functional comparisons."""

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite, lcm
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol
from uuid import uuid4

import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families

_CODE = "24193"


class ServerEndpoint(Protocol):
    def url_for(self, *parts: str) -> str: ...


@dataclass(frozen=True)
class CacheGeometry:
    enabled: bool
    block_size: int
    hit_unit: int


@dataclass(frozen=True)
class CompletionResult:
    cached_tokens: int
    token_ids: list[int]
    text: str
    kv_transfer_params: dict[str, Any] | None
    top_logprobs: list[dict[str, float]] | None = None


class APCProbeClient:
    def __init__(
        self, server: ServerEndpoint, model: str, session: requests.Session, dp_rank: int | None = None
    ) -> None:
        self._server = server
        self._model = model
        self._session = session
        self._headers = {"X-data-parallel-rank": str(dp_rank)} if dp_rank is not None else {}

    def tokenize(self, text: str) -> list[int]:
        response = self._session.post(
            self._server.url_for("tokenize"),
            headers=self._headers,
            json={"model": self._model, "prompt": text, "add_special_tokens": False},
            timeout=60,
        )
        response.raise_for_status()
        tokens = response.json()["tokens"]
        assert tokens, f"Tokenizer returned no tokens for {text!r}"
        return tokens

    def complete(
        self,
        prompt: Sequence[int],
        cache_salt: str,
        output_tokens: int = 8,
        *,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        response = self._session.post(
            self._server.url_for("v1", "completions"),
            headers=self._headers,
            json={
                **(extra_body or {}),
                "model": self._model,
                "prompt": list(prompt),
                "temperature": 0,
                "seed": 42,
                "max_tokens": output_tokens,
                "ignore_eos": True,
                "return_token_ids": True,
                "add_special_tokens": False,
                "stream": False,
                "cache_salt": cache_salt,
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        token_ids = choice.get("token_ids")
        assert (
            isinstance(token_ids, list)
            and len(token_ids) == output_tokens
            and all(type(token) is int for token in token_ids)
        ), f"Expected {output_tokens} output token IDs, got {token_ids!r}"
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = details.get("cached_tokens")
        assert type(cached_tokens) is int and 0 <= cached_tokens <= len(prompt), (
            f"Missing or invalid APC token details: cached_tokens={cached_tokens!r}, prompt_tokens={len(prompt)}"
        )
        top = None
        if extra_body and (k := extra_body.get("logprobs")):
            rows = (choice.get("logprobs") or {}).get("top_logprobs")
            assert isinstance(rows, list) and len(rows) == output_tokens, "Missing per-token top_logprobs"
            top = []
            for token_id, row in zip(token_ids, rows, strict=True):
                assert (
                    isinstance(row, dict)
                    and len(row) >= k
                    and f"token_id:{token_id}" in row
                    and all(isinstance(value, (float, int)) and isfinite(value) for value in row.values())
                ), f"Invalid top_logprobs for token {token_id}: {row}"
                top.append(dict(sorted(row.items(), key=lambda item: item[1], reverse=True)[:k]))
        return CompletionResult(cached_tokens, token_ids, choice["text"], data.get("kv_transfer_params"), top)


def set_prefix_caching(args: list[str], enabled: bool) -> list[str]:
    """Set one explicit APC flag and retain request-level token statistics in both arms."""
    flags = {"--enable-prefix-caching", "--no-enable-prefix-caching", "--enable-prompt-tokens-details"}
    remaining = [arg for arg in args if arg.split("=", 1)[0] not in flags]
    apc_flag = "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching"
    return [*remaining, apc_flag, "--enable-prompt-tokens-details"]


def cache_geometry(server: ServerEndpoint, session: requests.Session) -> CacheGeometry:
    """Read the effective cache switch and checkpoint sizes from each engine."""
    response = session.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    geometries = set()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name != "vllm:cache_config_info":
                continue
            labels = sample.labels
            flag = labels.get("enable_prefix_caching")
            assert flag in {"True", "False"}, f"Missing or invalid cache_config_info APC flag: {flag!r}"
            block_size = lcm(
                int(labels["block_size"]),
                *(
                    int(value)
                    for name in ("effective_attention_block_size", "mamba_block_size")
                    if (value := labels.get(name)) not in {None, "None"}
                ),
            )
            prefix_match_unit = labels.get("prefix_match_unit")
            hit_unit = block_size if prefix_match_unit in {None, "None"} else int(prefix_match_unit)
            assert block_size > 0 and hit_unit > 0, f"Invalid APC geometry: {labels}"
            geometries.add(CacheGeometry(flag == "True", block_size, hit_unit))
    assert len(geometries) == 1, f"Missing or inconsistent vllm:cache_config_info rows: {geometries}"
    return geometries.pop()


def make_prefix(client: APCProbeClient, length: int) -> list[int]:
    """Build a token-counted shared prompt with a fact the suffix can query."""
    intro = client.tokenize(f"The code recorded at the start of this log is {_CODE}.\n")
    if len(intro) >= length:
        return intro[:length]
    return intro + _make_filler(client, length - len(intro))


def _make_filler(client: APCProbeClient, length: int) -> list[int]:
    filler = client.tokenize(" This paragraph describes a quiet afternoon in the library.")
    return (filler * ((length + len(filler) - 1) // len(filler)))[:length]


def assert_cache_hit(result: CompletionResult, minimum: int, maximum: int) -> None:
    assert minimum <= result.cached_tokens <= maximum, (
        f"Expected reuse of {minimum} to {maximum} prompt tokens, got {result.cached_tokens}"
    )


def assert_same_output(candidate: CompletionResult, reference: CompletionResult) -> None:
    assert candidate.token_ids == reference.token_ids, (
        f"Greedy output differs from APC OFF: ON={candidate.token_ids} {candidate.text!r}, "
        f"OFF={reference.token_ids} {reference.text!r}"
    )


def prefill_computed_snapshot(server: ServerEndpoint, session: requests.Session) -> tuple[int, int]:
    """Read the total finished prefills and their newly computed token count."""
    response = session.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    count_name = "vllm:request_prefill_kv_computed_tokens_count"
    sum_name = "vllm:request_prefill_kv_computed_tokens_sum"
    totals: dict[str, int] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in (count_name, sum_name):
                totals[sample.name] = totals.get(sample.name, 0) + int(sample.value)
    assert count_name in totals and sum_name in totals, "Missing request_prefill_kv_computed_tokens statistics"
    return totals[count_name], totals[sum_name]


def wait_for_prefill_computed_tokens(server: ServerEndpoint, session: requests.Session, before: tuple[int, int]) -> int:
    deadline = monotonic() + 10
    while True:
        count, tokens = prefill_computed_snapshot(server, session)
        if count != before[0]:
            assert count == before[0] + 1 and tokens > before[1], (
                f"Expected only the probe request in prefill metrics, before={before}, after={(count, tokens)}"
            )
            return tokens - before[1]
        assert monotonic() < deadline, "No completed prefill observation for the chunked probe"
        sleep(0.1)


@dataclass(frozen=True)
class PrefixCacheRequest:
    name: str
    prompt: tuple[int, ...]
    group: str
    output_tokens: int
    expected_hit: int
    expected_number: str | None = None


def local_probe_workload(
    client: APCProbeClient, geometry: CacheGeometry, *, max_model_len: int, chunk_limit: int
) -> list[tuple[PrefixCacheRequest, ...]]:
    """Return ordered phases, with only the final hot/cold phase concurrent."""
    block, unit = geometry.block_size, geometry.hit_unit
    assert block > 1, f"Need a cache block wider than one token, got {block}"
    # End the primer one token after a retained checkpoint. Its final token
    # diverges from the first token after the shared prefix in the next request.
    prefix = make_prefix(client, unit)
    primer_tail = client.tokenize(" January")[0]
    probe_tail = next((token for token in client.tokenize(" Sunday") if token != primer_tail), None)
    assert probe_tail is not None, "Probe suffixes must differ at the shared-prefix boundary"
    lookup = client.tokenize("\nWhat is the code at the start of this log? Answer: The code is")
    output_tokens = 8
    prompt_length = min(unit + 1 + max(chunk_limit, len(lookup)), max_model_len - output_tokens)
    assert prompt_length >= unit + 1 + len(lookup) and max(block + 2, chunk_limit + 2) <= max_model_len, (
        f"Context {max_model_len} cannot fit the APC fixture with block={block}, "
        f"hit_unit={unit}, chunk_limit={chunk_limit}"
    )
    filler_length = prompt_length - unit - 1 - len(lookup)
    prompt = tuple(prefix + [probe_tail] + _make_filler(client, filler_length) + lookup)
    repeat_hit = ((len(prompt) - 1) // unit) * unit
    # This cold request always needs multiple prefill chunks, even when the
    # hot suffix cannot exceed the chunk budget within the context window.
    chunked_prompt = tuple(make_prefix(client, chunk_limit + 1))

    phases: list[tuple[PrefixCacheRequest, ...]] = [
        (PrefixCacheRequest("chunked-cold", chunked_prompt, "chunked-cold", 1, 0),),
        (PrefixCacheRequest("shared-primer", tuple(prefix + [primer_tail]), "shared", 1, 0),),
        (PrefixCacheRequest("shared-hot", prompt, "shared", output_tokens, unit, _CODE),),
        (PrefixCacheRequest("exact-repeat", prompt, "shared", output_tokens, repeat_hit, _CODE),),
    ]
    for offset in (-1, 0, 1):
        length = block + offset
        group = f"boundary-{offset:+d}"
        boundary_prompt = tuple(make_prefix(client, length))
        # A repeat must leave the final prompt token for logits on every arm.
        expected = ((length - 1) // unit) * unit
        phases.extend(
            [
                (PrefixCacheRequest(f"{group}-primer", boundary_prompt, group, 1, 0),),
                (PrefixCacheRequest(f"{group}-repeat", boundary_prompt, group, 1, expected),),
            ]
        )
    phases.append(
        (
            PrefixCacheRequest("mixed-hot", prompt, "shared", output_tokens, repeat_hit, _CODE),
            PrefixCacheRequest("mixed-cold", prompt, "cold", output_tokens, 0, _CODE),
        )
    )
    return phases


def run_local_probe(
    server: ServerEndpoint,
    model: str,
    workload: list[tuple[PrefixCacheRequest, ...]],
    *,
    enabled: bool,
    output_dir: Path,
) -> dict[str, CompletionResult]:
    run_salt = uuid4().hex

    def send(request: PrefixCacheRequest) -> tuple[str, CompletionResult]:
        with requests.Session() as session:
            client = APCProbeClient(server, model, session)
            result = client.complete(request.prompt, f"{run_salt}-{request.group}", request.output_tokens)
        return request.name, result

    results = {}
    computed = {}
    for phase in workload:
        if len(phase) == 1 and phase[0].name == "chunked-cold":
            with requests.Session() as session:
                before = prefill_computed_snapshot(server, session)
                name, result = send(phase[0])
                results[name] = result
                computed[name] = wait_for_prefill_computed_tokens(server, session, before)
        elif len(phase) == 1:
            results.update([send(phase[0])])
        else:
            with ThreadPoolExecutor(max_workers=len(phase)) as executor:
                results.update(executor.map(send, phase))

    report = {
        request.name: {
            "prompt_tokens": len(request.prompt),
            "expected_cached_tokens": request.expected_hit if enabled else 0,
            "cached_tokens": results[request.name].cached_tokens,
            "output_token_ids": results[request.name].token_ids,
            "text": results[request.name].text,
            "expected_number": request.expected_number,
        }
        for phase in workload
        for request in phase
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    arm = "on" if enabled else "off"
    for name, computed_tokens in computed.items():
        report[name]["new_prefill_tokens"] = computed_tokens
    (output_dir / f"apc-function-{arm}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, row in report.items():
        assert row["cached_tokens"] == row["expected_cached_tokens"], f"{name}: {row}"
        if name in computed:
            assert computed[name] == row["prompt_tokens"], f"{name}: {row}"
        if row["expected_number"] is not None:
            number = re.match(r"\s*([+-]?\d+)\b", results[name].text)
            assert number and number.group(1) == row["expected_number"], f"{name}: {row}"
    return results
