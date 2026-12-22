# SPDX-License-Identifier: Apache-2.0
"""Shared checks for context-parallel runners and Mooncake PD services."""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import ExitStack
from threading import Condition
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.utils.network_utils import get_open_ports_list
from vllm.v1.metrics.loggers import AggregateStatLoggerBase

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.pull_request.kv_pool_watch import assert_hit_tokens, assert_no_hit, snapshot_metrics

if TYPE_CHECKING:
    from tests.e2e.conftest import VllmRunner


# Worker topology


class CPTopologyProbe:
    """Read the groups and KV layout selected by the live worker."""

    model_runner: Any

    def get_cp_topology(self) -> dict[str, list[int] | int]:
        from vllm.distributed import get_dcp_group, get_pcp_group, get_tp_group

        return {
            "tp": get_tp_group().ranks,
            "pcp": get_pcp_group().ranks,
            "dcp": get_dcp_group().ranks,
            "interleave": self.model_runner.vllm_config.parallel_config.cp_kv_cache_interleave_size,
        }


# Output accuracy


def check_cp_accuracy(
    runner: VllmRunner,
    *,
    prompts: Sequence[str],
    max_tokens: int,
    expected: Sequence[Sequence[str]],
    output_prefix_tokens: int | None = None,
) -> tuple[str, ...]:
    """Match a complete ordered batch and return it for repeat checks."""
    assert prompts
    if output_prefix_tokens is not None:
        assert 0 < output_prefix_tokens <= max_tokens
        tokenizer = runner.model.get_tokenizer()

    # These IDs contain only the completion. Keep the full generation window for speculation.
    generated = runner.generate_greedy_logprobs(list(prompts), max_tokens, num_logprobs=None)
    outputs = []
    for prompt, (token_ids, text, _) in zip(prompts, generated, strict=True):
        assert token_ids, f"No tokens generated for prompt {len(outputs)}"
        if output_prefix_tokens is not None:
            text = tokenizer.decode(
                token_ids[:output_prefix_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        assert text.strip(), f"Empty completion for prompt {len(outputs)}"
        outputs.append((prompt + text).strip())

    batch = tuple(outputs)
    goldens = [tuple(text.strip() for text in group) for group in expected]
    assert batch in goldens, f"Expected one of {goldens!r}, got {batch!r}"
    return batch


# Scheduling and cache reuse


def start_cp_memcache_pool(stack: ExitStack, case_name: str) -> dict:
    """Start the four-card pool before the runner so the runner exits first."""
    meta_port, store_port = get_open_ports_list(2)
    config = MemcacheKVPoolConfig(
        meta_service_port=meta_port,
        config_store_port=store_port,
        standalone_dram_size="20GB",
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "5GB",
            },
        },
    )
    pool = stack.enter_context(SingleNodeMemcacheManager(config, case_name))
    stack.enter_context(patch.dict(os.environ, pool.server_envs))
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"backend": "memcache", "lookup_rpc_port": "1", "use_layerwise": False},
    }


class _CPSchedulingStats(AggregateStatLoggerBase):
    """Observe only the functional batch, after the golden run warmed up the engine."""

    def __init__(self, max_short: int, long_tokens: int, decode_query_len: int = 1) -> None:
        assert decode_query_len > 0
        self.decode_query_len = decode_query_len
        self.max_short = max_short
        self.long_tokens = long_tokens
        self.mixed = False
        self.padded_decode = False
        self.piecewise = False

    def log_engine_initialized(self) -> None:
        pass

    def record(self, scheduler_stats, iteration_stats, **kwargs) -> None:
        if scheduler_stats is None:
            return
        for step in scheduler_stats.iteration_records:
            workload = step.scheduled_workload
            if step.num_ctx_requests == 1 and step.num_generation_tokens > 0 and workload is not None:
                # With one prefill, its end position identifies the long request and excludes its final chunk.
                end = workload.sum_prefill_kv_tokens + step.num_ctx_tokens
                self.mixed |= step.num_ctx_tokens > 0 and self.max_short < end < self.long_tokens
        graph = scheduler_stats.cudagraph_stats
        if graph is not None:
            self.piecewise |= graph.runtime_mode == "PIECEWISE"
            self.padded_decode |= (
                graph.runtime_mode == "FULL"
                and getattr(graph, "is_decode", True)  # vLLM 0.35 does not report this flag.
                and graph.num_unpadded_tokens == 3 * self.decode_query_len
                and graph.num_paddings > 0
            )


class _CPWorkload:
    def __init__(self, runner: VllmRunner, virtual_block_size: int) -> None:
        self.model = runner.model
        self.sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        self.virtual_block_size = virtual_block_size
        self.long = self._prompt(
            "Each spring, melting snow feeds the river that runs through the valley. "
            "The water spreads across the floodplain, leaving a thin layer of rich soil. "
            "As the river recedes, farmers plant their fields and migrating birds return to the wetlands.",
            2085,
        )
        self.unrelated = self._prompt(
            "On clear nights, the astronomers open the dome and point the telescope at a nearby star. "
            "They record its brightness every few minutes. A small, regular dip in the light curve "
            "can reveal a planet passing in front of the star.",
            len(self.long),
        )
        assert self.long[:virtual_block_size] != self.unrelated[:virtual_block_size]
        self.short, self.medium = self.long[:23], self.unrelated[:64]

    def _prompt(self, passage: str, length: int) -> list[int]:
        ids = self.model.get_tokenizer().encode(passage + "\n\n", add_special_tokens=False)
        assert ids, "Tokenizer returned an empty passage"
        return (ids * (length // len(ids) + 1))[:length]

    def _generate(self, *prompts: list[int], cached: int = 0, salt: str = "workload") -> list[list[int]]:
        inputs = [TokensPrompt(prompt_token_ids=ids, cache_salt=salt) for ids in prompts]
        results = self.model.generate(inputs, self.sampling, use_tqdm=False)
        tokens = []
        for ids, result in zip(prompts, results, strict=True):
            assert result.prompt_token_ids == ids
            assert result.num_cached_tokens == cached, (len(ids), result.num_cached_tokens, cached)
            generated = list(result.outputs[0].token_ids)
            assert len(generated) == self.sampling.max_tokens
            tokens.append(generated)
        return tokens

    def check_mixed_scheduling(self, *, piecewise: bool, decode_query_len: int) -> list[list[int]]:
        stats = _CPSchedulingStats(len(self.medium), len(self.long), decode_query_len)
        loggers = self.model.llm_engine.logger_manager.stat_loggers
        loggers.append(stats)
        try:
            mixed = self._generate(self.short, self.medium, self.long)
        finally:
            loggers.remove(stats)
        assert stats.mixed, "No iteration mixed unfinished long prefill with decode"
        assert stats.padded_decode, "No FULL graph padded a three-request decode batch"
        if piecewise:
            assert stats.piecewise, "No PIECEWISE graph used during prefill"
        return mixed

    def check_batch_consistency(self, mixed: list[list[int]]) -> list[list[int]]:
        """Compare mixed and block-boundary batches with cold single requests."""
        block = self.virtual_block_size
        # Keep the first blocks distinct so each boundary request starts cold.
        edges = [
            self._prompt(f"{day} is market day in the village. Families bring fresh produce to the square.", size)
            for day, size in zip(("Monday", "Friday", "Sunday"), (block - 1, block, block + 1), strict=True)
        ]
        boundary = self._generate(*edges)
        short_out, medium_out, long_out = mixed
        prompts = [self.short, self.medium, *edges]
        for ids, expected in zip(prompts, [short_out, medium_out, *boundary], strict=True):
            assert self._generate(ids, salt="single") == [expected], f"Batch mismatch at {len(ids)} tokens"

        # Keep the shared prefix cold for the changed-tail reference below.
        long_reference = self._generate(self.long, salt="long-cold")
        assert long_reference == [long_out], f"Batch mismatch at {len(self.long)} tokens"
        return long_reference

    def check_cache_reuse(self, long_reference: list[list[int]], *, use_pool: bool) -> None:
        model = self.model
        block = self.virtual_block_size
        aligned = len(self.long) // block * block
        assert 0 < aligned <= len(self.long) - 2, f"Need a cached prefix and two tail tokens for {block=}"
        changed = self.long[:aligned] + self.unrelated[aligned:]
        changed_reference = self._generate(changed, salt="single")
        # Each reference shares the same complete prefix and needs its own cold cache.
        tails = [self.long[: aligned + n] for n in (1, 2)]
        cold_tails = [self._generate(p, salt=f"cold-{len(p)}") for p in tails]

        before = snapshot_metrics(model)
        assert self._generate(self.long, cached=aligned) == long_reference
        assert self._generate(changed, cached=aligned) == changed_reference
        for prompt, cold in zip(tails, cold_tails, strict=True):
            assert self._generate(prompt, cached=aligned) == cold, f"APC mismatch at {len(prompt)} tokens"
        assert_no_hit(before, snapshot_metrics(model), tag="local APC")

        if use_pool:
            reset = model.reset_prefix_cache(reset_running_requests=True, reset_connector=False)
            assert reset, "Local APC reset failed"
            before = snapshot_metrics(model)
            assert self._generate(self.long, cached=aligned) == long_reference
            after = snapshot_metrics(model)
            assert_hit_tokens(before, after, expected=aligned, tag="CP pool")
            assert after.load_keys > before.load_keys, "No AscendStore backend reads after local APC reset"

        before = snapshot_metrics(model)
        self._generate(self.unrelated)
        assert_no_hit(before, snapshot_metrics(model), tag="unrelated prefix")


def check_cp_scheduling_and_cache(
    runner: VllmRunner, *, virtual_block_size: int, use_pool: bool, piecewise: bool, decode_query_len: int = 1
) -> None:
    """Exercise mixed scheduling, block boundaries and cache reuse on one engine.

    For speculative decoding, pass the per-request verification width including the bonus token.
    """
    workload = _CPWorkload(runner, virtual_block_size)
    mixed = workload.check_mixed_scheduling(piecewise=piecewise, decode_query_len=decode_query_len)
    long_reference = workload.check_batch_consistency(mixed)
    workload.check_cache_reuse(long_reference, use_pool=use_pool)


# Mooncake PD transfer


def _get_prompt_token_metrics(url: str) -> dict[str, int]:
    response = requests.get(f"{url}/metrics", timeout=30)
    response.raise_for_status()
    counts = {
        sample.labels["source"]: int(sample.value)
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "vllm:prompt_tokens_by_source_total"
    }
    assert {"local_compute", "local_cache_hit", "external_kv_transfer"} <= counts.keys(), counts
    return counts


class MooncakeReadTracker:
    """Correlate single-prompt completions with successful READs on the D workers."""

    # The engine appends the prompt index and an optional random suffix to the completion ID.
    _read = re.compile(
        r"KV cache transfer for requests \['(cmpl-[^']+)-0(?:-[0-9a-f]{8})?'\] took .*?"
        r"\((\d+) ranges, (\d+) bytes\)\. local_ip \S+ local_device_id (\d+)\b"
    )

    def __init__(self, dcp_size: int, interleave: int) -> None:
        self.dcp_size = dcp_size
        self.interleave = interleave
        self._ranks: dict[str, set[int]] = {}
        self._unparsed: str | None = None
        self._ready = Condition()

    def record(self, line: str) -> None:
        match = self._read.search(line)
        if not match:
            if "KV cache transfer" in line:
                with self._ready:
                    self._unparsed = line.strip()[:300]
            return
        request_id, ranges, size, rank = match.groups()
        if int(ranges) > 0 and int(size) > 0:
            with self._ready:
                self._ranks.setdefault(request_id, set()).add(int(rank))
                self._ready.notify_all()

    def check_transfer(
        self,
        request_id: str,
        before: dict[str, int],
        after: dict[str, int],
        prompt_tokens: int,
        *,
        warm: bool,
        timeout: float = 10,
    ) -> None:
        local = after["local_cache_hit"] - before["local_cache_hit"]
        remote = after["external_kv_transfer"] - before["external_kv_transfer"]
        computed = after["local_compute"] - before["local_compute"]
        assert local > 0 if warm else local == 0, f"Unexpected D cache hits: {warm=}, {local=}"
        assert remote > 0 and 0 <= computed <= 1, f"D transfer or recompute mismatch: {remote=}, {computed=}"
        assert local + remote + computed == prompt_tokens, (local, remote, computed, prompt_tokens)

        # D replays the last token. Only shards owning tokens in [local, prompt_tokens - 1) need a READ.
        first = local // self.interleave
        last = (prompt_tokens - 2) // self.interleave
        expected = {block % self.dcp_size for block in range(first, last + 1)}
        with self._ready:
            received = self._ranks.setdefault(request_id, set())
            assert expected and self._ready.wait_for(lambda: expected <= received, timeout), (
                f"Missing Mooncake READ for {request_id}: {expected=}, {received=}. "
                f"Check INFO logging and the READ log format. Last unparsed transfer: {self._unparsed!r}"
            )


def check_mooncake_pd_transfer(
    model: str,
    p_url: str,
    d_url: str,
    *,
    reads: MooncakeReadTracker,
    golden_prompts: Sequence[str],
    expected: Sequence[str],
    transfer_prompts: Sequence[str],
    max_tokens: int,
) -> None:
    """Check a whole golden batch on D, then compare individual direct and PD requests."""

    def complete(url: str, prompt: str | Sequence[str], **kwargs):
        response = requests.post(
            f"{url}/v1/completions",
            json={"model": model, "prompt": prompt, "temperature": 0, "max_tokens": max_tokens, **kwargs},
            timeout=180,
        )
        assert response.ok, f"{url}: HTTP {response.status_code}: {response.text}"
        return response.json()

    def checked_text(result: dict) -> str:
        assert result["usage"]["completion_tokens"] == max_tokens, result["usage"]
        text = result["choices"][0]["text"]
        assert text.strip(), "Empty completion"
        return text

    before = _get_prompt_token_metrics(d_url)
    # Keep the calibrated batch, single-request references and cold transfers in separate caches.
    choices = complete(d_url, golden_prompts, cache_salt="golden")["choices"]
    batch = [(p + c["text"]).strip() for p, c in zip(golden_prompts, choices, strict=True)]
    assert batch == [s.strip() for s in expected]

    references = [checked_text(complete(d_url, prompt, cache_salt="reference")) for prompt in transfer_prompts]
    d_metrics = _get_prompt_token_metrics(d_url)
    assert d_metrics["external_kv_transfer"] == before["external_kv_transfer"], "Direct D used remote KV"

    def transfer(prompt: str, reference: str, previous: dict[str, int], *, warm: bool) -> dict[str, int]:
        prefill = complete(p_url, prompt, max_tokens=1, kv_transfer_params={"do_remote_decode": True})
        params = prefill.get("kv_transfer_params")
        assert params and params.get("do_remote_prefill") and any(params.get("remote_block_ids", [])), prefill
        decoded = complete(d_url, prompt, kv_transfer_params=params)
        assert checked_text(decoded) == reference
        current = _get_prompt_token_metrics(d_url)
        reads.check_transfer(decoded["id"], previous, current, prefill["usage"]["prompt_tokens"], warm=warm)
        return current

    # Requests are serial, so each D snapshot starts the next transfer's measurement.
    for prompt, reference in zip(transfer_prompts, references, strict=True):
        d_metrics = transfer(prompt, reference, d_metrics, warm=False)
    # The final prompt spans a complete DCP block and an unaligned tail.
    p_before = _get_prompt_token_metrics(p_url)
    transfer(transfer_prompts[-1], references[-1], d_metrics, warm=True)
    assert _get_prompt_token_metrics(p_url)["local_cache_hit"] > p_before["local_cache_hit"], "No APC hit on P"
