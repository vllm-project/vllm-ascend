# SPDX-License-Identifier: Apache-2.0
"""Shared single-engine checks for context-parallel VllmRunner tests."""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.utils.network_utils import get_open_ports_list
from vllm.v1.metrics.loggers import AggregateStatLoggerBase
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.pull_request.kv_pool_watch import assert_hit_tokens, assert_no_hit, snapshot_metrics

if TYPE_CHECKING:
    from tests.e2e.conftest import VllmRunner

__all__ = [
    "CPTopologyProbe",
    "check_cp_accuracy",
    "check_cp_prefix_cache",
    "check_cp_scheduling_and_cache",
    "check_cp_spec_decode",
    "check_cp_topology",
    "cp_workload_runner_kwargs",
    "expected_cp_groups",
    "get_cp_counter",
    "start_cp_memcache_pool",
]


# 1. Worker & host topology


class CPTopologyProbe:
    """Read live parallel groups and attention implementations on each worker."""

    model_runner: Any
    _dcp_impl_attr: str | None = "dcp_group"

    def get_attention_impls(self, *, required_attr: str | None = None) -> list[Any]:
        layers = self.model_runner.vllm_config.compilation_config.static_forward_context.values()
        implementations: dict[int, Any] = {}
        for layer in layers:
            impl = getattr(layer, "impl", None)
            if impl is not None and (required_attr is None or hasattr(impl, required_attr)):
                implementations[id(impl)] = impl
        return list(implementations.values())

    def get_cp_topology(self) -> dict[str, list[int] | int]:
        from vllm.distributed import get_dcp_group, get_pcp_group, get_tp_group

        dcp_ranks = get_dcp_group().ranks
        if len(dcp_ranks) > 1 and self._dcp_impl_attr is not None:
            # A backend can identify its DCP layers even if one failed to bind its group.
            attr = self._dcp_impl_attr
            impls = [impl for impl in self.get_attention_impls() if hasattr(impl, "dcp_group") or hasattr(impl, attr)]
            assert impls, "No DCP attention implementation registered in static_forward_context"
            for impl in impls:
                group = getattr(impl, "dcp_group", None)
                assert group is not None, f"{type(impl).__name__} missing dcp_group"
                assert group.ranks == dcp_ranks
        return {
            "tp": get_tp_group().ranks,
            "pcp": get_pcp_group().ranks,
            "dcp": dcp_ranks,
            "interleave": self.model_runner.vllm_config.parallel_config.cp_kv_cache_interleave_size,
        }


def expected_cp_groups(tp_size: int, pcp_size: int, dcp_size: int) -> list[dict[str, list[int]]]:
    """Derive per-worker TP/PCP/DCP rank lists matching vLLM parallel_state (PP=1, DP=1)."""
    world_size = tp_size * pcp_size
    assert tp_size >= 1 and pcp_size >= 1 and dcp_size >= 1 and world_size % dcp_size == 0
    grid = [[p * tp_size + t for t in range(tp_size)] for p in range(pcp_size)]
    if dcp_size == 1:
        dcp_by_rank = {rank: [rank] for rank in range(world_size)}
    else:
        # vLLM transposes (pcp, tp) -> (tp, pcp) so DCP spans PCP first, then sorts each group.
        transposed = [grid[p][t] for t in range(tp_size) for p in range(pcp_size)]
        chunks = [sorted(transposed[i : i + dcp_size]) for i in range(0, world_size, dcp_size)]
        dcp_by_rank = {rank: chunk for chunk in chunks for rank in chunk}

    return [
        {
            "tp": grid[p],
            "pcp": [grid[r][t] for r in range(pcp_size)],
            "dcp": dcp_by_rank[grid[p][t]],
        }
        for p in range(pcp_size)
        for t in range(tp_size)
    ]


def check_cp_topology(runner: VllmRunner, *, tp_size: int, pcp_size: int, dcp_size: int, interleave: int) -> None:
    states = runner.model.collective_rpc("get_cp_topology")
    expected = [{**groups, "interleave": interleave} for groups in expected_cp_groups(tp_size, pcp_size, dcp_size)]
    assert states == expected, f"CP topology mismatch: {expected=}, {states=}"


# 2. Accuracy, speculative decoding & local prefix cache


def get_cp_counter(runner: VllmRunner, name: str) -> int:
    metrics = runner.model.get_metrics()
    return sum(int(metric.value) for metric in metrics if isinstance(metric, Counter) and metric.name == name)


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
    tokenizer: Any = None
    if output_prefix_tokens is not None:
        assert 0 < output_prefix_tokens <= max_tokens
        tokenizer = runner.model.get_tokenizer()

    # These IDs contain only the completion. Keep the full generation window for speculation.
    generated = runner.generate_greedy_logprobs(list(prompts), max_tokens, num_logprobs=None)
    completions = (output[:2] for output in generated)
    outputs: list[str] = []
    for prompt, (token_ids, text) in zip(prompts, completions, strict=True):
        assert token_ids, f"No tokens generated for prompt {len(outputs)}"
        if tokenizer is not None:
            text = tokenizer.decode(
                token_ids[:output_prefix_tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        assert text.strip(), f"Empty completion for prompt {len(outputs)}"
        outputs.append((prompt + text).strip())

    batch = tuple(outputs)
    goldens = [tuple(text.strip() for text in group) for group in expected]
    assert batch in goldens, f"Expected one of {goldens!r}, got {batch!r}"
    return batch


def _spec_decode_counts(runner: VllmRunner, num_speculative_tokens: int) -> tuple[int, list[int]]:
    drafts = 0
    accepted = [0] * num_speculative_tokens
    for metric in runner.model.get_metrics():
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            for position, count in enumerate(metric.values):
                accepted[position] += count
    return drafts, accepted


def check_cp_spec_decode(
    runner: VllmRunner,
    *,
    prompts: Sequence[str],
    max_tokens: int,
    expected: Sequence[Sequence[str]],
    num_speculative_tokens: int,
    output_prefix_tokens: int | None = None,
    min_acceptance_rates: Sequence[float] | None = None,
    acceptance_tolerance: float = 0.03,
) -> tuple[str, ...]:
    """Match outputs against goldens and verify draft proposals (plus optional acceptance floors)."""
    drafts_before, accepted_before = _spec_decode_counts(runner, num_speculative_tokens)
    batch = check_cp_accuracy(
        runner,
        prompts=prompts,
        max_tokens=max_tokens,
        expected=expected,
        output_prefix_tokens=output_prefix_tokens,
    )
    # A random speculative head can propose drafts without accepting any.
    drafts_after, accepted_after = _spec_decode_counts(runner, num_speculative_tokens)
    drafts = drafts_after - drafts_before
    assert drafts > 0, "No speculative drafts proposed during generation"
    if min_acceptance_rates is not None:
        rates = [(end - start) / drafts for start, end in zip(accepted_before, accepted_after, strict=True)]
        print(f"Acceptance rates per draft position: {rates}", flush=True)
        assert len(rates) == len(min_acceptance_rates), (
            f"Expected {len(min_acceptance_rates)} acceptance rates, got {len(rates)}"
        )
        for position, (actual, minimum) in enumerate(zip(rates, min_acceptance_rates, strict=True)):
            assert actual >= minimum or minimum - actual < acceptance_tolerance, (
                f"Acceptance rate at draft position {position} is {actual}, below minimum {minimum}"
            )
    return batch


def check_cp_prefix_cache(
    runner: VllmRunner,
    *,
    prompts: Sequence[str],
    max_tokens: int,
    expected: Sequence[Sequence[str]],
    virtual_block_size: int,
) -> tuple[str, ...]:
    """Match cold outputs to goldens, warm outputs to cold, and cache hits to virtual blocks."""
    cold = check_cp_accuracy(runner, prompts=prompts, max_tokens=max_tokens, expected=expected)
    hits = "vllm:prefix_cache_hits"
    before = get_cp_counter(runner, hits)
    check_cp_accuracy(runner, prompts=prompts, max_tokens=max_tokens, expected=(cold,))
    # APC reuses full virtual blocks, leaving at least the last prompt token for computation.
    tokenizer = runner.model.get_tokenizer()
    expected_hits = sum((len(tokenizer.encode(p)) - 1) // virtual_block_size * virtual_block_size for p in prompts)
    actual_hits = get_cp_counter(runner, hits) - before
    assert actual_hits == expected_hits > 0, f"Prefix cache hits: {actual_hits=}, {expected_hits=}"
    return cold


# 3. Mixed scheduling, block boundaries & cache reuse


def cp_workload_runner_kwargs(graph_mode: str, *, decode_query_len: int = 1) -> dict[str, Any]:
    """Return observability and compilation settings paired with check_cp_scheduling_and_cache."""
    assert decode_query_len > 0
    piecewise = graph_mode == "FULL_AND_PIECEWISE"
    decode_sizes = [size * decode_query_len for size in (1, 2, 4)]
    capture_sizes = sorted({*decode_sizes, 256, 512}) if piecewise else decode_sizes
    return {
        "disable_log_stats": False,
        "enable_logging_iteration_details": True,
        "cudagraph_metrics": True,
        "compilation_config": {
            "cudagraph_mode": graph_mode,
            "cudagraph_capture_sizes": capture_sizes,
        },
    }


def start_cp_memcache_pool(stack: ExitStack, case_name: str) -> dict[str, Any]:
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
    def __init__(self, runner: VllmRunner, virtual_block_size: int, *, decode_query_len: int = 1) -> None:
        assert decode_query_len > 0
        self.model = runner.model
        self.decode_query_len = decode_query_len
        # Scale with verification width so short requests stay active until the long prefill enters decode.
        self.sampling = SamplingParams(temperature=0, max_tokens=8 * decode_query_len, ignore_eos=True)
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
        self.short = self._prompt(
            "Early morning trains cross the stone bridge while fishing boats leave the harbor.",
            23,
        )
        self.medium = self._prompt(
            "Inside the workshop, potters shape wet clay on spinning wheels before stacking bowls near the kiln.",
            64,
        )
        prefix_len = min(virtual_block_size, len(self.short))
        assert len({tuple(p[:prefix_len]) for p in (self.long, self.unrelated, self.short, self.medium)}) == 4

    def _prompt(self, passage: str, length: int) -> list[int]:
        ids = self.model.get_tokenizer().encode(passage + "\n\n", add_special_tokens=False)
        assert ids, "Tokenizer returned an empty passage"
        return (ids * (length // len(ids) + 1))[:length]

    def _generate(self, *prompts: list[int], cached: int = 0, salt: str = "workload") -> list[list[int]]:
        inputs = [TokensPrompt(prompt_token_ids=ids, cache_salt=salt) for ids in prompts]
        results = self.model.generate(inputs, self.sampling, use_tqdm=False)
        tokens: list[list[int]] = []
        for ids, result in zip(prompts, results, strict=True):
            assert result.prompt_token_ids == ids
            assert result.num_cached_tokens == cached, (len(ids), result.num_cached_tokens, cached)
            generated = list(result.outputs[0].token_ids)
            assert len(generated) == self.sampling.max_tokens
            tokens.append(generated)
        return tokens

    def check_mixed_scheduling(self, *, piecewise: bool, decode_query_len: int | None = None) -> list[list[int]]:
        width = self.decode_query_len if decode_query_len is None else decode_query_len
        stats = _CPSchedulingStats(len(self.medium), len(self.long), width)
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

    def check_batch_consistency(self, mixed: list[list[int]] | None = None) -> list[list[int]]:
        """Compare mixed and block-boundary batches with cold single requests."""
        if mixed is None:
            mixed = self._generate(self.short, self.medium, self.long)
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

    def check_cache_reuse(self, long_reference: list[list[int]] | None = None, *, use_pool: bool) -> None:
        if long_reference is None:
            long_reference = self._generate(self.long)
        model = self.model
        block = self.virtual_block_size
        aligned = len(self.long) // block * block
        assert 0 < aligned <= len(self.long) - 2, f"Need a cached prefix and two tail tokens for {block=}"
        changed = self.long[:aligned] + self.unrelated[aligned:]
        changed_reference = self._generate(changed, salt="changed-cold")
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
    workload = _CPWorkload(runner, virtual_block_size, decode_query_len=decode_query_len)
    mixed = workload.check_mixed_scheduling(piecewise=piecewise)
    long_reference = workload.check_batch_consistency(mixed)
    workload.check_cache_reuse(long_reference, use_pool=use_pool)
