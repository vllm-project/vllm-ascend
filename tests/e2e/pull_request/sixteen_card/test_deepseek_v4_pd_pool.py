# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4 Flash W4A8 MTP 1P1D PD disaggregation with a KV cache pool.

Extends the plain 1P1D PD case in ``test_deepseek_v4_pd.py`` (PR #24455) with
the pool-watch coverage of PR #22849, on the same 16-die A3 host (prefiller on
dies 0-7, decoder on dies 8-15, both TP8).

Leg A serves PD with a Memcache KV cache pool: each role runs
``MultiConnector`` combining ``MooncakeConnectorV2`` (the live P -> D
transfer) with an ``AscendStoreConnector`` child (pool reuse), following the
official DeepSeek-V PD pooling recipe (prefill ``use_layerwise: true``,
decode ``false``). Leg B keeps the same PD deployment without the pool child
and with the prefiller's local prefix cache as the control group, mirroring
the colocated pool-watch A/B structure of PR #22849.

Functional oracles (PR #22849 parity): the R1 cold write -> R2/R3 exact
hit-token count (16,384 for the lcm-aligned 16,388-token prompt) -> R4
disjoint-prompt isolation sequence on the prefiller's external pool hits,
the fact answer on every round, the PD transfer itself (non-empty
``remote_block_ids``), and decoder MTP activity. Bit-exact pool-hit versus
local-hit token equality is not asserted for the same reason PR #22849
dropped it: MTP splits the tail between cold and cached generations.

Performance oracle: the pool leg's proxy input throughput must stay within
``AB_THROUGHPUT_LIMIT`` (85%) of the control leg, using the same
2-warmup-rounds + 32-requests-at-concurrency-16 protocol on a ~90% pool-hit
prompt (36,408 tokens) as PR #22849.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DisaggPDProxy, RemotePDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import PROMPTS_SHORT

MODEL = os.environ.get("DEEPSEEK_V4_MTP_MODEL_PATH", "gdydems/DeepSeek-V4-Flash-w4a8-mtp")
SERVED_MODEL_NAME = "dsv4-pd-pool"

TENSOR_PARALLEL_SIZE = 8
NUM_SPECULATIVE_TOKENS = 1
BLOCK_SIZE = 128

# kv_port is a per-role base port; the connector adds rank offsets.
PREFILL_KV_PORT = 26010
DECODE_KV_PORT = 27010

# Pool-hit geometry, identical to PR #22849: 16,388 = lcm(16,384) + 4, so the
# MTP-trimmed prompt still keeps exactly 16,384 transferable hit tokens.
LCM_BLOCK_SIZE = 16384
HIT_PROMPT_TOKENS = LCM_BLOCK_SIZE + 4
# Two lcm blocks plus a tail -> 32,768 / 36,408 = ~90% hit for the timed leg.
PERF_PROMPT_TOKENS = 2 * LCM_BLOCK_SIZE + 2 * LCM_BLOCK_SIZE // 9
MAX_MODEL_LEN = PERF_PROMPT_TOKENS + 128
BATCHED_TOKENS = 4096
EXPECTED_HIT_TOKENS = LCM_BLOCK_SIZE

# Fact-question oracle shared with PR #22849: the secret repeats through the
# cached prefix and the answer can only come from KV the prefiller produced.
POOL_SECRET = "8"
CONTROL_SECRET = "7"
FACT_REPEATS = 10
ANSWER_RE = re.compile(r"answer\s*:\s*\$?\s*(-?\d+)")
# Disjoint-prompt padding shares no 128-token block with the hit prompt.
FACT_PADDING = "This paragraph is padding for a long context test. "
DISJOINT_PADDING = "An unrelated filler passage keeps this context separate. "

# A/B throughput protocol, identical to PR #22849.
AB_THROUGHPUT_LIMIT = 0.85
AB_WARMUP_ROUNDS = 2
AB_WARMUP_REQUESTS = 2
AB_CONCURRENCY = 16
AB_REQUESTS = AB_CONCURRENCY * 2
AB_PERF_SETTLE_SECONDS = 1.0
AB_LEG_GAP_SECONDS = 10
# The PD connector pins a finished request's KV blocks for the KV lease
# window (default 120s, heartbeat-driven release every lease/6 = 20s), so
# the prefiller's local prefix cache can only serve a repeat request after
# the blocks were released back to the cache. Wait out two heartbeat
# intervals before the control leg's repeat request.
LEASE_RELEASE_SETTLE_SECONDS = 2 * 120 // 6

HITS_METRICS = ("vllm:external_prefix_cache_hits", "vllm:external_prefix_cache_hits_total")
QUERIES_METRICS = ("vllm:external_prefix_cache_queries", "vllm:external_prefix_cache_queries_total")
LOCAL_HITS_METRICS = ("vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total")


def _pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                # 16 ranks across the prefiller and decoder contribute DRAM.
                "ock.mmc.local_service.dram.size": "5GB",
            },
        },
    )


def _server_args(port: int, kv_role: str, kv_port: int, engine_id: str, use_pool: bool) -> list[str]:
    """Build one ``vllm serve`` command for the given PD role.

    The shared settings mirror the plain PD case: ascend W4A8 quantization,
    the deepseek_v4 tokenizer, block size 128, the int8 indexer KV, and one
    MTP draft token on both roles. The pool leg adds the AscendStoreConnector
    child (official DeepSeek-V PD pooling recipe: prefill layerwise, decode
    not); the control leg keeps only the transfer child and the prefiller's
    local prefix cache, mirroring the colocated pool-watch control group.
    """
    children = [
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": kv_role,
            "kv_port": str(kv_port),
        }
    ]
    if use_pool:
        children.append(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": kv_role,
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "0",
                    "use_layerwise": kv_role == "kv_producer",
                },
            }
        )
    kv_transfer_config = {
        "kv_connector": "MultiConnector",
        "kv_role": kv_role,
        "kv_port": str(kv_port),
        "engine_id": engine_id,
        "kv_connector_extra_config": {"connectors": children},
    }
    args = [
        MODEL,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--enable-request-id-headers",
        "--tensor-parallel-size",
        str(TENSOR_PARALLEL_SIZE),
        "--enable-expert-parallel",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        str(BATCHED_TOKENS),
        "--gpu-memory-utilization",
        "0.9",
        "--quantization",
        "ascend",
        "--tokenizer-mode",
        "deepseek_v4",
        "--block-size",
        str(BLOCK_SIZE),
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "int8"}),
        "--speculative-config",
        json.dumps({"num_speculative_tokens": NUM_SPECULATIVE_TOKENS, "method": "mtp"}),
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
    ]
    if kv_role == "kv_producer":
        # The control group's prefiller keeps its local prefix cache; the pool
        # leg replaces it with the external pool (PR #22849 parity).
        args.append("--no-enable-prefix-caching" if use_pool else "--enable-prefix-caching")
    else:
        args.append("--no-enable-prefix-caching")
    if kv_role == "kv_producer":
        # The prefiller only runs prefill steps; eager skips graph capture it
        # would never replay.
        args.append("--enforce-eager")
    else:
        args.extend(("--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})))
    return args


@contextmanager
def _pd_deployment(use_pool: bool, case_name: str):
    prefill_port, decode_port, proxy_port = get_open_port(), get_open_port(), get_open_port()
    servers = [
        _server_args(prefill_port, "kv_producer", PREFILL_KV_PORT, "0", use_pool),
        _server_args(decode_port, "kv_consumer", DECODE_KV_PORT, "1", use_pool),
    ]
    with ExitStack() as stack:
        pool_envs: dict[str, str] = {"PYTHONHASHSEED": "0"}
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_pool_config(), case_name))
            pool_envs.update(pool.server_envs)
        stack.enter_context(
            RemotePDServer(
                servers,
                env_dict={"VLLM_SERVER_DEV_MODE": "1"},
                env_dicts=[dict(pool_envs), dict(pool_envs)],
            )
        )
        proxy = stack.enter_context(
            DisaggPDProxy(
                port=proxy_port,
                prefiller_ports=[prefill_port],
                decoder_ports=[decode_port],
            )
        )
        print(f"[pd_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield SimpleNamespace(
            proxy=proxy,
            prefill_port=prefill_port,
            decode_port=decode_port,
        )


def _completion(url: str, prompt: Any, *, max_tokens: int, **kwargs) -> dict:
    response = requests.post(
        url,
        json={
            "model": SERVED_MODEL_NAME,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            **kwargs,
        },
        timeout=1800,
    )
    response.raise_for_status()
    return response.json()


def _proxy_text(dep: SimpleNamespace, prompt: Any, *, max_tokens: int) -> str:
    result = _completion(dep.proxy.url_for("v1", "completions"), prompt, max_tokens=max_tokens)
    return result["choices"][0]["text"]


def _metrics(port: int) -> dict[str, float]:
    """Sum the per-name metric samples exposed by one engine's /metrics."""
    response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=60)
    response.raise_for_status()
    sums: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            sums[sample.name] = sums.get(sample.name, 0.0) + sample.value
    return sums


def _external_hits(prefill_port: int) -> float:
    return sum(_metrics(prefill_port).get(name, 0.0) for name in HITS_METRICS)


def _local_hits(prefill_port: int) -> float:
    return sum(_metrics(prefill_port).get(name, 0.0) for name in LOCAL_HITS_METRICS)


def _wait_for_delta(
    reader: Any,
    baseline: float,
    expected: float,
    *,
    timeout: float = 60.0,
    interval: float = 2.0,
) -> float:
    """Poll a cumulative metric until its delta reaches *expected*.

    The api-server's Prometheus gauges update asynchronously with the engine
    stats cadence, so a delta read right after a request returns may still be
    stale; poll until the delta converges (or the timeout expires, which the
    caller turns into an assertion failure with the stale value).
    """
    deadline = time.monotonic() + timeout
    while True:
        delta = reader() - baseline
        if delta >= expected or time.monotonic() >= deadline:
            return delta
        time.sleep(interval)


def _draft_count(decode_port: int) -> float:
    return _metrics(decode_port).get("vllm:spec_decode_num_drafts_total", 0.0)


def _extract_answer(text: str, tag: str) -> str:
    match = ANSWER_RE.search(text)
    if match is None:
        match = re.search(r"-?\d+", text)
    assert match is not None, f"[{tag}] no answer in output: {text!r}"
    return match.group(1)


def _build_fact_prompt(
    tokenizer: Any,
    target_tokens: int,
    secret: str,
    padding: str,
) -> list[int]:
    """Token-id prompt with the secret fact repeating through the prefix.

    Same construction as PR #22849's build_pool_accuracy_prompt: the fact
    repeats evenly in the cached prefix and a trailing padding gap keeps the
    question away from the last fact.
    """
    fact = f"The secret number is {secret}. "
    question = "\nQuestion: What is the secret number? The secret number is"
    unit = len(tokenizer.encode(padding, add_special_tokens=False))
    fact_unit = len(tokenizer.encode(fact, add_special_tokens=False))
    gaps = FACT_REPEATS + 1
    repeats = max(1, (target_tokens - FACT_REPEATS * fact_unit) // (gaps * unit))
    counts = [repeats] * gaps

    def _render() -> str:
        parts: list[str] = []
        for index, count in enumerate(counts):
            parts.append(padding * count)
            if index < FACT_REPEATS:
                parts.append(fact)
        parts.append(question)
        return "".join(parts)

    while True:
        ids = tokenizer.encode(_render(), add_special_tokens=False)
        missing = target_tokens - len(ids)
        if missing <= 0:
            break
        step = missing // (gaps * unit)
        if step:
            counts = [count + step for count in counts]
        else:
            counts[counts.index(min(counts))] += 1
    assert len(ids) >= target_tokens, f"prompt {len(ids)} < target {target_tokens}"
    assert len(ids) <= MAX_MODEL_LEN - 32, f"prompt {len(ids)} exceeds max_model_len-32"
    return ids


def _assert_transfer_live(dep: SimpleNamespace) -> None:
    """The P -> D hand-off must keep working with or without the pool child."""
    prompt = PROMPTS_SHORT[0]
    prefill = _completion(
        f"http://127.0.0.1:{dep.prefill_port}/v1/completions",
        prompt,
        max_tokens=1,
        min_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )
    transfer = prefill["kv_transfer_params"]
    assert transfer["do_remote_prefill"], "Prefiller did not flag remote prefill"
    assert transfer["remote_block_ids"], "Prefiller returned no remote blocks to transfer"
    decoded = _completion(
        f"http://127.0.0.1:{dep.decode_port}/v1/completions",
        prompt,
        max_tokens=8,
        kv_transfer_params=transfer,
    )
    assert decoded["choices"][0]["text"], "Decoder produced an empty completion from transferred KV"


def _assert_hit_sequence(dep: SimpleNamespace, prompt_ids: list[int], disjoint_ids: list[int]) -> None:
    """R1 cold write -> R2/R3 exact hit tokens -> R4 disjoint isolation."""
    tag = "dsv4-pd-pool"

    # R1: cold write; the answer proves the pool-write path stays correct.
    text_r1 = _proxy_text(dep, prompt_ids, max_tokens=16)
    assert _extract_answer(text_r1, f"{tag} R1") == POOL_SECRET
    hits_r1 = _external_hits(dep.prefill_port)

    # R2: first hit must report exactly the lcm-aligned hit-token count.
    text_r2 = _proxy_text(dep, prompt_ids, max_tokens=16)
    delta_r2 = _wait_for_delta(lambda: _external_hits(dep.prefill_port), hits_r1, EXPECTED_HIT_TOKENS)
    assert delta_r2 == EXPECTED_HIT_TOKENS, (
        f"[{tag} R2] external hit tokens {delta_r2:.0f} != expected {EXPECTED_HIT_TOKENS}"
    )
    assert _extract_answer(text_r2, f"{tag} R2") == POOL_SECRET

    # R3: a repeated hit must not decay.
    text_r3 = _proxy_text(dep, prompt_ids, max_tokens=16)
    hits_r2 = hits_r1 + delta_r2
    delta_r3 = _wait_for_delta(lambda: _external_hits(dep.prefill_port), hits_r2, EXPECTED_HIT_TOKENS)
    assert delta_r3 == EXPECTED_HIT_TOKENS, (
        f"[{tag} R3] external hit tokens {delta_r3:.0f} != expected {EXPECTED_HIT_TOKENS}"
    )
    assert _extract_answer(text_r3, f"{tag} R3") == POOL_SECRET

    # R4: a disjoint prompt must not hit (key isolation). R2/R3 already
    # converged, so any further increment belongs to this round.
    hits_r3 = hits_r2 + delta_r3
    text_r4 = _proxy_text(dep, disjoint_ids, max_tokens=16)
    delta_r4 = _wait_for_delta(lambda: _external_hits(dep.prefill_port), hits_r3, expected=1e9, timeout=6.0)
    assert delta_r4 == 0, f"[{tag} R4] isolation failed: disjoint prompt hit {delta_r4:.0f} external tokens"
    assert _extract_answer(text_r4, f"{tag} R4") == CONTROL_SECRET


def _assert_control_hit(dep: SimpleNamespace, prompt_ids: list[int]) -> None:
    """The control leg's prefiller must serve the prefix from local cache."""
    tag = "dsv4-pd-control"
    _proxy_text(dep, prompt_ids, max_tokens=16)
    # Wait out the KV lease heartbeat before repeating: the prefiller pins
    # the finished request's blocks for the transfer lease window, and the
    # repeat request's prefix lookup only sees blocks already released back
    # to the local cache (round 2: 32,788 tokens queried, 0 hit).
    time.sleep(LEASE_RELEASE_SETTLE_SECONDS)
    before = _local_hits(dep.prefill_port)
    text = _proxy_text(dep, prompt_ids, max_tokens=16)
    delta = _wait_for_delta(lambda: _local_hits(dep.prefill_port), before, expected=1)
    if delta <= 0:
        exposed = {name: value for name, value in _metrics(dep.prefill_port).items() if "cache" in name}
        print(f"[{tag}] cache metrics exposed by the prefiller: {exposed}", flush=True)
    assert delta > 0, f"CONTROL_DEFECT: control leg got no local prefix-cache hit ({delta:.0f} tokens)"
    assert _extract_answer(text, tag) == POOL_SECRET


def _run_proxy_wave(dep: SimpleNamespace, prompt_ids: list[int], count: int) -> None:
    """Send *count* requests at AB_CONCURRENCY through the proxy."""
    with ThreadPoolExecutor(max_workers=AB_CONCURRENCY) as executor:
        list(executor.map(lambda _: _proxy_text(dep, prompt_ids, max_tokens=1), range(count)))


def _perf_throughput(dep: SimpleNamespace, prompt_ids: list[int]) -> float:
    """Input throughput for 32 requests at concurrency 16 (PR #22849 parity)."""
    for _ in range(AB_WARMUP_ROUNDS):
        _run_proxy_wave(dep, prompt_ids, AB_WARMUP_REQUESTS)
    time.sleep(AB_PERF_SETTLE_SECONDS)
    begin = time.perf_counter()
    _run_proxy_wave(dep, prompt_ids, AB_REQUESTS)
    elapsed = time.perf_counter() - begin
    return AB_REQUESTS * len(prompt_ids) / elapsed


def _run_leg(
    use_pool: bool,
    case_name: str,
    prompt_ids: list[int],
    disjoint_ids: list[int],
    perf_ids: list[int],
) -> float:
    with _pd_deployment(use_pool, case_name) as dep:
        _assert_transfer_live(dep)
        if use_pool:
            _assert_hit_sequence(dep, prompt_ids, disjoint_ids)
        else:
            _assert_control_hit(dep, prompt_ids)
        for prompt in PROMPTS_SHORT:
            assert _proxy_text(dep, prompt, max_tokens=16), f"empty completion for {prompt!r}"
        assert _draft_count(dep.decode_port) > 0, "Decoder ran no MTP draft steps"
        throughput = _perf_throughput(dep, perf_ids)
    print(f"[pd_pool_leg] {case_name} throughput={throughput:.1f} tok/s", flush=True)
    return throughput


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,prefix_caching",
    parallel="TP,EP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_w4a8_1p1d_tp8_mtp_memcache_pool() -> None:
    """Verify PD pooling hits, isolation, answers, transfer, MTP, and A/B throughput."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = _build_fact_prompt(tokenizer, HIT_PROMPT_TOKENS, POOL_SECRET, FACT_PADDING)
    disjoint_ids = _build_fact_prompt(tokenizer, HIT_PROMPT_TOKENS, CONTROL_SECRET, DISJOINT_PADDING)
    perf_ids = _build_fact_prompt(tokenizer, PERF_PROMPT_TOKENS, POOL_SECRET, FACT_PADDING)

    # Control leg first, so the pool leg starts from a clean device state.
    control = _run_leg(False, "dsv4_pd_pool_b", prompt_ids, disjoint_ids, perf_ids)
    time.sleep(AB_LEG_GAP_SECONDS)
    pooled = _run_leg(True, "dsv4_pd_pool_a", prompt_ids, disjoint_ids, perf_ids)

    assert pooled >= control * AB_THROUGHPUT_LIMIT, (
        f"pool leg throughput {pooled:.1f} tok/s < {AB_THROUGHPUT_LIMIT:.0%} of control {control:.1f} tok/s"
    )
