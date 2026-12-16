# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Paired APC scenarios for the 1P1D Mooncake pull topology."""

import ast
import json
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfig, RankInfo
from tests.e2e.common.multi_node.external_dp.runtime import (
    ExternalDPProxyLauncher,
    ExternalDPServerManager,
    proxy_server_health_url,
    rank_health_url,
    rank_log_file,
    wait_ranks_ready,
)
from tests.e2e.common.multi_node.external_dp.utils import wait_http_unready
from tests.e2e.common.multi_node.utils import ProxyServer
from tests.e2e.common.prefix_cache_probe import (
    APCProbeClient,
    CacheGeometry,
    CompletionResult,
    assert_cache_hit,
    assert_same_output,
    cache_geometry,
    make_prefix,
    set_prefix_caching,
)

logger = logging.getLogger(__name__)

LOCAL_HITS = "vllm:prefix_cache_hits_total"
LOCAL_COMPUTE = "vllm:prompt_tokens_by_source_total"
EXTERNAL_QUERIES = "vllm:external_prefix_cache_queries_total"
EXTERNAL_HITS = "vllm:external_prefix_cache_hits_total"
PULL_LINE = re.compile(r"KV cache transfer for requests (\[[^\]]*\]) took [\d.]+ ms \((\d+) ranges, (\d+) bytes\)")
PULL_ERRORS = ("Mooncake transfer task failed", "Mooncake batch pull failed", "Mooncake D receive failed")


def _publish(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}-{uuid4().hex}")
    tmp.write_text(content, encoding="utf-8")
    deadline = time.monotonic() + 1
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except PermissionError:
        # Reads on Windows can briefly see a sharing violation during replace.
        if os.name != "nt":
            raise
        return None


def _wait(description: str, timeout: float, condition: Callable[[], str | int | None]) -> str | int:
    deadline = time.monotonic() + timeout
    while True:
        value = condition()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {description}")
        time.sleep(0.25)


def pair_directory(root: Path, node: int, timeout: float) -> Path:
    """Match the current pytest invocations even when AOP reuses LOG_PREFIX."""
    root.mkdir(parents=True, exist_ok=True)
    nonce = uuid4().hex
    if node == 0:
        run_dir = root / nonce
        run_dir.mkdir()
        _publish(root / "offer", nonce)
        worker_nonce = _wait("decode acknowledgement of this APC invocation", timeout, lambda: _read(run_dir / "ack"))
        _publish(run_dir / "confirmed", str(worker_nonce))
        return run_dir

    acknowledged = None

    def _join_latest() -> str | None:
        nonlocal acknowledged
        offer = _read(root / "offer")
        if not offer:
            return None
        run_dir = root / offer
        if acknowledged != offer:
            # The prior trial may still have its offer on disk. Its confirmation
            # cannot match this worker invocation's freshly generated nonce.
            _publish(run_dir / "ack", nonce)
            acknowledged = offer
        return offer if _read(run_dir / "confirmed") == nonce else None

    return root / str(_wait("prefill confirmation of this APC invocation", timeout, _join_latest))


class PhaseSync:
    """Release either peer promptly on an error and wait for both to stop before reuse."""

    def __init__(self, path: Path, node: int, timeout: float):
        self.path = path
        self.node = node
        self.timeout = timeout
        self.path.mkdir(exist_ok=True)

    def publish(self, marker: str, content: str = "1") -> None:
        _publish(self.path / f"{marker}-{self.node}", content)

    def check_peer(self) -> None:
        peer = 1 - self.node
        failure = _read(self.path / f"failed-{peer}")
        if failure:
            raise RuntimeError(f"APC {self.path.name} peer node {peer} failed: {failure}")

    def wait_peer(self, marker: str, *, check_local: Callable[[], None] | None = None) -> str:
        peer = 1 - self.node

        def _check() -> str | None:
            self.check_peer()
            if check_local is not None:
                check_local()
            return _read(self.path / f"{marker}-{peer}")

        return str(_wait(f"node {peer} {marker} for APC {self.path.name}", self.timeout, _check))


def _configure_arm(config: ExternalDPConfig, roles: tuple[RankInfo, RankInfo], enabled: tuple[bool, bool]):
    templates = list(config.launch_templates)
    for rank, apc_enabled in zip(roles, enabled, strict=True):
        template = templates[rank.node_index]
        args = set_prefix_caching(template.server_cmd_template, apc_enabled)
        transfer_index = args.index("--kv-transfer-config") + 1
        transfer = json.loads(args[transfer_index])
        connector_extra = transfer.get("kv_connector_extra_config", {})
        if transfer["kv_connector"] != "MooncakeConnectorV2" or connector_extra.get("use_layerwise", False):
            raise ValueError("PD APC scenarios require MooncakeConnectorV2 pull")
        if rank.role == "decoder":
            transfer["kv_load_failure_policy"] = "fail"
        args[transfer_index] = json.dumps(transfer)
        templates[rank.node_index] = replace(template, server_cmd_template=args)
    return replace(config, launch_templates=templates)


def _metrics(session: requests.Session, server: ProxyServer, names: tuple[str, ...]) -> dict[str, float]:
    response = session.get(server.url_for("metrics"), timeout=10)
    response.raise_for_status()
    totals: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name not in names:
                continue
            if sample.name == LOCAL_COMPUTE and sample.labels.get("source") != "local_compute":
                continue
            totals[sample.name] = totals.get(sample.name, 0) + sample.value
    missing = set(names) - totals.keys()
    if missing:
        raise AssertionError(f"Missing metrics from {server.url_for('metrics')}: {sorted(missing)}")
    return totals


def _satisfy_metrics(session, server, before, validate):
    names = tuple(before)
    last = {}

    def _measure() -> bool:
        current = _metrics(session, server, names)
        for name in names:
            last[name] = current[name] - before[name]
        assert all(value >= 0 for value in last.values()), f"APC counters reset during probe: {last}"
        return validate(last)

    try:
        _wait(f"expected deltas at {server.url_for('metrics')}", 20, _measure)
    except TimeoutError as exc:
        raise AssertionError(f"{exc}; observed deltas: {last}") from exc
    return last


def pull_bytes(log: str, marker: str) -> int:
    """Attribute positive-byte Pull-worker success to this exact D request ID."""
    identity = re.compile(rf"(?<![\w-])cmpl-{re.escape(marker)}(?:-[\w-]+)?(?![\w-])")
    size = 0
    for line in log.splitlines():
        if not identity.search(line):
            continue
        if any(error in line for error in PULL_ERRORS):
            raise AssertionError(f"Mooncake pull reported failure for {marker}: {line}")
        match = PULL_LINE.search(line)
        if match and any(identity.fullmatch(request_id) for request_id in ast.literal_eval(match[1])):
            if int(match[2]) > 0:
                size += int(match[3])
    return size


def _wait_pull(decode_log: Path, marker: str) -> int:
    def _transferred_bytes() -> int:
        try:
            log = decode_log.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return 0
        return pull_bytes(log, marker)

    return int(_wait(f"positive-byte Mooncake pull for {marker} in {decode_log}", 20, _transferred_bytes))


@dataclass(frozen=True)
class PDProbe:
    name: str
    prompt: list[int]
    expected_hits: int
    primer: list[int] | None = None
    chunked: bool = False


def _functional_workload(
    client: APCProbeClient,
    geometry: CacheGeometry,
    args: list[str],
    output_tokens: int,
    *,
    chunked: bool,
) -> tuple[list[PDProbe], list[PDProbe]]:
    block, unit = geometry.block_size, geometry.hit_unit
    max_model_len = int(args[args.index("--max-model-len") + 1])
    prefix = make_prefix(client, max(block + 1, unit))
    primer_marker = client.tokenize(" January")[0]
    probe_marker = client.tokenize(" Sunday")[0]
    assert primer_marker != probe_marker, "Probe suffixes must diverge at the prefix boundary"
    suffix = client.tokenize("\nWhat is the code at the start of this log? Answer: The code is")
    shared = prefix[:unit]
    hot = shared + [probe_marker] + suffix
    # The stateful P/D path leaves its final prompt token to D. APC
    # additionally leaves the last of the P tokens un-reused for logits.
    assert len(hot) - 2 >= unit
    repeat_hits = (len(hot) - 2) // unit * unit
    probes = [
        PDProbe("shared", hot, unit, shared + [primer_marker]),
        PDProbe("repeat", hot, repeat_hits, hot),
    ]
    mixed = []
    if chunked:
        for length in (block - 1, block, block + 1):
            shared = prefix[:length]
            # Terminate the primer immediately after the latest common cache
            # boundary so sparse retention preserves that checkpoint.
            retained = length // unit * unit
            primer = shared[: retained + 1]
            if len(primer) == retained:
                primer = [*primer, primer_marker]
            prompt = shared + [probe_marker] + suffix
            assert len(prompt) - 2 >= retained
            probes.append(PDProbe(f"boundary-{length}", prompt, retained, primer))

        assert "--enable-chunked-prefill" in args and "--no-enable-chunked-prefill" not in args
        budget = int(args[args.index("--max-num-batched-tokens") + 1])
        length = min(budget + block, max_model_len - output_tokens)
        assert length - 1 > budget, f"Cannot cross P chunk budget {budget} at max_model_len={max_model_len}"
        cold_prompt = make_prefix(client, length - len(suffix)) + suffix
        assert len(cold_prompt) - 1 > budget, "The truncated P prompt must exceed the scheduler token budget"
        probes.append(PDProbe("chunked-cold", cold_prompt, 0, chunked=True))
        cold = [primer_marker if hot[0] != primer_marker else probe_marker] + hot[1:]
        local_repeat_hits = (len(hot) - 1) // unit * unit
        mixed = [PDProbe("mixed-hot", hot, local_repeat_hits, hot), PDProbe("mixed-cold", cold, 0)]

    for probe in [*probes, *mixed]:
        assert len(probe.prompt) + output_tokens <= max_model_len, (
            f"{probe.name} exceeds max_model_len={max_model_len}: prompt={len(probe.prompt)} output={output_tokens}"
        )
    return probes, mixed


def _run_functional_arm(
    config: ExternalDPConfig,
    prefill: ProxyServer,
    decode: ProxyServer,
    enabled: tuple[bool, bool],
    *,
    chunked: bool,
    prefill_rank: RankInfo,
    proxy: ProxyServer,
    workload: tuple[list[PDProbe], list[PDProbe]] | None,
) -> tuple[tuple[list[PDProbe], list[PDProbe]], dict[str, CompletionResult], dict[str, str]]:
    output_tokens = 8
    diagnostics = {"logprobs": 5, "return_tokens_as_token_ids": True} if chunked else {}
    results = {}
    pull_markers = {}
    with requests.Session() as session:
        p = APCProbeClient(prefill, config.model, session)
        d = APCProbeClient(decode, config.model, session)
        p_geometry = cache_geometry(prefill, session)
        d_geometry = cache_geometry(decode, session)
        assert (p_geometry.enabled, d_geometry.enabled) == enabled
        if workload is None:
            args = config.launch_templates[prefill_rank.node_index].server_cmd_template
            workload = _functional_workload(p, p_geometry, args, output_tokens, chunked=chunked)
        probes, mixed = workload

        def _transfer(probe: PDProbe) -> CompletionResult:
            salt = f"apc-pd-{probe.name}"
            if probe.primer is not None:
                assert_cache_hit(p.complete(probe.primer, salt, output_tokens=1), 0, 0)
            p_metrics = (LOCAL_HITS, LOCAL_COMPUTE) if probe.chunked else (LOCAL_HITS,)
            p_before = _metrics(session, prefill, p_metrics)
            producer = p.complete(
                probe.prompt,
                salt,
                output_tokens=1,
                extra_body={"kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False}},
            )
            expected = probe.expected_hits if enabled[0] else 0
            assert_cache_hit(producer, expected, expected)
            # The source-qualified counter records actual scheduler compute.
            # The frontend count can include the token that D replays.
            p_delta = _satisfy_metrics(
                session,
                prefill,
                p_before,
                lambda delta: delta[LOCAL_HITS] == expected
                and (not probe.chunked or delta[LOCAL_COMPUTE] == len(probe.prompt) - 1),
            )
            transfer = producer.kv_transfer_params
            assert transfer and transfer.get("do_remote_prefill") is True
            assert transfer.get("remote_request_id") and any(transfer["remote_block_ids"])

            # Only P has seen this salt. D must take the external KV path even
            # when D APC is enabled, and D's response-level count can report P.
            before = _metrics(session, decode, (LOCAL_HITS, EXTERNAL_QUERIES, EXTERNAL_HITS))
            marker = f"apc{uuid4().hex}"
            result = d.complete(
                probe.prompt,
                salt,
                output_tokens,
                extra_body={**diagnostics, "request_id": marker, "kv_transfer_params": transfer},
            )
            delta = _satisfy_metrics(
                session,
                decode,
                before,
                lambda delta: delta[EXTERNAL_QUERIES] > 0 and delta[EXTERNAL_HITS] > 0,
            )
            assert delta[LOCAL_HITS] == 0, f"D already had local APC for {probe.name}: {delta}"
            pull_markers[probe.name] = marker
            logger.info(
                "PD APC probe %s P cached_tokens=%d P local deltas=%s D local/external deltas=%s D request marker=%s",
                probe.name,
                producer.cached_tokens,
                p_delta,
                delta,
                marker,
            )
            return result

        for probe in probes:
            results[probe.name] = _transfer(probe)
            if chunked and enabled[0] and probe.expected_hits:
                # Same prompt, fresh salt, no primer. Verify the full PD path again.
                cold = replace(probe, name=f"{probe.name}-control", primer=None, expected_hits=0)
                results[cold.name] = _transfer(cold)

        if mixed:
            # Submit a known hot prompt and an unrelated cold prompt together
            # on P. Use distinct salts even if a tokenizer produces common IDs.
            def _local(probe: PDProbe) -> CompletionResult:
                with requests.Session() as concurrent_session:
                    client = APCProbeClient(prefill, config.model, concurrent_session)
                    return client.complete(probe.prompt, f"apc-pd-{probe.name}", output_tokens, extra_body=diagnostics)

            for probe in mixed:
                if probe.primer is not None:
                    assert_cache_hit(p.complete(probe.primer, f"apc-pd-{probe.name}", output_tokens=1), 0, 0)
            with ThreadPoolExecutor(max_workers=len(mixed)) as pool:
                for probe, reply in zip(mixed, pool.map(_local, mixed), strict=True):
                    expected = probe.expected_hits if enabled[0] else 0
                    assert_cache_hit(reply, expected, expected)
                    results[probe.name] = reply
            for probe in mixed:
                if enabled[0] and probe.expected_hits:
                    cold = replace(probe, name=f"{probe.name}-control", primer=None, expected_hits=0)
                    results[cold.name] = _local(cold)
                    assert_cache_hit(results[cold.name], 0, 0)
        # Also exercise the production PD proxy with an independent cache
        # group. Direct requests above retain role-level attribution.
        proxy_client = APCProbeClient(proxy, config.model, session)
        results["proxy-smoke"] = proxy_client.complete(
            probes[0].prompt, "apc-pd-proxy-smoke", output_tokens, extra_body=diagnostics
        )
    return workload, results, pull_markers


def _first_difference(
    name: str, left: str, candidate: CompletionResult, right: str, baseline: CompletionResult
) -> dict[str, object] | None:
    # Both completions have already been checked for the requested length.
    for index, (a, b) in enumerate(zip(candidate.token_ids, baseline.token_ids, strict=True)):
        if a == b:
            continue
        diff: dict[str, object] = {"scenario": name, "position_1based": index + 1}
        for label, result in ((left, candidate), (right, baseline)):
            assert result.top_logprobs is not None, f"Missing top_logprobs for {name} {label}"
            diff[label] = {"token_id": result.token_ids[index], "top_logprobs": result.top_logprobs[index]}
        return diff
    return None


def _compare_f3_outputs(on: dict[str, CompletionResult], off: dict[str, CompletionResult], output_dir: Path) -> None:
    """Keep every complete generation and all first differences, even when the first probe fails."""
    outputs = {}
    for arm, results in (("on", on), ("off", off)):
        outputs[arm] = {
            name: {"token_ids": result.token_ids, "text": result.text, "response_cached_tokens": result.cached_tokens}
            for name, result in results.items()
        }
        logger.info("F3 APC %s outputs: %s", arm, json.dumps(outputs[arm], ensure_ascii=False))

    assert set(off) == {key for key in on if not key.endswith("-control")}, "F3 scenario sets differ"
    differences = []
    for name, reference in off.items():
        pairs = [("on", on[name], "off", reference)]
        control = on.get(f"{name}-control")
        if control is not None:
            pairs.extend([("on-cold", control, "off", reference), ("on", on[name], "on-cold", control)])
        for pair in pairs:
            if diff := _first_difference(name, *pair):
                differences.append(diff)
                logger.error("F3 first token difference: %s", json.dumps(diff))

    # These probes use the same prompt but different batching and execution paths.
    # Record their differences separately from the strict within-route comparisons.
    route_differences = []
    for label, results, suffix in (("off", off, ""), ("on", on, ""), ("on-cold", on, "-control")):
        if "mixed-hot" + suffix in results:
            if diff := _first_difference(label, "p", results["mixed-hot" + suffix], "pd", results["shared" + suffix]):
                route_differences.append(diff)
                logger.info("F3 P vs PD first token difference: %s", json.dumps(diff))

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"outputs": outputs, "differences": differences, "route_differences": route_differences}
    (output_dir / "apc-f3-comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    assert not differences, f"APC output mismatch in {len(differences)} F3 comparisons: {differences}"


async def run_pd_apc(
    config: ExternalDPConfig,
    ranks: list[RankInfo],
    current_node: int,
    run_dir: Path,
    timeout: int,
) -> None:
    options = config.pd_apc
    assert options is not None
    scenario = options["scenario"]
    if scenario not in {"local-and-transfer", "chunked-prefill", "performance"}:
        raise ValueError(f"Unknown pd_apc scenario {scenario!r}")
    if len(ranks) != 2 or {rank.role for rank in ranks} != {"prefiller", "decoder"} or config.kv_pool is not None:
        raise ValueError("PD APC validation requires 1P1D with local prefix cache and no external cache pool")
    p_rank, d_rank = sorted(ranks, key=lambda rank: rank.node_index)
    if [p_rank.role, d_rank.role] != ["prefiller", "decoder"] or config.routing.proxy_node_index != 0:
        raise ValueError("PD APC validation requires Prefill/proxy on node 0 and Decode on node 1")

    prefill = ProxyServer(p_rank.host, p_rank.port)
    decode = ProxyServer(d_rank.host, d_rank.port)
    proxy = ProxyServer(config.routing.proxy_host, config.routing.proxy_port)
    chunked = scenario == "chunked-prefill"
    performance = scenario == "performance"
    log_root = run_dir / "logs"
    phase_results = {}
    output_dir = Path("outputs") / config.test_name
    workload = None
    arms = [("off", (False, False)), ("on", (True, not chunked))]
    if not performance:
        # An APC-disabled hybrid model can report max_model_len as its Mamba
        # block size. Build the fixture from the ON arm and replay it unchanged.
        arms.reverse()

    for name, enabled in arms:
        phase = PhaseSync(run_dir / name, current_node, timeout)
        try:
            arm = _configure_arm(config, (p_rank, d_rank), enabled)
            launcher = ExternalDPProxyLauncher(
                config=arm, ranks=ranks, current_node_index=current_node, log_root=log_root, log_subdir=name
            )
            with (
                ExternalDPServerManager(
                    config=arm,
                    ranks=ranks,
                    current_node_index=current_node,
                    log_root=log_root,
                    log_subdir=name,
                    check_peer=phase.check_peer,
                ) as manager,
                launcher,
            ):
                phase.publish("ready")
                phase.wait_peer("ready", check_local=manager.check_alive)
                if current_node == 0:
                    launcher.wait_ready()
                    if performance:
                        from tests.e2e.common.prefix_cache_performance import run_apc_performance_round

                        perf_args = {**options["performance_args"], "apc_enabled": enabled[0]}
                        with requests.Session() as session:
                            p_geometry = cache_geometry(prefill, session)
                            d_geometry = cache_geometry(decode, session)
                        assert (p_geometry.enabled, d_geometry.enabled) == enabled
                        if enabled[0]:
                            unit = p_geometry.hit_unit
                            min_hits = perf_args["prefix_tokens"] // unit * unit
                            assert min_hits > 0, f"Performance prefix is shorter than P's hit unit {unit}"
                            perf_args["expected_warm_cache_min"] = min_hits
                        phase_results[name] = await run_apc_performance_round(
                            perf_args,
                            model=config.model,
                            server_url=proxy.url_root,
                            tokenize_url=prefill.url_root,
                            local_metrics_urls=[prefill.url_root],
                            external_metrics_urls=[decode.url_root],
                            output_dir=output_dir,
                        )
                    else:
                        workload, phase_results[name], pull_markers = _run_functional_arm(
                            arm,
                            prefill,
                            decode,
                            enabled,
                            chunked=chunked,
                            prefill_rank=p_rank,
                            proxy=proxy,
                            workload=workload,
                        )
                    wait_ranks_ready(ranks, timeout=30, check_peer=phase.check_peer)
                    phase.publish("exercised", "1" if performance else json.dumps(pull_markers))
                else:
                    evidence = phase.wait_peer("exercised", check_local=manager.check_alive)
                    if not performance:
                        # Read on the writer node. The prefiller may still see an older
                        # NFS snapshot of the open rank log after a successful transfer.
                        markers = json.loads(evidence)
                        assert markers, "Missing decode request markers"
                        decode_log = rank_log_file(log_root, d_rank, name)
                        for probe_name, marker in markers.items():
                            received = _wait_pull(decode_log, marker)
                            logger.info("PD APC %s request %s D pull bytes=%d", probe_name, marker, received)
            wait_http_unready(rank_health_url((p_rank, d_rank)[current_node]), timeout=30, interval=0.25)
            if current_node == 0:
                wait_http_unready(proxy_server_health_url(arm), timeout=30, interval=0.25)
            phase.publish("stopped")
            phase.wait_peer("stopped")
        except BaseException as exc:
            phase.publish("failed", str(exc) or type(exc).__name__)
            raise

    if current_node == 0:
        if performance:
            from tests.e2e.common.prefix_cache_performance import validate_apc_performance_pair

            validate_apc_performance_pair(
                phase_results["off"], phase_results["on"], options["performance_args"], output_dir=output_dir
            )
        elif chunked:
            _compare_f3_outputs(phase_results["on"], phase_results["off"], output_dir)
        else:
            for name, result in phase_results["on"].items():
                try:
                    assert_same_output(result, phase_results["off"][name])
                except AssertionError as exc:
                    raise AssertionError(f"APC output mismatch for PD scenario {name}: {exc}") from exc
            logger.info("APC %s passed for %s", scenario, ", ".join(phase_results["on"]))
