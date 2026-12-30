# SPDX-License-Identifier: Apache-2.0
"""Single-host MooncakeConnectorV2 1P1D harness and transfer verification."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import Condition
from typing import TYPE_CHECKING, Any

import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_ip

from tests.e2e.common.multi_node.utils import get_available_port

if TYPE_CHECKING:
    from tests.e2e.conftest import RemotePDServer

__all__ = [
    "MooncakePDCluster",
    "check_mooncake_pd_transfer",
    "start_mooncake_pd",
]

_HTTP_HOST = "127.0.0.1"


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


class _MooncakeReadTracker:
    """Correlate single-prompt completions with successful READs on the D workers."""

    # The engine appends the prompt index and an optional random suffix to the completion ID.
    _read = re.compile(
        r"KV cache transfer for requests \['(cmpl-[^']+)-0(?:-[0-9a-f]{8})?'\] took .*?"
        r"\((\d+) ranges, (\d+) bytes\)\. local_ip \S+ local_device_id (\d+)\b"
    )

    def __init__(self, dcp_size: int, interleave: int, *, tp_size: int | None = None) -> None:
        resolved_tp = dcp_size if tp_size is None else tp_size
        assert resolved_tp >= 1 and dcp_size >= 1 and resolved_tp % dcp_size == 0
        assert interleave >= 1
        self.tp_size = resolved_tp
        self.dcp_size = dcp_size
        self.interleave = interleave
        self._bytes: dict[str, dict[int, int]] = {}
        self._expected: dict[str, set[int]] = {}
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
            rank_id, size_bytes = int(rank), int(size)
            with self._ready:
                by_rank = self._bytes.setdefault(request_id, {})
                by_rank[rank_id] = by_rank.get(rank_id, 0) + size_bytes
                self._ready.notify_all()

    def total_bytes(self, request_id: str) -> int:
        with self._ready:
            return sum(self._bytes.get(request_id, {}).values())

    def check_exact_ranks(self) -> None:
        with self._ready:
            for request_id, expected in self._expected.items():
                received = set(self._bytes.get(request_id, ()))
                assert received == expected, (
                    f"Unexpected Mooncake READ ranks for {request_id}: {expected=}, {received=}"
                )

    def check_transfer(
        self,
        request_id: str,
        before: dict[str, int],
        after: dict[str, int],
        prompt_tokens: int,
        *,
        warm: bool,
        timeout: float = 10,
    ) -> int:
        local = after["local_cache_hit"] - before["local_cache_hit"]
        remote = after["external_kv_transfer"] - before["external_kv_transfer"]
        computed = after["local_compute"] - before["local_compute"]
        assert local > 0 if warm else local == 0, f"Unexpected D cache hits: {warm=}, {local=}"
        assert remote > 0 and 0 <= computed <= 1, f"D transfer or recompute mismatch: {remote=}, {computed=}"
        assert local + remote + computed == prompt_tokens, (local, remote, computed, prompt_tokens)

        # Only shards owning transferred tokens in [local, local + remote) need a READ.
        # Mooncake logs local_device_id as the consumer's tp_rank.
        first = local // self.interleave
        last = (local + remote - 1) // self.interleave
        dcp_shards = {block % self.dcp_size for block in range(first, last + 1)}
        expected = {tp_rank for tp_rank in range(self.tp_size) if tp_rank % self.dcp_size in dcp_shards}
        assert expected, f"No expected Mooncake READ ranks for {request_id}"
        with self._ready:
            by_rank = self._bytes.setdefault(request_id, {})
            ok = self._ready.wait_for(lambda: expected <= by_rank.keys(), timeout)
            received = set(by_rank)
            assert ok, (
                f"Missing Mooncake READ for {request_id}: {expected=}, {received=}. "
                f"Check INFO logging and the READ log format. Last unparsed transfer: {self._unparsed!r}"
            )
            assert received == expected, f"Unexpected Mooncake READ ranks for {request_id}: {expected=}, {received=}"
            self._expected[request_id] = expected
            return sum(by_rank.values())


class MooncakePDCluster:
    """HTTP client and transfer verifier for a running 1P1D Mooncake pair."""

    def __init__(self, model: str, p_url: str, d_url: str, reads: _MooncakeReadTracker) -> None:
        self.model = model
        self.p_url = p_url
        self.d_url = d_url
        self.reads = reads

    def complete(self, url: str, prompt: str | Sequence[str], *, max_tokens: int, **kwargs: Any) -> dict[str, Any]:
        response = requests.post(
            f"{url}/v1/completions",
            json={"model": self.model, "prompt": prompt, "temperature": 0, "max_tokens": max_tokens, **kwargs},
            timeout=180,
        )
        assert response.ok, f"{url}: HTTP {response.status_code}: {response.text}"
        return response.json()

    @staticmethod
    def checked_text(result: dict[str, Any], max_tokens: int) -> str:
        assert result["usage"]["completion_tokens"] == max_tokens, result["usage"]
        text: str = result["choices"][0]["text"]
        assert text.strip(), "Empty completion"
        return text

    def complete_text(self, url: str, prompt: str, *, max_tokens: int, **kwargs: Any) -> str:
        return self.checked_text(self.complete(url, prompt, max_tokens=max_tokens, **kwargs), max_tokens)

    def p_metrics(self) -> dict[str, int]:
        return _get_prompt_token_metrics(self.p_url)

    def d_metrics(self) -> dict[str, int]:
        return _get_prompt_token_metrics(self.d_url)

    def transfer_once(
        self,
        prompt: str,
        *,
        reference: str,
        max_tokens: int,
        prev_d_metrics: dict[str, int],
        warm: bool,
    ) -> tuple[dict[str, int], str]:
        prefill = self.complete(self.p_url, prompt, max_tokens=1, kv_transfer_params={"do_remote_decode": True})
        params = prefill.get("kv_transfer_params")
        assert params and params.get("do_remote_prefill") and any(params.get("remote_block_ids", [])), prefill
        decoded = self.complete(self.d_url, prompt, max_tokens=max_tokens, kv_transfer_params=params)
        assert self.checked_text(decoded, max_tokens) == reference
        current = self.d_metrics()
        request_id: str = decoded["id"]
        self.reads.check_transfer(request_id, prev_d_metrics, current, prefill["usage"]["prompt_tokens"], warm=warm)
        return current, request_id


def _mooncake_pd_ports(prefill_ranks: int, decode_ranks: int) -> tuple[int, int, int, int]:
    # Each engine uses one handshake port per worker, then one scheduler port.
    d_offset = prefill_ranks + 1
    http_offset = d_offset + decode_ranks + 1
    kv_host = get_ip()
    if kv_host == "0.0.0.0":
        raise ValueError("Set VLLM_HOST_IP to a concrete address for Mooncake KV ports")
    ports: list[int] = []
    start = 26770
    while len(ports) < http_offset + 2:
        host = kv_host if len(ports) < http_offset else _HTTP_HOST
        port = get_available_port(start, 28000, host=host)
        if port != start:
            # A port found on loopback must be rechecked on the KV interface after a gap.
            ports.clear()
            start = port
            continue
        ports.append(port)
        start = port + 1
    return ports[0], ports[d_offset], ports[-2], ports[-1]


def _mooncake_server(servers: list[list[str]], reads: _MooncakeReadTracker) -> RemotePDServer:
    # Keep NPU platform initialization out of CPU tests that import these helpers.
    from tests.e2e.conftest import RemotePDServer

    class _Server(RemotePDServer):
        def __init__(self) -> None:
            env = {
                "LD_LIBRARY_PATH": f"/usr/local/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
                "VLLM_LOGGING_LEVEL": "INFO",
            }
            try:
                super().__init__(servers, env_dict=env)
            except BaseException:
                # If D fails to start, the context manager cannot stop P yet.
                self._terminate_server()
                raise

        def _read_output(self, pipe, prefix):
            with pipe:
                for line in pipe:
                    if prefix.strip() == "[PD_1]":
                        reads.record(line)
                    print(f"{prefix}: {line}", end="")

    return _Server()


@contextmanager
def start_mooncake_pd(
    *,
    model: str,
    prefill: dict[str, int],
    decode: dict[str, int],
    model_args: Sequence[str],
    prefill_args: Sequence[str] = (),
    decode_args: Sequence[str] = (),
    interleave: int | None = None,
    kv_connector_extra_config: dict[str, Any] | None = None,
) -> Iterator[MooncakePDCluster]:
    """Start one Mooncake V2 producer and consumer on a single host with DP1 and PP1."""
    p_cfg = {"tp_size": 1, "pcp_size": 1, "dcp_size": 1, "dp_size": 1, **prefill}
    d_cfg = {"tp_size": 1, "pcp_size": 1, "dcp_size": 1, "dp_size": 1, **decode}
    for parallel in (p_cfg, d_cfg):
        if parallel["dp_size"] != 1 or parallel.get("pp_size", 1) != 1:
            raise ValueError(f"Mooncake PD checks require DP1 and PP1, got {parallel}")
    if d_cfg["pcp_size"] != 1:
        raise ValueError(f"Mooncake READ tracking requires decode pcp_size=1, got {d_cfg}")
    if d_cfg["dcp_size"] > 1 and interleave is None:
        raise ValueError("interleave is required when decode dcp_size > 1")

    # DCP reuses existing ranks, so only TP and PCP contribute to the worker count.
    p_kv, d_kv, p_port, d_port = _mooncake_pd_ports(
        p_cfg["tp_size"] * p_cfg["pcp_size"], d_cfg["tp_size"] * d_cfg["pcp_size"]
    )

    def server_args(port: int, kv_port: int, *, producer: bool) -> list[str]:
        parallel = p_cfg if producer else d_cfg
        role_args = prefill_args if producer else decode_args
        transfer: dict[str, Any] = {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer" if producer else "kv_consumer",
            "kv_port": kv_port,
            "kv_load_failure_policy": "fail",
        }
        if kv_connector_extra_config is not None:
            transfer["kv_connector_extra_config"] = dict(kv_connector_extra_config)
        args = [
            model,
            "--host",
            _HTTP_HOST,
            "--port",
            str(port),
            *model_args,
            *role_args,
            "--tensor-parallel-size",
            str(parallel["tp_size"]),
            "--prefill-context-parallel-size",
            str(parallel["pcp_size"]),
            "--decode-context-parallel-size",
            str(parallel["dcp_size"]),
        ]
        if interleave is not None:
            args.extend(["--cp-kv-cache-interleave-size", str(interleave)])
        args.extend(["--kv-transfer-config", json.dumps(transfer)])
        return args

    servers = [server_args(p_port, p_kv, producer=True), server_args(d_port, d_kv, producer=False)]
    reads = _MooncakeReadTracker(dcp_size=d_cfg["dcp_size"], interleave=interleave or 1, tp_size=d_cfg["tp_size"])
    with _mooncake_server(servers, reads):
        yield MooncakePDCluster(model, f"http://{_HTTP_HOST}:{p_port}", f"http://{_HTTP_HOST}:{d_port}", reads)


def check_mooncake_pd_transfer(
    cluster: MooncakePDCluster,
    *,
    golden_prompts: Sequence[str],
    expected: Sequence[str],
    transfer_prompts: Sequence[str],
    max_tokens: int,
) -> None:
    """Check a whole golden batch on D, then compare individual direct and PD requests."""
    before = cluster.d_metrics()
    # Keep the calibrated batch, single-request references and cold transfers in separate caches.
    choices = cluster.complete(cluster.d_url, golden_prompts, max_tokens=max_tokens, cache_salt="golden")["choices"]
    batch = [(p + c["text"]).strip() for p, c in zip(golden_prompts, choices, strict=True)]
    assert batch == [s.strip() for s in expected]

    references = [
        cluster.complete_text(cluster.d_url, prompt, max_tokens=max_tokens, cache_salt="reference")
        for prompt in transfer_prompts
    ]
    d_metrics = cluster.d_metrics()
    assert d_metrics["external_kv_transfer"] == before["external_kv_transfer"], "Direct D used remote KV"

    # Requests are serial, so each D snapshot starts the next transfer's measurement.
    cold_id = ""
    for prompt, reference in zip(transfer_prompts, references, strict=True):
        d_metrics, cold_id = cluster.transfer_once(
            prompt, reference=reference, max_tokens=max_tokens, prev_d_metrics=d_metrics, warm=False
        )
    # The final prompt spans a complete DCP block and an unaligned tail.
    p_before = cluster.p_metrics()
    _, warm_id = cluster.transfer_once(
        transfer_prompts[-1], reference=references[-1], max_tokens=max_tokens, prev_d_metrics=d_metrics, warm=True
    )
    assert cluster.p_metrics()["local_cache_hit"] > p_before["local_cache_hit"], "No APC hit on P"
    cluster.reads.check_exact_ranks()
    cold_bytes = cluster.reads.total_bytes(cold_id)
    warm_bytes = cluster.reads.total_bytes(warm_id)
    assert 0 < warm_bytes < cold_bytes, f"Warm PD transfer did not reduce READ bytes: {warm_bytes=}, {cold_bytes=}"
