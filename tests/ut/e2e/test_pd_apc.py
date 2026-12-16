# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from unittest.mock import Mock

import pytest
import requests

from tests.e2e.common import prefix_cache_performance as perf
from tests.e2e.common.multi_node import dp_mode
from tests.e2e.common.multi_node.external_dp import pd_apc
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfigLoader, RankResolver
from tests.e2e.common.prefix_cache_probe import CacheGeometry

CONFIG_DIR = Path(__file__).resolve().parents[2] / "SIT/cases/models/configs/Kimi"
CHUNKED_CASE = "Kimi-K3-A3-PD-APC-Functional.yaml"
TRANSFER_CASE = "Kimi-K3.1-Pro-A3-PD-APC-Functional.yaml"
PERFORMANCE_CASE = "Kimi-K3.1-Pro-A3-PD-APC-Performance.yaml"


@pytest.mark.parametrize(
    ("name", "scenario"),
    [
        (CHUNKED_CASE, "chunked-prefill"),
        (TRANSFER_CASE, "local-and-transfer"),
        (PERFORMANCE_CASE, "performance"),
    ],
)
def test_pd_apc_case_reuses_original_topology(monkeypatch, name, scenario):
    monkeypatch.setenv("CONFIG_BASE_PATH", str(CONFIG_DIR))
    monkeypatch.setenv("CONFIG_YAML_PATH", name)
    assert dp_mode.resolve_dp_load_balancing() == "external"
    ips = ["10.20.0.1", "10.20.0.2"]
    config = ExternalDPConfigLoader.from_yaml(cluster_ips=ips)
    assert config.pd_apc is not None
    assert config.pd_apc["scenario"] == scenario
    base_config = ExternalDPConfigLoader.from_yaml(config.pd_apc["base_config"], cluster_ips=ips)
    assert config.model == base_config.model
    assert config.nodes == base_config.nodes
    assert config.launch_templates == base_config.launch_templates
    assert config.routing == base_config.routing
    assert config.benchmark_cases == []
    assert all(case["case_type"] == "accuracy" for case in base_config.benchmark_cases)

    prefill, decode = RankResolver(config).resolve()
    off = pd_apc._configure_arm(config, (prefill, decode), (False, False))
    on = pd_apc._configure_arm(config, (prefill, decode), (True, scenario != "chunked-prefill"))
    assert all("--no-enable-prefix-caching" in template.server_cmd_template for template in off.launch_templates)
    assert ("--enable-prefix-caching" in on.launch_templates[1].server_cmd_template) == (scenario != "chunked-prefill")
    assert "--enable-prefix-caching" in on.launch_templates[0].server_cmd_template
    for arm in (on, off):
        for index, template in enumerate(arm.launch_templates):
            args = template.server_cmd_template
            assert "--enable-prompt-tokens-details" in args
            if index == 1:
                transfer = json.loads(args[args.index("--kv-transfer-config") + 1])
                assert transfer["kv_load_failure_policy"] == "fail"


def test_pd_performance_primer_preserves_shared_checkpoint():
    config = ExternalDPConfigLoader.from_yaml(
        str(CONFIG_DIR / PERFORMANCE_CASE), cluster_ips=["10.20.0.1", "10.20.0.2"]
    )
    assert config.pd_apc is not None
    options = config.pd_apc["performance_args"]
    pool = list(range(32))
    off = perf._make_workload(pool, {**options, "apc_enabled": False})
    on = perf._make_workload(pool, {**options, "apc_enabled": True})
    assert off == on
    primer = on["prime"][0]
    # Mooncake leaves the last token to D. P needs one more for logits.
    prefill = primer[:-1]
    assert len(prefill) == 13825
    assert (len(prefill) - 1) // 768 * 768 == 13824
    assert all(prompt[:13824] == prefill[:13824] for prompt in on["hot"])
    assert all(len(prompt) == 16384 for prompt in on["cold"] + on["hot"])


def test_rendezvous_ignores_an_earlier_trial(tmp_path):
    stale = tmp_path / "previous"
    stale.mkdir()
    (tmp_path / "offer").write_text(stale.name, encoding="utf-8")
    (stale / "confirmed").write_text("previous-worker", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = pool.submit(pd_apc.pair_directory, tmp_path, 1, 4)
        pd_apc._wait("worker reads stale offer", 3, lambda: (stale / "ack").exists())
        assert not worker.done()
        leader = pool.submit(pd_apc.pair_directory, tmp_path, 0, 4)
        result = leader.result()
        assert result == worker.result() != stale


def test_phase_wait_surfaces_peer_failure(tmp_path):
    leader = pd_apc.PhaseSync(tmp_path / "on", 0, timeout=1)
    worker = pd_apc.PhaseSync(tmp_path / "on", 1, timeout=1)
    worker.publish("failed", "NPU server exited")
    with pytest.raises(RuntimeError, match="peer node 1 failed: NPU server exited"):
        leader.wait_peer("ready")


def test_pull_success_requires_matching_request_positive_bytes_and_no_failure():
    target = "apc012345"
    timestamp = "03:20"
    zero = f"{timestamp} KV cache transfer for requests ['cmpl-{target}-0'] took 0.02 ms (1 ranges, 0 bytes)."
    unrelated = (
        f"{timestamp} KV cache transfer for requests ['cmpl-{target}other-0'] took 0.08 ms (2 ranges, 192 bytes)."
    )
    matched = f"{timestamp} KV cache transfer for requests ['cmpl-{target}-0'] took 0.09 ms (2 ranges, 512 bytes)."
    failed = f"{timestamp} Mooncake D receive failed after worker aggregation: request_id=cmpl-{target}-0"
    assert pd_apc.pull_bytes("\n".join((unrelated, zero)), target) == 0
    assert pd_apc.pull_bytes("\n".join((unrelated, matched, zero)), target) == 512
    with pytest.raises(AssertionError, match="pull reported failure"):
        pd_apc.pull_bytes("\n".join((matched, failed)), target)


def test_decode_metrics_fail_when_external_statistics_are_absent():
    session = Mock(spec=requests.Session)
    session.get.return_value.text = "vllm:prefix_cache_hits_total 0\n"
    with pytest.raises(AssertionError, match="external_prefix_cache_hits_total"):
        pd_apc._metrics(session, pd_apc.ProxyServer("decode", 8080), (pd_apc.LOCAL_HITS, pd_apc.EXTERNAL_HITS))


def test_chunking_counter_excludes_cache_hits_and_external_compute():
    session = Mock(spec=requests.Session)
    session.get.return_value.text = (
        'vllm:prompt_tokens_by_source_total{source="local_compute"} 3839\n'
        'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 768\n'
        'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 2048\n'
    )
    counters = pd_apc._metrics(session, pd_apc.ProxyServer("prefill", 8080), (pd_apc.LOCAL_COMPUTE,))
    assert counters == {pd_apc.LOCAL_COMPUTE: 3839}


def test_f3_fixture_respects_hybrid_boundary_and_actual_a3_context_limit():
    def tokenize(text):
        if text == " January":
            return [5]
        if text == " Sunday":
            return [6]
        return list(text.encode())

    client = Mock(spec=pd_apc.APCProbeClient)
    client.tokenize.side_effect = tokenize

    config = ExternalDPConfigLoader.from_yaml(str(CONFIG_DIR / CHUNKED_CASE), cluster_ips=["10.20.0.1", "10.20.0.2"])
    p_args = config.launch_templates[0].server_cmd_template
    probes, mixed = pd_apc._functional_workload(client, CacheGeometry(True, 768, 768), p_args, 8, chunked=True)
    assert [probe.name for probe in probes] == [
        "shared",
        "repeat",
        "boundary-767",
        "boundary-768",
        "boundary-769",
        "chunked-cold",
    ]
    assert [probe.expected_hits for probe in probes] == [768, 768, 0, 768, 768, 0]
    primer = probes[0].primer
    assert primer is not None
    assert primer[:768] == probes[0].prompt[:768]
    assert primer[768] != probes[0].prompt[768]
    assert probes[1].primer == probes[1].prompt
    assert all(len(probe.prompt) > 768 for probe in probes)
    assert probes[-1].chunked and 3072 < len(probes[-1].prompt) - 1 < 4096 - 8
    assert len(mixed) == 2
    assert mixed[0].primer is not None and mixed[1].primer is None
    assert mixed[0].prompt[0] != mixed[1].prompt[0]


def test_pd_functional_phases_restart_both_nodes_and_compare_same_fixture(monkeypatch, tmp_path):
    config = ExternalDPConfigLoader.from_yaml(str(CONFIG_DIR / TRANSFER_CASE), cluster_ips=["10.20.0.1", "10.20.0.2"])
    ranks = RankResolver(config).resolve()
    steps: list[tuple[str, str, int]] = []
    lock = Lock()

    class ServerManager:
        def __init__(self, **kwargs):
            self.node = kwargs["current_node_index"]
            self.arm = kwargs["log_subdir"]

        def __enter__(self):
            with lock:
                if self.arm == "off":
                    assert {node for action, arm, node in steps if action == "stop" and arm == "on"} == {0, 1}
                steps.append(("start", self.arm, self.node))
            return self

        def __exit__(self, *_exc):
            with lock:
                steps.append(("stop", self.arm, self.node))

        def check_alive(self):
            pass

    class ProxyLauncher:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def wait_ready(self):
            pass

    generated_workload = object()
    functional_calls = []
    comparisons = []

    def exercise(_config, _prefill, _decode, enabled, *, workload, proxy, **kwargs):
        assert proxy.url_root == "http://10.20.0.1:1999"
        functional_calls.append((enabled, workload))
        return generated_workload, {"request": enabled}, {"request": "apcon" if enabled[0] else "apcoff"}

    pulls = []

    def verify_pull(log, marker):
        pulls.append((log.parent.name, marker))
        return 512

    monkeypatch.setattr(pd_apc, "_wait_pull", verify_pull)

    monkeypatch.setattr(pd_apc, "ExternalDPServerManager", ServerManager)
    monkeypatch.setattr(pd_apc, "ExternalDPProxyLauncher", ProxyLauncher)
    monkeypatch.setattr(pd_apc, "wait_ranks_ready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pd_apc, "wait_http_unready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pd_apc, "_run_functional_arm", exercise)
    monkeypatch.setattr(pd_apc, "assert_same_output", lambda on, off: comparisons.append((on, off)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        peers = [pool.submit(asyncio.run, pd_apc.run_pd_apc(config, ranks, node, tmp_path, 4)) for node in (0, 1)]
        for peer in peers:
            peer.result()

    assert functional_calls == [((True, True), None), ((False, False), generated_workload)]
    assert comparisons == [((True, True), (False, False))]
    assert pulls == [("on", "apcon"), ("off", "apcoff")]


def test_f3_logprobs_keep_token_ids_and_reject_missing_candidates():
    session = Mock(spec=requests.Session)
    client = pd_apc.APCProbeClient(pd_apc.ProxyServer("decode", 8000), "kimi", session)
    row = {f"token_id:{i}": -float(i) for i in range(6, 0, -1)}
    choice = {"token_ids": [1], "text": "a", "logprobs": {"top_logprobs": [row]}}
    session.post.return_value.json.return_value = {
        "choices": [choice],
        "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
    }
    options = {"logprobs": 5, "return_tokens_as_token_ids": True}
    result = client.complete([9], "salt", 1, extra_body=options)
    assert result.top_logprobs == [{f"token_id:{i}": -float(i) for i in range(1, 6)}]
    choice.pop("logprobs")
    with pytest.raises(AssertionError, match="Missing per-token"):
        client.complete([9], "salt", 1, extra_body=options)


def test_f3_records_all_first_differences_before_failing(tmp_path):
    def result(last):
        ids = [220, 24663, 11063, 341, last, 6, 7, 8]
        return pd_apc.CompletionResult(0, ids, f"24193.\n{last}", None, [{f"token_id:{i}": -0.1} for i in ids])

    off = {"shared": result(5376), "repeat": result(5376), "proxy-smoke": result(5376)}
    off["mixed-hot"] = result(2512)
    on = {**off, "shared-control": result(5376), "repeat-control": result(5376), "mixed-hot-control": result(2512)}
    pd_apc._compare_f3_outputs(on, off, tmp_path)
    on["shared"] = result(2512)
    on["repeat-control"] = result(2512)
    with pytest.raises(AssertionError, match="4 F3 comparisons"):
        pd_apc._compare_f3_outputs(on, off, tmp_path)
    report = json.loads((tmp_path / "apc-f3-comparison.json").read_text())
    assert report["outputs"]["on"]["proxy-smoke"]["token_ids"] == off["proxy-smoke"].token_ids
    assert report["outputs"]["off"]["shared"]["text"] == "24193.\n5376"
    first, hot_cold, cold_off, last = report["differences"]
    assert first["position_1based"] == 5
    assert first["on"]["top_logprobs"] == {"token_id:2512": -0.1}
    assert first["off"]["token_id"] == 5376
    assert hot_cold["on-cold"]["token_id"] == 5376
    assert cold_off["scenario"] == last["scenario"] == "repeat"
    assert cold_off["on-cold"]["token_id"] == 2512
    assert [row["scenario"] for row in report["route_differences"]] == ["off", "on-cold"]


@pytest.mark.parametrize("control_hits", [0, 768])
def test_f3_control_uses_fresh_salt_and_checks_pd_transfer(monkeypatch, control_hits):
    config = ExternalDPConfigLoader.from_yaml(str(CONFIG_DIR / CHUNKED_CASE), cluster_ips=["10.20.0.1", "10.20.0.2"])
    prefill, decode, proxy = [pd_apc.ProxyServer(host, 8000) for host in ("p", "d", "proxy")]
    clients = {server.url_root: Mock(spec=pd_apc.APCProbeClient) for server in (prefill, decode, proxy)}
    monkeypatch.setattr(pd_apc, "APCProbeClient", lambda server, *_: clients[server.url_root])
    monkeypatch.setattr(pd_apc, "cache_geometry", lambda server, _: CacheGeometry(server is prefill, 768, 768))
    monkeypatch.setattr(pd_apc, "_metrics", lambda *_: {})
    transfer = {"do_remote_prefill": True, "remote_request_id": "request", "remote_block_ids": [[1]]}
    p = clients[prefill.url_root]
    p.complete.side_effect = [pd_apc.CompletionResult(n, [1], "a", transfer) for n in (0, 768, control_hits)]
    hits = iter([768, 0])

    def metrics(_session, server, _before, predicate):
        delta = {
            pd_apc.LOCAL_HITS: next(hits) if server is prefill else 0,
            pd_apc.EXTERNAL_HITS: 785,
            pd_apc.EXTERNAL_QUERIES: 786,
        }
        assert predicate(delta)
        return delta

    monkeypatch.setattr(pd_apc, "_satisfy_metrics", metrics)
    probe = pd_apc.PDProbe("shared", [1] * 786, 768, [1] * 769)

    def exercise():
        return pd_apc._run_functional_arm(
            config,
            prefill,
            decode,
            (True, False),
            chunked=True,
            prefill_rank=RankResolver(config).resolve()[0],
            proxy=proxy,
            workload=([probe], []),
        )

    if control_hits:
        with pytest.raises(AssertionError, match="Expected reuse of 0 to 0"):
            exercise()
        return
    _, results, markers = exercise()
    primer, hot, cold = p.complete.call_args_list
    assert primer.args[1] == hot.args[1] != cold.args[1]
    assert hot.args[0] == cold.args[0] == probe.prompt
    assert set(markers) == {"shared", "shared-control"} and len(set(markers.values())) == 2
    assert "shared-control" in results
    for call in clients[decode.url_root].complete.call_args_list:
        body = call.kwargs["extra_body"]
        assert body["logprobs"] == 5 and body["return_tokens_as_token_ids"] is True
        assert body["kv_transfer_params"] == transfer
