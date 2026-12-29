# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Python-only, two-node N11 DRAM pool watch; run each leg on both nodes.

Use ``python -m tests.SIT.cases.features.kv_pool.test_dsv41_flash_a5_n11_1p1d
--help``. No YAML, SSH orchestration, SSD, or automatic hardware selection.
P and D each own eight NPUs. Both comparison legs retain P-to-D transfer;
only the P-side pool/local-prefix-cache choice changes.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ROUTING_DISAGGREGATED_PREFILL,
    ExternalDPConfig,
    ExternalDPConfigLoader,
    NodeInfo,
    NodeTemplate,
    RankResolver,
    RoutingConfig,
)
from tests.e2e.common.multi_node.external_dp.runtime import (
    ExternalDPProxyLauncher,
    ExternalDPServerManager,
    build_all_server_commands,
    build_proxy_server_cmd,
    create_kv_pool_manager,
    wait_master_rank_stopped,
    wait_ranks_ready,
)
from tests.e2e.pull_request.kv_pool_watch import (
    _collect_perf,
    _control_hit_outputs,
    build_pool_accuracy_prompt,
    expected_hit_token_count,
    extract_pool_answer,
    resolve_model_path,
    run_pool_hit_sequence,
)

DP_SIZE = 8
BLOCK_SIZE = 128
LCM_BLOCK_SIZE = 16384
ACCURACY_TOKENS = LCM_BLOCK_SIZE + 4
PERF_SHARED_TOKENS = 2 * LCM_BLOCK_SIZE
PERF_PROMPT_TOKENS = PERF_SHARED_TOKENS + PERF_SHARED_TOKENS // 9
MAX_MODEL_LEN = 1048576
MAX_OUTPUT_TOKENS = 32
SECRET = "7391"
API_MODEL = "dsv41-flash-pool-watch"
THROUGHPUT_RATIO = 0.90
HTTP_TIMEOUT_SECONDS = 3600
METRICS_SETTLE_SECONDS = 3
LEG_PORT_OFFSET = 100
STORE_ERROR_MARKERS = (
    "Failed to get ",
    "Failed to load blocks.",
    "KV load failed for hybrid request",
    "Transfer failed for key:",
)


def _transfer_config(prefill: bool, use_pool: bool) -> dict[str, Any]:
    role = "kv_producer" if prefill else "kv_consumer"
    transfer = {
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": role,
        "kv_port": 26010 if prefill else 27010,
        "kv_connector_extra_config": {
            "prefill": {"dp_size": DP_SIZE, "tp_size": 1},
            "decode": {"dp_size": DP_SIZE, "tp_size": 1},
        },
    }
    if not use_pool:
        return transfer
    return {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "connectors": [
                transfer,
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_role": role,
                    "kv_connector_extra_config": {
                        "backend": "mooncake",
                        "lookup_rpc_port": "0",
                        "use_layerwise": False,
                    },
                },
            ],
        },
    }


def _template(prefill: bool, use_pool: bool) -> NodeTemplate:
    envs = {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_USE_MODELSCOPE": "true",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_HOST_IP": "${LOCAL_IP}",
        "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        # Cross-node PD needs UBoE; single-node PEER2PEER is insufficient.
        "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.protocol_desc":["uboe:device"]}',
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "HCCL_BUFFSIZE": "1024" if prefill else "1600",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,pinned_mem_register:True",
        "PYTHONHASHSEED": "0",
    }
    values = {
        "--host": "0.0.0.0",
        "--port": "${PORT}",
        "--served-model-name": API_MODEL,
        "--data-parallel-size": "${DP_SIZE}",
        "--data-parallel-size-local": "1",
        "--data-parallel-rank": "${DP_RANK}",
        "--data-parallel-address": "${DP_ADDRESS}",
        "--data-parallel-rpc-port": "${DP_RPC_PORT}",
        "--tensor-parallel-size": "1",
        "--max-model-len": str(MAX_MODEL_LEN),
        "--max-num-batched-tokens": "5120" if prefill else "1024",
        "--max-num-seqs": "16" if prefill else "64",
        "--gpu-memory-utilization": "0.90" if prefill else "0.92",
        "--block-size": str(BLOCK_SIZE),
        "--quantization": "deepseek_v4_fp8",
        "--engram-config": json.dumps({"cpu_offload": True, "dp_shared_memory": True}),
        "--tokenizer-mode": "deepseek_v41",
        "--tool-call-parser": "deepseek_v41",
        "--reasoning-parser": "deepseek_v41",
        "--speculative-config": json.dumps(
            {"method": "dspark", "num_speculative_tokens": 5, **({"enforce_eager": True} if prefill else {})}
        ),
        "--additional-config": json.dumps(
            {"multistream_engram_overlap": False, "multistream_overlap_shared_expert": True}
            if prefill
            else {
                "multistream_overlap_shared_expert": True,
                "combine_quant_mode": 4,
                "scheduler_config": {"recompute_scheduler_enable": True},
            }
        ),
        "--kv-transfer-config": json.dumps(_transfer_config(prefill, use_pool)),
    }
    command = [arg for pair in values.items() for arg in pair]
    command += ["--trust-remote-code", "--enable-expert-parallel", "--enable-auto-tool-choice"]
    command += ["--enable-prefix-caching" if prefill and not use_pool else "--no-enable-prefix-caching"]
    if prefill:
        command += ["--enforce-eager", "--swa-bounded-replay"]
    else:
        command += ["--no-swa-bounded-replay", "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}']
    return NodeTemplate(envs=envs, server_cmd_template=command)


def build_config(model: str, cluster_ips: list[str], use_pool: bool) -> ExternalDPConfig:
    if len(cluster_ips) != 2 or len(set(cluster_ips)) != 2:
        raise ValueError("Specify two different node IPs in P, D order")
    offset = 0 if use_pool else LEG_PORT_OFFSET
    nodes = [
        NodeInfo(
            ip=ip,
            port_start=7100 + offset,
            dp_rpc_port=12321 + offset,
            dp_size=DP_SIZE,
            dp_size_local=DP_SIZE,
            dp_rank_start=0,
            tp_size=1,
            dp_address=ip,
        )
        for ip in cluster_ips
    ]
    config = ExternalDPConfig(
        test_name="a5_n11_1p1d_mooncake_dram",
        model=model,
        num_nodes=2,
        npu_per_node=DP_SIZE,
        cluster_hosts=None,
        cluster_ips=cluster_ips,
        routing=RoutingConfig(
            type=ROUTING_DISAGGREGATED_PREFILL,
            proxy_node_index=0,
            proxy_host=cluster_ips[0],
            proxy_port=1999 + offset,
            proxy_script="examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py",
            groups={"prefiller": [0], "decoder": [1]},
        ),
        nodes=nodes,
        launch_templates=[_template(True, use_pool), _template(False, use_pool)],
        kv_pool=MooncakeKVPoolConfig(
            master_port=30050,
            metrics_port=30052,
            config={
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "4GB",
                "local_buffer_size": "5GB",
                "preferred_segment": False,
                "prefer_alloc_in_same_node": True,
            },
        )
        if use_pool
        else None,
    )
    ExternalDPConfigLoader._validate_config(config)
    return config


class ProxyRunner:
    """Adapt the PD HTTP path to the existing pool watch helper protocol."""

    def __init__(self, config: ExternalDPConfig, prefill_log_dir: Path | None = None):
        self.prefill_log_dir = prefill_log_dir
        self.proxies = [
            f"http://{config.routing.proxy_host}:{config.routing.proxy_port + rank}" for rank in range(DP_SIZE)
        ]
        self.prefill_urls = [
            f"http://{config.nodes[0].ip}:{config.nodes[0].port_start + rank}" for rank in range(DP_SIZE)
        ]

    def _generate(self, index: int, prompt: list[int], max_tokens: int) -> tuple[list[int], str]:
        response = requests.post(
            f"{self.proxies[index % DP_SIZE]}/v1/completions",
            json={
                "model": API_MODEL,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "ignore_eos": True,
            },
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("choices"):
            raise AssertionError(f"PD proxy returned no completion: {payload}")
        # HTTP does not provide output token IDs. Only semantic checks are used.
        return [], str(payload["choices"][0]["text"])

    def generate_greedy(self, prompts: list[list[int]], max_tokens: int) -> list[tuple[list[int], str]]:
        if not prompts:
            return []
        # Each proxy is pinned to one P/D pair. Pad small batches so every P
        # cache is seeded; a load-balancing proxy cannot guarantee coverage.
        padded = prompts + [prompts[0]] * ((-len(prompts)) % DP_SIZE)
        with ThreadPoolExecutor(max_workers=len(padded)) as executor:
            futures = [
                executor.submit(self._generate, index, prompt, max_tokens) for index, prompt in enumerate(padded)
            ]
            outputs = [future.result() for future in futures]
        return outputs[: len(prompts)]

    def get_metrics(self) -> dict[str, float]:
        time.sleep(METRICS_SETTLE_SECONDS)
        self.assert_no_store_errors()
        totals: dict[str, float] = {}
        for url in self.prefill_urls:
            response = requests.get(f"{url}/metrics", timeout=60)
            response.raise_for_status()
            for family in text_string_to_metric_families(response.text):
                for sample in family.samples:
                    name = sample.name.removesuffix("_total")
                    if name.startswith("vllm:"):
                        totals[name] = totals.get(name, 0.0) + sample.value
        return totals

    def assert_no_store_errors(self) -> None:
        # Lookup hit counters can grow even when the subsequent Store get fails.
        if self.prefill_log_dir is None:
            return
        for path in self.prefill_log_dir.glob("rank-*.log"):
            text = path.read_text(errors="replace")
            for marker in STORE_ERROR_MARKERS:
                assert marker not in text, f"Store transfer error in {path}: {marker}"


def measure(config: ExternalDPConfig, use_pool: bool, log_root: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(config.model), trust_remote_code=True)
    prompt = build_pool_accuracy_prompt(tokenizer, ACCURACY_TOKENS, MAX_MODEL_LEN, secret=SECRET)
    runner = ProxyRunner(config, log_root / "node-0")
    outputs = runner.generate_greedy([prompt] * DP_SIZE, MAX_OUTPUT_TOKENS)
    assert all(extract_pool_answer(text) == SECRET for _, text in outputs), outputs
    if use_pool:
        hit = run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=len(prompt),
            prompt_ids=prompt,
            replicas=DP_SIZE,
            max_tokens=MAX_OUTPUT_TOKENS,
            lcm_block_size=LCM_BLOCK_SIZE,
            check_output=False,
            answer_secret=SECRET,
            tag="n11-1p1d-dram",
        )
        hit_tokens = hit["r3"]
    else:
        _, hit_tokens = _control_hit_outputs(runner, len(prompt), MAX_OUTPUT_TOKENS, prompt)
    probe: dict[str, int] = {}
    throughput = _collect_perf(
        runner,
        PERF_PROMPT_TOKENS,
        shared_tokens=PERF_SHARED_TOKENS,
        seed_block_tokens=BLOCK_SIZE,
        probe_hits=probe,
        pool_leg=use_pool,
    )
    runner.assert_no_store_errors()
    expected_probe = DP_SIZE * expected_hit_token_count(PERF_SHARED_TOKENS + BLOCK_SIZE, BLOCK_SIZE, LCM_BLOCK_SIZE)
    assert probe["hits"] == expected_probe, f"Expected {expected_probe} probe hits, got {probe}"
    return {
        "phase": "pool" if use_pool else "control",
        "model": config.model,
        "cluster_ips": config.cluster_ips,
        "accuracy": True,
        "hit_tokens": hit_tokens,
        "probe_hits": probe["hits"],
        "throughput": throughput,
        "perf_prompt_tokens": PERF_PROMPT_TOKENS,
        "perf_shared_tokens": PERF_SHARED_TOKENS,
    }


def compare_reports(log_dir: Path) -> dict[str, Any]:
    pool = json.loads((log_dir / "pool" / "result.json").read_text())
    control = json.loads((log_dir / "control" / "result.json").read_text())
    for key in ("model", "cluster_ips", "perf_prompt_tokens", "perf_shared_tokens", "probe_hits"):
        assert pool[key] == control[key], f"A/B mismatch for {key}: {pool[key]} != {control[key]}"
    assert pool["phase"] == "pool" and control["phase"] == "control"
    assert pool["accuracy"] and control["accuracy"] and pool["probe_hits"] > 0
    for result in (pool, control):
        assert math.isfinite(result["throughput"]) and result["throughput"] > 0
    ratio = pool["throughput"] / control["throughput"]
    report = {
        "pool": pool,
        "control": control,
        "ratio": ratio,
        "threshold": THROUGHPUT_RATIO,
        "pass": ratio >= THROUGHPUT_RATIO,
    }
    (log_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["pass"], f"PD pool/local throughput ratio {ratio:.4f} < {THROUGHPUT_RATIO}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pool", "control", "compare"), required=True)
    parser.add_argument("--cluster-ips", nargs=2, metavar=("P_IP", "D_IP"))
    parser.add_argument("--node-index", type=int, choices=(0, 1))
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Render commands without starting services")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.phase == "compare":
        print(json.dumps(compare_reports(args.log_dir), indent=2))
        return
    if args.cluster_ips is None or args.node_index is None:
        parser.error("pool/control require --cluster-ips P_IP D_IP and --node-index 0|1")
    config = build_config(args.model, args.cluster_ips, args.phase == "pool")
    ranks = RankResolver(config).resolve()
    if args.dry_run:
        commands = [{"command": cmd.cmd, "env": cmd.env} for cmd in build_all_server_commands(config, ranks)]
        proxies = [
            build_proxy_server_cmd(
                replace(config, routing=replace(config.routing, proxy_port=config.routing.proxy_port + rank)),
                [item for item in ranks if item.local_rank == rank],
            )
            for rank in range(DP_SIZE)
        ]
        print(json.dumps({"servers": commands, "proxies": proxies}, indent=2))
        return
    log_root = args.log_dir / args.phase
    result_path = log_root / "result.json"
    if args.node_index == 0:
        log_root.mkdir(parents=True, exist_ok=True)
        if result_path.exists():
            raise FileExistsError(f"Use a new --log-dir; refusing stale report {result_path}")
    with ExitStack() as stack:
        pool = stack.enter_context(
            create_kv_pool_manager(config=config, current_node_index=args.node_index, log_root=log_root)
        )
        stack.enter_context(
            ExternalDPServerManager(
                config=config,
                ranks=ranks,
                current_node_index=args.node_index,
                log_root=log_root,
                extra_envs=pool.server_envs,
            )
        )
        if args.node_index == 1:
            wait_master_rank_stopped(ranks, timeout=HTTP_TIMEOUT_SECONDS)
            return
        wait_ranks_ready(ranks, timeout=HTTP_TIMEOUT_SECONDS)
        for rank_index in range(DP_SIZE):
            proxy_config = replace(
                config, routing=replace(config.routing, proxy_port=config.routing.proxy_port + rank_index)
            )
            proxy = stack.enter_context(
                ExternalDPProxyLauncher(
                    config=proxy_config,
                    ranks=[rank for rank in ranks if rank.local_rank == rank_index],
                    current_node_index=0,
                    log_root=log_root / f"proxy-{rank_index}",
                )
            )
            proxy.wait_ready()
        result = measure(config, args.phase == "pool", log_root)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
