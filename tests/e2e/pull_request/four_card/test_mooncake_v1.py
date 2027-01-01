# SPDX-License-Identifier: Apache-2.0
"""V1 pull/layerwise PD output parity and cache reuse on two or four NPUs."""

import json
import random
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
import requests
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e import conftest as pd_utils
from tests.e2e.conftest import DisaggPDProxy, RemotePDServer, wait_until_npu_memory_free

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "The capital of France is",
    "用一句话解释什么是缓存。",
    "def fibonacci(n):\n    ",
    "Caching stores previous computation. " * 80 + "Summarize:",
]
pytestmark = pytest.mark.e2e_model(MODEL)


def _pd_port_base(tp_size: int, callback_count: int) -> int:
    # Keep the proxy port outside Ascend Direct's 20000-35999 range and
    # Linux's default ephemeral range (32768-60999). Health checks open
    # outbound connections between this probe and the proxy's bind.
    count = 3 + callback_count + 2 * tp_size
    for _ in range(32):
        base = random.randint(61000, 65536 - count)
        with ExitStack() as sockets:
            try:
                for port in range(base, base + count):
                    sockets.enter_context(socket.socket()).bind(("", port))
            except OSError:
                continue
            return base
    raise RuntimeError(f"Could not find {count} consecutive free ports for Mooncake PD")


def _completions(port: int, model: str, prompt: str | list[str]) -> list[tuple[str, str]]:
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            f"http://127.0.0.1:{port}/v1/completions",
            json={
                "model": model,
                "prompt": prompt,
                "temperature": 0,
                "seed": 0,
                "max_tokens": 32,
                "ignore_eos": True,
            },
            timeout=180,
        )
        response.raise_for_status()
        choices = sorted(response.json()["choices"], key=lambda choice: choice["index"])
        expected_count = len(prompt) if isinstance(prompt, list) else 1
        assert [choice["index"] for choice in choices] == list(range(expected_count))
        assert all(choice["text"] for choice in choices), "empty completion"
        return [(choice["text"], choice["finish_reason"]) for choice in choices]


def _complete(port: int, model: str, prompt: str) -> tuple[str, str]:
    return _completions(port, model, prompt)[0]


@pytest.mark.parametrize(
    "connector,tp_size",
    [("MooncakeConnectorV1", 1), ("MooncakeConnectorV1", 2), ("MooncakeLayerwiseConnector", 1)],
    ids=["pull-tp1", "pull-tp2", "layerwise-tp1"],
)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="prefix_caching,batch_invariant",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A2",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_mooncake_v1_output_parity(connector, tp_size, monkeypatch):
    model = maybe_model_redirect(MODEL)
    # The layerwise proxy binds one callback port per worker after its public port.
    callback_count = 4 if connector == "MooncakeLayerwiseConnector" else 0
    p_port = _pd_port_base(tp_size, callback_count)
    d_port, proxy_port, kv_base = p_port + 1, p_port + 2, p_port + 3 + callback_count
    if connector == "MooncakeLayerwiseConnector":
        monkeypatch.setattr(
            pd_utils,
            "DISAGG_PD_PROXY_SCRIPT",
            pd_utils.DISAGG_PD_PROXY_SCRIPT.with_name("load_balance_proxy_layerwise_server_example.py"),
        )
    servers = []
    for port, role, kv_port in ((p_port, "kv_producer", kv_base), (d_port, "kv_consumer", kv_base + tp_size)):
        servers.append(
            [
                model,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tensor-parallel-size",
                str(tp_size),
                "--max-model-len",
                "2048",
                "--max-num-batched-tokens",
                "2048",
                "--max-num-seqs",
                "8",
                "--gpu-memory-utilization",
                "0.25",
                "--enable-prefix-caching",
                "--compilation-config",
                '{"cudagraph_mode":"NONE"}',
                "--additional-config",
                '{"ascend_compilation_config":{"fuse_norm_quant":false}}',
                "--kv-transfer-config",
                json.dumps(
                    {
                        "kv_connector": connector,
                        "kv_role": role,
                        "kv_port": kv_port,
                        "kv_connector_extra_config": {
                            "use_ascend_direct": True,
                            "prefill": {"dp_size": 1, "tp_size": tp_size},
                            "decode": {"dp_size": 1, "tp_size": tp_size},
                        },
                    }
                ),
            ]
        )
    with (
        RemotePDServer(servers, env_dict={"VLLM_BATCH_INVARIANT": "1", "HCCL_BUFFSIZE": "1024"}),
        DisaggPDProxy(proxy_port, [p_port], [d_port]),
    ):
        # Ordinary inference on P supplies the reference without a third model.
        expected = [_complete(p_port, model, prompt) for prompt in PROMPTS]
        if connector == "MooncakeLayerwiseConnector":
            # One HTTP request with multiple children exercises D destinations
            # and terminal IDs independently of the concurrent requests below.
            assert _completions(proxy_port, model, PROMPTS) == expected
            # The two continuations share full blocks already cached by D.
            # Only their distinct suffixes need to be transferred.
            continuations = [PROMPTS[-1] + suffix for suffix in (" in English", " in French")]
            references = [_complete(p_port, model, prompt) for prompt in continuations]
            assert _completions(proxy_port, model, continuations) == references
        assert [_complete(proxy_port, model, prompt) for prompt in PROMPTS] == expected
        # Repeat prompts concurrently to exercise cached blocks and request isolation.
        with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
            actual = list(pool.map(lambda prompt: _complete(proxy_port, model, prompt), PROMPTS))
        assert actual == expected
        with requests.Session() as session:
            session.trust_env = False
            metrics = session.get(f"http://127.0.0.1:{d_port}/metrics", timeout=10)
            metrics.raise_for_status()
        hits = [
            float(line.rsplit(" ", 1)[1])
            for line in metrics.text.splitlines()
            if line.startswith("vllm:external_prefix_cache_hits_total{")
        ]
        assert hits and sum(hits) > 0, "decode completed without any external KV cache hits"
