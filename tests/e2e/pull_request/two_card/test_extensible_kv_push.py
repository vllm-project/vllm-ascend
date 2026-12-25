# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_ports_list

from tests.e2e.conftest import DisaggPDProxy, RemotePDServer, wait_until_npu_memory_free

MODEL = "Qwen/Qwen3-0.6B"
pytestmark = pytest.mark.e2e_model(MODEL)


def _run_push(enabled: bool) -> list[int]:
    model = maybe_model_redirect(MODEL)
    p, d, proxy, p_kv, d_kv = get_open_ports_list(5)
    servers = [
        [
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "16",
            "--enable-sleep-mode",
            "--enable-extensible-kv-cache" if enabled else "--no-enable-extensible-kv-cache",
            "--additional-config",
            json.dumps({"weight_nz_mode": 0}),
            "--kv-transfer-config",
            json.dumps({"kv_connector": "MooncakePushConnector", "kv_role": role, "kv_port": kv_port}),
        ]
        for port, role, kv_port in ((p, "kv_producer", p_kv), (d, "kv_consumer", d_kv))
    ]
    # Sleep uses the memory pool, which disallows expandable segments.
    env = {"VLLM_SERVER_DEV_MODE": "1", "PYTORCH_NPU_ALLOC_CONF": "", "VLLM_HOST_IP": "127.0.0.1"}
    with RemotePDServer(servers, env_dicts=[env, env]), DisaggPDProxy(proxy, [p], [d], layerwise=True):

        def complete():
            response = requests.post(
                f"http://127.0.0.1:{proxy}/v1/completions",
                json=dict(
                    model=model,
                    prompt="The harbour was quiet. " * 120 + "Write a story about the harbour.",
                    temperature=0,
                    max_tokens=16,
                    return_token_ids=True,
                ),
                timeout=90,
            )
            response.raise_for_status()
            body = response.json()
            return body["choices"][0]["token_ids"], body["usage"]["prompt_tokens"]

        tokens, length = complete()
        assert tokens and length > 128
        for action in ("sleep?level=1", "wake_up"):
            for port in (p, d):
                requests.post(f"http://127.0.0.1:{port}/{action}", timeout=60).raise_for_status()
        assert complete() == (tokens, length)
        metrics = requests.get(f"http://127.0.0.1:{d}/metrics", timeout=10)
        metrics.raise_for_status()
        hits = sum(
            sample.value
            for family in text_string_to_metric_families(metrics.text)
            for sample in family.samples
            if sample.name == "vllm:prompt_tokens_by_source_total"
            and sample.labels.get("source") == "external_kv_transfer"
        )
        assert hits == 2 * length
        return tokens


@pytest.mark.e2e_coverage(
    arch="dense",
    parallel="",
    feature="sleep_wake,prefix_caching",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="BF16",
    graph_mode="aclgraph",
)
@wait_until_npu_memory_free()
def test_extensible_kv_push():
    assert _run_push(False) == _run_push(True)
