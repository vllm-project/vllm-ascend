# SPDX-License-Identifier: Apache-2.0
"""Services and handoff evidence for the Layerwise EPD tests."""

import json
import time
from collections.abc import Callable

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families

from tests.e2e.conftest import DISAGG_EPD_PROXY_SCRIPT, DisaggEpdProxy

HOST = "127.0.0.1"


class LayerwiseEpdProxy(DisaggEpdProxy):
    script = (
        DISAGG_EPD_PROXY_SCRIPT.parents[1] / "epd_disaggregated" / "epd_load_balance_proxy_layerwise_server_example.py"
    )
    health_endpoint = "healthcheck"

    def __init__(
        self, prefill: int, decode: int, port: int, *, encode: int | None = None, prefill_timeout: int | None = None
    ):
        args = ["--host", HOST, "--port", str(port)]
        for role, endpoint in (("encoder", encode), ("prefiller", prefill), ("decoder", decode)):
            if endpoint is not None:
                args += [f"--{role}-hosts", HOST, f"--{role}-ports", str(endpoint)]
        if prefill_timeout is not None:
            args += ["--prefill-timeout-seconds", str(prefill_timeout)]
        super().__init__(args, server_host=HOST, max_wait_seconds=120)


def kv_transfer_config(role: str, port: int) -> str:
    return json.dumps(
        {
            "kv_connector": "MooncakeLayerwiseConnector",
            "kv_role": role,
            "kv_port": port,
            "kv_connector_extra_config": {
                "use_ascend_direct": True,
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode": {"dp_size": 1, "tp_size": 1},
            },
        }
    )


def remote_kv_hits(port: int) -> float:
    response = requests.get(f"http://{HOST}:{port}/metrics", timeout=5)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "vllm:external_prefix_cache_hits_total"
    )


def wait_until(predicate: Callable[[], bool], timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out after {timeout}s waiting for {description}")
        time.sleep(0.2)
