# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Two-card EPD fault injection: encoder disconnect, restart and graceful shutdown."""

from __future__ import annotations

import signal
import time
from pathlib import Path

import psutil
import pytest
import requests

from tests.e2e.conftest import RemoteEPDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import (
    MODEL,
    REQUEST_TIMEOUT_SECONDS,
    assert_outputs_equal,
    collect_baseline,
    encoder_server_args,
    epd_pair,
    image_payload,
    image_urls,
    post_chat,
    post_chat_request,
)

# Proxy CLI value used by the disconnect case; a refused connection must fail
# long before this budget, so the test can assert a much smaller real bound.
ENCODE_STAGE_TIMEOUT_SECONDS = 30.0
# Measured upper bound for one image request after the E process was killed.
DISCONNECT_ERROR_MAX_SECONDS = 10.0
# Task requirement: every EPD process must exit within 60 s of SIGTERM.
GRACEFUL_SHUTDOWN_MAX_SECONDS = 60.0


def _metrics_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/metrics"


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal",
    feature="",
    parallel="",
    deploy="epd",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_encoder_disconnect_returns_error() -> None:
    with epd_pair("fault_disconnect", encode_timeout=ENCODE_STAGE_TIMEOUT_SECONDS) as cluster:
        cluster.servers.terminate_instance(0)
        request_body = image_payload([image_urls()[0]], "Describe this image.", max_tokens=8)

        started = time.monotonic()
        response = post_chat_request(cluster.proxy_chat_url, request_body, timeout=REQUEST_TIMEOUT_SECONDS)
        elapsed = time.monotonic() - started

        assert response.status_code == 502, (
            f"dead encoder request returned {response.status_code}, expected a 502: {response.text}"
        )
        assert elapsed < DISCONNECT_ERROR_MAX_SECONDS, (
            f"dead encoder request took {elapsed:.3f}s, expected less than {DISCONNECT_ERROR_MAX_SECONDS}s"
        )

        metrics = requests.get(_metrics_url(cluster.proxy_port), timeout=30)
        assert metrics.status_code == 200, metrics.text
        assert 'epd_requests_total{stage="encode",status="connection"}' in metrics.text, metrics.text
        assert 'epd_retries_total{stage="encode"}' in metrics.text, metrics.text


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal",
    feature="",
    parallel="",
    deploy="epd",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_encoder_restart_recovers() -> None:
    payload = image_payload([image_urls()[0]], "Describe this image.", max_tokens=16)
    baseline = collect_baseline([payload])[0]
    with epd_pair("fault_restart", encode_timeout=ENCODE_STAGE_TIMEOUT_SECONDS) as cluster:
        shared_storage_path = cluster.shared_storage_path
        cluster.servers.terminate_instance(0)
        with RemoteEPDServer(vllm_serve_args=[encoder_server_args(MODEL, cluster.encode_port, shared_storage_path)]):
            recovered = post_chat(cluster.proxy_chat_url, payload)

    assert_outputs_equal(recovered, baseline, context="encoder restart")


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal",
    feature="",
    parallel="",
    deploy="epd",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_graceful_shutdown_exit_codes() -> None:
    with epd_pair("fault_shutdown", encode_timeout=ENCODE_STAGE_TIMEOUT_SECONDS) as cluster:
        shared_storage_path = cluster.shared_storage_path
        post_chat(cluster.proxy_chat_url, image_payload([image_urls()[0]], "Describe this image.", max_tokens=4))
        pids = cluster.servers.instance_pids(include_children=True) + cluster.proxy.instance_pids(include_children=True)

        started = time.monotonic()
        # Drain the proxy before stopping the model servers.
        cluster.proxy.stop()
        cluster.servers.stop()
        elapsed = time.monotonic() - started
        print(f"EPD graceful shutdown completed in {elapsed:.3f}s")

        # A clean API-server code alone must not hide forced worker shutdown.
        cluster.proxy._assert_clean_shutdown()
        cluster.servers._assert_clean_shutdown()
        pids += cluster.servers.instance_pids(include_children=True) + cluster.proxy.instance_pids(
            include_children=True
        )

        # Uvicorn can re-raise SIGTERM after lifespan shutdown completes.
        assert cluster.proxy.exit_codes in ([0], [-signal.SIGTERM]), cluster.proxy.exit_codes
        assert len(cluster.servers.exit_codes) == 2
        assert all(code in (0, -signal.SIGTERM) for code in cluster.servers.exit_codes), cluster.servers.exit_codes
        assert elapsed < GRACEFUL_SHUTDOWN_MAX_SECONDS, (
            f"graceful shutdown took {elapsed:.3f}s, expected less than {GRACEFUL_SHUTDOWN_MAX_SECONDS}s"
        )

    assert not Path(shared_storage_path).exists(), f"EC shared storage was not cleaned up: {shared_storage_path}"
    alive = [pid for pid in pids if psutil.pid_exists(pid)]
    assert not alive, f"EPD processes still alive after shutdown: {alive}"
