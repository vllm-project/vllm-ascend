# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Shared server, device and control helpers for RLHF tests across card counts."""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from tests.e2e.conftest import RemoteOpenAIServer

CONTROL_TIMEOUT = 60


def server_visible_devices(device_index: int, world_size: int) -> str:
    """Map consecutive parent logical devices to child-server physical IDs."""
    if device_index < 0 or world_size < 1:
        raise ValueError("Device index must be non-negative and world size must be positive")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is None:
        return ",".join(str(index) for index in range(device_index, device_index + world_size))
    devices = [device.strip() for device in visible.split(",")]
    if any(not device.isdecimal() for device in devices) or len(set(devices)) != len(devices):
        raise ValueError(f"Invalid ASCEND_RT_VISIBLE_DEVICES: {visible!r}; expected distinct numeric device IDs")
    if device_index + world_size > len(devices):
        raise ValueError(
            f"Logical devices [{device_index}, {device_index + world_size}) exceed parent visibility {visible!r}"
        )
    return ",".join(devices[device_index : device_index + world_size])


def post_control(server: RemoteOpenAIServer, route: str, *, json=None, params=None, timeout=CONTROL_TIMEOUT):
    response = requests.post(server.url_for(route), json=json, params=params, timeout=timeout)
    response.raise_for_status()
    return response


def wait_for_free_device_memory(
    device_index: int,
    gpu_memory_utilization: float,
    *,
    timeout: float = 300.0,
    margin_bytes: int = 2 * 2**30,
) -> None:
    """Block until a card has enough free HBM for a server at this utilization.

    The reference server and the live-update lane share one card, and a vLLM
    server reserves ``gpu_memory_utilization`` of whatever HBM is free *when it
    starts*. The previous server's process tree needs a moment to hand its HBM
    back after it exits, so a lane started in that window dies in
    ``init_device`` with "Free memory ... is less than desired GPU memory
    utilization" — an environment race, not a transfer bug. Waiting here turns
    that into a short pause. A device that reports no total (stubbed CPU
    environments) is not gated at all.
    """
    import torch

    deadline = time.monotonic() + timeout
    while True:
        free_bytes, total_bytes = torch.npu.mem_get_info(device_index)
        if total_bytes <= 0:
            return
        if free_bytes >= gpu_memory_utilization * total_bytes + margin_bytes:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"device {device_index} did not free enough HBM for "
                f"gpu_memory_utilization={gpu_memory_utilization}: "
                f"{free_bytes / 2**30:.1f}/{total_bytes / 2**30:.1f} GiB free after {timeout:.0f}s"
            )
        time.sleep(5)


_ENGINES_REGISTERED = False


def register_engines_once() -> None:
    """Register the Ascend weight transfer engines exactly once per process.

    ``register_engine()`` is not idempotent: the underlying factories raise
    ``ValueError: Weight transfer trainer engine 'hccl' is already registered``
    when a backend name is registered twice. Every test module that needs the
    engines must therefore share this process-wide guard instead of keeping a
    per-module flag, which would raise as soon as two modules run in the same
    pytest session (e.g. the NPU IPC and HCCL suites).
    """
    global _ENGINES_REGISTERED
    if _ENGINES_REGISTERED:
        return
    from vllm_ascend.distributed.weight_transfer import register_engine

    register_engine()
    _ENGINES_REGISTERED = True


@contextmanager
def rlhf_server(
    model: str,
    *,
    vllm_serve_args: list[str],
    server_port: int,
    env_dict: dict[str, str] | None = None,
    server_host: str = "127.0.0.1",
) -> Iterator[RemoteOpenAIServer]:
    """Start a server on an explicit port and release it when the caller exits."""
    from tests.e2e.conftest import RemoteOpenAIServer

    with RemoteOpenAIServer(
        model,
        vllm_serve_args=vllm_serve_args,
        server_host=server_host,
        server_port=server_port,
        env_dict=env_dict,
        auto_port=False,
    ) as server:
        yield server


# ---------------------------------------------------------------------------
# Model / server defaults
# ---------------------------------------------------------------------------

MODEL_NAME = os.environ.get("VLLM_TEST_MODEL", "Qwen/Qwen3-0.6B")

_BASE_ARGS = [
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "2048",
    "--max-num-seqs",
    "32",
    "--gpu-memory-utilization",
    "0.75",
    "--enable-sleep-mode",
    "--enforce-eager",
]

# Lightweight args for state-machine / protocol tests that don't need real
# weights (avoids spending time downloading a 1B checkpoint in T0 tests).
_DUMMY_ARGS = [
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "128",
    "--max-num-seqs",
    "8",
    "--gpu-memory-utilization",
    "0.5",
    "--enable-sleep-mode",
    "--enforce-eager",
    "--load-format",
    "dummy",
]


def _wait_for_port_free(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return
        time.sleep(0.5)


def _stop_server(proc, port: int, timeout: float = 10.0) -> None:
    """Stop the server and its EngineCore children, then wait for the port."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=timeout)
    # EngineCore can outlive the API server; reap the whole server session.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    _wait_for_port_free(port, timeout)


# ---------------------------------------------------------------------------
# Server harness
# ---------------------------------------------------------------------------


@contextmanager
def server(
    extra_args=None,
    port: int = 8770,
    timeout: float = 180.0,
    dummy_weights: bool = False,
    weight_nz_mode: int | None = 0,
):
    """Launch a vLLM server with the dev router; yield its base URL.

    Args:
        extra_args:      Additional CLI flags appended after the base args.
        port:            HTTP port to bind (caller is responsible for uniqueness).
        timeout:         Seconds to wait for /health before giving up.
        dummy_weights:   If True, use --load-format dummy (fast, no real weights).
        weight_nz_mode:  Override AscendConfig.weight_nz_mode; pass None to keep
                         the default (FRACTAL_NZ enabled).
    """
    env = {
        **os.environ,
        "VLLM_SERVER_DEV_MODE": "1",
        "HF_HUB_OFFLINE": "1",
    }
    base = _DUMMY_ARGS if dummy_weights else _BASE_ARGS
    nz_args = ["--additional-config", f'{{"weight_nz_mode": {weight_nz_mode}}}'] if weight_nz_mode is not None else []
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_NAME,
        "--port",
        str(port),
        "--served-model-name",
        "m",
        *nz_args,
        *(base + (extra_args or [])),
    ]
    # Establish the test process's NPU device context while the card is still
    # idle, before the server reserves most of device memory. Otherwise the
    # first in-process mem_get_info() in npu_free_bytes() would cold-init the
    # device against a running server — the pattern that made the old
    # subprocess helper time out on CI.
    import torch

    torch.npu.mem_get_info(0)
    gpu_memory_utilization = float(base[base.index("--gpu-memory-utilization") + 1])
    wait_for_free_device_memory(0, gpu_memory_utilization)
    _wait_for_port_free(port)
    # EngineCore is a child of the API server; a new session lets teardown
    # kill the whole tree without touching the pytest process group.
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    url = f"http://localhost:{port}"
    try:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vllm server exited during startup (exit code {proc.returncode}); see server logs")
            with contextlib.suppress(Exception):
                if requests.get(f"{url}/health", timeout=3).status_code == 200:
                    break
            time.sleep(1)
        else:
            raise RuntimeError("vllm server did not start in time")
        yield url
    finally:
        _stop_server(proc, port)


# ---------------------------------------------------------------------------
# Polling helper (200-lie workaround)
# ---------------------------------------------------------------------------


def poll_until(
    predicate: Callable[[], bool],
    timeout: float = 10.0,
    interval: float = 0.5,
) -> bool:
    """Poll predicate() until it returns True or timeout expires.

    Workaround for the vLLM sleep/wake "200-lie" — the HTTP endpoints may
    return 200 before the underlying operation is complete, so callers that
    need to verify state *after* an operation can use this helper instead of
    assuming the 200 means completion.

    Returns True if predicate became true within timeout, False otherwise.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if predicate():
                return True
        except Exception:
            pass
        time.sleep(interval)
    return False


# ---------------------------------------------------------------------------
# HTTP helpers — generation
# ---------------------------------------------------------------------------


def gen(url, prompt="The capital of France is", max_tokens=8, timeout=30):
    """Fire a /v1/completions request; return JSON or None on any error."""
    try:
        r = requests.post(
            f"{url}/v1/completions",
            json={
                "model": "m",
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
            },
            timeout=timeout,
        )
        return r.json()
    except Exception:
        return None


def gen_with_logprobs(url, prompt="The capital of France is", max_tokens=8, logprobs=5, timeout=30):
    """Fire a /v1/completions request with logprobs; return JSON or None."""
    try:
        r = requests.post(
            f"{url}/v1/completions",
            json={
                "model": "m",
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "logprobs": logprobs,
            },
            timeout=timeout,
        )
        return r.json()
    except Exception:
        return None


def ok(resp) -> bool:
    """True iff resp is a successful completion (has choices, no error key)."""
    return resp is not None and "choices" in resp and bool(resp["choices"]) and "error" not in resp


# ---------------------------------------------------------------------------
# HTTP helpers — sleep / wake / pause / resume
# ---------------------------------------------------------------------------


def sleep(url, level=1, mode="abort"):
    # Level-1 sleep backs up ~1.2 GiB of weights through pinned host memory
    # and takes ~10 s on A3; under CI load 15 s was not enough.
    return requests.post(f"{url}/sleep", params={"level": level, "mode": mode}, timeout=60).status_code


def wake(url, tags=None):
    params = {"tags": tags} if tags else {}
    return requests.post(f"{url}/wake_up", params=params, timeout=60).status_code


def release_kv_cache(url):
    return requests.post(f"{url}/release_kv_cache_memory", timeout=CONTROL_TIMEOUT).status_code


def pause(url, mode="abort", clear_cache=True):
    return requests.post(
        f"{url}/pause",
        params={"mode": mode, "clear_cache": clear_cache},
        timeout=60,
    ).status_code


def resume(url):
    return requests.post(f"{url}/resume", timeout=10).status_code


def is_sleeping(url) -> bool:
    return requests.get(f"{url}/is_sleeping", timeout=5).json()["is_sleeping"]


def is_paused(url) -> bool:
    return requests.get(f"{url}/is_paused", timeout=5).json()["is_paused"]


def health(url) -> int:
    try:
        return requests.get(f"{url}/health", timeout=5).status_code
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# HTTP helpers — weight transfer
# ---------------------------------------------------------------------------


def start_weight_update(url, is_checkpoint_format=True):
    return requests.post(
        f"{url}/start_weight_update",
        json={"is_checkpoint_format": is_checkpoint_format},
        timeout=10,
    )


def finish_weight_update(url):
    return requests.post(f"{url}/finish_weight_update", timeout=10)


def get_world_size(url, include_dp=True):
    return requests.get(
        f"{url}/get_world_size",
        params={"include_dp": include_dp},
        timeout=5,
    )


# ---------------------------------------------------------------------------
# NPU / metrics helpers
# ---------------------------------------------------------------------------


def npu_free_bytes(device: int = 0) -> int:
    """Read NPU free bytes in-process (device-wide free memory).

    Do NOT shell out to a fresh python subprocess as the upstream CUDA test
    does: on Ascend a cold ``import torch`` + device-context init in a child
    process can exceed a 10s timeout while the vLLM server holds the same card
    busy (torch_npu init is far heavier than CUDA's). ``mem_get_info`` reports
    device-wide free bytes, so an in-process query returns the same value
    without paying subprocess startup cost. The device context is warmed up in
    ``server()`` while the card is still idle.
    """
    import torch

    return int(torch.npu.mem_get_info(device)[0])


def sleep_metrics(url):
    """Return (awake, weights_offloaded, discard_all) from /metrics."""
    try:
        from prometheus_client.parser import text_string_to_metric_families
    except ImportError:
        return None, None, None

    r = requests.get(f"{url}/metrics", timeout=5)
    vals: dict = {}
    for family in text_string_to_metric_families(r.text):
        if family.name == "vllm:engine_sleep_state":
            for s in family.samples:
                vals[s.labels.get("sleep_state", "")] = s.value
    return vals.get("awake"), vals.get("weights_offloaded"), vals.get("discard_all")
