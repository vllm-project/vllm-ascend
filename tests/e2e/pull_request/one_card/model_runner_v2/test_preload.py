# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Use one idle A2 or A3 NPU. From the repository root, run:

pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_preload.py
"""

import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import pytest
from vllm import LLM

from vllm_ascend.model_loader.preload import preload_supported


@pytest.mark.skipif(not preload_supported(), reason="Requires the legacy vLLM WeightCacheDaemon API")
def test_preload(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model = "Qwen/Qwen3-0.6B"
    # Keep the UUID-based socket path within the AF_UNIX length limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as socket_dir:
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "preload",
            "--model",
            model,
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "2048",
            "--enforce-eager",
            "--additional-config",
            '{"weight_nz_mode":0}',
            "--weight-cache-socket-dir",
            socket_dir,
        ]
        daemon = subprocess.Popen(command, start_new_session=True)
        try:
            deadline = time.monotonic() + 300
            while not any(path.is_socket() for path in Path(socket_dir).iterdir()):
                if daemon.poll() is not None:
                    pytest.fail(f"Preload daemon exited with code {daemon.returncode}")
                if time.monotonic() >= deadline:
                    pytest.fail("Timed out waiting for the preload socket")
                time.sleep(1)

            # A failed IPC import must fail initialization, even when the checkpoint is available.
            llm = LLM(
                model=model,
                dtype="bfloat16",
                max_model_len=2048,
                enforce_eager=True,
                gpu_memory_utilization=0.55,
                additional_config={"weight_nz_mode": 0},
                load_format="ipc_cache",
                model_loader_extra_config={"socket_dir": socket_dir, "fallback": False},
            )
            llm.llm_engine.engine_core.shutdown()
        finally:
            with suppress(ProcessLookupError):
                os.killpg(daemon.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                daemon.wait(timeout=30)
            with suppress(ProcessLookupError):
                os.killpg(daemon.pid, signal.SIGKILL)
            daemon.wait()
