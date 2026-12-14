# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Exercise benchmark validation and cleanup without launching any services."""

import contextlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil
import pytest

EXAMPLE = Path(__file__).resolve().parents[4] / "examples/disaggregated_encoder/disagg_1e1pd_example.sh"


@pytest.mark.parametrize(("completed", "failed", "exit_code"), [(4, 0, 0), (3, 1, 1), (3, 0, 1), (0, 4, 1)])
def test_benchmark_requires_every_prompt_to_succeed(tmp_path, completed, failed, exit_code):
    script = EXAMPLE.read_text()
    benchmark = script[script.index("\nrun_client vllm bench serve ") :]
    # Match vLLM 0.34, which writes failure counts but returns zero.
    stub = """
set -euo pipefail
MODEL=m NUM_PROMPTS=4 PROXY_PORT=10001 run_dir=$PWD
run_client() { "$@"; }
vllm() {
    [[ " $* " == *" --save-result "* ]]
    [[ " $* " == *" --result-dir $run_dir --result-filename bench.json "* ]]
    printf '%s\n' "$result" > "$run_dir/bench.json"
}
result=$1
"""
    result = json.dumps({"completed": completed, "failed": failed})
    run = subprocess.run(
        ["bash", "-c", stub + benchmark, "example", result], cwd=tmp_path, capture_output=True, text=True
    )
    assert run.returncode == exit_code, run.stderr
    if exit_code:
        assert f"completed {completed}/4 requests with {failed} failures" in run.stderr


@pytest.mark.parametrize("client", ["curl", "vllm"])
def test_sigterm_interrupts_active_client_and_stops_services(tmp_path, client):
    # Leave setsid, Bash's signal handling and the entire cleanup path real.
    # Replace every network, model and NPU command, including Python's port probe.
    stub = """#!/usr/bin/env bash
case "${0##*/}:$1" in
    vllm:serve|python:*/disagg_epd_proxy.py) ;;
    curl:*) [[ "$*" != */health* && "$CLIENT" == curl ]] || exit 0
            : > curl.started ;;
    vllm:bench) : > vllm.started ;;
    *) exit 0 ;;
esac
exec sleep 30
"""
    for command in ("python", "curl", "vllm"):
        path = tmp_path / command
        path.write_text(stub)
        path.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "LOG_PATH": str(tmp_path),
        "EC_SHARED_STORAGE_PATH": "",
        "MM_IMAGE_PATH": str(EXAMPLE),
        "CLIENT": client,
    }
    process = subprocess.Popen(["bash", str(EXAMPLE)], cwd=tmp_path, env=env)
    parent = psutil.Process(process.pid)
    children = []
    try:
        deadline = time.monotonic() + 5
        while True:
            children = parent.children()
            if (tmp_path / f"{client}.started").exists() and len(children) == 4:
                break
            assert process.poll() is None and time.monotonic() < deadline, "client did not start"
            time.sleep(0.05)

        # Signal only the launcher. It must stop the four independent sessions.
        process.terminate()
        assert process.wait(timeout=8) == 128 + signal.SIGTERM
        assert not any(child.is_running() for child in children)
    finally:
        for child in children:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        process.kill()
        process.wait(timeout=5)
