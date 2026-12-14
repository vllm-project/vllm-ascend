# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Replay the three GLM-5.1 prompt suites on the pinned two-runner Ascend checkout."""

# ruff: noqa: E402
import os
import sys

# Direct execution puts tools/bisect ahead of the standard library.
if sys.path and os.path.realpath(sys.path[0]) == os.path.dirname(os.path.realpath(__file__)):
    sys.path.pop(0)

import argparse
import hashlib
import json
import signal
import socket
import subprocess
import time
import urllib.request
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any

import regex as re
import yaml

REPO_COMMIT = "3307459937f18712d0671f5caa7a3e12e6ad32c7"
VLLM_COMMIT = "4ba787ec9959e566d3b587a796dff07673324da5"
CONFIG = Path("tests/e2e/cases/models/configs/GLM/GLM5_1-W4A8-A2-MRV-prefill-replay.yaml")
PROMPTS = CONFIG.with_name("GLM5_1-W4A8-A2-MRV-prompts.jsonl")
TOOLS = Path(__file__).resolve().parent
RUNNER_ENV = "VLLM_USE_V2_MODEL_RUNNER"
CLIENT = [sys.executable, str(TOOLS / "mrv1_mrv2_compare.py")]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_checkout(root: Path, package: str, commit: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, timeout=60).strip()

    paths = [package, "csrc"]
    if package == "vllm_ascend":
        paths.extend([str(CONFIG), str(PROMPTS), "tools/mrv1_mrv2_prompts.jsonl"])
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=all", "--", *paths):
        raise ValueError(f"Expected clean {package} sources at {commit} in {root}")


def server_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    return env


def validate_runtime(root: Path, env: dict[str, str]) -> dict[str, str]:
    """Probe in a fresh interpreter with the same import paths as the server."""
    check_checkout(root, "vllm_ascend", REPO_COMMIT)
    name = "mrv1_mrv2_prompts.jsonl"
    if sha256(TOOLS / name) != sha256(root / "tools" / name):
        raise ValueError("Original prompts differ from the historical checkout")
    probe = """
import importlib.metadata, importlib.util, json, os, platform, subprocess, torch, vllm, vllm_ascend
from pathlib import Path
cann = Path(os.environ["ASCEND_HOME_PATH"]) / (platform.machine() + "-linux") / "ascend_toolkit_install.info"
version = next(line for line in cann.read_text().splitlines() if line.startswith("version=")).split("=", 1)[1]
hardware = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15).split("Process id")[0].strip()
native = importlib.util.find_spec("vllm_ascend.vllm_ascend_C")
print(json.dumps(dict(vllm=vllm.__file__, plugin=vllm_ascend.__file__, cann_version=version, hardware=hardware,
    vllm_version=vllm.__version__, torch_version=torch.__version__,
    torch_npu_version=importlib.metadata.version("torch-npu"),
    native_extension=native.origin if native else "")))
"""
    result = subprocess.check_output([sys.executable, "-c", probe], cwd=root, env=env, text=True, timeout=120)
    info: dict[str, str] = json.loads(result.strip().split("\n")[-1])
    package = root / "vllm_ascend"
    native = Path(info["native_extension"]).resolve()
    if (
        Path(info["plugin"]).resolve() != package / "__init__.py"
        or not native.is_file()
        or native.parent != package
        or native.name not in {f"vllm_ascend_C{suffix}" for suffix in EXTENSION_SUFFIXES}
        or info["vllm_version"].split("+")[0] != "0.33.0"
        or info["torch_version"] != "2.10.0+cpu"
        or info["torch_npu_version"] != "2.10.0.post7"
    ):
        raise ValueError(f"Activate vLLM 0.33.0 with the matching plugin and native extension in {package}")
    check_checkout(Path(info["vllm"]).resolve().parents[1], "vllm", VLLM_COMMIT)
    return {**info, "vllm_commit": VLLM_COMMIT, "native_sha256": sha256(native)}


def verify_runner(log: Path, backend: str, tp_size: int) -> None:
    """Require an explicit runner choice from each rank in the pinned TP deployment."""
    expected = {"mrv1": ({"false", "0"}, "V1"), "mrv2": ({"true", "1"}, "V2")}[backend]
    ranks: set[int] = set()
    with log.open(errors="replace") as stream:
        for line in stream:
            if "VLLM_USE_V2_MODEL_RUNNER is unset" in line or "using the V1 model runner instead" in line:
                raise ValueError(f"Unexpected runner fallback in {log}")
            for value, tag in re.findall(r"VLLM_USE_V2_MODEL_RUNNER=(\S+) is set; using Model Runner (V[12])", line):
                if value.lower() not in expected[0] or tag != expected[1]:
                    raise ValueError(f"Conflicting runner selection in {log}")
                if worker := re.search(r"VllmWorker-(\d+)\b", line):
                    ranks.add(int(worker[1]))
    if ranks != set(range(tp_size)):
        raise ValueError(f"Expected {backend} on all {tp_size} ranks in {log}, found {sorted(ranks)}")


def wait_ready(process: subprocess.Popen, port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while (remaining := deadline - time.monotonic()) > 0:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited during health check with code {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=min(5, remaining)) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    raise TimeoutError(f"Server on port {port} did not become healthy in {timeout}s")


def stop_server(process: subprocess.Popen, grace: float = 60) -> bool:
    """Reap the group and report whether the server stopped normally at our request."""
    # Let vLLM shut its workers down before signalling the whole group.
    clean = process.poll() is None
    if clean:
        process.terminate()
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            clean = False
    for sig, seconds in ((signal.SIGTERM, min(grace, 5)), (signal.SIGKILL, 10)):
        deadline = time.monotonic() + seconds
        try:
            os.killpg(process.pid, sig)
            if sig == signal.SIGKILL:
                clean = False
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.1)
        except ProcessLookupError:
            return process.wait(timeout=10) in (0, -signal.SIGTERM) and clean
    raise RuntimeError(f"Server group {process.pid} still exists after SIGKILL")


def check_engine_errors(log: Path, shutdown_offset: int) -> bool:
    """Recognize a single output-queue cancellation after our own shutdown request."""
    trigger = b"[shutdown] API server: shutdown triggered"
    complete = b"[shutdown] MPClient: complete"
    handler = b"AsyncLLM output_handler failed."
    frame = b"in get_output_async"
    error = b"vllm.v1.engine.exceptions.EngineDeadError:"
    expected = (trigger, complete, handler, frame, error)
    events = []
    with log.open("rb") as stream:
        for line in stream:
            if (
                b"MPClient: engine core exited unexpectedly" in line
                or b"EngineCore encountered a fatal error" in line
                or b"WorkerProc failed" in line
                or (b"Worker proc" in line and b"died unexpectedly" in line)
                or (b"EngineDeadError" in line and error not in line)
            ):
                raise RuntimeError(f"Unexpected engine exit in {log}")
            for event in expected:
                if event in line:
                    if stream.tell() - len(line) < shutdown_offset:
                        raise RuntimeError(f"Engine stopped during collection in {log}")
                    events.append(event)
                    break
            else:
                if handler in events and re.search(rb"\w+(?:Error|Exception):", line):
                    raise RuntimeError(f"Unexpected output handler exception in {log}")
    if handler not in events and error not in events:
        return False
    if tuple(events) != expected:
        raise RuntimeError(f"Unexpected output failure or EngineDeadError in {log}")
    return True


def shutdown_server(process: subprocess.Popen, leg: dict[str, Any], log: Path) -> None:
    # Deliver further terminal signals only after reaping the group and saving its diagnostics.
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP})
    try:
        shutdown = leg["shutdown"]
        try:
            shutdown["expected_exit"] = stop_server(process)
        finally:
            shutdown["returncode"] = process.returncode
            leg["log_sha256"] = sha256(log)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def collect(root: Path, leg: dict[str, Any], log: Path, port: int, backend: str) -> None:
    # Do not use or tear down an unrelated service already listening on the port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    env = {**server_env(root), **leg["env"]}
    client_env = {**os.environ, RUNNER_ENV: env[RUNNER_ENV], "no_proxy": "127.0.0.1"}
    with log.open("xb") as stream:
        process = subprocess.Popen(
            leg["command"], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        shutdown: dict[str, Any] = {}
        leg["shutdown"] = shutdown
        try:
            wait_ready(process, port, int(env["VLLM_ENGINE_READY_TIMEOUT_S"]))
            command = leg["command"]
            tp_size = int(command[command.index("--tensor-parallel-size") + 1])
            verify_runner(log, backend, tp_size)
            for command in leg["collect"]:
                subprocess.run(command, env=client_env, check=True, timeout=3600)
                if process.poll() is not None:
                    raise RuntimeError(f"{backend} exited during collection")
            # The HTTP process can survive a failed engine.
            wait_ready(process, port, 5)
            shutdown["log_offset"] = log.stat().st_size
        finally:
            shutdown_server(process, leg, log)
    if not shutdown["expected_exit"]:
        raise RuntimeError(f"{backend} exited early or failed to shut down cleanly (code {process.returncode})")
    verify_runner(log, backend, tp_size)
    reported = check_engine_errors(log, shutdown["log_offset"])
    shutdown["engine_dead_after_cleanup"] = reported
    if reported:
        print(f"{backend}: output handler reported EngineDeadError after MPClient cleanup in {log}", file=sys.stderr)


def replay(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    root, checkpoint, dest = args.repo_root.resolve(), args.checkpoint.resolve(), args.data_dir.resolve()
    if not 1 <= args.port < 65535:
        raise ValueError("Choose a base port between 1 and 65534")
    if any(c in str(checkpoint) for c in ";|&$`<>\\\"'\n\r#!()"):
        raise ValueError("Unexpected shell metacharacter in checkpoint path")
    if not args.dry_run:
        config = checkpoint / "config.json"
        if "GlmMoeDsaForCausalLM" not in json.loads(config.read_text()).get("architectures", []):
            raise ValueError(f"Expected a GLM-5.1 snapshot at {checkpoint}")
        manifest["model_config_sha256"] = sha256(config)
        manifest["runtime"] = validate_runtime(root, server_env(root))

    (case,) = yaml.safe_load((root / CONFIG).read_text())["test_cases"]
    server_args = case["server_cmd"]
    model = server_args[server_args.index("--served-model-name") + 1]
    suites = {
        "fixed": ["--requests", str(root / PROMPTS)],
        "original": ["--requests", str(TOOLS / "mrv1_mrv2_prompts.jsonl")],
        "mixed": ["--glm-mixed"],
    }
    manifest.update(
        repo_commit=REPO_COMMIT,
        repo_root=str(root),
        model_id=model,
        model_revision=server_args[server_args.index("--revision") + 1],
        graph=json.loads(server_args[server_args.index("--compilation-config") + 1]),
        config=str(CONFIG),
        inputs={name: sha256(Path(opts[1])) for name, opts in suites.items() if opts[0] == "--requests"},
        backends={},
    )
    for index, backend in enumerate(("mrv1", "mrv2")):
        port = args.port + index
        # The historical case is an argv list. Never interpolate values into a shell.
        envs = {
            **case["envs"],
            RUNNER_ENV: str(index),
            "SERVER_PORT": str(port),
            # Allow TP workers to release IPC resources before the launcher deadline.
            "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "40",
        }
        serve = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(checkpoint)]
        serve.extend(str(port) if arg == "$SERVER_PORT" else arg for arg in server_args)
        client = [*CLIENT, "collect", "--backend", backend, "--base-url", f"http://127.0.0.1:{port}", "--model", model]
        commands = [[*client, *opts, "--out", str(dest / f"{backend}-{suite}.jsonl")] for suite, opts in suites.items()]
        leg = {"command": serve, "env": envs, "collect": commands}
        manifest["backends"][backend] = leg
        if not args.dry_run:
            collect(root, leg, dest / f"{backend}.log", port, backend)

    manifest["compare"] = []
    failed = {}
    for suite in suites:
        command = [
            *CLIENT,
            "compare",
            "--a",
            str(dest / f"mrv1-{suite}.jsonl"),
            "--b",
            str(dest / f"mrv2-{suite}.jsonl"),
            "--out",
            str(dest / f"{suite}.json"),
        ]
        manifest["compare"].append(command)
        if not args.dry_run:
            try:
                subprocess.run(command, check=True, timeout=120)
            except subprocess.CalledProcessError as exc:
                failed[suite] = exc.returncode
    if failed:
        raise RuntimeError(f"Comparison exit codes for failed suites: {failed}")


def interrupt(signum: int, frame: Any) -> None:
    raise RuntimeError(f"Received signal {signum}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path, help="historical Ascend checkout")
    parser.add_argument("--checkpoint", required=True, type=Path, help="local GLM-5.1 W4A8 snapshot")
    parser.add_argument("--data-dir", required=True, type=Path, help="new or empty output directory")
    parser.add_argument("--port", default=8000, type=int, help="first of two consecutive local ports")
    parser.add_argument("--dry-run", action="store_true", help="write the command manifest without launching servers")
    args = parser.parse_args(argv)
    manifest: dict[str, Any] = {"status": "failed", "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        if any(args.data_dir.iterdir()):
            raise ValueError("Output directory must be empty")
        with (args.data_dir / "manifest.json").open("x") as stream:
            previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
            try:
                replay(args, manifest)
                manifest["status"] = "dry-run" if args.dry_run else "passed"
            except (Exception, KeyboardInterrupt) as exc:
                manifest["error"] = str(exc)
                raise
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
                json.dump(manifest, stream, indent=2)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        yaml.YAMLError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        print(f"GLM replay failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
