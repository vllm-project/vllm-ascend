import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from http.client import HTTPConnection
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from tools import mrv_parity_run as parity

RUNNER = "VLLM_USE_V2_MODEL_RUNNER"
LOG_V1 = (
    "(VllmWorker-0 pid=321) INFO [mrv2_utils.py:91] VLLM_USE_V2_MODEL_RUNNER=False is set; using Model Runner V1.\n"
)
LOG_V2 = "(VllmWorker-0 pid=323) INFO [mrv2_utils.py:91] VLLM_USE_V2_MODEL_RUNNER=True is set; using Model Runner V2.\n"
CONFIG = """
env_common: &env_common
  VLLM_USE_V2_MODEL_RUNNER: "1"
  VLLM_ENGINE_READY_TIMEOUT_S: "5400"
  SERVER_PORT: DEFAULT_PORT
test_cases:
  - model: ${GLM51_CHECKPOINT}
    envs:
      <<: *env_common
    server_cmd: [
      --host, 127.0.0.1, --port, $SERVER_PORT, --served-model-name, glm-5.1,
      --tensor-parallel-size, "1", --revision, 9e6baebede169f2daee1d1d73850c3cc479c75d4,
      --compilation-config, '{"cudagraph_mode":"PIECEWISE"}'
    ]
"""


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "historical plugin"
    for path, content in ((parity.CONFIG, CONFIG), (parity.PROMPTS, '{"id":"zh","prompt":"你好"}\n')):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content, encoding="utf-8")
    snapshot = tmp_path / "model snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"architectures":["GlmMoeDsaForCausalLM"]}')
    return ["--repo-root", root.name, "--checkpoint", snapshot.name, "--data-dir", "results", "--port", "17438"]


def manifest():
    return json.loads(Path("results/manifest.json").read_text())


def arg(command, flag):
    return command[command.index(flag) + 1]


def test_dry_run_resolves_relative_paths_before_changing_checkout(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("dry run spawned a process"))
    monkeypatch.setenv("PYTHONPATH", "/private-value")
    assert parity.main([*cli, "--dry-run"]) == 0
    plan = manifest()
    assert plan["status"] == "dry-run"
    assert "private-value" not in json.dumps(plan)
    prompts = tmp_path / "historical plugin" / parity.PROMPTS
    assert plan["inputs"]["fixed"] == hashlib.sha256(prompts.read_bytes()).hexdigest()
    for index, backend in enumerate(("mrv1", "mrv2")):
        lane = plan["backends"][backend]
        command = lane["command"]
        assert command[:4] == [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
        assert command[4] == str(tmp_path / "model snapshot")
        assert arg(command, "--port") == str(17438 + index)
        assert arg(command, "--revision") == plan["model_revision"]
        assert json.loads(arg(command, "--compilation-config")) == {"cudagraph_mode": "PIECEWISE"}
        assert lane["env"][RUNNER] == str(index)
        assert lane["env"]["SERVER_PORT"] == str(17438 + index)
        assert lane["env"]["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] == "40"


def test_refuses_to_overwrite_existing_results(cli):
    Path("results").mkdir()
    previous = Path("results/manifest.json")
    previous.write_text('{"status":"passed"}')
    assert parity.main([*cli, "--dry-run"]) == 2
    assert manifest() == {"status": "passed"}


@pytest.mark.parametrize(
    ("flag", "value"), [("--port", "0"), ("--port", "65535"), ("--checkpoint", "bad("), ("--checkpoint", "bad)")]
)
def test_invalid_arguments_are_rejected_before_launch(cli, flag, value):
    assert parity.main([*cli, flag, value, "--dry-run"]) == 2
    assert manifest()["status"] == "failed"


@pytest.mark.parametrize(
    "text",
    [
        "server ready",
        LOG_V2.replace("VllmWorker-0", "APIServer"),
        LOG_V1,
        LOG_V2 + LOG_V1,
        LOG_V2.replace("True", "False"),
        LOG_V2 + "VLLM_USE_V2_MODEL_RUNNER is unset; using Model Runner V2 by default.",
        LOG_V2 + "Model Runner V2 does not yet support drafted tokens; using the V1 model runner instead.",
    ],
)
def test_runner_requires_consistent_explicit_selection(tmp_path, text):
    log = tmp_path / "server.log"
    log.write_text(text)
    with pytest.raises(ValueError):
        parity.verify_runner(log, "mrv2", 1)


def test_duplicate_messages_cannot_stand_in_for_missing_rank(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(LOG_V2 * 2)
    with pytest.raises(ValueError, match="rank"):
        parity.verify_runner(log, "mrv2", 2)
    log.write_text(LOG_V2 + LOG_V2.replace("VllmWorker-0", "VllmWorker-1"))
    parity.verify_runner(log, "mrv2", 2)


@pytest.fixture
def servers(monkeypatch):
    """Keep the launcher's process groups and teardown, replacing only the device workload."""
    children = []
    spawn = subprocess.Popen

    def launch(argv, *, cwd, env, stdout, **kwargs):
        assert not kwargs.get("shell")
        assert kwargs["start_new_session"]
        assert Path(cwd) == Path("historical plugin").resolve()
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(cwd)
        assert argv[4] == str(Path("model snapshot").resolve())
        line = LOG_V1 if env[RUNNER] == "0" else LOG_V2
        os.write(stdout.fileno(), line.encode())
        child = spawn([sys.executable, "-c", "import time; time.sleep(60)"], stdout=stdout, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(parity, "validate_runtime", lambda root, env: {})
    monkeypatch.setattr(parity.socket, "socket", MagicMock())
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(parity.urllib.request, "build_opener", lambda *args: opener)
    try:
        yield children
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def test_run_collects_each_suite_for_both_runners_and_compares_matching_files(cli, servers, monkeypatch):
    collected: dict[str, list[list[str]]] = {"mrv1": [], "mrv2": []}
    compared = []
    monkeypatch.setenv(RUNNER, "0")

    def run(argv, *, check, **kwargs):
        assert check and not kwargs.get("shell")
        output = Path(arg(argv, "--out"))
        output.write_text('{"verdict":"PASS"}\n')
        if "collect" in argv:
            backend = arg(argv, "--backend")
            assert arg(argv, "--model") == "glm-5.1"
            assert kwargs["env"]["no_proxy"] == "127.0.0.1"
            assert kwargs["env"][RUNNER] == ("0" if backend == "mrv1" else "1")
            assert arg(argv, "--base-url") == f"http://127.0.0.1:{17438 if backend == 'mrv1' else 17439}"
            collected[backend].append(argv)
        else:
            compared.append((arg(argv, "--a"), arg(argv, "--b")))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert parity.main(cli) == 0
    result = manifest()
    assert result["status"] == "passed"
    assert [child.returncode for child in servers] == [-signal.SIGTERM, -signal.SIGTERM]
    for backend, line in (("mrv1", LOG_V1), ("mrv2", LOG_V2)):
        leg = result["backends"][backend]
        assert leg["log_sha256"] == hashlib.sha256(line.encode()).hexdigest()
        assert leg["shutdown"]["expected_exit"] and leg["shutdown"]["log_offset"] == len(line.encode())
        fixed, original, mixed = collected[backend]
        assert Path(arg(fixed, "--requests")) == Path("historical plugin").resolve() / parity.PROMPTS
        assert Path(arg(original, "--requests")).name == "mrv1_mrv2_prompts.jsonl"
        assert "--glm-mixed" in mixed and "--requests" not in mixed
    pairs = zip(collected["mrv1"], collected["mrv2"], strict=True)
    assert len(set(compared)) == 3
    assert compared == [(arg(a, "--out"), arg(b, "--out")) for a, b in pairs]


@pytest.mark.parametrize(
    ("failure", "collections"),
    [("wrong runner", 0), ("late conflict", 3), ("timeout", 1), (signal.SIGTERM, 1), (signal.SIGHUP, 1)],
)
def test_failure_stops_first_server_and_preserves_diagnostics(cli, servers, monkeypatch, failure, collections):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    log = Path("results/mrv1.log")
    if failure == "wrong runner":
        monkeypatch.setattr(parity, "wait_ready", lambda *args: log.write_text(LOG_V2))

    def collect(argv, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 10)
        if failure in previous:
            handler = signal.getsignal(failure)
            assert callable(handler)
            handler(failure, None)
        log.write_text(LOG_V1 + LOG_V2)
        Path(arg(argv, "--out")).write_text("{}\n")

    collector = Mock(side_effect=collect)
    monkeypatch.setattr(subprocess, "run", collector)
    assert parity.main(cli) == 2
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
    assert collector.call_count == collections
    assert len(servers) == 1 and servers[0].returncode == -signal.SIGTERM
    result = manifest()
    assert result["status"] == "failed" and result["error"]
    assert result["backends"]["mrv1"]["log_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()


def test_dead_engine_with_live_api_server_fails_final_health_check(cli, servers, monkeypatch):
    health = Mock(side_effect=[None, TimeoutError("unhealthy after collection")])
    monkeypatch.setattr(parity, "wait_ready", health)
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    assert parity.main(cli) == 2
    assert len(servers) == 1 and run.call_count == 3
    assert "unhealthy after collection" in manifest()["error"]
    assert manifest()["backends"]["mrv1"]["log_sha256"]


TRIGGER = "[shutdown] API server: shutdown triggered\n"
COMPLETE = "[shutdown] MPClient: complete\n"
HANDLER = "AsyncLLM output_handler failed.\n"
FRAME = 'File "core_client.py", line 1278, in get_output_async\n'
DEAD = "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.\n"


CANCELLATION = TRIGGER + COMPLETE + HANDLER + FRAME + DEAD
MONITOR = "[shutdown] MPClient: engine core exited unexpectedly; starting cleanup\n"


@pytest.mark.parametrize(
    ("before", "after", "accepted"),
    [
        (CANCELLATION, "", False),
        ("", MONITOR, False),
        ("", MONITOR + CANCELLATION, False),
        ("", "EngineCore encountered a fatal error.\n" + CANCELLATION, False),
        ("", "Worker proc VllmWorker-0 died unexpectedly\n", False),
        ("", TRIGGER + "WorkerProc failed.\n" + COMPLETE + HANDLER + FRAME + DEAD, False),
        ("EngineDeadError: lost connection\n", CANCELLATION, False),
        ("", COMPLETE + HANDLER + FRAME + DEAD, False),
        ("", TRIGGER + HANDLER + FRAME + DEAD, False),
        ("", TRIGGER + COMPLETE + DEAD, False),
        ("", TRIGGER + COMPLETE + HANDLER + DEAD, False),
        ("", TRIGGER + COMPLETE + HANDLER + FRAME + "ValueError: bad\n" + DEAD, False),
        ("", CANCELLATION, True),
        ("", CANCELLATION + HANDLER + FRAME + DEAD, False),
    ],
)
def test_engine_failure_during_service_or_shutdown(cli, servers, monkeypatch, before, after, accepted):
    log = Path("results/mrv1.log")
    stop = parity.stop_server

    def append(text):
        with log.open("a") as stream:
            stream.write(text)

    def finish(process):
        result = stop(process)
        if process is servers[0]:
            append(after)
        return result

    monkeypatch.setattr(parity, "stop_server", finish)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: append(before))
    rc = parity.main(cli)
    result = manifest()
    leg = result["backends"]["mrv1"]
    assert leg["log_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    if accepted:
        assert rc == 0
        assert leg["shutdown"]["engine_dead_after_cleanup"]
        assert not result["backends"]["mrv2"]["shutdown"]["engine_dead_after_cleanup"]
    else:
        assert rc == 2 and str(log.resolve()) in result["error"]
        assert len(servers) == 1


def test_failed_cleanup_still_saves_log_and_exit_code(cli, servers, monkeypatch):
    stop = parity.stop_server

    def fail(process):
        stop(process)
        raise RuntimeError("leftover workers")

    monkeypatch.setattr(parity, "stop_server", fail)
    monkeypatch.setattr(subprocess, "run", Mock())
    assert parity.main(cli) == 2
    result = manifest()
    assert result["error"] == "leftover workers"
    leg = result["backends"]["mrv1"]
    assert leg["shutdown"]["returncode"] == servers[0].returncode
    assert leg["log_sha256"] == hashlib.sha256(LOG_V1.encode()).hexdigest()


@pytest.mark.parametrize("premature", [True, False])
def test_abnormal_server_exit_fails_even_after_last_response(cli, servers, monkeypatch, premature):
    stop = parity.stop_server

    def finish(process):
        if premature:
            process.terminate()
            process.wait(timeout=5)
        else:
            monkeypatch.setattr(process, "terminate", process.kill)
        return stop(process)

    monkeypatch.setattr(parity, "stop_server", finish)
    monkeypatch.setattr(subprocess, "run", Mock())
    assert parity.main(cli) == 2
    assert len(servers) == 1
    shutdown = manifest()["backends"]["mrv1"]["shutdown"]
    assert not shutdown["expected_exit"]
    assert shutdown["returncode"] == (-signal.SIGTERM if premature else -signal.SIGKILL)


def test_failed_first_comparison_still_runs_remaining_suites(cli, servers, monkeypatch):
    def run(argv, **kwargs):
        if "compare" in argv:
            out = Path(arg(argv, "--out"))
            out.write_text("{}")
            if out.stem == "fixed":
                raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert parity.main(cli) == 2
    result = manifest()
    assert result["status"] == "failed" and "fixed" in result["error"]
    assert len(result["compare"]) == 3
    assert all(Path(arg(command, "--out")).exists() for command in result["compare"])


def test_interrupt_during_shutdown_reaps_server_before_propagating(cli, servers, monkeypatch):
    stop = parity.stop_server

    def interrupt(process):
        assert callable(signal.getsignal(signal.SIGTERM))
        signal.raise_signal(signal.SIGTERM)
        stop(process)

    monkeypatch.setattr(parity, "stop_server", interrupt)
    monkeypatch.setattr(subprocess, "run", Mock())
    assert parity.main(cli) == 2
    assert len(servers) == 1 and servers[0].returncode == -signal.SIGTERM
    assert "Received signal" in manifest()["error"]


def test_late_group_exit_does_not_mask_shutdown_timeout(monkeypatch):
    process = Mock(pid=123, poll=Mock(return_value=None))
    process.wait.side_effect = [subprocess.TimeoutExpired("serve", 60), 0]
    monkeypatch.setattr(parity.os, "killpg", Mock(side_effect=ProcessLookupError))
    assert not parity.stop_server(process)


def test_stop_escalates_for_leftover_workers_even_if_leader_already_exited(monkeypatch):
    process = Mock(pid=123, returncode=0)
    process.poll.return_value = 0
    signals = []

    def killpg(group, sig):
        assert group == process.pid
        if not sig and signal.SIGKILL in signals:
            raise ProcessLookupError
        signals.append(sig)

    monkeypatch.setattr(os, "killpg", killpg)
    assert not parity.stop_server(process, grace=0)
    assert signals == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.parametrize(
    ("code", "interrupted", "error"),
    [(7, False, RuntimeError), (None, False, TimeoutError), (None, True, RuntimeError)],
)
def test_readiness_aborts_on_exit_timeout_or_signal(monkeypatch, code, interrupted, error):
    process = Mock(returncode=code, poll=Mock(return_value=code))
    clock = Mock()
    clock.monotonic.side_effect = [0, 0, 2, 2]
    monkeypatch.setattr(parity, "time", clock)
    # urllib wraps socket errors in URLError. A termination signal must still abort immediately.
    request = Mock(side_effect=ConnectionRefusedError)
    if interrupted:
        request.side_effect = lambda *args, **kwargs: parity.interrupt(signal.SIGTERM, None)
    monkeypatch.setattr(HTTPConnection, "request", request)
    with pytest.raises(error):
        parity.wait_ready(process, port=17438, timeout=1)
    assert request.call_count == int(code is None)


@pytest.mark.parametrize(
    "fault", [None, "plugin", "torch_version", "torch_npu_version", "vllm_version", "extension", "prompts"]
)
def test_validate_pinned_runtime(tmp_path, monkeypatch, fault):
    prompts = tmp_path / "tools/mrv1_mrv2_prompts.jsonl"
    prompts.parent.mkdir()
    shutil.copyfile(parity.TOOLS / prompts.name, prompts)
    if fault == "prompts":
        prompts.write_text("changed")
    package = tmp_path / "vllm_ascend"
    package.mkdir()
    extension = package / f"vllm_ascend_C{EXTENSION_SUFFIXES[0]}"
    extension.write_bytes(b"stub")
    if fault == "extension":
        foreign = tmp_path / extension.name
        extension.rename(foreign)
        extension.symlink_to(foreign)
    probe = {
        "plugin": str(package / "__init__.py"),
        "vllm_version": "0.33.0",
        "vllm": str(tmp_path / "upstream/vllm/__init__.py"),
        "torch_version": "2.10.0+cpu",
        "torch_npu_version": "2.10.0.post7",
        "native_extension": str(extension),
    }
    if fault in probe:
        probe[fault] = "wrong"
    checkouts = []

    def check(root, package, commit):
        checkouts.append((root, package, commit))

    monkeypatch.setattr(parity, "check_checkout", check)
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kw: "starting\n" + json.dumps(probe))
    if fault:
        with pytest.raises(ValueError):
            parity.validate_runtime(tmp_path, {})
    else:
        info = parity.validate_runtime(tmp_path, {})
        assert info["native_sha256"] == hashlib.sha256(b"stub").hexdigest()
        assert checkouts == [
            (tmp_path, "vllm_ascend", "3307459937f18712d0671f5caa7a3e12e6ad32c7"),
            (tmp_path / "upstream", "vllm", "4ba787ec9959e566d3b587a796dff07673324da5"),
        ]


@pytest.mark.parametrize(("revision", "status"), [("another", ""), ("pinned", " M csrc/kernel.cpp")])
def test_checkout_rejects_wrong_revision_or_dirty_sources(tmp_path, monkeypatch, revision, status):
    def git(argv, **kwargs):
        if "rev-parse" in argv:
            return revision
        assert {"vllm_ascend", "csrc", str(parity.CONFIG), str(parity.PROMPTS)}.issubset(argv)
        return status

    monkeypatch.setattr(subprocess, "check_output", git)
    with pytest.raises(ValueError):
        parity.check_checkout(tmp_path, "vllm_ascend", "pinned")
