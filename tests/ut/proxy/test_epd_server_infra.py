#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""CPU-only unit tests for the EPD test-server infrastructure.

Serving launch and HTTP readiness waits are mocked. One shutdown check starts
a small CPU-only process tree; no test starts vLLM/NPU or touches the network.
"""

import io
import json
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types
from unittest.mock import Mock

import pytest
from requests.exceptions import RequestException

from tests.e2e.common.epd import epd_servers
from tests.e2e.common.epd.epd_servers import DISAGG_EPD_PROXY_SCRIPT, DisaggEpdProxy, RemoteEPDServer
from tests.e2e.common.serving import remote_openai_server
from tests.e2e.common.serving.remote_openai_server import RemoteOpenAIServer

# Captured before the autouse fixture replaces it with a no-op.
_REAL_WAIT_FOR_MULTIPLE_SERVERS = RemoteOpenAIServer._wait_for_multiple_servers
_REAL_TERMINATE_PROCESS_TREE = RemoteOpenAIServer._terminate_process_tree

ENCODE_PORT = "19534"
PREFILL_DECODE_PORT = "19535"
PROXY_PORT = "10001"


class _FakeProcess:
    """Stand-in for subprocess.Popen with a scripted exit behavior."""

    _next_pid = 1000

    def __init__(self, exit_code: int = 0, *, wait_times_out: bool = False) -> None:
        type(self)._next_pid += 1
        self.pid = type(self)._next_pid
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")
        self.exit_code = exit_code
        self.wait_times_out = wait_times_out
        self.alive = True

    def wait(self, timeout: float | None = None) -> int:
        if self.wait_times_out:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0)
        self.alive = False
        return self.exit_code

    def poll(self) -> int | None:
        return None if self.alive else self.exit_code

    def terminate(self):
        if not self.wait_times_out:
            self.alive = False

    def kill(self):
        self.alive = False
        self.exit_code = -signal.SIGKILL
        self.wait_times_out = False


class _FakePopenFactory:
    """Records every launched command/env and returns scripted fake processes."""

    def __init__(self, exit_codes: list[int] | None = None, timeout_indexes: set[int] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.exit_codes = list(exit_codes or [])
        self.timeout_indexes = timeout_indexes or set()

    def __call__(self, cmd, **kwargs):
        assert kwargs["start_new_session"] is True
        index = len(self.calls)
        self.calls.append((list(cmd), dict(kwargs.get("env") or {})))
        exit_code = self.exit_codes[index] if index < len(self.exit_codes) else 0
        return _FakeProcess(exit_code, wait_times_out=index in self.timeout_indexes)


def _install_fake_popen(monkeypatch, factory: _FakePopenFactory) -> None:
    monkeypatch.setattr(
        epd_servers,
        "subprocess",
        types.SimpleNamespace(
            Popen=factory,
            PIPE=subprocess.PIPE,
            TimeoutExpired=subprocess.TimeoutExpired,
        ),
    )


def _make_server(monkeypatch, **kwargs) -> tuple[RemoteEPDServer, _FakePopenFactory]:
    factory = _FakePopenFactory(
        exit_codes=kwargs.pop("exit_codes", None),
        timeout_indexes=kwargs.pop("timeout_indexes", None),
    )
    _install_fake_popen(monkeypatch, factory)
    vllm_serve_args = kwargs.pop(
        "vllm_serve_args",
        [["--model", "dummy", "--port", ENCODE_PORT], ["--model", "dummy", "--port", PREFILL_DECODE_PORT]],
    )
    server = RemoteEPDServer(vllm_serve_args=vllm_serve_args, max_wait_seconds=1, **kwargs)
    return server, factory


@pytest.fixture(autouse=True)
def _mock_waits_and_process_tree(monkeypatch):
    """Never wait on HTTP readiness and never kill real process trees."""
    monkeypatch.setattr(RemoteOpenAIServer, "_wait_for_multiple_servers", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", lambda self, proc: None)


def test_assigns_devices_and_environment(monkeypatch):
    server, factory = _make_server(monkeypatch)

    assert len(factory.calls) == 2
    expected_ports = [ENCODE_PORT, PREFILL_DECODE_PORT]
    for index, (cmd, env) in enumerate(factory.calls):
        assert cmd[:2] == ["vllm", "serve"]
        assert cmd[cmd.index("--port") + 1] == expected_ports[index]
        assert cmd[-2:] == ["--shutdown-timeout", "30"]
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == str(index)
        assert env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] == "1"
        assert env["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"
        assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert server.port == int(PREFILL_DECODE_PORT)
    assert server.exit_codes == []


def test_rejects_missing_port(monkeypatch):
    factory = _FakePopenFactory()
    _install_fake_popen(monkeypatch, factory)

    with pytest.raises(ValueError, match="port"):
        RemoteEPDServer(vllm_serve_args=[["--model", "dummy"]], max_wait_seconds=1)
    assert factory.calls == []


def test_per_instance_env_overrides(monkeypatch):
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    server, factory = _make_server(
        monkeypatch,
        vllm_serve_args=[["--port", ENCODE_PORT], ["--port", PREFILL_DECODE_PORT]],
        per_instance_env=[
            {"VLLM_USE_V2_MODEL_RUNNER": "0"},
            {"VLLM_USE_V2_MODEL_RUNNER": "1", "EXTRA_FLAG": 7},
        ],
    )

    first_env = factory.calls[0][1]
    second_env = factory.calls[1][1]
    assert first_env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert second_env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert second_env["EXTRA_FLAG"] == "7"
    assert first_env["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    assert second_env["ASCEND_RT_VISIBLE_DEVICES"] == "1"
    for env in (first_env, second_env):
        assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    # Per-instance environments are copies; the shared env dict is not mutated.
    assert "ASCEND_RT_VISIBLE_DEVICES" not in server.env_dict

    with pytest.raises(ValueError, match="per_instance_env"):
        RemoteEPDServer(
            vllm_serve_args=[["--port", ENCODE_PORT]],
            per_instance_env=[{}, {}],
            max_wait_seconds=1,
        )


def test_caller_owned_ec_storage_survives_service_exit_and_startup_failure(monkeypatch, tmp_path):
    factory = _FakePopenFactory()
    _install_fake_popen(monkeypatch, factory)
    entry = tmp_path / "entry.safetensors"
    entry.write_text("in use by another server")
    config = json.dumps({"ec_connector_extra_config": {"shared_storage_path": str(tmp_path)}})
    args = ["--port", ENCODE_PORT, "--ec-transfer-config", config]

    with RemoteEPDServer(vllm_serve_args=[args]):
        with RemoteEPDServer(vllm_serve_args=[[*args[:1], PREFILL_DECODE_PORT, *args[2:]]]):
            pass
        assert entry.is_file()
    assert entry.is_file()

    with pytest.raises(ValueError, match="port"):
        RemoteEPDServer(vllm_serve_args=[["--ec-transfer-config", config], args])
    assert entry.read_text() == "in use by another server"


def test_exit_asserts_clean_exit(monkeypatch):
    server, _ = _make_server(monkeypatch, exit_codes=[0, -15])
    with server:
        pass
    assert server.exit_codes == [0, -15]

    # Exit code outside {0, -SIGTERM} fails the teardown assertion.
    server, _ = _make_server(monkeypatch, exit_codes=[0, 1])
    with pytest.raises(AssertionError, match="unexpected server exit codes"), server:
        pass
    assert server.exit_codes == [0, 1]

    # A process that is still alive fails the teardown assertion.
    server, _ = _make_server(monkeypatch, exit_codes=[0], timeout_indexes={0})
    with pytest.raises(AssertionError, match="still alive"), server:
        pass


def test_exit_assertion_can_be_disabled(monkeypatch):
    server, _ = _make_server(monkeypatch, exit_codes=[0, 1], assert_clean_exit=False)
    with server:
        pass
    assert server.exit_codes == [0, 1]
    server.assert_no_forced_shutdown()


@pytest.mark.parametrize("explicit", [["--shutdown-timeout", "5"], ["--shutdown-timeout=7"]])
def test_explicit_shutdown_timeout_is_preserved(monkeypatch, explicit):
    original = ["--port", ENCODE_PORT, *explicit]
    server, factory = _make_server(monkeypatch, vllm_serve_args=[original])
    assert factory.calls[0][0] == ["vllm", "serve", *original]
    assert original == ["--port", ENCODE_PORT, *explicit]
    server.stop()


def test_exit_does_not_mask_exception(monkeypatch):
    server, _ = _make_server(
        monkeypatch,
        vllm_serve_args=[["--model", "dummy", "--port", ENCODE_PORT]],
        exit_codes=[1],
    )
    with pytest.raises(RuntimeError, match="boom"), server:
        raise RuntimeError("boom")
    assert server.exit_codes == [1]


def test_layerwise_proxy_uses_healthcheck_and_rejects_forced_exit(monkeypatch):
    factory = _FakePopenFactory(exit_codes=[-signal.SIGKILL])
    _install_fake_popen(monkeypatch, factory)
    targets = []
    monkeypatch.setattr(
        RemoteOpenAIServer, "_wait_for_multiple_servers", lambda self, urls, timeout: targets.extend(urls)
    )
    with (
        pytest.raises(AssertionError, match="SIGKILL"),
        epd_servers.LayerwiseEpdProxy(["--port", PROXY_PORT], server_host="127.0.0.1") as proxy,
    ):
        assert proxy.script.exists()
        assert factory.calls[0][0][:2] == [sys.executable, str(proxy.script)]
        assert targets == [("127.0.0.1", f"http://127.0.0.1:{PROXY_PORT}/healthcheck")]


def test_disagg_epd_proxy_uses_sys_executable(monkeypatch):
    factory = _FakePopenFactory(exit_codes=[0])
    _install_fake_popen(monkeypatch, factory)

    proxy = DisaggEpdProxy(proxy_args=["--host", "127.0.0.1", "--port", PROXY_PORT], max_wait_seconds=1)
    cmd, _ = factory.calls[0]
    assert cmd[0] == sys.executable
    assert cmd[1] == str(DISAGG_EPD_PROXY_SCRIPT)
    assert DISAGG_EPD_PROXY_SCRIPT.exists()
    assert proxy.port == int(PROXY_PORT)
    with proxy:
        pass
    assert proxy.exit_codes == [0]

    # The proxy keeps the optional teardown-assertion switch too.
    factory = _FakePopenFactory(exit_codes=[1])
    _install_fake_popen(monkeypatch, factory)
    proxy = DisaggEpdProxy(
        proxy_args=["--port", PROXY_PORT],
        max_wait_seconds=1,
        assert_clean_exit=False,
    )
    with proxy:
        pass
    assert proxy.exit_codes == [1]

    # A rejected argument list must not launch a proxy: the context manager is
    # never entered, so nothing would terminate it.
    factory = _FakePopenFactory()
    _install_fake_popen(monkeypatch, factory)
    with pytest.raises(ValueError, match="port"):
        DisaggEpdProxy(proxy_args=["--host", "127.0.0.1"], max_wait_seconds=1)
    assert factory.calls == [], "a proxy rejected before launch must not leave a process behind"


def test_poll_reports_a_crashed_instance(monkeypatch):
    """The readiness loop must notice a server that already exited."""
    server, _ = _make_server(monkeypatch, exit_codes=[7, 0])

    assert server._poll() is None, "live instances are not failures"
    server._proc_list[0].alive = False
    assert server._poll() == 7, "a crashed instance must surface its non-zero exit code"

    clean, _ = _make_server(monkeypatch, exit_codes=[0, 0])
    for proc in clean._proc_list:
        proc.alive = False
    assert clean._poll() == 0, "a process exiting before readiness cannot serve requests"


def test_instance_helpers_expose_pids_and_teardown(monkeypatch):
    server, _ = _make_server(monkeypatch, exit_codes=[0, 0])

    assert server.instance_pids() == [proc.pid for proc in server._proc_list]
    assert server.terminate_instance(0) == 0
    assert server.stop() == [0, 0]

    stuck, _ = _make_server(monkeypatch, exit_codes=[0], timeout_indexes={0})
    assert stuck.terminate_instance(0) is None, "a process that ignores SIGTERM reports no exit code"


def test_stop_is_idempotent(monkeypatch):
    """A second stop must not signal already-reaped pids again."""
    reaped: list[int] = []

    def _record_reap(self, proc):
        reaped.append(proc.pid)

    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", _record_reap)
    server, _ = _make_server(monkeypatch, exit_codes=[0, 0])

    assert server.stop() == [0, 0]
    assert len(reaped) == 2
    assert server.stop() == [0, 0], "the recorded exit codes are returned again"
    assert len(reaped) == 2, "an already-reaped pid must not be signalled twice"


def test_epd_waits_for_each_stage_and_stops_in_reverse(monkeypatch):
    stages = [ENCODE_PORT, PREFILL_DECODE_PORT, "19536"]
    checks = []
    stopped = []

    def wait(self, targets, timeout, always_check_nodes):
        assert always_check_nodes
        assert 0 < timeout <= 1
        assert len(self._proc_list) == len(checks) + 1
        checks.append([url for _, url in targets])

    monkeypatch.setattr(RemoteOpenAIServer, "_wait_for_multiple_servers", wait)
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", lambda self, proc: stopped.append(proc.pid))
    server, _ = _make_server(
        monkeypatch,
        vllm_serve_args=[["--port", port] for port in stages],
        env_dict={"ASCEND_RT_VISIBLE_DEVICES": "0,1,2"},
        exit_codes=[0, 1, 2],
    )
    urls = [f"http://{server.host}:{port}/health" for port in stages]
    assert checks == [urls[:1], urls[:2], urls]
    assert server.stop() == [0, 1, 2]
    assert stopped == server.instance_pids()[::-1]


def test_readiness_loop_fails_fast_when_an_instance_died(monkeypatch):
    """A crashed instance must abort the startup wait instead of timing out."""
    terminated: list[bool] = []

    def _record_terminate(self):
        terminated.append(True)
        return []

    def _mark_dead_then_wait(self, targets, timeout, **kwargs):
        for proc in self._proc_list:
            proc.alive = False
        _REAL_WAIT_FOR_MULTIPLE_SERVERS(self, targets, timeout, **kwargs)

    def _refuse(*args, **kwargs):
        raise RequestException("connection refused")

    monkeypatch.setattr(RemoteEPDServer, "_terminate_server", _record_terminate)
    monkeypatch.setattr(RemoteOpenAIServer, "_wait_for_multiple_servers", _mark_dead_then_wait)
    monkeypatch.setattr(remote_openai_server.requests, "get", _refuse)
    factory = _FakePopenFactory(exit_codes=[7, 7])
    _install_fake_popen(monkeypatch, factory)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        RemoteEPDServer(
            vllm_serve_args=[["--port", ENCODE_PORT], ["--port", PREFILL_DECODE_PORT]],
            max_wait_seconds=30,
        )
    elapsed = time.monotonic() - started

    assert elapsed < 10, "the readiness loop waited for the startup timeout instead of failing fast"
    # The base wait already terminates on failure; the constructor retries it, so
    # only "at least once" is contractual here.
    assert terminated, "the aborted wait must terminate the started instances"


def test_failed_readiness_wait_terminates_started_instances(monkeypatch):
    terminated: list[bool] = []

    def _fail(*args, **kwargs):
        raise RuntimeError("startup health probe failed")

    def _record_terminate(self):
        terminated.append(True)
        return []

    monkeypatch.setattr(RemoteOpenAIServer, "_wait_for_multiple_servers", _fail)
    monkeypatch.setattr(RemoteEPDServer, "_terminate_server", _record_terminate)

    factory = _FakePopenFactory()
    _install_fake_popen(monkeypatch, factory)
    with pytest.raises(RuntimeError, match="startup health probe failed"):
        RemoteEPDServer(
            vllm_serve_args=[["--port", ENCODE_PORT], ["--port", PREFILL_DECODE_PORT]],
            max_wait_seconds=1,
        )

    assert len(factory.calls) == 1, "failure of the first stage must prevent subsequent launches"
    assert terminated == [True], "instances started before the failed wait must be terminated"


@pytest.mark.parametrize("server_class", [RemoteEPDServer, DisaggEpdProxy])
@pytest.mark.parametrize("failed_reader", [0, 1])
def test_reader_start_failure_reaps_service_and_closes_pipes(monkeypatch, server_class, failed_reader):
    proc = _FakeProcess()
    _install_fake_popen(monkeypatch, lambda *args, **kwargs: proc)
    terminated = []
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", lambda self, child: terminated.append(child))
    readers = []
    start = threading.Thread.start

    def start_reader(thread):
        if len(readers) == failed_reader:
            raise RuntimeError("cannot start reader")
        readers.append(thread)
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", start_reader)
    with pytest.raises(RuntimeError, match="cannot start reader"):
        server_class(["--port", ENCODE_PORT])
    assert terminated == [proc]
    assert proc.poll() == 0
    assert proc.stdout.closed and proc.stderr.closed
    assert not any(thread.is_alive() for thread in readers)


def test_late_invalid_instance_terminates_started_instances(monkeypatch):
    terminated: list[bool] = []

    def _record_terminate(self):
        terminated.append(True)
        return []

    monkeypatch.setattr(RemoteEPDServer, "_terminate_server", _record_terminate)

    factory = _FakePopenFactory()
    _install_fake_popen(monkeypatch, factory)
    with pytest.raises(ValueError, match="port"):
        RemoteEPDServer(
            vllm_serve_args=[["--port", ENCODE_PORT], ["--model", "dummy"]],
            max_wait_seconds=1,
        )

    assert len(factory.calls) == 1, "only the valid first instance may start"
    assert terminated == [True], "the already-started instance must be terminated on failure"


def test_epd_instances_respect_allocated_devices(monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6")
    _, factory = _make_server(monkeypatch)
    assert [env["ASCEND_RT_VISIBLE_DEVICES"] for _, env in factory.calls] == ["4", "5"]
    _, factory = _make_server(monkeypatch, per_instance_env=[{}, {"ASCEND_RT_VISIBLE_DEVICES": "5,6"}])
    assert factory.calls[1][1]["ASCEND_RT_VISIBLE_DEVICES"] == "5,6"


@pytest.mark.parametrize("force_worker", [False, True])
def test_shutdown_checks_descendants_when_root_exits_zero(monkeypatch, force_worker):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]])
    root = server._proc_list[0]

    class Process:
        def __init__(self, pid, *, ignores_term=False):
            self.pid = pid
            self.ignores_term = ignores_term
            self.alive = True
            self.returncode = None

        def is_running(self):
            return root.alive if self.pid == root.pid else self.alive

        def status(self):
            return "running"

        def children(self, recursive):
            assert recursive
            return [worker, grandchild]

        def terminate(self):
            if self.pid != root.pid and not self.ignores_term:
                self.alive = False
                self.returncode = -signal.SIGTERM

        def kill(self):
            self.alive = False
            self.returncode = -signal.SIGKILL

    parent = Process(root.pid)
    worker = Process(root.pid + 10000)
    grandchild = Process(root.pid + 20000, ignores_term=force_worker)
    monkeypatch.setattr(remote_openai_server.psutil, "Process", lambda pid: parent)
    monkeypatch.setattr(remote_openai_server.psutil, "pids", lambda: [])
    monkeypatch.setattr(
        remote_openai_server.psutil,
        "wait_procs",
        lambda processes, timeout: (
            [process for process in processes if not process.alive],
            [process for process in processes if process.alive],
        ),
    )
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", _REAL_TERMINATE_PROCESS_TREE)

    assert set(server.instance_pids(include_children=True)) == {root.pid, worker.pid, grandchild.pid}
    assert server.terminate_instance(0) == 0
    assert server.stop() == [0]
    result = server.shutdown_results[root.pid]
    assert result.pids == (root.pid, worker.pid, grandchild.pid)
    assert result.alive_pids == ()
    if force_worker:
        assert result.killed_pids == (grandchild.pid,)
        assert result.exit_codes[grandchild.pid] == -signal.SIGKILL
        with pytest.raises(AssertionError, match="SIGKILL"):
            server._assert_clean_shutdown()
    else:
        assert result.killed_pids == ()
        server._assert_clean_shutdown()
    assert server.stop() == [0]
    assert server.shutdown_results[root.pid] is result, "repeated stop must retain forced-kill evidence"


@pytest.mark.parametrize("previously_observed", [False, True])
@pytest.mark.parametrize("root_pid_reused", [False, True])
def test_reaped_root_recovers_only_owned_workers(monkeypatch, previously_observed, root_pid_reused):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]])
    root = server._proc_list[0]
    parent = Mock(pid=root.pid)
    worker = Mock(pid=root.pid + 1, returncode=-signal.SIGTERM)
    unrelated = Mock(pid=root.pid + 2)
    stale = Mock(pid=root.pid + 3)
    parent.children.return_value = [worker, stale]
    stale.is_running.return_value = False
    worker.is_running.side_effect = lambda: not worker.terminate.called
    processes = {p.pid: p for p in (parent, worker, unrelated)}
    monkeypatch.setattr(epd_servers.psutil, "Process", processes.__getitem__)
    monkeypatch.setattr(epd_servers.psutil, "pids", lambda: list(processes))
    monkeypatch.setattr(epd_servers.psutil, "pid_exists", lambda pid: root_pid_reused)
    monkeypatch.setattr(epd_servers.psutil, "wait_procs", lambda processes, timeout: (processes, []))
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", _REAL_TERMINATE_PROCESS_TREE)
    # A previously observed worker can move out of the original session.
    sessions = {worker.pid: worker.pid if previously_observed else root.pid, unrelated.pid: unrelated.pid}
    monkeypatch.setattr(epd_servers.os, "getsid", sessions.__getitem__)
    if previously_observed:
        assert server.instance_pids(include_children=True) == [root.pid, worker.pid, stale.pid]
    root.alive = False
    assert server._poll() == 0
    assert server.stop() == [0]
    result = server.shutdown_results[root.pid]
    if previously_observed or not root_pid_reused:
        worker.terminate.assert_called_once_with()
        assert worker.pid in result.pids
        if previously_observed:
            assert result.exit_codes[stale.pid] is None, "an old PID must not be reaped after reuse"
    else:
        worker.terminate.assert_not_called()
        assert result.pids == (root.pid,)
    parent.terminate.assert_not_called()
    unrelated.terminate.assert_not_called()
    stale.terminate.assert_not_called()
    assert result.alive_pids == result.killed_pids == ()
    server._assert_clean_shutdown()


def test_root_force_kill_is_recorded(monkeypatch):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]], timeout_indexes={0})
    root = server._proc_list[0]
    monkeypatch.setattr(epd_servers.psutil, "Process", Mock(side_effect=epd_servers.psutil.NoSuchProcess(root.pid)))
    monkeypatch.setattr(epd_servers.psutil, "pids", lambda: [])
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", _REAL_TERMINATE_PROCESS_TREE)
    assert server.stop() == [-signal.SIGKILL]
    assert server.shutdown_results[root.pid].killed_pids == (root.pid,)
    with pytest.raises(AssertionError, match="SIGKILL"):
        server._assert_clean_shutdown()


def test_shutdown_rejects_surviving_or_abnormal_descendants(monkeypatch):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]])
    assert server.stop() == [0]
    root_pid = server.instance_pids()[0]
    child_pid = root_pid + 10000
    server.shutdown_results[root_pid] = remote_openai_server.ProcessTreeTermination(
        root_pid, (root_pid, child_pid), {root_pid: 0, child_pid: None}, (), (child_pid,)
    )
    with pytest.raises(AssertionError, match="descendants still alive"):
        server._assert_clean_shutdown()
    server.shutdown_results[root_pid] = remote_openai_server.ProcessTreeTermination(
        root_pid, (root_pid, child_pid), {root_pid: 0, child_pid: 7}, (), ()
    )
    with pytest.raises(AssertionError, match="descendant exit codes"):
        server._assert_clean_shutdown()


@pytest.mark.parametrize("pipe_name", ["stdout", "stderr"])
@pytest.mark.parametrize("stop_one", [False, True])
def test_shutdown_drains_internal_force_kill_diagnostic(monkeypatch, pipe_name, stop_one):
    ready = threading.Event()
    diagnostic = (
        "(APIServer pid=1000) WARNING [utils.py:653] [shutdown] "
        "Process manager: force killing remaining process EngineCore pid 2000\n"
    )

    class ShutdownOutput(io.StringIO):
        def readline(self, *args):
            assert ready.wait(timeout=2), "The process was never reaped"
            return super().readline(*args)

    proc = _FakeProcess(exit_code=0)
    setattr(proc, pipe_name, ShutdownOutput("ordinary startup line\n" + diagnostic))
    original_wait = proc.wait

    def wait(timeout=None):
        code = original_wait(timeout)
        ready.set()
        return code

    proc.wait = wait
    _install_fake_popen(monkeypatch, lambda *args, **kwargs: proc)

    def terminate(self, process):
        return remote_openai_server.ProcessTreeTermination(
            process.pid, (process.pid, 2000), {process.pid: 0, 2000: None}, (), ()
        )

    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", terminate)
    server = RemoteEPDServer(vllm_serve_args=[["--port", ENCODE_PORT]], max_wait_seconds=1)
    assert server._forced_shutdown_messages == {}
    if stop_one:
        assert server.terminate_instance(0) == 0
    else:
        assert server.stop() == [0]
    assert not any(thread.is_alive() for thread in server._output_threads[proc.pid])
    assert list(server._forced_shutdown_messages["[VLLM_0] "]) == [diagnostic.strip()]
    assert server.shutdown_results[proc.pid].killed_pids == ()
    assert server.shutdown_results[proc.pid].exit_codes[2000] is None
    with pytest.raises(AssertionError, match="internally forced process shutdown"):
        server.assert_no_forced_shutdown()
    assert server.stop() == [0]
    with pytest.raises(AssertionError, match="internally forced process shutdown"):
        server._assert_clean_shutdown()


@pytest.mark.parametrize(
    "diagnostic",
    [
        "[shutdown] Process manager: force killing remaining processes count=1",
        "[shutdown] Subprocess manager: force killing remaining processes count=1",
        "DP server worker-1 did not exit within 30.0s; force killing.",
    ],
)
def test_forced_shutdown_diagnostic_capture_is_bounded(monkeypatch, diagnostic):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]])
    server._observe_output_line("ordinary generation log", "[VLLM_0] ")
    assert server._forced_shutdown_messages == {}
    for _ in range(epd_servers._MAX_FORCED_SHUTDOWN_MESSAGES + 1):
        server._observe_output_line(diagnostic, "[VLLM_0] ")
    assert len(server._forced_shutdown_messages["[VLLM_0] "]) == epd_servers._MAX_FORCED_SHUTDOWN_MESSAGES
    server.stop()
    with pytest.raises(AssertionError, match="internally forced process shutdown"):
        server._assert_clean_shutdown()


def test_no_forced_shutdown_rejects_unfinished_output_readers(monkeypatch):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]])
    server.stop()
    waiting_reader = types.SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
    server._output_threads[server.instance_pids()[0]] = (waiting_reader,)
    with pytest.raises(AssertionError, match="output readers did not finish"):
        server.assert_no_forced_shutdown()


def test_non_utf8_output_does_not_hide_forced_shutdown(monkeypatch):
    def launch(*args, **kwargs):
        proc = _FakeProcess()
        data = b"invalid byte: \xff\nProcess manager: force killing remaining process EngineCore pid 2000\n"
        proc.stderr = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors=kwargs.get("errors"))
        return proc

    _install_fake_popen(monkeypatch, launch)
    with (
        pytest.raises(AssertionError, match="internally forced process shutdown"),
        RemoteEPDServer(["--port", ENCODE_PORT]),
    ):
        pass


@pytest.mark.parametrize("server_class", [RemoteEPDServer, DisaggEpdProxy])
def test_failed_output_reader_invalidates_shutdown_evidence(monkeypatch, server_class):
    class BrokenOutput(io.StringIO):
        def readline(self, *args):
            raise OSError("lost diagnostic pipe")

    proc = _FakeProcess()
    proc.stdout = BrokenOutput()
    _install_fake_popen(monkeypatch, lambda *args, **kwargs: proc)
    with server_class(["--port", ENCODE_PORT], assert_clean_exit=False) as server:
        pass
    assert proc.stdout.closed and proc.stderr.closed
    with pytest.raises(AssertionError, match="lost diagnostic pipe"):
        server.assert_no_forced_shutdown()


def test_no_forced_shutdown_rejects_observed_sigkill(monkeypatch):
    server, _ = _make_server(monkeypatch, vllm_serve_args=[["--port", ENCODE_PORT]], exit_codes=[-signal.SIGKILL])
    server.stop()
    with pytest.raises(AssertionError, match="SIGKILL"):
        server.assert_no_forced_shutdown()


def test_real_cpu_process_tree_exits_without_force(monkeypatch):
    script = textwrap.dedent(
        """
        import signal
        import subprocess
        import sys
        import time

        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])

        def stop(*args):
            child.terminate()
            child.wait()
            sys.exit(0)

        signal.signal(signal.SIGTERM, stop)
        print(child.pid, flush=True)
        while True:
            time.sleep(1)
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    server = RemoteEPDServer.__new__(RemoteEPDServer)
    server._proc_list = [proc]
    server.exit_codes = []
    server.shutdown_results = {}
    server._terminated_instances = {}
    server._terminated = False
    child_pid = None
    monkeypatch.setattr(RemoteOpenAIServer, "_terminate_process_tree", _REAL_TERMINATE_PROCESS_TREE)
    try:
        child_pid = int(proc.stdout.readline())
        assert set(server.instance_pids(include_children=True)) == {proc.pid, child_pid}
        assert server.stop() == [0]
        server._assert_clean_shutdown()
        result = server.shutdown_results[proc.pid]
        assert set(result.pids) == {proc.pid, child_pid}
        assert result.killed_pids == result.alive_pids == ()
        assert not remote_openai_server.psutil.pid_exists(child_pid)
    finally:
        if proc.poll() is None:
            _REAL_TERMINATE_PROCESS_TREE(server, proc, parent_timeout=2, child_timeout=2, kill_timeout=2)
        proc.stdout.close()
