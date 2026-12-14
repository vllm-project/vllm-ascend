# SPDX-License-Identifier: Apache-2.0
"""Exercise the EPD server lifecycle without starting vLLM or touching NPUs."""

import io
import signal
import socket
import subprocess
import sys
from typing import NamedTuple
from unittest.mock import MagicMock

import psutil
import pytest

from tests.e2e import conftest as serving
from tests.e2e.common.epd.layerwise_utils import LayerwiseEpdProxy
from tests.e2e.pull_request.four_card.test_ec_mooncake_cross_encoder_store import _CapturingEPDServer
from tests.e2e.pull_request.two_card.epd.test_epd_layerwise_failures import _is_engine_core

HOST = "127.0.0.1"
COMMANDS = [["m", "--port", "24100"], ["m", "--port", "24101"]]


class _Services(NamedTuple):
    processes: list[MagicMock]
    popen: MagicMock
    process: MagicMock
    wait_procs: MagicMock
    get: MagicMock


@pytest.fixture
def services(monkeypatch) -> _Services:
    def process(pid):
        proc = MagicMock(pid=pid, stdout=io.StringIO(), stderr=io.StringIO())
        proc.poll.return_value = None
        proc.wait.return_value = -signal.SIGTERM
        return proc

    procs = [process(101), process(102)]
    mocks = _Services(
        processes=procs,
        popen=MagicMock(side_effect=procs),
        process=MagicMock(),
        wait_procs=MagicMock(return_value=([], [])),
        get=MagicMock(return_value=MagicMock(status_code=200)),
    )
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(serving.subprocess, "Popen", mocks.popen)
    monkeypatch.setattr(serving.psutil, "Process", mocks.process)
    monkeypatch.setattr(serving.psutil, "wait_procs", mocks.wait_procs)
    monkeypatch.setattr(serving.requests, "get", mocks.get)
    monkeypatch.setattr(serving.time, "sleep", lambda _: None)
    monkeypatch.setattr(serving.socket, "create_server", MagicMock())
    return mocks


def test_device_mapping_and_consumer_first_shutdown(services: _Services):
    stopped = []
    for proc in services.processes:
        proc.terminate.side_effect = lambda pid=proc.pid: stopped.append(pid)
    with serving.RemoteEPDServer(COMMANDS, server_host=HOST) as servers:
        assert [call.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"] for call in services.popen.call_args_list] == ["3", "7"]
        assert servers._proc_list == services.processes
        assert servers.health_url_list == [f"http://{HOST}:{port}/health" for port in (24100, 24101)]
    assert stopped == [102, 101]


@pytest.mark.parametrize(
    "commands, message",
    [
        ([["m", "--port", "0"]], "Invalid"),
        ([COMMANDS[0], COMMANDS[0]], "duplicate"),
        ([COMMANDS[0], ["m"]], "one --port"),
        (COMMANDS + [["m", "--port", "24102"]], "allocated NPU"),
    ],
)
def test_invalid_topology_does_not_start_a_partial_cluster(services: _Services, commands, message):
    with pytest.raises(ValueError, match=message):
        serving.RemoteEPDServer(commands)
    services.popen.assert_not_called()


def test_existing_listener_is_not_mistaken_for_the_proxy(monkeypatch):
    popen = MagicMock()
    monkeypatch.setattr(serving.subprocess, "Popen", popen)
    with socket.create_server((HOST, 0)) as listener, pytest.raises(OSError):
        serving.DisaggEpdProxy(["--port", str(listener.getsockname()[1])], server_host=HOST)
    popen.assert_not_called()


@pytest.mark.parametrize("exit_status", [0, 7])
def test_exit_during_last_health_probe_reaps_peers(services: _Services, exit_status):
    def probe(url, timeout):
        if ":24101" in url:
            services.processes[1].poll.return_value = exit_status
        return MagicMock(status_code=200)

    services.get.side_effect = probe
    with pytest.raises(RuntimeError, match=f"status {exit_status}"):
        serving.RemoteEPDServer(COMMANDS)
    services.processes[0].terminate.assert_called_once()
    services.processes[1].terminate.assert_not_called()


def test_later_launch_failure_reaps_started_servers(services: _Services):
    services.popen.side_effect = [services.processes[0], OSError("launch failed")]
    with pytest.raises(OSError, match="launch failed"):
        serving.RemoteEPDServer(COMMANDS)
    services.processes[0].terminate.assert_called_once()


def test_layerwise_proxy_requires_http_success(services: _Services):
    services.get.side_effect = [MagicMock(status_code=503), MagicMock(status_code=200)]
    with LayerwiseEpdProxy(24100, 24101, 24102) as proxy:
        assert [call.args[0] for call in services.get.call_args_list] == [proxy.url_for("healthcheck")] * 2
        assert proxy.script.is_file()
        assert "--encoder-ports" not in proxy.proxy_args


def test_proxy_timeout_cleans_up_before_context_entry(services: _Services):
    services.get.return_value.status_code = 503
    with pytest.raises(RuntimeError, match="did not become ready"):
        serving.DisaggEpdProxy("--port 24102", max_wait_seconds=0)
    services.processes[0].terminate.assert_called_once()


def test_store_output_and_shutdown_diagnostics_are_both_preserved(services: _Services):
    services.processes[0].stdout = io.StringIO("Stored encoder output in Mooncake Store\n")
    services.processes[0].stderr = io.StringIO("Mooncake EC memory unregistration failed\n")
    with pytest.raises(AssertionError, match="unregistration failed"), _CapturingEPDServer(COMMANDS[0]) as server:
        pass
    assert server.wait_for_output("Stored encoder output in Mooncake Store", "[VLLM_0]")


def test_forced_kill_does_not_hide_surviving_workers(services: _Services):
    services.processes[0].wait.side_effect = [subprocess.TimeoutExpired("vllm", 60), -signal.SIGKILL]
    worker = MagicMock(pid=201)
    services.process.return_value.children.return_value = [worker]
    services.wait_procs.side_effect = [([], [worker]), ([worker], [])]
    with pytest.raises(AssertionError, match="required SIGKILL"), serving.RemoteEPDServer(COMMANDS[0]):
        pass
    services.processes[0].kill.assert_called_once()
    worker.kill.assert_called_once()


@pytest.mark.parametrize("read", ["name", "cmdline"])
def test_engine_discovery_handles_short_lived_startup_workers(read):
    engine = MagicMock()
    engine.name.return_value = "python"
    engine.cmdline.return_value = ["EngineCore"]
    helper = MagicMock()
    helper.name.return_value = "python"
    getattr(helper, read).side_effect = psutil.NoSuchProcess(101)
    assert [proc for proc in (helper, engine) if _is_engine_core(proc)] == [engine]


def test_real_cpu_server_stops_after_health_probe(monkeypatch, tmp_path):
    # Keep the same Popen and output readers, replacing only the server binary.
    class CPUService(serving.RemoteEPDServer):
        def _start_server_with_prefix(self, server_cmd, env_dict, log_prefix):
            cmd = [sys.executable, "-m", "http.server", server_cmd[-1], "--bind", HOST, "--directory", str(tmp_path)]
            return super()._start_server_with_prefix(cmd, env_dict, log_prefix)

    (tmp_path / "health").write_text("ok")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    with socket.create_server((HOST, 0)) as listener:
        port = listener.getsockname()[1]
    with CPUService(["--port", str(port)], server_host=HOST, max_wait_seconds=10) as server:
        (proc,) = server._proc_list
        assert proc.poll() is None
    assert proc.returncode == -signal.SIGTERM
