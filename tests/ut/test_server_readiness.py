# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, call

import pytest
import requests

from tests.e2e import conftest as servers


@pytest.fixture
def process(monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(servers.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(servers.RemoteOpenAIServer, "_terminate_process_tree", process.terminate_tree)
    return process


@pytest.mark.parametrize("timeout", [True, 0, -1, float("nan"), float("inf"), "later"])
def test_invalid_timeout_rejected_before_start(monkeypatch, timeout):
    monkeypatch.setattr(servers.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected launch")))
    with pytest.raises(ValueError, match="max_wait_seconds"):
        servers.RemoteOpenAIServer("model", [], auto_port=False, max_wait_seconds=timeout)


@pytest.mark.parametrize(
    "server, args",
    [
        (servers.RemotePDServer, (["--port", "8000"],)),
        (servers.RemoteEPDServer, (["--port", "8000"],)),
        (servers.DisaggPDProxy, (8000, [8001], [8002])),
        (servers.DisaggEpdProxy, (["--port", "8000"],)),
    ],
)
def test_invalid_timeout_rejected_before_disaggregated_server_start(monkeypatch, server, args):
    start = Mock(side_effect=AssertionError("unexpected launch"))
    monkeypatch.setattr(server, "_start_server_with_prefix", start)
    with pytest.raises(ValueError, match="max_wait_seconds"):
        server(*args, max_wait_seconds=float("nan"))


@pytest.mark.parametrize("error", [ValueError("bad response"), KeyboardInterrupt()])
def test_startup_exception_terminates_server_once(monkeypatch, process, error):
    monkeypatch.setattr(servers.requests, "get", Mock(side_effect=error))
    with pytest.raises(type(error)) as exc:
        servers.RemoteOpenAIServer("model", [], auto_port=False)
    assert exc.value is error
    process.terminate_tree.assert_called_once_with(process)


@pytest.mark.parametrize("server", [servers.RemotePDServer, servers.RemoteEPDServer])
def test_disaggregated_subclass_can_retry_startup_cleanup(monkeypatch, process, server):
    monkeypatch.setattr(server, "_start_server_with_prefix", Mock(return_value=process))
    monkeypatch.setattr(servers.requests, "get", Mock(side_effect=ValueError("bad response")))
    instance = server.__new__(server)
    with pytest.raises(ValueError, match="bad response"):
        instance.__init__(["--port", "8000"])
    process.terminate_tree.assert_called_once_with(process)
    # Some subclasses also clean up if their parent constructor raises.
    instance._terminate_server()
    process.terminate_tree.assert_called_once_with(process)


def test_readiness_retries_unavailable_server(monkeypatch, process):
    url = "http://127.0.0.1:8000/health"
    get = Mock(side_effect=[Mock(status_code=503), Mock(status_code=200)])
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(servers, "time", clock)
    monkeypatch.setattr(servers.requests, "get", get)

    servers.RemoteOpenAIServer(
        "model", [], server_host="127.0.0.1", server_port=8000, auto_port=False, max_wait_seconds=30
    )

    assert get.call_args_list == [call(url, timeout=5.0), call(url, timeout=5.0)]
    clock.sleep.assert_called_once_with(5.0)
    process.terminate_tree.assert_not_called()


@pytest.mark.parametrize("server", [servers.RemotePDServer, servers.RemoteEPDServer])
def test_partial_launch_cleans_up_previous_servers(monkeypatch, process, server):
    monkeypatch.setattr(server, "_start_server_with_prefix", Mock(return_value=process))
    with pytest.raises(ValueError, match="port"):
        server([["--port", "8000"], ["--model", "other"]])
    process.terminate_tree.assert_called_once_with(process)


def test_invalid_proxy_port_rejected_before_launch(monkeypatch):
    start = Mock(side_effect=AssertionError("unexpected proxy launch"))
    monkeypatch.setattr(servers.DisaggEpdProxy, "_start_server_with_prefix", start)
    with pytest.raises(ValueError, match="port"):
        servers.DisaggEpdProxy([])


@pytest.mark.parametrize("status", [0, 1])
def test_healthy_endpoint_cannot_mask_server_exit(monkeypatch, process, status):
    process.poll.return_value = status
    monkeypatch.setattr(servers.requests, "get", Mock(return_value=Mock(status_code=200)))
    with pytest.raises(RuntimeError, match="exited"):
        servers.RemoteOpenAIServer("model", [], auto_port=False)
    process.terminate_tree.assert_called_once_with(process)


def test_stalled_health_probe_uses_remaining_startup_budget(monkeypatch, process):
    url = "http://127.0.0.1:8000/health"
    get = Mock(side_effect=requests.Timeout)
    clock = Mock()
    clock.monotonic.side_effect = [10.0, 10.0, 10.5, 12.0]
    monkeypatch.setattr(servers, "time", clock)
    monkeypatch.setattr(servers.requests, "get", get)

    with pytest.raises(RuntimeError, match="Timeout:.*8000/health"):
        servers.RemoteOpenAIServer(
            "model", [], server_host="127.0.0.1", server_port=8000, auto_port=False, max_wait_seconds="2"
        )

    get.assert_called_once_with(url, timeout=1.5)
    clock.sleep.assert_not_called()
    process.terminate_tree.assert_called_once_with(process)
