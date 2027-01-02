# SPDX-License-Identifier: Apache-2.0
"""Regression tests for RemoteOpenAIServer port synchronization when auto_port=True."""

from unittest.mock import patch

import pytest

from tests.e2e import conftest as e2e_conftest
from tests.e2e.conftest import RemoteOpenAIServer


def test_auto_port_syncs_server_port_and_health_url() -> None:
    """When auto_port=True, self.port and health-check URL must match the allocated --port."""
    started_cmds: list[list[str]] = []
    waited_targets: list[list[tuple[str, str]]] = []

    with (
        patch.object(e2e_conftest, "get_open_port", return_value=43210),
        patch.object(
            RemoteOpenAIServer,
            "_start_server",
            side_effect=lambda _model, cmd, _env: started_cmds.append(cmd),
        ),
        patch.object(
            RemoteOpenAIServer,
            "_wait_for_multiple_servers",
            side_effect=lambda targets, timeout: waited_targets.append(targets),
        ),
    ):
        server = RemoteOpenAIServer(
            "dummy/model",
            ["--dtype", "bfloat16"],
            server_host="127.0.0.1",
            auto_port=True,
        )

    assert server.port == 43210
    assert server.url_for("health") == "http://127.0.0.1:43210/health"
    assert started_cmds == [["vllm", "serve", "dummy/model", "--dtype", "bfloat16", "--port", "43210"]]
    assert waited_targets == [[("127.0.0.1", "http://127.0.0.1:43210/health")]]


def test_auto_port_false_preserves_explicit_server_port() -> None:
    """When auto_port=False, explicit server_port is kept and get_open_port is not called."""
    started_cmds: list[list[str]] = []

    with (
        patch.object(e2e_conftest, "get_open_port", side_effect=AssertionError("should not be called")),
        patch.object(
            RemoteOpenAIServer,
            "_start_server",
            side_effect=lambda _model, cmd, _env: started_cmds.append(cmd),
        ),
        patch.object(RemoteOpenAIServer, "_wait_for_multiple_servers"),
    ):
        server = RemoteOpenAIServer(
            "dummy/model",
            ["--port", "9090"],
            server_host="127.0.0.1",
            server_port=9090,
            auto_port=False,
        )

    assert server.port == 9090
    assert server.url_for("health") == "http://127.0.0.1:9090/health"
    assert started_cmds == [["vllm", "serve", "dummy/model", "--port", "9090"]]


def test_auto_port_with_uds_skips_port_allocation() -> None:
    """When --uds is provided with auto_port=True, no --port flag is appended."""
    started_cmds: list[list[str]] = []

    with (
        patch.object(e2e_conftest, "get_open_port", side_effect=AssertionError("should not be called")),
        patch.object(
            RemoteOpenAIServer,
            "_start_server",
            side_effect=lambda _model, cmd, _env: started_cmds.append(cmd),
        ),
        patch.object(RemoteOpenAIServer, "_wait_for_multiple_servers"),
    ):
        server = RemoteOpenAIServer(
            "dummy/model",
            ["--uds", "/tmp/vllm.sock"],
            server_host="127.0.0.1",
            auto_port=True,
        )

    assert server.port == 8080
    assert "--port" not in started_cmds[0]


@pytest.mark.parametrize("port_flag", ["--port", "-p"])
def test_auto_port_rejects_manual_port_flag(port_flag: str) -> None:
    """Specifying --port or -p with auto_port=True must raise ValueError."""
    with pytest.raises(ValueError, match="manually specified the port"):
        RemoteOpenAIServer("dummy/model", [port_flag, "9000"], auto_port=True)
