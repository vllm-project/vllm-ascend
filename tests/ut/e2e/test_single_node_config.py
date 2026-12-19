# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from vllm.utils import network_utils

from tests.e2e.common.single_node.single_node_config import SingleNodeConfig, SingleNodeConfigLoader

EPD_CASE = Path(__file__).resolve().parents[2] / "SIT/cases/models/configs/Qwen/Qwen2.5-VL-7B-Instruct-EPD.yaml"


@pytest.fixture(autouse=True)
def free_ports(monkeypatch):
    # Every probe succeeds. With VLLM_PORT, standalone probes keep returning the first port.
    monkeypatch.delenv("VLLM_DP_MASTER_PORT", raising=False)
    monkeypatch.setattr(network_utils, "envs", SimpleNamespace(VLLM_PORT=24000))
    monkeypatch.setattr(network_utils, "socket", MagicMock())


def test_epd_uses_distinct_ports():
    (config,) = SingleNodeConfigLoader.from_yaml_cases(str(EPD_CASE))
    commands = [*config.epd_server_cmds, config.epd_proxy_args]
    ports = [int(cmd[cmd.index("--port") + 1]) for cmd in commands]
    assert ports == [config.encode_port, config.pd_port, config.proxy_port]
    assert len(set(ports)) == 3
    assert f"http://localhost:{config.encode_port}" in config.epd_proxy_args
    assert f"http://localhost:{config.pd_port}" in config.epd_proxy_args


def test_epd_default_ports_exclude_configured_ports():
    config = SingleNodeConfig(
        name="mixed", model="m", service_mode="epd", envs={"PD_PORT": "24001", "PROXY_PORT": 24000}
    )
    assert config.pd_port == 24001
    assert config.proxy_port == 24000
    assert config.encode_port not in (config.pd_port, config.proxy_port)
    assert config.envs["PROXY_PORT"] == "24000"


def test_epd_numeric_ports_are_valid_environment_values_without_default_ports():
    keys = ["SERVER_PORT", "ENCODE_PORT", "PD_PORT", "PROXY_PORT", "PREFILL_PORT", "DECODE_PORT"]
    ports = dict(zip(keys, range(24000, 24006), strict=True))
    config = SingleNodeConfig(name="fixed", model="m", service_mode="epd", envs=ports.copy())
    assert config.envs == {key: str(port) for key, port in ports.items()}
    network_utils.socket.socket.assert_not_called()


def _shared_storage(commands: list[list[str]]) -> Path:
    paths = set()
    for cmd in commands:
        ec_config = json.loads(cmd[cmd.index("--ec-transfer-config") + 1])
        paths.add(Path(ec_config["ec_connector_extra_config"]["shared_storage_path"]))
    (storage,) = paths
    assert storage.is_dir()
    return storage


@pytest.mark.parametrize("profiling", [False, True])
def test_epd_report_preserves_launched_commands(monkeypatch, tmp_path, profiling):
    (config,) = SingleNodeConfigLoader.from_yaml_cases(str(EPD_CASE))
    with patch.object(SingleNodeConfigLoader, "from_yaml_cases", return_value=[config]):
        from tests.e2e.common.single_node import test_single_node as runner

    monkeypatch.setattr(runner, "profile_root", lambda: tmp_path)
    proxy_script = runner.DisaggEpdProxy.script
    servers = MagicMock()
    servers.__enter__.return_value = servers

    def launch(vllm_serve_args, env_dict):
        servers.vllm_serve_args_list = [cmd + ["--shutdown-timeout", "30"] for cmd in vllm_serve_args]
        return servers

    proxy = MagicMock(script=proxy_script)
    monkeypatch.setattr(runner, "RemoteEPDServer", launch)
    monkeypatch.setattr(runner, "DisaggEpdProxy", proxy)
    monkeypatch.setattr(runner, "_dispatch_tests", AsyncMock())
    monkeypatch.setattr(runner, "create_single_node_kv_pool_manager", MagicMock())
    monkeypatch.setattr(runner.ProfileSpec, "from_env", lambda: SimpleNamespace(enabled=profiling, with_stack=True))
    benchmark = AsyncMock()
    monkeypatch.setattr(runner, "_run_benchmarks_and_spec_decode", benchmark)

    asyncio.run(runner._run_single_node(config))
    assert benchmark.await_args is not None
    commands = runner._build_serve_cmd(benchmark.await_args.args[0])
    assert commands.keys() == {"epd_0", "epd_1", "proxy"}
    for index, args in enumerate(servers.vllm_serve_args_list):
        assert shlex.split(commands[f"epd_{index}"]) == ["vllm", "serve", *args]
        assert "{TEMP_EC_STORAGE}" not in commands[f"epd_{index}"]
    assert shlex.split(commands["proxy"]) == [sys.executable, str(proxy_script), *config.epd_proxy_args]
    assert "{TEMP_EC_STORAGE}" in str(config.epd_server_cmds)
    assert "--profiler-config" not in str(config.epd_server_cmds)
    manifest = tmp_path / "serve_manifest.json"
    assert manifest.exists() is profiling
    if profiling:
        instances = runner.ServeManifest.read(manifest).instances
        assert [instance.endpoint for instance in instances] == [
            f"http://127.0.0.1:{port}" for port in (config.encode_port, config.pd_port)
        ]
        for instance, args in zip(instances, servers.vllm_serve_args_list, strict=True):
            profile = json.loads(args[args.index("--profiler-config") + 1])
            assert profile["torch_profiler_dir"] == instance.raw_trace_dir


def test_epd_isolates_storage_per_launch_and_cleans_up_on_failure():
    (config,) = SingleNodeConfigLoader.from_yaml_cases(str(EPD_CASE))
    with config.epd_server_commands() as first:
        original = _shared_storage(first)
        cache = original / "encoder_cache.safetensors"
        cache.touch()
        with pytest.raises(RuntimeError, match="startup failed"), config.epd_server_commands() as second:
            other = _shared_storage(second)
            assert other != original
            assert not list(other.iterdir())
            raise RuntimeError("startup failed")
        assert not other.exists()
        assert cache.exists()
    assert not original.exists()


def test_epd_preserves_user_storage(tmp_path):
    cache = tmp_path / "encoder_cache.safetensors"
    cache.touch()
    ec_config = {"ec_connector_extra_config": {"shared_storage_path": str(tmp_path)}}
    commands = [["--ec-transfer-config", json.dumps(ec_config)]]
    config = SingleNodeConfig(name="explicit", model="m", service_mode="epd", epd_server_cmds=commands)
    with config.epd_server_commands() as actual:
        assert actual == commands
    assert cache.exists()


@pytest.mark.parametrize("mode", ["openai", "pd"])
def test_other_modes_preserve_port_overrides(mode):
    config = SingleNodeConfig(
        name="other",
        model="m",
        service_mode=mode,
        envs={"PROXY_PORT": "24099"},
        server_cmd=["--port", "$SERVER_PORT"],
    )
    assert config.server_cmd == ["--port", "24000"]
    assert config.proxy_port == 24099
