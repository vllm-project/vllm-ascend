# SPDX-License-Identifier: Apache-2.0
"""Prepare DeepSeek A5 PD LocalCommRes files before splitting device visibility."""

import json
import os
import platform
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import regex as re

from tests.e2e.common.single_node.deepseek_hixl_probe import generate_probe_tables
from tests.e2e.common.single_node.hixl_diagnostics import SYSTEMD_DETECT_VIRT, run_hixl_tool

# Pin the official 9.3.0 branch. Older CLIs lack --comm_resource_config.
_HIXL_REVISION = "cb1fa44a67dbb15526bcb5a3ed2a267e2b65d15a"


def _ensure_hixl_dependencies(env: dict[str, str], *, build: bool) -> None:
    # DCMI forks and execs this absolute path during container detection. If exec fails,
    # the child can hang in CANN teardown while the parent waits for it to exit.
    tools = {"pkg-config": "pkg-config", "unzip": "unzip"} if build else {}
    tools["systemd"] = SYSTEMD_DETECT_VIRT
    path = env.get("PATH")
    missing = [package for package, command in tools.items() if not shutil.which(command, path=path)]
    if not missing:
        return

    print(f"Installing missing HIXL dependencies: {' '.join(missing)}", flush=True)
    subprocess.run(["apt-get", "update"], env=env, check=True, timeout=300)
    subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", *missing], env=env, check=True, timeout=300)
    for package in missing:
        command = tools[package]
        if not shutil.which(command, path=path):
            raise FileNotFoundError(f"{command} is missing or not executable after installing {package}")


@contextmanager
def _hixl_tool(env: dict[str, str]) -> Iterator[str]:
    """Use the runner's CLI or build a matching CLI/library pair for this invocation."""
    tool = shutil.which("hixl_tool", path=env.get("PATH"))
    if tool:
        _ensure_hixl_dependencies(env, build=False)
        yield tool
        return

    home = Path(env.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/ascend-toolkit/latest")
    info = home / f"{platform.machine()}-linux/ascend_toolkit_install.info"
    if not info.is_file():
        raise FileNotFoundError(f"hixl_tool missing and no CANN Toolkit version file at {info}")
    version = re.search(r"^version=(\S+)", info.read_text(), re.MULTILINE)
    if not version or not re.fullmatch(r"9\.3\.0(?:\.P\d+)?", version[1]):
        raise RuntimeError(f"Expected CANN 9.3.0 or a 9.3.0 patch in {info} to build hixl_tool. Provide a matching CLI")

    print(f"No hixl_tool on PATH. Building HIXL {_HIXL_REVISION} for CANN {version[1]}", flush=True)
    with TemporaryDirectory(prefix="deepseek-hixl-") as tmp:
        source = Path(tmp)
        build_env = {**env, "ASCEND_HOME_PATH": str(home), "GIT_TERMINAL_PROMPT": "0"}
        for args in (
            ["init", "--quiet"],
            ["fetch", "--depth=1", "--no-tags", "https://gitcode.com/cann/hixl.git", _HIXL_REVISION],
            ["checkout", "--quiet", "--detach", _HIXL_REVISION],
        ):
            subprocess.run(["git", *args], cwd=source, env=build_env, check=True, timeout=180)

        _ensure_hixl_dependencies(build_env, build=True)

        # The nightly runs with CANN loaded. Also support a bare Toolkit installation.
        build = ["bash", "build.sh", "--examples"]
        setup = home / "set_env.sh"
        if not setup.is_file() and home.name == "latest":
            setup = home.parent / "set_env.sh"
        if setup.is_file():
            build = ["bash", "-c", 'source "$1" && exec bash build.sh --examples', "bash", str(setup)]
        subprocess.run(build, cwd=source, env=build_env, check=True, timeout=1800)

        binary = source / "build/scripts/tools/hixl_tool/hixl_tool"
        library = source / "build/src/hixl/libcann_hixl.so"
        if not binary.is_file() or not os.access(binary, os.X_OK) or not library.is_file():
            raise FileNotFoundError(f"Expected an executable {binary} and its matching {library}")
        # Only the CLI needs this library. Keep the serving processes on their original CANN stack.
        paths = [str(library.parent), str(home / "lib64"), env.get("LD_LIBRARY_PATH", "")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
        result = subprocess.run(
            [str(binary), "local_comm_res", "--help"], env=env, stdout=subprocess.PIPE, text=True, timeout=30
        )
        # HIXL 9.3.0 prints usage and returns 1 for --help.
        if result.returncode not in (0, 1) or "--comm_resource_config" not in result.stdout:
            raise RuntimeError(f"hixl_tool local_comm_res --help failed ({result.returncode}): {result.stdout}")
        yield str(binary)


def _install_tables(directory: Path, device_count: int) -> None:
    """Validate the single-node PEER2PEER mesh, then rename the original tool output."""
    files: dict[int, Path] = {}
    ordinals: set[int] = set()
    links: dict[tuple[str, str], int] = {}
    networks: set[str] = set()
    for path in sorted(directory.glob("local_comm_res_*.json")):
        match = re.fullmatch(r"local_comm_res_([0-9]+)_([0-9]+)\.json", path.name)
        if not match:
            raise ValueError(f"Unexpected LocalCommRes filename: {path}")
        # CANN resolves container remapping. The last ID is the host physical NPU.
        ordinal, physical = map(int, match.groups())
        if ordinal in ordinals or physical in files:
            raise ValueError(f"Duplicate device ordinal or physical NPU in {path}")
        ordinals.add(ordinal)
        files[physical] = path

        try:
            data = json.loads(path.read_bytes())
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid LocalCommRes JSON in {path}") from error
        if not isinstance(data, dict) or data.get("version") != "1.3":
            raise ValueError(f"Expected LocalCommRes version 1.3 in {path}")
        network = data.get("net_instance_id")
        endpoints = data.get("endpoint_list")
        if not isinstance(network, str) or not network or not isinstance(endpoints, list) or not endpoints:
            raise ValueError(f"Missing network or endpoints in {path}")
        networks.add(network)
        for ep in endpoints:
            if not isinstance(ep, dict) or ep.get("protocol") != "ub_ctp" or ep.get("placement") != "device":
                raise ValueError(f"Expected ub_ctp:device endpoints in {path}")
            if ep.get("net_instance_id", network) != network:
                raise ValueError(f"Inconsistent network in {path}")
            # Switch planes have no destination and cannot prove a direct P/D link.
            src, dst = ep.get("comm_id"), ep.get("dst_eid", "")
            if not isinstance(src, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", src):
                raise ValueError(f"Invalid HIXL comm_id in {path}")
            if dst == "" and ep.get("plane"):
                continue
            if not isinstance(dst, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", dst):
                raise ValueError(f"Invalid HIXL dst_eid in {path}")
            key = (src.lower(), dst.lower())
            if key in links:
                raise ValueError(f"Duplicate HIXL link in {path}")
            links[key] = physical

    if ordinals != set(range(device_count)):
        raise ValueError(f"Expected LocalCommRes ordinals 0..{device_count - 1}, got {sorted(ordinals)}")
    if len(networks) != 1:
        raise ValueError("Different LocalCommRes networks for the single-node allocation")
    peers = {(owner, links.get((dst, src))) for (src, dst), owner in links.items()}
    for physical in files:
        missing = [other for other in files if other != physical and (physical, other) not in peers]
        if missing:
            raise ValueError(f"Missing reciprocal HIXL links from NPU {physical} to {missing}")
    for physical, path in files.items():
        path.rename(directory / f"ub_endpoint_npu_{physical}.json")


def _generate_cli_tables(directory: Path, env: dict[str, str], device_count: int) -> None:
    with _hixl_tool(env) as tool:
        print(f"Running {tool} local_comm_res for NPUs {env['ASCEND_RT_VISIBLE_DEVICES']} in {directory}", flush=True)
        run_hixl_tool(
            [
                tool,
                "local_comm_res",
                "--protocol_desc",
                "ub_ctp:device",
                "--comm_resource_config",
                '{"link_priority":"PEER2PEER"}',
                "--output",
                str(directory),
            ],
            directory=directory,
            env=env,
            timeout=180 * device_count,
        )


def _prepare_tables(directory: Path, env: dict[str, str], device_count: int) -> None:
    """Publish one complete mesh. Never reuse partial CLI output or its temporary library path."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent, prefix="hixl-") as tmp:
        tables = Path(tmp) / "cli"
        tables.mkdir()
        try:
            _generate_cli_tables(tables, env.copy(), device_count)
            _install_tables(tables, device_count)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
            print(f"[HIXL] CLI preparation failed ({error}). Falling back to Mooncake probes.", flush=True)
            tables = Path(tmp) / "probes"
            tables.mkdir()
            generate_probe_tables(tables, env, device_count)
            _install_tables(tables, device_count)
        tables.rename(directory)


def prepare_pd_commands(
    directory: Path, commands: list[list[str]], serving_env: dict[str, str], device_count: int
) -> list[list[str]]:
    """Validate the shared P/D configuration before trying either discovery path."""
    env = {**os.environ, **serving_env}
    if env.get("MC_ASCEND_LOCAL_COMM_RES") or env.get("MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        raise ValueError("Mooncake resource overrides conflict with the generated HIXL configuration")
    if env.get("HCCL_INTRA_ROCE_ENABLE") == "1":
        raise ValueError("HCCL_INTRA_ROCE_ENABLE=1 forces Host RoCE instead of device UB")
    resource_config = json.loads(env.get("ASCEND_GLOBAL_RESOURCE_CONFIG", "{}"))
    if resource_config.get("comm_resource_config.link_priority") != "PEER2PEER":
        raise ValueError("Pre-generated device links require PEER2PEER on both servers")
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
    devices = visible.split(",")[:device_count] if visible else [str(i) for i in range(device_count)]
    if device_count <= 0 or len(set(devices)) != device_count or not all(d.isdecimal() for d in devices):
        raise ValueError(f"Expected {device_count} distinct visible NPU IDs, got {devices}")
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices)

    prepared = [cmd.copy() for cmd in commands]
    for cmd in prepared:
        index = cmd.index("--kv-transfer-config") + 1
        config = json.loads(cmd[index])
        if config.get("kv_connector") != "MooncakeConnectorV2":
            raise ValueError("HIXL pre-generation requires MooncakeConnectorV2")
        extra = config.setdefault("kv_connector_extra_config", {})
        if "ascend_local_comm_res_path" in extra:
            raise ValueError("Cannot combine HIXL pre-generation with an explicit ascend_local_comm_res_path")
        extra["ascend_local_comm_res_path"] = str(directory)
        cmd[index] = json.dumps(config, separators=(",", ":"))

    _prepare_tables(directory, env, device_count)
    return prepared
