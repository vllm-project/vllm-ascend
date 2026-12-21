# SPDX-License-Identifier: Apache-2.0
"""Prepare DeepSeek A5 PD LocalCommRes files before splitting device visibility."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import regex as re

from tests.e2e.common.single_node.deepseek_hixl_probe import generate_probe_tables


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


def prepare_pd_commands(
    directory: Path, commands: list[list[str]], serving_env: dict[str, str], device_count: int
) -> list[list[str]]:
    """Prefer the official tool. Only a missing executable permits probe-based discovery."""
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

    tool = shutil.which("hixl_tool", path=env.get("PATH"))
    directory.mkdir(parents=True, exist_ok=False)
    if tool:
        print(f"Running {tool} local_comm_res for NPUs {devices} in {directory}", flush=True)
        subprocess.run(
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
            env=env,
            check=True,
            timeout=180 * device_count,
        )
    else:
        if shutil.which("hixl_tool", mode=os.F_OK, path=env.get("PATH")):
            raise PermissionError("hixl_tool is on PATH but is not executable")
        print(f"hixl_tool absent from PATH, probing DeepSeek P/D endpoints for NPUs {devices}", flush=True)
        generate_probe_tables(directory, env, device_count)
    _install_tables(directory, device_count)
    return prepared
