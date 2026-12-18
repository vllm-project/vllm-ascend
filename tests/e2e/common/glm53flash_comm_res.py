# SPDX-License-Identifier: Apache-2.0
"""Generate complete HIXL resources before isolating the P/D compute devices.

For PEER2PEER, prefer the matching hixl_tool on PATH. GLM and runners
without the tool use isolated Mooncake probes with full device visibility.
The resulting files use the existing ascend_local_comm_res_path loader.
"""

import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import regex as re

PROBE_TIMEOUT_SECONDS = 180
PROBE_STOP_TIMEOUT_SECONDS = 10


def comm_resource_signature(serving_environment, device_count=4):
    environment = {**os.environ, **serving_environment}
    # Match RemotePDServer's ordinal slicing without probing any devices outside this allocation.
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = tuple(inherited.split(",")[:device_count]) if inherited else tuple(map(str, range(device_count)))
    if device_count <= 0 or len(set(assigned)) != device_count or not all(item.isdecimal() for item in assigned):
        raise ValueError(f"Expected {device_count} distinct visible NPU IDs, got {assigned}")
    # Include inherited transport/runtime inputs as well as the explicit serving environment.
    relevant = {
        key: value
        for key, value in environment.items()
        if key in serving_environment
        or key.startswith(("ASCEND_", "CANN_", "HCCL_", "MC_", "MOONCAKE_", "HIXL_", "TEST_MF_"))
        or key in ("LD_PRELOAD", "LD_LIBRARY_PATH")
    }
    return assigned, relevant


def probe_group_members(pgid: int) -> dict[int, str]:
    members = {}
    for process_dir in Path("/proc").iterdir():
        if not process_dir.name.isdecimal():
            continue
        try:
            # The command name in stat can contain spaces and closing parentheses.
            state, _, group, *_ = (process_dir / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
        except (OSError, ValueError, IndexError):
            continue
        if group == str(pgid):
            members[int(process_dir.name)] = state
    return members


def save_probe_wait_state(pgid: int, output: Path, phase: str) -> None:
    processes = []
    for pid, state in sorted(probe_group_members(pgid).items()):
        tasks = Path(f"/proc/{pid}/task")
        threads = []
        try:
            for task in tasks.iterdir():
                try:
                    status = (task / "status").read_text(errors="replace")
                    thread_state = next(
                        (line.partition(":")[2].strip() for line in status.splitlines() if line.startswith("State:")),
                        "unknown",
                    )
                    wchan = (task / "wchan").read_text().strip()
                    threads.append({"tid": int(task.name), "state": thread_state, "wchan": wchan})
                except OSError as error:
                    threads.append({"tid": int(task.name), "error": str(error)})
        except OSError as error:
            processes.append({"pid": pid, "state": state, "error": str(error)})
        else:
            processes.append({"pid": pid, "state": state, "threads": threads})
    (output / "timeout.json").write_text(json.dumps({"phase": phase, "pgid": pgid, "processes": processes}, indent=2))


def stop_probe_group(process: subprocess.Popen) -> None:
    # Each probe owns a new session and therefore a private process group.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    deadline = time.monotonic() + PROBE_STOP_TIMEOUT_SECONDS
    process.wait(timeout=PROBE_STOP_TIMEOUT_SECONDS)
    while True:
        live = {pid: state for pid, state in probe_group_members(process.pid).items() if state not in ("Z", "X")}
        if not live:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed-out HIXL probe process group {process.pid} still has live members: {live}")
        time.sleep(0.05)


def run_probe(root, index, assigned, environment, *, include_planes=False):
    for attempt in (1, 2):
        output = root / (f"full-{index}" if attempt == 1 else f"full-{index}-retry")
        logs = output / "plogs"
        logs.mkdir(parents=True)
        # read_endpoints needs per-probe files even when the runner logs to stdout.
        child_env = {**environment, "ASCEND_SLOG_PRINT_TO_STDOUT": "0", "ASCEND_PROCESS_LOG_PATH": str(logs)}
        command = [
            sys.executable,
            "-m",
            "tests.e2e.common.glm53flash_comm_res",
            str(output),
            str(index),
            environment["VLLM_HOST_IP"],
            str(len(assigned)),
        ]
        with (output / "console.log").open("wb") as stream:
            process = subprocess.Popen(
                command, env=child_env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                status = process.wait(timeout=PROBE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                started = (output / "initialize-started").exists()
                finished = (output / "initialize-finished").exists()
                phase = "initialize" if started and not finished else "teardown" if finished else "startup"
                print(
                    f"Flash PD HIXL probe {index} attempt {attempt} timed out during {phase}; diagnostics: {output}",
                    flush=True,
                )
                try:
                    save_probe_wait_state(process.pid, output, phase)
                finally:
                    stop_probe_group(process)
                if phase != "initialize" or attempt == 2:
                    raise
                print(f"Flash PD HIXL probe {index}: retrying initialization in a fresh process", flush=True)
                continue
            except BaseException:
                stop_probe_group(process)
                raise
        if status:
            raise subprocess.CalledProcessError(status, command)
        record = json.loads((output / "probe.json").read_text())
        record["endpoints"] = read_endpoints(logs, include_planes=include_planes)
        record["attempt"] = attempt
        if attempt == 2:
            print(f"Flash PD HIXL probe {index}: initialization recovered on the second attempt", flush=True)
        return record
    raise AssertionError("Probe retry loop did not produce a result")


def read_endpoints(log_dir, *, include_planes=False):
    pattern = re.compile(
        r"LogEndpointList:  \[(\d+)\] protocol=(.*?), comm_id=(.*?), placement=(.*?), "
        r"plane=(.*?), dst_eid=(.*?), net_instance_id=(.*)$"
    )
    entries = {}
    for path in sorted(log_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".log", ".gz"):
            continue
        with (
            gzip.open(path, "rt", encoding="utf-8", errors="replace")
            if path.suffix == ".gz"
            else path.open("rt", encoding="utf-8", errors="replace")
        ) as stream:
            for line in stream:
                match = pattern.search(line.rstrip())
                if match is None:
                    continue
                index = int(match[1])
                assert index not in entries, f"Repeated endpoint list in {log_dir}"
                entry = dict(
                    zip(("protocol", "comm_id", "placement", "plane", "dst_eid", "net_instance_id"), match.groups()[1:])
                )
                assert entry["protocol"] == "ub_ctp" and entry["placement"] == "device", entry
                assert entry["comm_id"] and entry["net_instance_id"], entry
                assert entry["dst_eid"] or entry["plane"] in ("plane_pg_0", "plane_pg_1"), entry
                entries[index] = entry
    assert entries and sorted(entries) == list(range(len(entries))), f"Incomplete endpoint logs: {log_dir}"
    # HIXL can also log switch planes without a specific peer. Check the original
    # indices before excluding those planes from the single-node mesh.
    mesh = [entries[index] for index in range(len(entries)) if entries[index]["dst_eid"]]
    assert mesh, f"No direct mesh endpoints in {log_dir}"
    if include_planes:
        return [entries[index] for index in range(len(entries))]
    return mesh


def mesh_pair_count(left, right):
    # hixl_tool omits empty fields. A switch plane alone cannot satisfy a direct pair.
    return sum(
        a["comm_id"] == b.get("dst_eid")
        and b["comm_id"] == a.get("dst_eid")
        and a.get("plane", "") == b.get("plane", "")
        and a["net_instance_id"] == b["net_instance_id"]
        for a in left
        for b in right
    )


def probe_device(output, device, host_ip, expected_count):
    # Imports must happen after the child process receives its visibility mask.
    import torch
    import torch_npu  # noqa: F401
    from mooncake.engine import TransferEngine  # type: ignore[import-not-found]  # Installed in the NPU CI image.
    from vllm.platforms import current_platform

    assert torch.npu.device_count() == expected_count
    torch.npu.set_device(device)
    physical = current_platform.visible_device_id_to_physical_device_id(device)
    engine = TransferEngine()
    (output / "initialize-started").touch()
    status = engine.initialize(host_ip, "P2PHANDSHAKE", "ascend", "")
    (output / "initialize-finished").touch()
    assert status == 0, f"Discovery initialization failed: {status}"
    record = {
        "pid": os.getpid(),
        "mask": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "device": device,
        "physical": physical,
        "device_count": expected_count,
        "initialize_status": status,
        "libraries": sorted(
            {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libcann_hixl" in line}
        ),
    }
    (output / "probe.json").write_text(json.dumps(record, indent=2))
    # Let the installed engine's destructor release the listener before exit.
    del engine
    print(json.dumps(record), flush=True)


def _run_hixl_tool(tool: str, root: Path, environment: dict[str, str], device_count: int) -> list[dict]:
    """Run local_comm_res once for the whole mask, before any worker narrows it."""
    output = root / "tool"
    output.mkdir()
    command = [
        tool,
        "local_comm_res",
        "--protocol_desc",
        "ub_ctp:device",
        "--comm_resource_config",
        '{"link_priority":"PEER2PEER"}',
        "--output",
        str(output),
    ]
    log = root / "hixl_tool.log"
    print(f"Flash PD: generating endpoint tables with {tool}, log: {log}", flush=True)
    with log.open("wb") as stream:
        subprocess.run(
            command,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=PROBE_TIMEOUT_SECONDS * device_count,
        )

    records = {}
    for path in sorted(output.glob("local_comm_res_*.json")):
        match = re.fullmatch(r"local_comm_res_([0-9]+)_([0-9]+)\.json", path.name)
        if not match:
            raise ValueError(f"Unexpected hixl_tool filename: {path}")
        # CANN resolves container remapping. The last ID is the host physical NPU.
        device, physical = map(int, match.groups())
        if device in records:
            raise ValueError(f"Duplicate hixl_tool device ordinal {device} in {output}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid hixl_tool JSON in {path}") from error
        if not isinstance(data, dict):
            raise ValueError(f"Expected a LocalCommRes object in {path}")
        network = data.get("net_instance_id")
        endpoints = data.get("endpoint_list")
        if data.get("version") != "1.3" or not isinstance(network, str) or not network.strip():
            raise ValueError(f"Invalid LocalCommRes version or net_instance_id in {path}")
        if not isinstance(endpoints, list) or not endpoints:
            raise ValueError(f"Missing HIXL endpoints in {path}")
        for ep in endpoints:
            if not isinstance(ep, dict) or ep.setdefault("net_instance_id", network) != network:
                raise ValueError(f"Invalid endpoint or inconsistent net_instance_id in {path}")
        records[device] = {"device": device, "physical": physical, "endpoints": endpoints, "source": str(path)}
    if set(records) != set(range(device_count)):
        raise ValueError(f"Expected hixl_tool ordinals 0..{device_count - 1}, got {sorted(records)} in {output}")
    return [records[i] for i in range(device_count)]


def _validate_pd_endpoints(results):
    """Check device-side UB CTP addresses for this eight-NPU direct mesh."""
    owners = {}
    for record in results:
        physical = record["physical"]
        for ep in record["endpoints"]:
            if ep.get("protocol") != "ub_ctp" or ep.get("placement") != "device":
                raise ValueError(f"Expected ub_ctp:device on physical NPU {physical}")
            comm_id = ep.get("comm_id")
            dst = ep.get("dst_eid", "")
            if not isinstance(comm_id, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", comm_id):
                raise ValueError(f"Invalid comm_id on physical NPU {physical}")
            if not isinstance(dst, str) or (dst and not re.fullmatch(r"[0-9a-fA-F]{32}", dst)):
                raise ValueError(f"Invalid dst_eid on physical NPU {physical}")
            if not dst and ep.get("plane") not in ("plane_pg_0", "plane_pg_1"):
                raise ValueError(f"Missing direct peer or switch plane on physical NPU {physical}")
            key = comm_id.lower()
            if key in owners:
                raise ValueError(f"Duplicate comm_id on physical NPUs {owners[key]} and {physical}")
            owners[key] = physical


def _discover_endpoints(root, assigned, environment, peer_to_peer):
    environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(assigned)
    if peer_to_peer:
        if environment.get("HCCL_INTRA_ROCE_ENABLE") == "1":
            raise ValueError("HCCL_INTRA_ROCE_ENABLE=1 forces Host RoCE, incompatible with this UB device mesh")
        tool = shutil.which("hixl_tool", path=environment.get("PATH"))
        if tool:
            return _run_hixl_tool(tool, root, environment, len(assigned))
        if shutil.which("hixl_tool", mode=os.F_OK, path=environment.get("PATH")):
            raise PermissionError("hixl_tool is on PATH but is not executable")
        print("Flash PD: hixl_tool absent from PATH, using Mooncake probes", flush=True)
    # Enable GE debug records only for endpoint discovery.
    log_levels = [
        item
        for item in environment.get("ASCEND_MODULE_LOG_LEVEL", "").split(":")
        if item and item.partition("=")[0] != "GE"
    ]
    environment["ASCEND_MODULE_LOG_LEVEL"] = ":".join([*log_levels, "GE=0"])
    return [
        run_probe(root, index, assigned, environment, include_planes=peer_to_peer) for index in range(len(assigned))
    ]


def prepare_comm_resources(root, serving_environment, *, device_count=4, peer_to_peer=False):
    """Discover the full allocation using the same link preference as the serving workers."""
    environment = {**os.environ, **serving_environment}
    if peer_to_peer:
        if json.loads(environment.get("ASCEND_GLOBAL_RESOURCE_CONFIG") or "{}") != {
            "comm_resource_config.link_priority": "PEER2PEER"
        }:
            raise ValueError("P/D discovery requires PEER2PEER in ASCEND_GLOBAL_RESOURCE_CONFIG")
        environment["VLLM_HOST_IP"] = environment.get("VLLM_HOST_IP") or environment.get("HCCL_IF_IP") or "127.0.0.1"
        if environment.get("MC_ASCEND_LOCAL_COMM_RES"):
            raise ValueError("MC_ASCEND_LOCAL_COMM_RES would override the generated HIXL resources")
    else:
        assert not environment.get("ASCEND_GLOBAL_RESOURCE_CONFIG"), "Unexpected global resource configuration"
    assert not environment.get("MC_ASCEND_GLOBAL_RESOURCE_CONFIG"), "Unexpected Mooncake global resource override"
    assert json.loads(environment.get("ASCEND_LOCAL_COMM_RES", "{}")) == {"version": "1.3"}
    assigned, _ = comm_resource_signature(serving_environment, device_count)
    root.mkdir(parents=True, exist_ok=False)
    results = _discover_endpoints(root, assigned, environment, peer_to_peer)
    full_ids = [item["physical"] for item in results]
    if len(set(full_ids)) != device_count:
        raise ValueError(f"Duplicate physical NPU IDs in HIXL discovery: {full_ids}")
    if peer_to_peer:
        _validate_pd_endpoints(results)
    matrix = [[mesh_pair_count(a["endpoints"], b["endpoints"]) for b in results] for a in results]
    (root / "discovery.json").write_text(
        json.dumps({"assigned": assigned, "probes": results, "matrix": matrix}, indent=2)
    )
    print("Flash PD communication resources:", {"physical_devices": full_ids, "endpoint_pairs": matrix}, flush=True)
    missing = [
        (full_ids[i], full_ids[j]) for i in range(device_count) for j in range(i + 1, device_count) if not matrix[i][j]
    ]
    if missing:
        raise ValueError(
            f"Missing reciprocal HIXL endpoints for physical NPU pairs {missing}. See {root}/discovery.json"
        )
    resources = root / "resources"
    resources.mkdir()
    for record in results:
        target = resources / f"ub_endpoint_npu_{record['physical']}.json"
        if "source" in record:
            # Preserve hixl_tool's exact JSON, including any additional fields.
            shutil.copyfile(record["source"], target)
            continue
        endpoints = record["endpoints"]
        instances = {entry["net_instance_id"] for entry in endpoints}
        assert len(instances) == 1
        if peer_to_peer:
            # Keep the switch plane alongside the direct links. Empty optional fields
            # are omitted and net_instance_id belongs to the enclosing LocalCommRes.
            endpoints = [{k: v for k, v in ep.items() if v and k != "net_instance_id"} for ep in endpoints]
        data = {"version": "1.3", "net_instance_id": instances.pop(), "endpoint_list": endpoints}
        target.write_text(json.dumps(data, indent=2))
    return resources


def prepare_pd_commands(root, commands, serving_environment, device_count):
    """Give each Mooncake instance a private command copy pointing to the same verified tables."""
    prepared = [list(cmd) for cmd in commands]
    configs = []
    for cmd in prepared:
        index = cmd.index("--kv-transfer-config") + 1
        config = json.loads(cmd[index])
        if config.get("kv_connector") != "MooncakeConnectorV2":
            raise ValueError("HIXL discovery requires MooncakeConnectorV2")
        if "ascend_local_comm_res_path" in config["kv_connector_extra_config"]:
            raise ValueError("Cannot combine HIXL discovery with an explicit ascend_local_comm_res_path")
        configs.append((cmd, index, config))

    resources = prepare_comm_resources(root, serving_environment, device_count=device_count, peer_to_peer=True)
    for cmd, index, config in configs:
        config["kv_connector_extra_config"]["ascend_local_comm_res_path"] = str(resources)
        cmd[index] = json.dumps(config, separators=(",", ":"))
    return prepared


if __name__ == "__main__":
    probe_device(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
