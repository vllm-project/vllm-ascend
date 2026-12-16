# SPDX-License-Identifier: Apache-2.0
"""Generate complete HIXL resources before isolating the P/D compute devices.

Probe the installed Mooncake/HIXL in a private process group. Preserve the
generated endpoint values from DEBUG logs.
The resulting files use the existing ascend_local_comm_res_path loader.
"""

import gzip
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import regex as re

PROBE_TIMEOUT_SECONDS = 180
PROBE_STOP_TIMEOUT_SECONDS = 10


def comm_resource_signature(serving_environment, device_count=4):
    environment = {**os.environ, **serving_environment}
    # Match RemotePDServer's ordinal slicing without expanding the allocation.
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = tuple(inherited.split(",")[:device_count]) if inherited else tuple(map(str, range(device_count)))
    if not all(item.isdecimal() for item in assigned) or len(set(map(int, assigned))) != device_count:
        raise ValueError(f"Expected {device_count} distinct NPU IDs for HIXL discovery, got {assigned}")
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


def run_probe(root, index, assigned, environment):
    for attempt in (1, 2):
        output = root / (f"full-{index}" if attempt == 1 else f"full-{index}-retry")
        logs = output / "plogs"
        logs.mkdir(parents=True)
        child_env = {**environment, "ASCEND_PROCESS_LOG_PATH": str(logs)}
        command = [
            sys.executable,
            "-m",
            "tests.e2e.common.hixl_comm_res",
            str(output),
            str(index),
            environment.get("VLLM_HOST_IP") or environment.get("HCCL_IF_IP", ""),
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
        record["endpoints"] = read_endpoints(logs)
        record["attempt"] = attempt
        if attempt == 2:
            print(f"Flash PD HIXL probe {index}: initialization recovered on the second attempt", flush=True)
        return record
    raise AssertionError("Probe retry loop did not produce a result")


def read_endpoints(log_dir):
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
                # This test uses the single-node device mesh.
                # Fail on a different schema/protocol rather than invent fields.
                assert entry["protocol"] == "ub_ctp" and entry["placement"] == "device", entry
                # Keep entries without a peer in the discovery report for diagnosis.
                assert entry["comm_id"] and entry["net_instance_id"], entry
                entries[index] = entry
    assert entries and sorted(entries) == list(range(len(entries))), f"Incomplete endpoint logs: {log_dir}"
    return [entries[index] for index in range(len(entries))]


def mesh_endpoints(left, right):
    """Return only device endpoints with a matching reverse edge on the peer."""
    return [
        a
        for a in left
        if a["dst_eid"]
        and any(
            a["comm_id"] == b["dst_eid"]
            and a["dst_eid"] == b["comm_id"]
            and a["plane"] == b["plane"]
            and a["net_instance_id"] == b["net_instance_id"]
            for b in right
        )
    ]


def probe_device(output, device, host_ip, expected_count):
    # Imports must happen after the child process receives its visibility mask.
    import torch
    import torch_npu  # noqa: F401
    from mooncake.engine import TransferEngine  # type: ignore[import-not-found]  # Installed in the NPU CI image.
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_ip

    assert torch.npu.device_count() == expected_count
    torch.npu.set_device(device)
    physical = current_platform.visible_device_id_to_physical_device_id(device)
    engine = TransferEngine()
    (output / "initialize-started").touch()
    status = engine.initialize(host_ip or get_ip(), "P2PHANDSHAKE", "ascend", "")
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


def prepare_comm_resources(root, serving_environment, *, pd_sizes=None):
    """Probe both PD device groups together. GLM requires all pairs in its four-device allocation."""
    environment = {**os.environ, **serving_environment}
    if pd_sizes is not None:
        # Discover the topology independently of the serving-time link preference.
        if json.loads(environment.get("ASCEND_GLOBAL_RESOURCE_CONFIG") or "{}") == {
            "comm_resource_config.link_priority": "PEER2PEER"
        }:
            environment.pop("ASCEND_GLOBAL_RESOURCE_CONFIG")
        environment["TEST_MF_TRANSPORT_FULL_MESH"] = "1"
    for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        assert not environment.get(key), f"Unexpected runner override prevents local mesh discovery: {key}"
    if json.loads(environment.get("ASCEND_LOCAL_COMM_RES") or "{}") != {"version": "1.3"}:
        raise ValueError("HIXL discovery requires automatic LocalCommRes version 1.3")
    count = sum(pd_sizes) if pd_sizes is not None else 4
    assigned, _ = comm_resource_signature(serving_environment, count)
    root.mkdir(parents=True, exist_ok=False)
    # Only discovery needs DEBUG endpoint records; serving uses INFO.
    log_levels = [
        item
        for item in environment.get("ASCEND_MODULE_LOG_LEVEL", "").split(":")
        if item and item.partition("=")[0] != "GE"
    ]
    environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(assigned)
    environment["ASCEND_MODULE_LOG_LEVEL"] = ":".join([*log_levels, "GE=0"])
    results = [run_probe(root, index, assigned, environment) for index in range(len(assigned))]

    full_ids = [item["physical"] for item in results]
    if len(set(full_ids)) != count:
        raise ValueError(f"Duplicate physical NPU IDs in HIXL discovery: {full_ids}")
    links = [[mesh_endpoints(a["endpoints"], b["endpoints"]) for b in results] for a in results]
    matrix = [[len(pair) for pair in row] for row in links]
    (root / "discovery.json").write_text(
        json.dumps({"assigned": assigned, "probes": results, "matrix": matrix}, indent=2)
    )
    print("Flash PD communication resources:", {"physical_devices": full_ids, "endpoint_pairs": matrix}, flush=True)
    # Single-node PD only transfers KV across the split. Every cross-group
    # pair needs matching direct endpoints in both directions.
    split = pd_sizes[0] if pd_sizes is not None else None
    missing = [
        (full_ids[i], full_ids[j])
        for i in range(count)
        for j in range(i + 1, count)
        if (split is None or i < split <= j) and not matrix[i][j]
    ]
    if missing:
        raise ValueError(
            f"Missing reciprocal HIXL endpoints for physical NPU pairs {missing}. See {root}/discovery.json"
        )
    resources = root / "resources"
    resources.mkdir()
    for i, record in enumerate(results):
        endpoints = record["endpoints"]
        if pd_sizes is None:
            assert all(entry["dst_eid"] for entry in endpoints), endpoints
        else:
            endpoints = [e for e in endpoints if any(i != j and e in pair for j, pair in enumerate(links[i]))]
        instances = {entry["net_instance_id"] for entry in endpoints}
        assert len(instances) == 1
        data = {"version": "1.3", "net_instance_id": endpoints[0]["net_instance_id"], "endpoint_list": endpoints}
        (resources / f"ub_endpoint_npu_{record['physical']}.json").write_text(json.dumps(data, indent=2))
    return resources


def prepare_hixl_pd_commands(commands, serving_environment, pd_sizes, log_dir=Path("/tmp/test-logs")):
    """Inject per-physical-NPU resources into a private copy of both serve commands."""
    if len(commands) != 2 or len(pd_sizes) != 2 or min(pd_sizes) <= 0:
        raise ValueError("HIXL discovery requires one prefill and one decode server")
    prepared = [list(cmd) for cmd in commands]
    configs = []
    for cmd in prepared:
        index = cmd.index("--kv-transfer-config") + 1
        cfg = json.loads(cmd[index])
        if cfg.get("kv_connector") != "MooncakeConnectorV2":
            raise ValueError("HIXL discovery requires MooncakeConnectorV2")
        extra = cfg.setdefault("kv_connector_extra_config", {})
        if "ascend_local_comm_res_path" in extra:
            raise ValueError("Cannot combine HIXL discovery with an explicit ascend_local_comm_res_path")
        configs.append((cmd, index, cfg))
    if {cfg["kv_role"] for _, _, cfg in configs} != {"kv_producer", "kv_consumer"}:
        raise ValueError("HIXL discovery requires one kv_producer and one kv_consumer")
    log_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="hixl-", dir=log_dir)) / "discovery"
    resources = prepare_comm_resources(root, serving_environment, pd_sizes=pd_sizes)
    for cmd, index, cfg in configs:
        cfg["kv_connector_extra_config"]["ascend_local_comm_res_path"] = str(resources)
        cmd[index] = json.dumps(cfg, separators=(",", ":"))
    return prepared


if __name__ == "__main__":
    probe_device(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
