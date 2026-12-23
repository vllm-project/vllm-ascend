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
import time
from contextlib import suppress
from pathlib import Path

import regex as re

PROBE_TIMEOUT_SECONDS = 180
PROBE_STOP_TIMEOUT_SECONDS = 10


def comm_resource_signature(serving_environment, device_count: int = 4):
    assert device_count >= 2, f"HIXL mesh discovery requires at least 2 devices, got {device_count}"
    environment = {**os.environ, **serving_environment}
    # Match RemotePDServer's ordinal slicing without expanding beyond its required devices.
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = (
        tuple(item.strip() for item in inherited.split(",")[:device_count])
        if inherited
        else tuple(str(index) for index in range(device_count))
    )
    assert len(assigned) == len(set(assigned)) == device_count and all(item.isdecimal() for item in assigned)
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
        child_env = {
            **environment,
            "ASCEND_PROCESS_LOG_PATH": str(logs),
            "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
        }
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
                assert entry["protocol"] == "ub_ctp" and entry["placement"] == "device", entry
                assert entry["comm_id"] and entry["net_instance_id"], entry
                assert entry["dst_eid"] or entry["plane"] in ("plane_pg_0", "plane_pg_1"), entry
                entries[index] = entry
    assert entries and sorted(entries) == list(range(len(entries))), f"Incomplete endpoint logs: {log_dir}"
    # HIXL can also log switch planes without a specific peer. Check the original
    # indices before excluding those planes from the single-node mesh.
    mesh = [entries[index] for index in range(len(entries)) if entries[index]["dst_eid"]]
    assert mesh, f"No direct mesh endpoints in {log_dir}"
    return mesh


def mesh_pair_count(left, right):
    return sum(
        a["comm_id"] == b["dst_eid"]
        and b["comm_id"] == a["dst_eid"]
        and a["plane"] == b["plane"]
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


def prepare_comm_resources(root, serving_environment, device_count: int = 4):
    environment = {**os.environ, **serving_environment}
    for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        assert not environment.get(key), f"Unexpected runner override prevents local mesh discovery: {key}"
    assert json.loads(environment.get("ASCEND_LOCAL_COMM_RES", "{}")) == {"version": "1.3"}
    assigned, _ = comm_resource_signature(serving_environment, device_count=device_count)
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
    assert len(set(full_ids)) == device_count
    matrix = [[mesh_pair_count(a["endpoints"], b["endpoints"]) for b in results] for a in results]
    (root / "discovery.json").write_text(
        json.dumps({"assigned": assigned, "probes": results, "matrix": matrix}, indent=2)
    )
    print("Flash PD communication resources:", {"physical_devices": full_ids, "endpoint_pairs": matrix}, flush=True)
    assert all(matrix[i][j] > 0 for i in range(device_count) for j in range(device_count) if i != j), (
        "Full-allocation discovery still lacks reciprocal mesh endpoints",
        matrix,
    )
    resources = root / "resources"
    resources.mkdir()
    for record in results:
        endpoints = record["endpoints"]
        instances = {entry["net_instance_id"] for entry in endpoints}
        assert len(instances) == 1
        data = {"version": "1.3", "net_instance_id": endpoints[0]["net_instance_id"], "endpoint_list": endpoints}
        (resources / f"ub_endpoint_npu_{record['physical']}.json").write_text(json.dumps(data, indent=2))
    return resources


if __name__ == "__main__":
    probe_device(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
