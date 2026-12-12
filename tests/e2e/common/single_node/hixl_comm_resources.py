# SPDX-License-Identifier: Apache-2.0
"""Generate complete HIXL resources before isolating the P/D compute devices.

Use the installed Mooncake/HIXL once per fresh probe process. Preserve its
generated endpoint values from DEBUG logs; do not replace runtime functions.
The resulting files use the existing ascend_local_comm_res_path loader.
"""

import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import regex as re


def read_endpoints(log_dir):
    pattern = re.compile(
        r"LogEndpointList:  \[(\d+)\] protocol=(.*?), comm_id=(.*?), placement=(.*?), "
        r"plane=(.*?), dst_eid=(.*?), net_instance_id=(.*)$"
    )
    entries = {}
    for path in sorted(log_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".log", ".gz"):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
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
                assert entry["comm_id"] and entry["dst_eid"] and entry["net_instance_id"], entry
                entries[index] = entry
    assert entries and sorted(entries) == list(range(len(entries))), f"Incomplete endpoint logs: {log_dir}"
    return [entries[index] for index in range(len(entries))]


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
    from mooncake.engine import TransferEngine  # type: ignore[import-not-found]
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_ip

    if torch.npu.device_count() != expected_count:
        raise RuntimeError(f"Expected {expected_count} visible NPUs, got {torch.npu.device_count()}")
    torch.npu.set_device(device)
    physical = current_platform.visible_device_id_to_physical_device_id(device)
    engine = TransferEngine()
    status = engine.initialize(host_ip or get_ip(), "P2PHANDSHAKE", "ascend", "")
    if status != 0:
        raise RuntimeError(f"HIXL discovery initialization failed on physical NPU {physical}: {status}")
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


def prepare_comm_resources(root, serving_environment):
    environment = {**os.environ, **serving_environment}
    for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        assert not environment.get(key), f"Unexpected runner override prevents local mesh discovery: {key}"
    assert json.loads(environment.get("ASCEND_LOCAL_COMM_RES", "{}")) == {"version": "1.3"}
    # Same ordinal slicing as RemotePDServer. Never expand to all host devices.
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = inherited.split(",")[:8] if inherited else list(map(str, range(8)))
    if len(assigned) != 8 or len(set(assigned)) != 8 or not all(item.isdecimal() for item in assigned):
        raise ValueError(f"Expected eight distinct NPU IDs for HIXL discovery, got {assigned}")
    if environment.get("TEST_MF_TRANSPORT_FULL_MESH") != "1":
        raise ValueError("HIXL discovery requires TEST_MF_TRANSPORT_FULL_MESH=1")
    # Only discovery needs DEBUG endpoint records; serving uses INFO.
    log_levels = [
        item
        for item in environment.get("ASCEND_MODULE_LOG_LEVEL", "").split(":")
        if item and item.partition("=")[0] != "GE"
    ]
    results = []
    for index in range(len(assigned)):
        output = root / f"full-{index}"
        logs = output / "plogs"
        logs.mkdir(parents=True)
        child_env = {
            **environment,
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(assigned),
            "ASCEND_PROCESS_LOG_PATH": str(logs),
            "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
            "ASCEND_MODULE_LOG_LEVEL": ":".join([*log_levels, "GE=0"]),
        }
        command = [
            sys.executable,
            "-m",
            "tests.e2e.common.single_node.hixl_comm_resources",
            str(output),
            str(index),
            environment.get("VLLM_HOST_IP") or environment.get("HCCL_IF_IP", ""),
            str(len(assigned)),
        ]
        with (output / "console.log").open("wb") as stream:
            subprocess.run(command, env=child_env, stdout=stream, stderr=subprocess.STDOUT, timeout=180, check=True)
        record = json.loads((output / "probe.json").read_text())
        record["endpoints"] = read_endpoints(logs)
        results.append(record)

    full_ids = [item["physical"] for item in results]
    if len(set(full_ids)) != len(assigned):
        raise ValueError(f"Duplicate physical NPU in HIXL probes: {full_ids}")
    pairs = {
        f"{p['physical']}<->{d['physical']}": mesh_pair_count(p["endpoints"], d["endpoints"])
        for p in results[:4]
        for d in results[4:]
    }
    (root / "discovery.json").write_text(
        json.dumps({"assigned": assigned, "probes": results, "pairs": pairs}, indent=2)
    )
    missing = [pair for pair, count in pairs.items() if not count]
    if missing:
        raise ValueError(f"Missing reciprocal HIXL endpoints for {', '.join(missing)}; see {root}/discovery.json")
    print(f"Matched all {len(pairs)} P/D endpoint pairs on physical NPUs {full_ids}", flush=True)
    resources = root / "resources"
    resources.mkdir()
    for record in results:
        endpoints = record["endpoints"]
        instances = {entry["net_instance_id"] for entry in endpoints}
        assert len(instances) == 1
        data = {"version": "1.3", "net_instance_id": endpoints[0]["net_instance_id"], "endpoint_list": endpoints}
        (resources / f"ub_endpoint_npu_{record['physical']}.json").write_text(json.dumps(data, indent=2))
    return resources


def prepare_hixl_pd_commands(commands, serving_environment, log_dir=Path("/tmp/test-logs")):
    """Inject the resource directory before RemotePDServer starts either engine."""
    configs = []
    for cmd in commands:
        index = cmd.index("--kv-transfer-config") + 1
        cfg = json.loads(cmd[index])
        if cfg.get("kv_connector") != "MooncakeConnectorV2":
            raise ValueError("HIXL discovery requires MooncakeConnectorV2")
        configs.append((index, cfg))
    if [cfg.get("kv_role") for _, cfg in configs] != ["kv_producer", "kv_consumer"]:
        raise ValueError("Expected one prefill command followed by one decode command")

    log_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="hixl-discovery-", dir=log_dir)).resolve()
    print(f"Probing HIXL resources; logs: {root}", flush=True)
    resources = prepare_comm_resources(root, serving_environment)
    result = []
    for cmd, (index, cfg) in zip(commands, configs):
        cfg.setdefault("kv_connector_extra_config", {})["ascend_local_comm_res_path"] = str(resources)
        updated = cmd.copy()
        updated[index] = json.dumps(cfg)
        result.append(updated)
    return result


if __name__ == "__main__":
    probe_device(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
