# SPDX-License-Identifier: Apache-2.0
"""CI-only comparison of full-allocation and per-role HIXL discovery.

Use the installed Mooncake/HIXL once per fresh probe process. Preserve its
generated endpoint values from DEBUG logs; do not replace runtime functions.
The resulting files use the existing ascend_local_comm_res_path loader.
"""

import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path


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
                # This experiment is specifically the observed device mesh.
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
    from mooncake.engine import TransferEngine
    from vllm.platforms import current_platform

    assert torch.npu.device_count() == expected_count
    torch.npu.set_device(device)
    physical = current_platform.visible_device_id_to_physical_device_id(device)
    engine = TransferEngine()
    status = engine.initialize(host_ip, "P2PHANDSHAKE", "ascend", "")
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


def prepare_comm_resources(root, serving_environment):
    environment = {**os.environ, **serving_environment}
    for key in ("ASCEND_GLOBAL_RESOURCE_CONFIG", "MC_ASCEND_GLOBAL_RESOURCE_CONFIG"):
        assert not environment.get(key), f"Unexpected runner override prevents isolated comparison: {key}"
    assert json.loads(environment.get("ASCEND_LOCAL_COMM_RES", "{}")) == {"version": "1.3"}
    # Same ordinal slicing as RemotePDServer. Never expand to all host devices.
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = inherited.split(",")[:4] if inherited else ["0", "1", "2", "3"]
    assert len(assigned) == len(set(assigned)) == 4 and all(item.isdecimal() for item in assigned)
    root.mkdir(parents=True, exist_ok=False)
    results = {"full": [], "split": []}
    for scope in results:
        for index in range(4):
            mask = assigned if scope == "full" else assigned[(index // 2) * 2 : (index // 2 + 1) * 2]
            output = root / f"{scope}-{index}"
            logs = output / "plogs"
            logs.mkdir(parents=True)
            child_env = {
                **environment,
                "ASCEND_RT_VISIBLE_DEVICES": ",".join(mask),
                "ASCEND_PROCESS_LOG_PATH": str(logs),
            }
            command = [
                sys.executable,
                "-m",
                "tests.e2e.common.glm53flash_comm_res",
                str(output),
                str(index if scope == "full" else index % 2),
                environment["VLLM_HOST_IP"],
                str(len(mask)),
            ]
            with (output / "console.log").open("wb") as stream:
                subprocess.run(command, env=child_env, stdout=stream, stderr=subprocess.STDOUT, timeout=180, check=True)
            record = json.loads((output / "probe.json").read_text())
            record["endpoints"] = read_endpoints(logs)
            results[scope].append(record)
            print("Flash PD discovery probe:", scope, index, record, flush=True)

    full_ids = [item["physical"] for item in results["full"]]
    assert len(set(full_ids)) == 4
    assert full_ids == [item["physical"] for item in results["split"]], "Full/split physical mapping differs"
    matrices = {
        scope: [[mesh_pair_count(a["endpoints"], b["endpoints"]) for b in records] for a in records]
        for scope, records in results.items()
    }
    (root / "comparison.json").write_text(
        json.dumps({"assigned": assigned, "probes": results, "matrices": matrices}, indent=2)
    )
    print("Flash PD endpoint pair matrices:", matrices, flush=True)
    assert all(matrices["full"][i][j] > 0 for i in range(4) for j in range(4) if i != j), (
        "Full-allocation discovery still lacks reciprocal mesh endpoints",
        matrices,
    )
    resources = root / "resources"
    resources.mkdir()
    for record in results["full"]:
        endpoints = record["endpoints"]
        instances = {entry["net_instance_id"] for entry in endpoints}
        assert len(instances) == 1
        data = {"version": "1.3", "net_instance_id": endpoints[0]["net_instance_id"], "endpoint_list": endpoints}
        (resources / f"ub_endpoint_npu_{record['physical']}.json").write_text(json.dumps(data, indent=2))
    return resources


if __name__ == "__main__":
    probe_device(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
