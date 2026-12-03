# SPDX-License-Identifier: Apache-2.0
"""Validate the runner's Flash PD resources without starting a transfer engine."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

RESOURCE_TIMEOUT_SECONDS = 180
INVENTORY_ROOTS = ("/etc", "/opt", "/usr/local/Ascend", "/usr/local/share", "/run", "/mnt")


def mesh_pair_count(left, right):
    return sum(
        a["comm_id"] == b["dst_eid"]
        and b["comm_id"] == a["dst_eid"]
        and a.get("plane", "") == b.get("plane", "")
        and a["net_instance_id"] == b["net_instance_id"]
        for a in left
        for b in right
    )


def inventory(environment: dict[str, str]) -> tuple[list[Path], list[Path]]:
    roots = [Path(name) for name in INVENTORY_ROOTS]
    if cann_home := environment.get("ASCEND_HOME_PATH"):
        roots.append(Path(cann_home).resolve())
    resource_dirs = set()
    tools = set()
    if tool := shutil.which("hixl_tool", path=environment["PATH"]):
        tools.add(Path(tool).resolve())
    for root in roots:
        for folder, dirs, names in os.walk(root):
            depth = len(Path(folder).relative_to(root).parts)
            if depth >= 7:
                dirs.clear()
            else:
                dirs[:] = [name for name in dirs if name not in ("site-packages", ".git", "modelscope", "models")]
            for name in names:
                path = Path(folder) / name
                if name == "hixl_tool" and os.access(path, os.X_OK):
                    tools.add(path.resolve())
                if name.endswith(".json") and name.startswith(("ub_endpoint_npu_", "local_comm_res_")):
                    resource_dirs.add(path.parent.resolve())
    return sorted(resource_dirs), sorted(tools)


def read_mesh(files: list[Path]) -> tuple[list[dict[str, Any]], list[list[int]]]:
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    endpoints = []
    for path, data in zip(files, records):
        assert data.get("version") == "1.3" and data.get("net_instance_id"), path
        entries = data.get("endpoint_list")
        assert entries, path
        for entry in entries:
            assert entry["protocol"] == "ub_ctp" and entry["placement"] == "device", path
            assert entry["comm_id"] and entry["dst_eid"], path
            assert entry["net_instance_id"] == data["net_instance_id"], path
        endpoints.append(entries)
    matrix = [[mesh_pair_count(a, b) for b in endpoints] for a in endpoints]
    assert all(matrix[i][j] > 0 for i in range(len(files)) for j in range(len(files)) if i != j), matrix
    return records, matrix


def runner_files(directory: Path, physical_ids: list[int]) -> list[Path]:
    canonical = [directory / f"ub_endpoint_npu_{device}.json" for device in physical_ids]
    if all(path.is_file() for path in canonical):
        return canonical
    files = [sorted(directory.glob(f"local_comm_res_*_{device}.json")) for device in physical_ids]
    if all(len(matches) == 1 for matches in files):
        return [matches[0] for matches in files]
    raise ValueError(f"No complete, unambiguous resource set for {physical_ids}")


def device_mapping() -> None:
    # Bind in a short-lived process so the pytest process holds no NPU contexts.
    import torch
    import torch_npu  # noqa: F401
    from vllm.platforms import current_platform

    physical = []
    assert torch.npu.device_count() == 4
    for device in range(4):
        torch.npu.set_device(device)
        physical.append(current_platform.visible_device_id_to_physical_device_id(device))
    print(json.dumps(physical), flush=True)


def loaded_hixl_library() -> None:
    import ctypes

    # Load only the shared library, without constructing a Mooncake engine.
    hixl = ctypes.CDLL("libcann_hixl.so")
    libraries = {
        str(Path(line.split()[-1]).resolve())
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libcann_hixl.so" in line
    }
    assert hixl and len(libraries) == 1, libraries
    print(json.dumps(libraries.pop()), flush=True)


def tool_files(
    tools: list[Path], expected_library: str, physical_ids: list[int], root: Path, environment: dict[str, str]
) -> tuple[list[Path], Path]:
    for tool in tools:
        dependencies = subprocess.run(
            ["ldd", str(tool)], env=environment, timeout=15, check=False, capture_output=True, text=True
        )
        linked = [
            Path(line.split("=>", 1)[1].split()[0]).resolve()
            for line in dependencies.stdout.splitlines()
            if "libcann_hixl.so" in line and "=> /" in line
        ]
        if dependencies.returncode or linked != [Path(expected_library)] or "not found" in dependencies.stdout:
            print(f"Flash PD resource inventory: incompatible hixl_tool {tool}; resolved HIXL={linked}", flush=True)
            continue
        generated = root / "generated"
        generated.mkdir()
        with (root / "hixl_tool.log").open("wb") as stream:
            subprocess.run(
                [
                    str(tool),
                    "local_comm_res",
                    "--output",
                    str(generated),
                    "--device_id",
                    ",".join(str(i) for i in range(len(physical_ids))),
                    "--protocol_desc",
                    "ub_ctp:device",
                ],
                env=environment,
                timeout=RESOURCE_TIMEOUT_SECONDS,
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        return [generated / f"local_comm_res_{i}_{device}.json" for i, device in enumerate(physical_ids)], tool
    raise AssertionError(f"No hixl_tool linked to the active runtime library {expected_library}")


def prepare_comm_resources(root: Path, serving_environment: dict[str, str]) -> Path:
    environment = {**os.environ, **serving_environment}
    inherited = environment.get("ASCEND_RT_VISIBLE_DEVICES")
    assigned = inherited.split(",")[:4] if inherited else ["0", "1", "2", "3"]
    assert len(assigned) == len(set(assigned)) == 4 and all(item.isdecimal() for item in assigned)
    environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(assigned)
    root.mkdir()
    dirs, tools = inventory(environment)
    print(
        "Flash PD resource inventory:",
        {"json_dirs": [str(path) for path in dirs], "hixl_tools": [str(path) for path in tools], "assigned": assigned},
        flush=True,
    )
    assert dirs or tools, "No existing endpoint JSON or hixl_tool found in the A5 job container"
    output = subprocess.check_output(
        [sys.executable, "-m", "tests.e2e.common.glm53flash_comm_res", "map"],
        env=environment,
        timeout=RESOURCE_TIMEOUT_SECONDS,
        stderr=subprocess.STDOUT,
        text=True,
    )
    physical_ids = json.loads(output.splitlines()[-1])
    assert len(physical_ids) == len(set(physical_ids)) == len(assigned), physical_ids
    for directory in dirs:
        try:
            records, matrix = read_mesh(runner_files(directory, physical_ids))
        except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
            print(f"Flash PD resource inventory: unusable endpoint JSON in {directory}: {error}", flush=True)
            continue
        source = directory
        break
    else:
        assert tools, f"No endpoint JSON covers all allocated NPU pairs: physical_devices={physical_ids}"
        output = subprocess.check_output(
            [sys.executable, "-m", "tests.e2e.common.glm53flash_comm_res", "hixl-library"],
            env=environment,
            timeout=RESOURCE_TIMEOUT_SECONDS,
            stderr=subprocess.STDOUT,
            text=True,
        )
        library = json.loads(output.splitlines()[-1])
        files, source = tool_files(tools, library, physical_ids, root, environment)
        records, matrix = read_mesh(files)
    resources = root / "resources"
    resources.mkdir()
    for device, data in zip(physical_ids, records):
        (resources / f"ub_endpoint_npu_{device}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (root / "discovery.json").write_text(
        json.dumps({"assigned": assigned, "physical": physical_ids, "matrix": matrix, "source": str(source)}, indent=2),
        encoding="utf-8",
    )
    print(
        "Flash PD communication resources:",
        {"source": str(source), "physical_devices": physical_ids, "endpoint_pairs": matrix},
        flush=True,
    )
    return resources


if __name__ == "__main__":
    if sys.argv[1] == "map":
        device_mapping()
    else:
        loaded_hixl_library()
