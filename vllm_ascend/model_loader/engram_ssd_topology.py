# SPDX-License-Identifier: Apache-2.0
"""Discover Linux block-device locality and select SSD worker CPUs."""

import os
import socket
from pathlib import Path

import regex as re

_SYS = Path("/sys")
_PROC = Path("/proc")


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _cpus(value: str) -> set[int]:
    result: set[int] = set()
    for part in value.split(","):
        first, _, last = part.partition("-")
        if first.isdecimal() and (not last or last.isdecimal()):
            result.update(range(int(first), int(last or first) + 1))
    return result


def _allowed_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        for line in _read(_PROC / "self/status").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return sorted(_cpus(line.split(":", 1)[1].strip()))
        return []


def _unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _filesystem(path: Path, dev_id: str) -> dict:
    result = {"device": dev_id, "fstype": "", "source": ""}
    best_length = -1
    for line in _read(_PROC / "self/mountinfo").splitlines():
        mount, _, description = line.partition(" - ")
        fields, fs = mount.split(), description.split()
        if len(fields) < 5 or len(fs) < 2 or fields[2] != dev_id:
            continue
        mountpoint = _unescape_mount(fields[4])
        if len(mountpoint) >= best_length and path.is_relative_to(mountpoint):
            result.update(fstype=fs[0], source=_unescape_mount(fs[1]))
            best_length = len(mountpoint)
    return result


def _leaf_devices(entry: Path) -> list[Path]:
    leaves: set[Path] = set()
    pending, visited = [entry], set()
    while pending:
        try:
            device = pending.pop().resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if (device / "partition").exists():
            device = device.parent
        if device in visited:
            continue
        visited.add(device)
        try:
            dependencies = list((device / "slaves").iterdir())
        except OSError:
            dependencies = []
        if dependencies:
            pending.extend(dependencies)
        else:
            leaves.add(device)
    return sorted(leaves, key=lambda device: (device.name, device))


def _device_info(device: Path) -> dict:
    node = None
    # PCI NUMA locality may be exposed on the controller or its parent.
    for parent in (device / "device", device, *device.parents):
        if parent == _SYS:
            break
        value = _read(parent / "numa_node")
        if value.isdecimal():
            node = int(value)
            break
    identity_files = ("wwid", "device/wwid", "dm/uuid", "md/uuid", "device/serial")
    identity = next((value for key in identity_files if (value := _read(device / key))), "")
    return {"name": device.name, "device": _read(device / "dev"), "id": identity or device.name, "numa_node": node}


def _cpu_order(allowed: list[int], nodes: list[int]) -> list[int]:
    system = _SYS / "devices/system"
    local: set[int] = set()
    for node in nodes:
        local.update(_cpus(_read(system / f"node/node{node}/cpulist")))
    groups: dict[tuple, int] = {}
    priority = []
    for cpu in allowed:
        topology = system / f"cpu/cpu{cpu}/topology"
        siblings = _cpus(_read(topology / "thread_siblings_list"))
        if siblings:
            key = ("siblings", min(siblings))
        else:
            package, core = _read(topology / "physical_package_id"), _read(topology / "core_id")
            if package.isdecimal() and core.isdecimal():
                key = ("core", package, _read(topology / "die_id"), core)
            else:
                key = ("cpu", cpu)
        # The first allowed sibling represents its core, even under sparse affinity.
        depth = groups.get(key, 0)
        groups[key] = depth + 1
        priority.append((depth, cpu not in local, cpu))
    return [cpu for _, _, cpu in sorted(priority)]


def discover_topology(table: str) -> dict:
    """Return a JSON-serializable snapshot for an existing table in this process's mount namespace."""
    path = Path(table).resolve(strict=True)
    dev = path.stat().st_dev
    dev_id = f"{os.major(dev)}:{os.minor(dev)}"
    devices = [_device_info(device) for device in _leaf_devices(_SYS / "dev/block" / dev_id)]
    nodes = sorted({device["numa_node"] for device in devices if device["numa_node"] is not None})
    allowed = _allowed_cpus()
    host = _read(_SYS / "class/dmi/id/product_uuid") or _read(Path("/etc/machine-id")) or socket.gethostname()
    return {
        "host": host,
        "filesystem": _filesystem(path, dev_id),
        "devices": devices,
        "numa_nodes": nodes,
        "allowed_cpus": allowed,
        "cpu_order": _cpu_order(allowed, nodes),
    }


def choose_cpus(topology: dict, count: int) -> list[int]:
    """Choose unique allowed CPUs, preferring physical cores and then storage locality."""
    allowed = set(topology["allowed_cpus"])
    order = list(dict.fromkeys(cpu for cpu in topology["cpu_order"] if cpu in allowed))
    if type(count) is not int or not 1 <= count <= len(order):
        raise ValueError(f"Cannot select {count} Engram SSD worker CPUs from {len(order)} allowed CPUs")
    return order[:count]


def shared_cpu_choices(topology, count):
    """Compare storage-local affinity with workers spread across allowed NUMA nodes."""
    from itertools import zip_longest

    local = choose_cpus(topology, count)
    by_node = []
    for node in sorted((_SYS / "devices/system/node").glob("node[0-9]*")):
        mask = _cpus(_read(node / "cpulist"))
        if cpus := [cpu for cpu in topology["cpu_order"] if cpu in mask]:
            by_node.append(cpus)
    spread = [cpu for stripe in zip_longest(*by_node) for cpu in stripe if cpu is not None][:count]
    return [local, spread] if len(spread) == count and spread != local else [local]
