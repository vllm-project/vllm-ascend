# SPDX-License-Identifier: Apache-2.0
import json
import os

import pytest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value}\n")


@pytest.fixture
def system(tmp_path, monkeypatch):
    from vllm_ascend.model_loader import engram_ssd_topology as topology

    sysfs = tmp_path / "sys"
    proc = tmp_path / "proc"
    table = tmp_path / "ssd tables" / "table.bin"
    write(table, "rows")
    alias = tmp_path / "table-link"
    alias.symlink_to(table)
    dev = table.stat().st_dev
    dev_id = f"{os.major(dev)}:{os.minor(dev)}"
    mountpoint = str(table.parent).replace(" ", r"\040")
    write(proc / "self/mountinfo", f"10 9 {dev_id} / {mountpoint} rw - nfs4 server:/tables rw")
    write(sysfs / "class/dmi/id/product_uuid", "host-uuid")
    monkeypatch.setattr(topology, "_SYS", sysfs)
    monkeypatch.setattr(topology, "_PROC", proc)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 5, 6, 7})
    for node, cpulist in enumerate(["0-3", "4-7"]):
        write(sysfs / f"devices/system/node/node{node}/cpulist", cpulist)
    for cpu in range(8):
        write(sysfs / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list", f"{cpu & ~1}-{cpu | 1}")
    return topology, sysfs, proc, alias, dev_id


def test_partition_through_nested_mappers_prefers_local_physical_cores(system):
    topology, sysfs, _, alias, dev_id = system
    mapper = sysfs / "devices/virtual/block/dm-0"
    layered = sysfs / "devices/virtual/block/dm-1"
    disk = sysfs / "devices/pci/0000:01:00.0/nvme/nvme0/nvme0n1"
    write(disk / "nvme0n1p2/partition", 2)
    write(disk / "wwid", "eui.disk0")
    write(disk / "dev", "259:0")
    write(disk.parents[2] / "numa_node", 1)
    (sysfs / "dev/block").mkdir(parents=True)
    (sysfs / "dev/block" / dev_id).symlink_to(mapper)
    (mapper / "slaves").mkdir(parents=True)
    (layered / "slaves").mkdir(parents=True)
    (mapper / "slaves/dm-1").symlink_to(layered)
    (layered / "slaves/nvme0n1p2").symlink_to(disk / "nvme0n1p2")

    found = topology.discover_topology(str(alias))
    assert found["host"] == "host-uuid"
    assert [device["name"] for device in found["devices"]] == ["nvme0n1"]
    assert found["devices"][0]["id"] == "eui.disk0"
    assert found["numa_nodes"] == [1]
    assert found["allowed_cpus"] == [0, 1, 2, 5, 6, 7]
    assert topology.choose_cpus(found, 6) == [5, 6, 0, 2, 7, 1]
    assert topology.choose_cpus(found, 2) == [5, 6]
    assert topology.discover_topology(str(alias.resolve())) == json.loads(json.dumps(found))


def test_multiple_leaf_devices_and_unknown_numa(system):
    topology, sysfs, _, alias, dev_id = system
    raid = sysfs / "devices/virtual/block/md0"
    (sysfs / "dev/block").mkdir(parents=True)
    (sysfs / "dev/block" / dev_id).symlink_to(raid)
    (raid / "slaves").mkdir(parents=True)
    for name, numa in [("sdb", -1), ("sda", 0)]:
        disk = sysfs / f"devices/{name}/block/{name}"
        write(disk / "device/numa_node", numa)
        write(disk / "device/serial", f"serial-{name}")
        (raid / "slaves" / name).symlink_to(disk)

    found = topology.discover_topology(str(alias))
    assert [(device["name"], device["id"]) for device in found["devices"]] == [
        ("sda", "serial-sda"),
        ("sdb", "serial-sdb"),
    ]
    assert found["numa_nodes"] == [0]
    assert topology.choose_cpus(found, 4) == [0, 2, 5, 6]


@pytest.mark.parametrize(("fstype", "source"), [("overlay", "overlay"), ("nfs4", "server:/tables")])
def test_non_block_mount_keeps_identity_and_cpuset_order(system, fstype, source):
    topology, _, proc, alias, dev_id = system
    mountpoint = str(alias.resolve().parent).replace(" ", r"\040")
    write(
        proc / "self/mountinfo",
        f"9 1 {dev_id} / / rw - tmpfs root rw\n10 9 {dev_id} / {mountpoint} rw - {fstype} {source} rw",
    )
    found = topology.discover_topology(str(alias))
    assert found["devices"] == [] and found["numa_nodes"] == []
    assert found["filesystem"] == {"device": dev_id, "fstype": fstype, "source": source}
    assert topology.choose_cpus(found, 6) == [0, 2, 5, 6, 1, 7]
    for invalid in [0, -1, 7]:
        with pytest.raises(ValueError):
            topology.choose_cpus(found, invalid)


def test_missing_sysfs_and_affinity_syscall_use_proc_allowed_mask(system, monkeypatch):
    topology, sysfs, proc, alias, _ = system

    def unavailable(_pid):
        raise OSError("affinity unavailable")

    monkeypatch.setattr(os, "sched_getaffinity", unavailable)
    monkeypatch.setattr(topology, "_SYS", sysfs / "inaccessible")
    write(proc / "self/status", "Name:\tworker\nCpus_allowed_list:\t3,8-9")
    found = topology.discover_topology(str(alias))
    assert topology.choose_cpus(found, 3) == [3, 8, 9]
    (proc / "self/status").unlink()
    with pytest.raises(ValueError):
        topology.choose_cpus(topology.discover_topology(str(alias)), 1)
