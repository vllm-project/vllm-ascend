"""图外NPU EID配置：device是当前进程可见的逻辑设备名，不是Pool设备或TCP端口。"""
from __future__ import annotations

import csv
import ipaddress
import re
from pathlib import Path

EID_LIST_FIELDS = ["npu_device", "npu_eid", "npu_eid_index", "host_device",
                   "host_eid", "host_eid_index", "status"]


def load_eid_list(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != EID_LIST_FIELDS:
            raise ValueError("eid-list必须由probe select生成，表头为" + ",".join(EID_LIST_FIELDS))
        rows = list(reader)
    devices, hosts = set(), set()
    for row in rows:
        if row["status"] != "pass":
            raise ValueError("eid-list只允许真实echo验证为pass的配对")
        device = normalize_device(row["npu_device"])
        if device in devices:
            raise ValueError(f"eid-list中{device}存在多个配对，请先选定一项")
        devices.add(device)
        row["npu_device"] = device
        for field in ("npu_eid", "host_eid"):
            if not re.fullmatch(r"[0-9a-f]{32}", row[field]) or row[field] == "0" * 32:
                raise ValueError(f"{field}必须为真实的32位小写hex EID")
        for field in ("npu_eid_index", "host_eid_index"):
            if not row[field].isdigit() or int(row[field]) > 2147483647:
                raise ValueError(f"invalid {field}")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", row["host_device"]):
            raise ValueError("invalid host_device")
        hosts.add((row["host_device"], row["host_eid"], row["host_eid_index"]))
    if len(hosts) != 1:
        raise ValueError("一份eid-list必须恰好对应一个Host endpoint，可包含多张NPU")
    return rows


def normalize_device(value):
    if not re.fullmatch(r"npu:\d+", value):
        raise ValueError(f"设备必须是 npu:N，收到 {value!r}")
    return f"npu:{int(value[4:])}"


def normalize_eid(value):
    value = value.strip()
    if value.lower() == "auto":
        return "0" * 32
    if ":" in value:
        return ipaddress.IPv6Address(value).packed.hex()
    if not re.fullmatch(r"[0-9a-fA-F]{32}", value):
        raise ValueError("EID必须为32位十六进制、IPv6格式或auto")
    return value.lower()


def load_eids(path):
    result = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["device", "eid"]:
            raise ValueError("EID CSV表头必须为 device,eid")
        for row in reader:
            device = normalize_device(row["device"].strip())
            if device in result:
                raise ValueError(f"EID CSV中设备重复：{device}")
            result[device] = normalize_eid(row["eid"])
    return result


def add_eid_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--device-eid", help="手动EID（32位hex/IPv6），或auto查询本卡EID/index")
    group.add_argument("--eid-file", type=Path, help="标准CSV：device,eid；按--device选择")
    group.add_argument("--eid-list", type=Path, help="Host/NPU共用的已验证配对CSV；按--device选择")


def resolve_eid(args):
    args.device = normalize_device(args.device)
    args.device_eid_index, args.expected_pool_eid = -1, ""
    if args.eid_list:
        rows = load_eid_list(args.eid_list)
        row = next((r for r in rows if r["npu_device"] == args.device), None)
        if row is None:
            raise ValueError(f"{args.eid_list}没有{args.device}的已验证配对")
        args.device_eid_index = int(row["npu_eid_index"])
        args.expected_pool_eid = row["host_eid"]
        return row["npu_eid"]
    if args.eid_file:
        entries = load_eids(args.eid_file)
        if args.device not in entries:
            raise ValueError(f"{args.eid_file} 中没有 {args.device}")
        return entries[args.device]
    return normalize_eid(args.device_eid)
