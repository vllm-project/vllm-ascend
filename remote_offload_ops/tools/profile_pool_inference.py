#!/usr/bin/env python3
"""统一启动单/双机推理；生产reply固定2MiB hugetlb，--shared-port-gather启用同NUMA跨端口共享。"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

from pool_roi_report import limited, report
from correlate_pool_spe_clock import analyze as analyze_clock


def cpu_list(value):
    result = set()
    for item in value.split(","):
        edges = [int(v) for v in item.split("-")]
        result.update(range(edges[0], edges[-1]+1))
    return result


def store_numa_nodes(value):
    if value == "local":
        return value
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", value):
        raise argparse.ArgumentTypeError("Store NUMA nodes must be local or comma-separated IDs, e.g. 0,1,2,3")
    nodes = [int(v) for v in value.split(",")]
    if len(nodes) != len(set(nodes)) or any(node > 2**32-1 for node in nodes):
        raise argparse.ArgumentTypeError("Store NUMA node IDs must be unique uint32 values")
    return ",".join(map(str, sorted(nodes)))


def run_text(command, timeout=30):
    p = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, p.stdout


def listening():
    ports = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        if not Path(path).exists():
            continue
        for line in Path(path).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A":
                ports.add(int(fields[1].split(":")[-1], 16))
    return ports


def snapshot(pid, directory):
    for name in ("maps", "numa_maps", "status", "smaps_rollup"):
        try:
            (directory / name).write_text(Path(f"/proc/{pid}/{name}").read_text())
        except OSError as exc:
            (directory / (name + ".error")).write_text(str(exc))
    tasks = []
    for status in Path(f"/proc/{pid}/task").glob("*/status"):
        fields = status.read_text().splitlines()
        tasks.extend([str(status), *[x for x in fields if x.startswith(("Name:", "Pid:", "Cpus_allowed_list:"))]])
    (directory / "threads.txt").write_text("\n".join(tasks))


class Recorder:
    def __init__(self, directory, args, event, cpu, faults=False):
        self.directory = directory
        self.stem = "faults" if faults else "perf"
        self.faults = None
        self.process = None
        self.control = None
        self.ack = None
        meta = json.loads((directory / "ready.json").read_text())
        if meta["clock"] != "cntvct" or meta["port"] != args.sample_port or meta["worker"] != args.sample_worker:
            raise RuntimeError("ROI clock/target differs from requested target")
        if not faults:
            snapshot(meta["pid"], directory)
        tids = [meta["main_tid"]]
        if args.sample_threads == "main-helper":
            tids.append(meta["helper_tid"])
        if not faults:
            target_pool = next(p for p in pool_specs(args) if args.sample_port in p["du_ports"])
            affinity = {tid: sorted(os.sched_getaffinity(tid)) for tid in tids}
            for tid, cpus in affinity.items():
                if len(cpus) != 1 or not set(cpus) <= cpu_list(target_pool["cpus"]):
                    raise RuntimeError(f"sample TID {tid} is not pinned to one CPU in Pool {target_pool['name']}: {cpus}")
            (directory / "sample-target.json").write_text(json.dumps(
                {"pid": meta["pid"], "tids": tids, "affinity": affinity, "pool": target_pool["name"],
                 "numa_node": target_pool["numa_node"], "store_mode": target_pool["store_mode"],
                 "store_port": target_pool["store_by_du"][args.sample_port],
                 "du_port": args.sample_port, "du_devices": target_pool["du_devices"]}, indent=2))
        control_read, control_write = os.pipe()
        ack_read, ack_write = os.pipe()
        self.control, self.ack = control_write, ack_read
        sampling = (["-e", "minor-faults,major-faults", "-c", "1", "--clockid", "mono", "-m", "1M"]
                    if faults else ["-e", event, "-c", str(args.period), "-m", "1M,16M"])
        command = ["taskset", "-c", str(cpu), args.perf, "record", *sampling,
                   "-T", "-d", "--sample-cpu", "--no-inherit", "-D", "-1",
                   f"--control=fd:{control_read},{ack_write}", "-t", ",".join(map(str, tids)),
                   "-o", str(directory / f"{self.stem}.data")]
        (directory / f"{self.stem}-command.txt").write_text(shlex.join(command)+"\n")
        try:
            with (directory / f"{self.stem}.log").open("w") as log:
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                pass_fds=(control_read, ack_write), start_new_session=True)
            os.close(control_read); control_read = -1
            os.close(ack_write); ack_write = -1
            os.write(self.control, b"enable\n")
            deadline, response = time.monotonic()+30, b""
            while b"ack\n" not in response:
                if self.process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{self.stem} enable ACK failed; see {self.stem}.log")
                if select.select([self.ack], [], [], .1)[0]:
                    response += os.read(self.ack, 1024)
            if faults:
                (directory / "faults-config.json").write_text(json.dumps(
                    {"clock": "monotonic", "period": 1, "pid": meta["pid"],
                     "tids": tids, "enabled_ns": time.monotonic_ns()}))
            else:
                if args.page_faults == "on":
                    self.faults = Recorder(directory, args, event, cpu, faults=True)
                (directory / "enabled").write_text("all requested perf enable ACKs received\n")
                print(f"POOL_ROI_ENABLED port={meta['port']} worker={meta['worker']} "
                      f"tids={tids} page_faults={args.page_faults}", flush=True)
        except BaseException:
            (directory / "failed").write_text("perf startup failed\n")
            self.stop()
            raise
        finally:
            for fd in (control_read, ack_write):
                if fd >= 0:
                    os.close(fd)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait()
                (self.directory / f"{self.stem}-incomplete").write_text("perf stop timeout\n")
        if self.process and self.process.returncode not in (0, None):
            (self.directory / f"{self.stem}-incomplete").write_text(f"perf exit_code={self.process.returncode}\n")
        if self.process and self.process.returncode == 0 and self.stem == "faults":
            marker = self.directory / "faults-done"
            if not marker.exists():
                marker.write_text(str(time.monotonic_ns()))
        if self.faults:
            self.faults.stop()
        for name in ("control", "ack"):
            fd = getattr(self, name)
            if fd is not None:
                os.close(fd); setattr(self, name, None)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("remote", "local", "baseline"), default="remote",
                   help="remote=远端卸载（默认）；local=本地DRAM卸载；baseline=不卸载；后两者不启动Pool或采Pool perf")
    p.add_argument("--output", type=Path,
                   help="报告目录；默认tmp/pool-roi-时间戳，双机额外附加-node0/1")
    p.add_argument("--analyze-only", type=Path)
    p.add_argument("--partial", nargs="?", const="samples-memory-v1.partial",
                   help="仅配合 --analyze-only；读取各 Session 的已有 partial，可指定文件名；不启动 perf script")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-perf", action="store_true",
                   help="只运行Pool和模型，保留overlap CSV；不采perf、不做时钟校准或ROI握手")
    p.add_argument("--preflight-only", action="store_true", help="只做 CPU/SPE 短采样，不启动 Pool/模型")
    p.add_argument("--cxx", default=os.environ.get("CXX", "c++"), help="编译独立 CPU 时钟预检程序")
    p.add_argument("--ops-repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--framework-repo", type=Path, default=Path("/home/w00919836/scp-va"))
    p.add_argument("--node-rank", type=int, choices=(0, 1),
                   help="省略则运行simple_test_1p.py；传0/1则本机运行simple_test_2p.py，不自动启动对端")
    p.add_argument("--master-addr", help="双机节点0的可达IP/主机名；缺省继承VLLM_ASCEND_SMOKE_MASTER_ADDR")
    p.add_argument("--master-port", type=int,
                   help="双机DP rendezvous端口；缺省继承VLLM_ASCEND_SMOKE_MASTER_PORT，否则29500")
    p.add_argument("--sync-port", type=int,
                   help="双机前端同步端口；缺省继承VLLM_ASCEND_SMOKE_SYNC_PORT，否则29600")
    p.add_argument("--remote-config", type=Path)
    p.add_argument("--pool-wrapper", type=Path)
    p.add_argument("--pool-binary", type=Path)
    p.add_argument("--python", default="python3")
    p.add_argument("--perf", default="perf")
    p.add_argument("--sample-port", type=int, default=19090)
    p.add_argument("--sample-worker", type=int, default=0)
    p.add_argument("--sample-threads", choices=("main", "main-helper"), default="main",
                   help="默认只采绑在一个逻辑CPU上的worker主线程；main-helper恢复旧主/辅双线程采样")
    p.add_argument("--period", type=int, default=2048)
    p.add_argument("--du-store-prefault", choices=("read", "off"), default="read")
    p.add_argument("--page-faults", choices=("on", "off"), default="on",
                   help="另采目标线程 minor/major faults，period=1，不在 Gather 中插系统调用")
    p.add_argument("--clock-tolerance-us", type=float, default=20, help="分阶段时钟关联精度门槛")
    p.add_argument("--profiler-cpu", type=int)
    p.add_argument("--pool-cpus", default="2-17,21-36,40-55,59-74,78-93")
    p.add_argument("--pool-count", type=int, choices=(1, 2), default=2,
                   help="默认启动A/B两组；1只启动A，原有Pool参数用于A")
    p.add_argument("--pool-b-cpus", default="192-207,211-226,230-245,249-264,268-283")
    p.add_argument("--pool-b-numa-node", type=int, default=2)
    p.add_argument("--pool-b-du-ports", default="19094,19095,19096,19097")
    p.add_argument("--pool-b-du-devices", default="udmac1d1e3")
    p.add_argument("--pool-b-du-eid-indices", default="0")
    p.add_argument("--store-mode", choices=("embedded", "shared"), default="embedded",
                   help="默认每DU独立Store；shared显式回退旧共享Store，JSON须设置put_visibility=immediate")
    b_store = p.add_mutually_exclusive_group()
    b_store.add_argument("--pool-b-store-port", type=int,
                         help="B的Store起始端口；embedded逐DU递增，默认接在A后；shared默认19081")
    b_store.add_argument("--pool-b-store-ports", help="B的Store端口列表；embedded须与B的DU端口逐项配对")
    p.add_argument("--pool-b-store-bytes", type=int, help="默认与A的--store-bytes相同；容量按每组计")
    p.add_argument("--du-ports", default="19090,19091,19092,19093")
    p.add_argument("--du-devices", default="udmac0d1e3")
    p.add_argument("--du-eid-indices", default="0")
    a_store = p.add_mutually_exclusive_group()
    a_store.add_argument("--store-port", type=int,
                         help="A的Store起始端口，默认19080；embedded逐DU递增，shared只用该端口")
    a_store.add_argument("--store-ports", help="A的Store端口列表；embedded须与A的DU端口逐项配对")
    p.add_argument("--store-bytes", type=int, default=64*1024**3)
    p.add_argument("--store-numa-nodes", type=store_numa_nodes, default="0,1,2,3",
                   help="A/B两组Store backing默认跨0,1,2,3交错分配；可改为1,3等；local恢复各组原单节点策略，CPU绑核不变")
    p.add_argument("--payload-layers", type=int, default=18)
    p.add_argument("--requests", type=int, default=128)
    p.add_argument("--source-capacity", type=int, default=131072)
    p.add_argument("--du-workers", type=int, default=7)
    p.add_argument("--shared-port-gather", action="store_true",
                   help="显式启用同一NUMA/wrapper的跨DU端口Gather workers共享，CPU任务128 token；默认关闭，保持端口内Gather")
    p.add_argument("--du-reply-segments", type=int, choices=(1, 2), default=1,
                   help="关闭固定MiB流水时：1整包（默认），2前后两段；仍只有一个最终completion")
    p.add_argument("--du-pipeline-mib", type=float, choices=(0, 0.5, *range(1, 65)), default=0.5, metavar="MIB",
                   help="0/0.5/1..64；DU_AND_GATHER/GATHER_ONLY均按token均分并逐段发送，默认0.5MiB；0恢复按请求job")
    p.add_argument("--numa-node", type=int, default=0)
    p.add_argument("--topk-memory", choices=("default", "normal", "l3"), default="l3")
    p.add_argument("--pool-start-timeout", type=float, default=120)
    p.add_argument("--model-timeout", type=float, default=3600)
    p.add_argument("--teardown-timeout", type=float, default=60)
    a = p.parse_args()
    a.gather_scheduler = "shared" if a.shared_port_gather else "port"
    if a.node_rank is None:
        if any(value is not None for value in (a.master_addr, a.master_port, a.sync_port)):
            p.error("--master-addr/--master-port/--sync-port require --node-rank 0 or 1")
    else:
        a.master_addr = (a.master_addr if a.master_addr is not None else
                         os.environ.get("VLLM_ASCEND_SMOKE_MASTER_ADDR", "")).strip()
        for field, default in (("master_port", 29500), ("sync_port", 29600)):
            value = getattr(a, field)
            if value is None:
                value = os.environ.get("VLLM_ASCEND_SMOKE_"+field.upper(), default)
            try:
                value = int(value)
            except (TypeError, ValueError):
                p.error(f"{field} must be an integer port")
            if not 1 <= value <= 65535:
                p.error(f"{field} must be in 1..65535")
            setattr(a, field, value)
        if a.master_port == a.sync_port:
            p.error("--master-port and --sync-port must differ")
        if not a.master_addr and not (a.analyze_only or a.preflight_only):
            p.error("2p requires --master-addr or VLLM_ASCEND_SMOKE_MASTER_ADDR (node 0's reachable address)")
    if a.output is None:
        suffix = f"-node{a.node_rank}" if a.node_rank is not None else ""
        a.output = Path("tmp/pool-roi-"+time.strftime("%Y%m%d-%H%M%S")+suffix)
    if a.mode != "remote" and (a.preflight_only or a.analyze_only):
        p.error("--preflight-only/--analyze-only 只用于 remote Pool 采样模式")
    if a.no_perf and (a.preflight_only or a.analyze_only):
        p.error("--no-perf 不能与 --preflight-only/--analyze-only 同用")
    if a.mode != "remote":
        a.no_perf = True
    elif a.gather_scheduler == "shared" and not a.du_pipeline_mib and not a.analyze_only:
        p.error("--shared-port-gather 需要 --du-pipeline-mib > 0；关闭流水请去掉 --shared-port-gather")
    return a


def model_entrypoint(a):
    return "examples/dsa_demo/simple_test_2p.py" if a.node_rank is not None else "examples/dsa_demo/simple_test_1p.py"


def pool_specs(a):
    pools = [dict(name="a", numa_node=a.numa_node, cpus=a.pool_cpus, du_ports=a.du_ports,
                  du_devices=a.du_devices, du_eid_indices=a.du_eid_indices,
                  store_port=a.store_port, store_ports=a.store_ports, store_bytes=a.store_bytes)]
    if a.pool_count == 2:
        pools.append(dict(name="b", numa_node=a.pool_b_numa_node, cpus=a.pool_b_cpus,
                          du_ports=a.pool_b_du_ports, du_devices=a.pool_b_du_devices,
                          du_eid_indices=a.pool_b_du_eid_indices, store_port=a.pool_b_store_port,
                          store_ports=a.pool_b_store_ports,
                          store_bytes=a.store_bytes if a.pool_b_store_bytes is None else a.pool_b_store_bytes))
    ports, cpus = set(), set()
    for p in pools:
        p["store_mode"] = a.store_mode
        p["store_numa_nodes"] = a.store_numa_nodes
        p["du_ports"] = [int(v) for v in p["du_ports"].split(",")]
        if p["store_ports"] is not None:
            p["store_ports"] = [int(v) for v in p["store_ports"].split(",")]
        else:
            base = p["store_port"]
            if base is None:
                if p["name"] == "a":
                    base = 19080
                else:
                    base = max(pools[0]["store_ports"])+1 if a.store_mode == "embedded" else 19081
            p["store_ports"] = list(range(base, base+(len(p["du_ports"]) if a.store_mode == "embedded" else 1)))
        if a.store_mode == "embedded" and len(p["store_ports"]) != len(p["du_ports"]):
            raise ValueError(f"Pool {p['name']} embedded Store needs one Store port per DU port, paired by list order")
        p["store_port"] = p["store_ports"][0]
        p["store_by_du"] = {du: p["store_ports"][i if a.store_mode == "embedded" else 0]
                            for i, du in enumerate(p["du_ports"])}
        current = [*p["store_ports"], *p["du_ports"]]
        if len(set(current)) != len(current) or ports.intersection(current) or any(not 0 < v < 65536 for v in current):
            raise ValueError(f"Pool {p['name']} Store/DU ports {current} must be valid and disjoint across both pools")
        ports.update(current)
        current_cpus = cpu_list(p["cpus"])
        if cpus & current_cpus:
            raise ValueError("Pool A/B CPU sets must not overlap")
        cpus.update(current_cpus)
        if p["store_bytes"] <= 0 or p["numa_node"] < 0:
            raise ValueError("invalid Pool memory capacity/NUMA node")
    if not a.no_perf and (not any(a.sample_port in p["du_ports"] for p in pools) or not 0 <= a.sample_worker < a.du_workers):
        raise ValueError("sample port/worker outside configured services")
    return pools


def commands(a):
    root, out = a.ops_repo.resolve(), a.output.resolve()
    model = [a.python, model_entrypoint(a)]
    if a.node_rank is not None:
        model += ["--node-rank", str(a.node_rank), "--master-addr", a.master_addr,
                  "--master-port", str(a.master_port), "--sync-port", str(a.sync_port)]
    if a.mode != "remote":
        return [], model, None, None
    config = (a.remote_config or root / "tmp/eid-probe-run01/remote-shared.json").resolve()
    wrapper = (a.pool_wrapper or root / "tmp/mempool-build/urma_pool_server").resolve()
    binary = (a.pool_binary or root / "test/urma_mock_pool/urma_mock_pool").resolve()
    pools = pool_specs(a)
    for p in pools:
        p["backing"] = f"/dev/shm/offload-numa-{p['numa_node']}-roi-{uuid.uuid4().hex[:12]}"
        p["backings"] = ([f"{p['backing']}.du-{port}" for port in p["du_ports"]]
                         if a.store_mode == "embedded" else [p["backing"]])
        if a.gather_scheduler == "shared":
            p["backings"].append(f"{p['backing']}.gather")
        p["command"] = ["taskset", "-c", p["cpus"], str(wrapper), "--numa-node", str(p["numa_node"]),
            "--store-numa-nodes", p["store_numa_nodes"],
            "--backing", p["backing"], "--store-bytes", str(p["store_bytes"]), "--payload-layers", str(a.payload_layers),
            "--requests", str(a.requests), "--store-mode", a.store_mode,
            "--store-ports", ",".join(map(str, p["store_ports"])), "--source-capacity", str(a.source_capacity),
            "--du-ports", ",".join(map(str, p["du_ports"])), "--du-devices", p["du_devices"], "--du-eid-indices", p["du_eid_indices"],
            "--pool-binary", str(binary), "--store-thp", "madvise", "--du-store-prefault", a.du_store_prefault,
            "--", "--jetty-count", "1",
            "--du-concurrency", "1", "--du-workers", str(a.du_workers), "--topk-memory", a.topk_memory,
            "--du-reply-segments", str(a.du_reply_segments),
            "--du-pipeline-mib", f"{a.du_pipeline_mib:g}",
            "--du-index-memory", "default", "--du-classify-timing", "--du-overlap-csv", str(out / "raw/overlap-{port}.csv")]
        if not a.no_perf:
            p["command"] += ["--du-profile-dir", str(out / "raw/roi"), "--du-profile-port", str(a.sample_port),
                             "--du-profile-worker", str(a.sample_worker)]
        if a.shared_port_gather:
            # wrapper默认port；页类型固定为hugetlb，与调度开关独立。
            split = p["command"].index("--")
            p["command"][split:split] = ["--gather-scheduler", "shared"]
    # 运行副本包含本次端口配对及明确默认值，不改用户的probe/EID原文件。
    model += ["--remote-shared-config", str(out / "raw/remote-shared.json")]
    return pools, model, config, binary


def effective_remote_config(source, pools, node_count=None):
    """只变更本轮Store路由及缺省策略；不改设备号、DU地址、EID或模型配置。"""
    config = json.loads(source.read_text())
    if not isinstance(config, dict) or not config.get("store_endpoint"):
        raise ValueError("remote config requires an object with store_endpoint")
    if node_count is not None:
        if "node_count" in config and (type(config["node_count"]) is not int or config["node_count"] != node_count):
            raise ValueError(f"remote config node_count must be {node_count} for --node-rank")
        config["node_count"] = node_count
    config.setdefault("graph_capture", "startup_pad")
    config.setdefault("put_transport", "urma_read")
    config.setdefault("put_visibility", "next_step_local")
    cache_mode = config.get("cache_mode", "staging")
    if cache_mode not in ("staging", "resident_blocks", "resident_blocks_first_scatter"):
        raise ValueError("remote config cache_mode must be staging, resident_blocks or resident_blocks_first_scatter")
    if cache_mode != "staging" and config["put_transport"] != "urma_read":
        raise ValueError("resident block modes require urma_read registered HBM")
    if (config["put_transport"] not in ("urma_read", "tcp") or
            config["put_visibility"] not in ("next_step_local", "immediate")):
        raise ValueError("remote config put_transport/put_visibility is unsupported")
    if config["put_visibility"] == "next_step_local" and (
            config["put_transport"] != "urma_read" or any(p["store_mode"] != "embedded" for p in pools)):
        raise ValueError("next_step_local requires urma_read and --store-mode embedded; "
                         "for rollback explicitly set JSON put_visibility=immediate (also for tcp)")
    devices = config.get("devices")
    if "devices" in config and (not isinstance(devices, dict) or not devices):
        raise ValueError("remote config devices must be a nonempty physical-device table")
    items = devices.items() if devices is not None else (("single", config),)
    owners = {port: p for p in pools for port in p["du_ports"]}
    changes = []
    for device, item in items:
        if not isinstance(item, dict) or not isinstance(item.get("du_endpoint"), str):
            raise ValueError(f"remote device {device} requires du_endpoint")
        host, sep, port = item["du_endpoint"].rpartition(":")
        if not host or not sep or not port.isdecimal() or not 0 < int(port) < 65536:
            raise ValueError(f"invalid DU endpoint for remote device {device}")
        p = owners.get(int(port))
        if p is None:
            continue  # 其它NUMA/节点的配置保留，不猜测哪些卡会被本轮使用。
        previous = item.get("store_endpoint", config["store_endpoint"])
        endpoint = f"{host}:{p['store_by_du'][int(port)]}"
        item["store_endpoint"] = endpoint
        changes.append(f"device={device} du={item['du_endpoint']} store={previous} -> {endpoint}")
    if not changes:
        raise ValueError("remote config has no device routed to the configured DU ports")
    return config, changes


def model_environment(a):
    # 只控制本次子进程的卸载分支及显式双机参数；不改父进程或DP/TP/MTP/输入/图配置。
    env = os.environ.copy()
    env["VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD"] = "0" if a.mode == "baseline" else "1"
    if a.node_rank is not None:
        for name in ("node_rank", "master_addr", "master_port", "sync_port"):
            env["VLLM_ASCEND_SMOKE_"+name.upper()] = str(getattr(a, name))
    return env


def sampling_precheck(a, used, allowed, raw, notes):
    for tool in (a.perf, "addr2line", "objdump"):
        if not shutil.which(tool):
            raise RuntimeError(f"missing executable: {tool}")
    _, version = run_text([a.perf, "version", "--build-options"])
    notes.append(version)
    if not re.search(r"(?:libpython|Python).*\bon\b", version, re.I):
        raise RuntimeError("perf needs Python scripting support to export SPE samples")
    event_dir = sorted(Path("/sys/bus/event_source/devices").glob("arm_spe_*"))
    if not event_dir:
        raise RuntimeError("ARM SPE PMU unavailable")
    pmu = event_dir[0]
    for key in ("jitter", "ts_enable", "load_filter", "store_filter"):
        if not (pmu / "format" / key).exists():
            raise RuntimeError(f"SPE PMU lacks {key}")
    event = f"{pmu.name}/jitter=1,ts_enable=1,load_filter=1,store_filter=1/"
    if (pmu / "format/pct_enable").exists():
        event = event[:-1]+",pct_enable=0/"
    excluded = set(used)
    for cpu in used:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if path.exists():
            excluded.update(cpu_list(path.read_text().strip()))
    free = allowed-excluded
    chosen = a.profiler_cpu if a.profiler_cpu is not None else (min(free) if free else None)
    if chosen not in free:
        raise RuntimeError("need a --profiler-cpu outside Pool physical cores within allowed cpuset")
    notes.append(f"profiler_cpu={chosen}; outside Pool cores, not guaranteed outside framework affinity")
    spe_preflight(a, raw, notes, event, chosen)
    if a.page_faults == "on":
        rc, output = run_text([a.perf, "record", "-e", "minor-faults,major-faults", "-c", "1",
                               "--clockid", "mono", "-o", str(raw / "preflight/faults.data"),
                               "--", a.python, "-c", "b=bytearray(4*1024*1024)"])
        (raw / "preflight/faults.log").write_text(output)
        if rc:
            raise RuntimeError("page-fault perf precheck failed; see raw/preflight/faults.log")
    return event, chosen


def reply_memory_plan(pool, dry, shared):
    """使用wrapper的实际wire容量规划，不在Python复制reply布局常量。"""
    lines = [line for line in dry.splitlines() if line.startswith("MEMPOOL_REPLY_PLAN ")]
    if len(lines) != 1:
        raise RuntimeError(f"Pool {pool['name']} has no unique hugetlb reply plan; rebuild Pool/wrapper")
    fields = dict(re.findall(r"(\w+)=([^\s]+)", lines[0]))
    try:
        plan = {key: int(fields[key]) for key in
                ("page_bytes", "ports", "contexts", "bytes_per_port", "total_bytes", "hugepages", "numa", "fallback", "dry_run")}
        valid = (fields["pages"] == "hugetlb-2m" and plan["page_bytes"] == 2*1024**2 and
                 plan["ports"] == len(pool["du_ports"]) and plan["contexts"] == (2 if shared else 1) and
                 plan["numa"] == pool["numa_node"] and plan["fallback"] == 0 and plan["dry_run"] == 1 and
                 plan["bytes_per_port"] > 0 and plan["bytes_per_port"] % plan["page_bytes"] == 0 and
                 plan["total_bytes"] == plan["ports"]*plan["bytes_per_port"] == plan["hugepages"]*plan["page_bytes"])
    except (KeyError, ValueError):
        valid = False
    if not valid:
        raise RuntimeError(f"Pool {pool['name']} invalid/mismatched hugetlb reply plan: {lines[0]}")
    return plan


def reply_hugepage_precheck(pools, notes):
    # 只读快照：不预留/释放大页，不改变NUMA或cgroup；实际mmap/populate/MR仍可能失败。
    needed = {}
    for pool in pools:
        plan = pool["reply_hugetlb_plan"]
        needed[plan["numa"]] = needed.get(plan["numa"], 0)+plan["hugepages"]
    def counter(path):
        try:
            value = int(Path(path).read_text().strip())
            if value < 0:
                raise ValueError("negative count")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"cannot check 2MiB reply hugetlb pages at {path}: {exc}; no small-page fallback") from exc
        notes.append(f"{path}={value}")
        return value
    root = "/sys/kernel/mm/hugepages/hugepages-2048kB"
    free, reserved = counter(root+"/free_hugepages"), counter(root+"/resv_hugepages")
    total = sum(needed.values())
    for node, count in sorted(needed.items()):
        available = counter(f"/sys/devices/system/node/node{node}/hugepages/hugepages-2048kB/free_hugepages")
        message = f"POOL_REPLY_HUGEPAGES numa={node} needed={count} node_free={available} page_bytes=2097152"
        notes.append(message)
        print(message, flush=True)
        if available < count:
            raise RuntimeError(f"reply hugetlb shortage on NUMA {node}: need {count} free 2MiB pages, have {available}; "
                               "reserve pages on this node before starting Pool; no automatic reservation/fallback")
    usable = max(0, free-reserved)
    if usable < total:
        raise RuntimeError(f"reply hugetlb global shortage: need {total} unreserved 2MiB pages on nodes {sorted(needed)}, "
                           f"free={free}, reserved={reserved}, usable={usable}; no automatic reservation/fallback")
    notes.append(f"POOL_REPLY_HUGEPAGES_CHECK needed={total} global_free={free} global_reserved={reserved} "
                 "snapshot_only=1; node reservations are not separately exposed; concurrent allocation, permissions, "
                 "hugetlb cgroup limits, populate and MR registration still require runtime validation")


def precheck(a, pools, config, binary, raw, notes):
    if not shutil.which(a.python):
        raise RuntimeError(f"missing executable: {a.python}")
    if not a.preflight_only and not (a.framework_repo / model_entrypoint(a)).is_file():
        raise RuntimeError(f"framework repo has no {model_entrypoint(a)}")
    if a.mode != "remote":
        if platform.system() != "Linux":
            raise RuntimeError("NPU推理需要 Linux；本机仅支持 --dry-run")
        notes.append(f"POOL_DISABLED mode={a.mode}: skipped Pool binaries, ports, EID/config, backing, SPE and ROI checks")
        return None, None
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        raise RuntimeError("Pool运行需要 Linux ARM64；本机仅支持 --dry-run/离线解析")
    for tool in ("taskset", "readelf", a.python):
        if not shutil.which(tool):
            raise RuntimeError(f"missing executable: {tool}")
    allowed = os.sched_getaffinity(0)
    used = set().union(*(cpu_list(p["cpus"]) for p in pools))
    if not used <= allowed:
        raise RuntimeError(f"Pool CPUs outside allowed cpuset: {sorted(used-allowed)}")
    if not a.preflight_only:
        config_data, changes = effective_remote_config(config, pools, 2 if a.node_rank is not None else None)
        if config_data.get("cache_mode", "staging") != "staging" and not a.du_pipeline_mib:
            raise ValueError("resident block modes require --du-pipeline-mib > 0")
        routes = validate_routes(config_data, pools, None if a.no_perf else a.sample_port)
        (raw / "remote-shared.json").write_text(json.dumps(config_data, indent=2)+"\n")
        notes.append(f"remote config source={config}; effective=raw/remote-shared.json; original left unchanged")
        notes.append(f"store_mode={a.store_mode} put_transport={config_data['put_transport']} "
                     f"put_visibility={config_data['put_visibility']} graph_capture={config_data['graph_capture']} "
                     f"cache_mode={config_data.get('cache_mode', 'staging')}")
        notes.extend(changes)
        print(f"POOL_REMOTE_CONFIG source={config} effective={raw / 'remote-shared.json'} "
              f"store_mode={a.store_mode} put_transport={config_data['put_transport']} "
              f"put_visibility={config_data['put_visibility']} cache_mode={config_data.get('cache_mode', 'staging')}", flush=True)
        for change in changes:
            print("POOL_STORE_ROUTE "+change, flush=True)
    event, chosen = None, None
    if a.no_perf:
        notes.append("PERF_DISABLED: skipped SPE/page-fault sampling, clock calibration and ROI handshake")
    else:
        event, chosen = sampling_precheck(a, used, allowed, raw, notes)
    if a.preflight_only:
        return event, chosen
    _, help_text = run_text([str(binary), "--help"])
    if "du-reply-pages=hugetlb-2m" not in help_text:
        raise RuntimeError("Pool binary has no fixed 2MiB hugetlb replies; rebuild test/urma_mock_pool/build.sh")
    if "--du-pipeline-mib" not in help_text:
        raise RuntimeError("Pool binary has no DU reply pipeline; rebuild test/urma_mock_pool/build.sh")
    if a.gather_scheduler == "shared" and "--du-gather-shared" not in help_text:
        raise RuntimeError("Pool binary has no cross-port Gather; rebuild test/urma_mock_pool/build.sh")
    if a.du_pipeline_mib and "DU_AND_GATHER/GATHER_ONLY" not in help_text:
        raise RuntimeError("Pool binary only pipelines GATHER_ONLY; rebuild test/urma_mock_pool/build.sh for DU_AND_GATHER")
    if a.du_reply_segments == 2 and "--du-reply-segments" not in help_text:
        raise RuntimeError("Pool binary has no segmented DU replies; rebuild test/urma_mock_pool/build.sh")
    if not a.no_perf:
        if "--du-profile-dir" not in help_text:
            raise RuntimeError("Pool binary is old; rebuild with PROFILE=1")
        rc, symbols = run_text(["readelf", "-SW", str(binary)])
        if rc or ".debug_info" not in symbols or ".symtab" not in symbols:
            raise RuntimeError("Pool binary needs .debug_info/.symtab: PROFILE=1 bash test/urma_mock_pool/build.sh")
    wrapper = (a.pool_wrapper or a.ops_repo / "tmp/mempool-build/urma_pool_server").resolve()
    rc, wrapper_help = run_text([str(wrapper), "--help"])
    if rc or "--du-store-prefault" not in wrapper_help or "--store-mode" not in wrapper_help:
        raise RuntimeError("Pool wrapper is old; rebuild build_store.sh / PROFILE=1 build.sh")
    if "du-reply-pages=hugetlb-2m" not in wrapper_help:
        raise RuntimeError("Pool wrapper has no fixed 2MiB hugetlb reply plan; rebuild test/urma_mock_pool/build_store.sh")
    if a.gather_scheduler == "shared" and "--gather-scheduler" not in wrapper_help:
        raise RuntimeError("Pool wrapper has no shared Gather; rebuild test/urma_mock_pool/build_store.sh")
    for path in ("/proc/meminfo", "/proc/mounts",
                 "/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/shmem_enabled"):
        notes.append(path + "\n" + Path(path).read_text())
    if not a.no_perf:
        notes.append("/proc/sys/kernel/perf_event_paranoid\n" + Path("/proc/sys/kernel/perf_event_paranoid").read_text())
    if not a.no_perf and shutil.disk_usage(raw).free < 2*1024**3:
        raise RuntimeError("need at least 2GiB free output space (monitor larger runs)")
    for device, item, p, endpoint in routes:
        notes.append(f"physical_device={device} pool={p['name']} numa={p['numa_node']} "
                     f"du={item['du_endpoint']} store={endpoint} host_devices={p['du_devices']}")
        # 只做地址解析，不连接服务，也不覆盖用户 EID/设备配置。
        for endpoint in (endpoint, item["du_endpoint"]):
            host, port = endpoint.rsplit(":", 1)
            notes.append(f"configured endpoint={endpoint} resolves="+str(socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)))
    for p in pools:
        command = p["command"]
        split = command.index("--")
        rc, dry = run_text(command[:split]+["--dry-run"]+command[split:])
        (raw / f"pool-{p['name']}-dry-run.log").write_text(dry)
        if rc:
            raise RuntimeError(f"Pool {p['name']} configuration/affinity dry-run failed")
        arena = re.search(r"MEMPOOL_GATHER_PLAN .*arena_bytes=(\d+)", dry)
        if a.gather_scheduler == "shared" and arena is None:
            raise RuntimeError("shared Gather wrapper did not report tmpfs IPC capacity")
        p["gather_arena_bytes"] = int(arena.group(1)) if arena else 0
        p["reply_hugetlb_plan"] = reply_memory_plan(p, dry, a.gather_scheduler == "shared")
        notes.append(dry)
    reply_hugepage_precheck(pools, notes)
    required = sum(p["store_bytes"]+p["gather_arena_bytes"] for p in pools)
    if shutil.disk_usage("/dev/shm").free < required:
        raise RuntimeError(f"/dev/shm available capacity smaller than Store + Gather IPC ({required} bytes); "
                           "hugetlb reply memory is accounted separately")
    return event, chosen


def validate_routes(config, pools, sample_port):
    """只校验本次启动的端口；其它物理卡条目保留，不推测可用卡号或修改EID。"""
    owners = {port: p for p in pools for port in p["du_ports"]}
    routes = []
    items = config["devices"].items() if "devices" in config else (("single", config),)
    for device, item in items:
        port = int(item["du_endpoint"].rsplit(":", 1)[1])
        if port not in owners:
            continue
        p = owners[port]
        endpoint = item.get("store_endpoint", config.get("store_endpoint", ""))
        expected = p["store_by_du"][port]
        if not endpoint or int(endpoint.rsplit(":", 1)[1]) != expected:
            raise ValueError(f"physical device {device} DU port {port} belongs to Pool {p['name']}; "
                             f"expected Store port {expected}, got {endpoint!r}")
        routes.append((device, item, p, endpoint))
    if sample_port is not None and not any(int(item["du_endpoint"].rsplit(":", 1)[1]) == sample_port for _,item,_,_ in routes):
        raise ValueError("sample port absent from remote-shared.json devices; select an active device's port")
    return routes


def spe_preflight(a, raw, notes, event, cpu):
    """真实 CPU 读写产生 SPE；同时检查起止时间锚点与样本/ROI 交集。"""
    directory = raw / "preflight"
    directory.mkdir()
    executable = directory / "clock-probe"
    command = [*shlex.split(a.cxx), "-std=c++17", "-O2", "-g", "-pthread",
               str(Path(__file__).with_name("pool_roi_clock_probe.cpp")), "-o", str(executable)]
    rc, text = run_text(command, timeout=60)
    (directory / "build.log").write_text(text)
    if rc:
        notes.append("CPU clock probe build failed:\n" + text[-6000:])
        raise RuntimeError("CPU clock probe build failed; see raw/preflight/build.log")
    command = ["taskset", "-c", str(cpu), a.perf, "record", "-e", event, "-c", str(a.period),
               "-m", "1M,16M", "-T", "-d", "--sample-cpu", "--no-inherit",
               "-o", str(directory / "perf.data"), "--", str(executable), str(directory), "--phases"]
    (directory / "perf-command.txt").write_text(shlex.join(command)+"\n")
    print("POOL_ROI_PREFLIGHT_BEGIN (CPU only; no Pool/model)", flush=True)
    rc, text = run_text(command)
    (directory / "perf.log").write_text(text)
    if rc:
        (directory / "capture-failed").write_text(f"perf preflight exit_code={rc}\n")
    detail = analyze_clock(directory, a.perf, a.clock_tolerance_us, 100)
    (directory / "clock-result.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2))
    limited(directory / "diagnostics.txt", json.dumps(detail, ensure_ascii=False, indent=2), 32)
    notes.append("SPE preflight: "+json.dumps(detail, ensure_ascii=False))
    if detail["status"] != "PASS":
        raise RuntimeError("SPE preflight failed BEFORE Pool/model startup; see diagnostics.txt: "+detail["reason"])
    print(f"POOL_ROI_PREFLIGHT_OK decoded={detail['decoded_samples']} "
          f"offset_interval_ns={detail['offset_interval_ns']} "
          f"fixed_delta_ns={detail['fixed_delta_ns']}; continuing with fixed-delta assumption", flush=True)


def stop_group(process, timeout):
    if process is None or process.poll() is not None:
        return True
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return True
    try:
        process.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return False


def main():
    a = arguments()
    if a.period <= 0 or not 0 < a.clock_tolerance_us < float("inf"):
        raise ValueError("period/clock-tolerance-us 必须为正的有限值")
    if a.partial is not None and not a.analyze_only:
        raise ValueError("--partial 必须配合 --analyze-only")
    if a.analyze_only:
        return 0 if report(a.analyze_only.resolve(), a.perf, a.partial) else 1
    pools, model_cmd, config, binary = commands(a)
    model_env = model_environment(a)
    launch = {"host": socket.gethostname(), "entrypoint": model_entrypoint(a),
              "node_count": 2 if a.node_rank is not None else 1,
              "node_rank": a.node_rank if a.node_rank is not None else 0,
              "master_addr": a.master_addr, "master_port": a.master_port, "sync_port": a.sync_port}
    if a.dry_run:
        print(f"Inference mode: {a.mode}; VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD="
              f"{model_env['VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD']}")
        print("Inference launch:", json.dumps(launch, ensure_ascii=False))
        for p in pools:
            print(f"Pool {p['name']}:", shlex.join(p["command"]))
        if pools:
            print(f"DU reply: segments={a.du_reply_segments}; concurrency=1; legacy_pipeline_mib=0; "
                  f"du_pipeline_mib={a.du_pipeline_mib:g}; gather_scheduler={a.gather_scheduler}; "
                  "ops=DU_AND_GATHER,GATHER_ONLY; one final completion per command")
        if not pools:
            print("POOL_DISABLED: no Pool/backing/EID config, SPE sampling, clock calibration or ROI handshake")
            if a.remote_config is not None:
                print(f"Ignored --remote-config in {a.mode} mode: {a.remote_config}")
        elif a.no_perf:
            print("PERF_DISABLED: no sampling, clock calibration or ROI handshake; overlap CSV retained")
        else:
            target = next(p for p in pools if a.sample_port in p["du_ports"])
            print(f"Sample: pool={target['name']} port={a.sample_port} worker={a.sample_worker} threads={a.sample_threads}")
        print(f"Total Store capacity: {sum(p['store_bytes'] for p in pools)} bytes")
        if pools:
            print(f"Store NUMA: nodes={a.store_numa_nodes}; CPU placement/EID/ports unchanged")
        if config is not None and config.exists():
            data, changes = effective_remote_config(config, pools, 2 if a.node_rank is not None else None)
            print(f"Effective remote config: store_mode={a.store_mode} put_transport={data['put_transport']} "
                  f"put_visibility={data['put_visibility']} graph_capture={data['graph_capture']} "
                  f"cache_mode={data.get('cache_mode', 'staging')}")
            print("Source JSON unchanged; runtime copy:", a.output.resolve() / "raw/remote-shared.json")
            for change in changes:
                print("Store route:", change)
            for device, item, p, endpoint in validate_routes(data, pools, None if a.no_perf else a.sample_port):
                print(f"Route: physical_device={device} pool={p['name']} du={item['du_endpoint']} store={endpoint}")
        elif config is not None:
            print(f"Source JSON not found: {config}; only commands previewed, routes not validated")
        print("Model cwd:", a.framework_repo, "\nModel:", shlex.join(model_cmd))
        print("按 --mode 和显式双机参数设置子进程；DP/TP/MTP/输入/图及模型profiling等环境原样继承。")
        if a.node_rank is not None:
            print("双机各执行一次本工具；仅启动本机Pool/模型，不SSH、不等待或关闭另一台Pool。")
        print("不删除已有 backing，不做 TCP 建链探测；--no-perf 不关闭模型 profiler。")
        return 0
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    raw = a.output / "raw"
    raw.mkdir()
    if not a.no_perf:
        (raw / "roi").mkdir()
    notes = [f"单次推理 mode={a.mode}；按 --mode 和显式双机参数设置子进程，其余环境继承。",
             "inference launch: "+json.dumps(launch, ensure_ascii=False)]
    if not pools and a.remote_config is not None:
        notes.append(f"Ignored --remote-config in {a.mode} mode: {a.remote_config}")
    model = None
    processes = {}
    recorders, errors = {}, []
    graceful = True
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        ports = {port for p in pools for port in [*p["store_ports"], *p["du_ports"]]}
        if pools and not a.preflight_only and ports & listening():
            raise RuntimeError(f"ports already in use: {sorted(ports & listening())}; existing processes left untouched")
        event, cpu = precheck(a, pools, config, binary, raw, notes)
        if a.preflight_only:
            return 0
        # 只保存配置类环境，避免把凭据或完整 prompt 收集到报告。
        env = {k: v for k, v in model_env.items() if k.startswith("VLLM_ASCEND_SMOKE_") or
               k in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_LAUNCH_BLOCKING", "COVER")}
        notes.append("effective model configuration:\n"+json.dumps(env, ensure_ascii=False, indent=2))
        (raw / "commands.json").write_text(json.dumps({"pools": pools, "model": model_cmd,
                                                       "cwd": str(a.framework_repo), "mode": a.mode,
                                                       "launch": launch,
                                                       "store_mode": a.store_mode if pools else None,
                                                       "remote_config_source": str(config) if config is not None else None,
                                                       "model_environment": env, "no_perf": a.no_perf,
                                                       "sample_port": None if a.no_perf else a.sample_port,
                                                       "sample_threads": None if a.no_perf else a.sample_threads,
                                                       "du_store_prefault": a.du_store_prefault,
                                                       "store_numa_nodes": a.store_numa_nodes if pools else None,
                                                       "du_reply_segments": a.du_reply_segments if pools else None,
                                                       "du_pipeline_mib": a.du_pipeline_mib if pools else None,
                                                       "gather_scheduler": a.gather_scheduler if pools else None,
                                                       "page_faults": "off" if a.no_perf else a.page_faults}, indent=2))
        build = {}
        for name, repo in (("ops", a.ops_repo), ("framework", a.framework_repo)):
            rc, revision = run_text(["git", "-C", str(repo), "rev-parse", "HEAD"])
            _, dirty = run_text(["git", "-C", str(repo), "status", "--short"])
            build[name] = {"revision": revision.strip() if not rc else "UNKNOWN", "dirty": dirty.strip()}
        if binary is not None:
            rc, identity = run_text(["readelf", "-n", str(binary)])
            build["pool_binary"] = {"path": str(binary), "build_id": re.findall(r"Build ID:\s*(\S+)", identity)}
        (raw / "build.json").write_text(json.dumps(build, indent=2))
        for p in pools:
            with (raw / f"pool-{p['name']}.log").open("w") as log:
                processes[p["name"]] = subprocess.Popen(p["command"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+a.pool_start_timeout
        while ports and not ports <= listening():
            failed = [name for name, process in processes.items() if process.poll() is not None]
            if failed or time.monotonic() > deadline:
                raise RuntimeError(f"Pool startup failed/timed out: {failed}; see raw/pool-a.log / pool-b.log")
            time.sleep(.1)
        if pools:
            print(f"POOL_ROI_POOL_READY groups={list(processes)}; starting model once (log: raw/model.log)", flush=True)
        else:
            print(f"POOL_INFERENCE_MODEL_BEGIN mode={a.mode} pool=disabled (log: raw/model.log)", flush=True)
        with (raw / "model.log").open("w") as log:
            model = subprocess.Popen(model_cmd, cwd=a.framework_repo, stdout=log,
                                     stderr=subprocess.STDOUT, env=model_env, start_new_session=True)
        deadline, progress = time.monotonic()+a.model_timeout, time.monotonic()
        while model.poll() is None:
            for ready in (() if a.no_perf else (raw / "roi").glob("*/ready.json")):
                directory = ready.parent
                if directory not in recorders:
                    try:
                        recorders[directory] = Recorder(directory, a, event, cpu)
                    except BaseException:
                        (directory / "failed").write_text("runner could not start target perf\n")
                        raise
            for directory, recorder in recorders.items():
                if (directory / "done").exists():
                    recorder.stop()
                elif recorder.process.poll() is not None:
                    raise RuntimeError("perf exited before normal ROI flush")
                elif recorder.faults and recorder.faults.process.poll() is not None:
                    (directory / "faults-incomplete").write_text("fault recorder exited before ROI flush\n")
                    raise RuntimeError("page-fault perf exited before normal ROI flush")
            failed = [name for name, process in processes.items() if process.poll() is not None]
            if failed:
                raise RuntimeError(f"Pool {failed} exited while inference active")
            if time.monotonic() > deadline:
                raise TimeoutError("model timeout; logs retained")
            if time.monotonic()-progress > 30:
                print(f"POOL_ROI_RUNNING model_pid={model.pid} sessions={len(recorders)} logs={raw}", flush=True)
                progress = time.monotonic()
                if not a.no_perf and shutil.disk_usage(raw).free < 512*1024**2:
                    raise RuntimeError("capture disk below 512MiB; abort to retain a parsable perf file")
            time.sleep(.05)
        if model.returncode:
            raise RuntimeError(f"model exited {model.returncode}; see raw/model.log")
        for name, process in processes.items():
            if process.poll() not in (None, 0):
                raise RuntimeError(f"Pool {name} exited {process.returncode}; see raw/pool-{name}.log")
        notes.append("model returned exit_code=0; " +
                     ("stopping only this run's Pool after client close/drain" if pools else "no Pool was started"))
    except BaseException as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        print(errors[-1], file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # 先停止/排空客户端，再停 Pool，最后停 perf，保证覆盖线程退出与 ROI 落盘。
        graceful &= stop_group(model, a.teardown_timeout)
        for process in processes.values():
            graceful &= stop_group(process, a.teardown_timeout)
        for recorder in recorders.values():
            recorder.stop()
        if not graceful:
            errors.append("forced kill: incomplete shutdown; backing retained, inspect processes/DMA before cleanup")
        # 不自动 unlink backing：即使 wrapper 退出，异常 DMA 排空仍须人工确认。
        for p in pools:
            for backing in p["backings"]:
                if Path(backing).exists():
                    notes.append(f"Pool {p['name']} backing 保留（未删除任何文件）：{backing}; 正常断链确认后可手工删除此单一路径")
        for log_name in ("model.log", *(f"pool-{p['name']}.log" for p in pools)):
            path = raw / log_name
            if path.exists():
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size-16000))
                    notes.append(log_name+" tail:\n"+f.read().decode(errors="replace"))
        notes.extend(errors)
        (a.output / "run-status.json").write_text(json.dumps({"errors": errors, "graceful": graceful,
                                                            "mode": a.mode, "no_perf": a.no_perf,
                                                            "store_numa_nodes": a.store_numa_nodes if pools else None,
                                                            "launch": launch,
                                                            "du_reply_segments": a.du_reply_segments if pools else None,
                                                            "du_pipeline_mib": a.du_pipeline_mib if pools else None,
                                                            "gather_scheduler": a.gather_scheduler if pools else None,
                                                            "reply_hugetlb": {p["name"]: p.get("reply_hugetlb_plan") for p in pools},
                                                            "pool_enabled": bool(pools)}, indent=2))
        limited(a.output / "precheck.txt", "\n".join(notes))
        if a.preflight_only:
            diagnostic = raw / "preflight/diagnostics.txt"
            limited(a.output / "diagnostics.txt", diagnostic.read_text() if diagnostic.exists() else "Preflight did not complete; see precheck.txt")
            limited(a.output / "summary.txt", "PREFLIGHT " + ("FAILED\n"+"\n".join(errors) if errors else "PASS; Pool/model not started"))
            ok = not errors
        elif a.mode != "remote":
            ok = not errors
            limited(a.output / "summary.txt", f"INFERENCE_MODE={a.mode}\nPOOL_DISABLED\n"
                    + ("RUN_FAILED\n" if errors else "RUN_OK model_exit=0\n")
                    + f"VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD={model_env['VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD']}\n"
                    + "未启动Pool或分配backing；未读取远端配置，未采集Pool SPE/缺页/ROI或overlap CSV。\n"
                    + "模型profiler、DP/TP、MTP、输入及图设置继承原环境；模型profiler未被关闭。\n"
                    + "推理日志: raw/model.log; 生效配置: raw/commands.json\n")
        elif a.no_perf:
            ok = not errors
            limited(a.output / "summary.txt", "PERF_DISABLED\n"
                    + ("RUN_FAILED\n" if errors else "RUN_OK model_exit=0; owned Pool processes stopped\n")
                    + "未采集SPE/缺页事件、未做时钟校准或ROI握手；不是ROI归因或性能准入结论。\n"
                    + "保留classify计时/overlap CSV: raw/overlap-*.csv\n"
                    + "推理日志: raw/model.log; Pool日志: raw/pool-*.log\n")
        else:
            ok = report(a.output, a.perf)
        if errors:
            path = a.output / "summary.txt"
            limited(path, "RUN_FAILED\n"+"\n".join(errors)+"\n"+path.read_text())
    print(f"POOL_ROI_REPORT {a.output}/summary.txt", flush=True)
    return 0 if ok and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
