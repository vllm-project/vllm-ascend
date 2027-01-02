#!/usr/bin/env python3
"""双机单卡HCCL穿刺：采集拓扑、校验真实NPU通信，不将通信成功等同于UB域认证。"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--node-rank", type=int, choices=(0, 1))
    p.add_argument("--master-addr", help="两台均填写节点0可达的Host IP/主机名；不是NPU EID")
    p.add_argument("--master-port", type=int, default=29700)
    p.add_argument("--device", default="npu:0", help="本进程使用的逻辑NPU，例如npu:3；选择空闲卡")
    p.add_argument("--physical-device", type=int, help="可选npu-smi物理NPU ID；不从逻辑device猜测")
    p.add_argument("--sizes", default="4096,1048576,8388608", help="逗号分隔的Tensor字节数，默认4KiB/1MiB/8MiB")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--timeout", type=int, default=120, help="TCPStore/通信组超时秒数；worker另有timeout+60秒硬门禁")
    p.add_argument("--output", type=Path)
    p.add_argument("--inventory-only", action="store_true", help="仅查询本机拓扑，不导入torch、不连接对端")
    p.add_argument("--dry-run", action="store_true", help="只显示测试计划，不查询设备或创建文件")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not re.fullmatch(r"npu:\d+", a.device) or (a.physical_device is not None and a.physical_device < 0):
        p.error("--device必须为npu:N，--physical-device必须非负")
    try:
        a.sizes = [int(v) for v in a.sizes.split(",")]
    except ValueError:
        p.error("--sizes必须是逗号分隔的整数")
    if not a.sizes or any(n < 8 or n % 8 or n > 64 * 1024**2 for n in a.sizes):
        p.error("每个size必须为8的倍数，范围8B..64MiB")
    if a.timeout < 1 or a.warmup < 0 or a.iterations < 1 or not 0 < a.master_port < 65536:
        p.error("timeout/iterations须为正，warmup非负，端口在1..65535")
    if a.master_addr is not None:
        a.master_addr = a.master_addr.strip()
    if not a.inventory_only and (a.node_rank is None or not a.master_addr):
        p.error("通信测试需要--node-rank 0/1以及--master-addr；或用--inventory-only")
    return a


def inventory(a, out):
    queries = [["npu-smi", "info", "-m"], ["urma_admin", "show"]]
    if a.physical_device is not None:
        queries.append(["npu-smi", "info", "-t", "spod-info", "-i", str(a.physical_device), "-c", "0"])
    details, pod = [], None
    for cmd in queries:
        try:
            p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
            text = p.stdout[:16384]
            details.append(f"$ {' '.join(cmd)}\nexit={p.returncode}\n{text}")
            if p.returncode == 0 and "spod-info" in cmd:
                match = re.search(r"(?im)^\s*\|?\s*Super\s*Pod\s*ID\s*[:|]\s*([\w-]+)", text)
                if match and match[1].lower() not in ("na", "none", "unknown") and not re.fullmatch(r"(?:0x)?0+", match[1]):
                    pod = match[1]
        except (OSError, subprocess.TimeoutExpired) as exc:
            details.append(f"$ {' '.join(cmd)}\nUNAVAILABLE: {exc}")
    (out / "topology.txt").write_text("\n\n".join(details), encoding="utf-8")
    boot = Path("/proc/sys/kernel/random/boot_id")
    return {"host": socket.gethostname(), "boot_id": boot.read_text().strip() if boot.exists() else None,
            "device": a.device, "physical_device": a.physical_device, "reported_pod_id": pod,
            "test_config": {"sizes": a.sizes, "warmup": a.warmup, "iterations": a.iterations},
            "environment": {k: os.environ[k] for k in (
                "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "HCCL_SOCKET_IFNAME",
                "HCCL_OP_EXPANSION_MODE", "HCCL_LOGIC_SUPERPOD_ID") if k in os.environ}}


def worker(a):
    out = a.output
    result = {"status": "FAIL", "tests": []}
    phase = "IMPORT_TORCH"
    try:
        import torch
        import torch_npu
        import torch.distributed as dist

        print("UB_PROBE_DEVICE_BEGIN", a.device, flush=True)
        phase = "SET_DEVICE"
        torch.npu.set_device(a.device)
        result.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__))
        phase = "TCP_RENDEZVOUS"
        print("UB_PROBE_TCP_BEGIN", a.master_addr, a.master_port, flush=True)
        store = dist.TCPStore(a.master_addr, a.master_port, 2, a.node_rank == 0,
                              timedelta(seconds=a.timeout))
        local = json.loads((out / "inventory.json").read_text())
        store.set(f"probe/topology/{a.node_rank}", json.dumps(local))
        peer = json.loads(store.get(f"probe/topology/{1-a.node_rank}"))
        result.update(local=local, peer=peer)
        if local["test_config"] != peer["test_config"]:
            raise RuntimeError("两端sizes/warmup/iterations不一致，拒绝进入HCCL测试")
        phase = "HCCL_INIT"
        print("UB_PROBE_HCCL_INIT_BEGIN", flush=True)
        dist.init_process_group("hccl", store=store, rank=a.node_rank, world_size=2,
                                timeout=timedelta(seconds=a.timeout))
        print("UB_PROBE_HCCL_INIT_OK", flush=True)

        def bench(name, size, call):
            nonlocal phase
            phase = f"{name}_{size}"
            print("UB_PROBE_COLLECTIVE_BEGIN", phase, flush=True)
            times = []
            for i in range(a.warmup + a.iterations):
                if name == "all_reduce":
                    send.fill_(a.node_rank + 1)
                torch.npu.synchronize()
                begin = time.perf_counter_ns()
                call()
                torch.npu.synchronize()
                if i >= a.warmup:
                    times.append((time.perf_counter_ns() - begin) / 1000)
            if name == "all_reduce":
                correct = bool((send == 3).all().item())
            else:
                rows = recv.view(2, -1)
                correct = all(bool((rows[src] == 100 * src + a.node_rank).all().item()) for src in range(2))
            result["tests"].append(dict(op=name, bytes=size, correct=correct,
                                        wall_p50_us=statistics.median(times), wall_mean_us=statistics.mean(times)))
            if not correct:
                raise RuntimeError(f"{phase}数据校验失败")
            print("UB_PROBE_COLLECTIVE_OK", phase, flush=True)

        with torch.inference_mode():
            for size in a.sizes:
                send = torch.empty(size // 4, dtype=torch.float32, device=a.device)
                recv = torch.empty_like(send)
                bench("all_reduce", size, lambda: dist.all_reduce(send))
                for dest in range(2):
                    send.view(2, -1)[dest].fill_(100 * a.node_rank + dest)
                bench("all_to_all", size, lambda: dist.all_to_all_single(recv, send))
        phase = "PEER_FINISH"
        store.set(f"probe/done/{a.node_rank}", "ok")
        if store.get(f"probe/done/{1-a.node_rank}") != b"ok":
            raise RuntimeError("peer finish mismatch")
        phase = "DESTROY_GROUP"
        dist.destroy_process_group()
        result["status"] = "HCCL_PASS_UB_UNCONFIRMED"
    except BaseException:
        result.update(error=traceback.format_exc()[-8000:], failed_phase=phase)
        print(result["error"], file=sys.stderr, flush=True)
    (out / "worker-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["status"] != "FAIL" else 1


def evidence(out):
    # 仅收集候选日志：支持列表/枚举里出现UB不能证明本次实际通道使用UB。
    lines, budget = [], 16 * 1024**2
    pattern = re.compile(r"\b(?:ubc(?:_ctp|_tp)?|ub_mem|ubg|uboe|roce|linkprotocol)\b|net_instance|super.?pod|protocol", re.I)
    for path in [out / "worker.log", *sorted((out / "plog").rglob("*"))]:
        if not path.is_file() or budget <= 0:
            continue
        with path.open("rb") as f:
            data = f.read(min(budget, 2 * 1024**2))
        budget -= len(data)
        for line in data.decode(errors="replace").splitlines():
            if pattern.search(line):
                lines.append(f"{path.relative_to(out)}: {line[:600]}")
                if len(lines) >= 60:
                    break
        if len(lines) >= 60:
            break
    (out / "channel-evidence.txt").write_text(
        "候选通道日志，不是UB使用证明；需核对实际建立的跨机通道。\n" +
        ("\n".join(lines) if lines else "没有匹配日志；保留plog及worker.log，不能据此判断未使用UB。"), encoding="utf-8")


def main():
    a = arguments()
    if a.dry_run:
        print(json.dumps(vars(a), default=str, ensure_ascii=False, indent=2))
        print("通信成功不等于同一UB域；本工具不加载模型/Pool，不认证MC2或全部16卡。")
        return 0
    if a._worker:
        return worker(a)
    label = "inventory" if a.inventory_only else f"node{a.node_rank}"
    out = (a.output or Path("tmp/ub-domain-"+time.strftime("%Y%m%d-%H%M%S")+f"-{label}")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    local = inventory(a, out)
    (out / "inventory.json").write_text(json.dumps(local, indent=2), encoding="utf-8")
    result = {"status": "INVENTORY_ONLY", "local": local, "tests": []}
    if not a.inventory_only:
        (out / "plog").mkdir()
        env = os.environ.copy()
        env["ASCEND_PROCESS_LOG_PATH"] = str(out / "plog")
        env.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "1")
        cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--_worker", "--output", str(out)]
        print(f"UB_PROBE_BEGIN node={a.node_rank} device={a.device} log={out / 'worker.log'}", flush=True)
        stop_error = None
        try:
            with (out / "worker.log").open("w") as log:
                child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = child.wait(timeout=a.timeout + 60)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    # 只终止本工具创建的worker进程组，不重置NPU、不操作已有服务。
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    stop_error = f"{type(exc).__name__}: worker stopped; see worker.log"
                    rc = 1
        except OSError as exc:
            stop_error, rc = f"worker launch failed: {exc}", 1
        path = out / "worker-result.json"
        if path.exists():
            result = json.loads(path.read_text())
        if rc:
            result.update(status="FAIL", exit_code=rc)
            if stop_error:
                result.update(error=stop_error, failed_phase="WORKER_WATCHDOG_OR_LAUNCH")
            elif not result.get("error"):
                result.update(error="worker exited before producing a result; see worker.log",
                              failed_phase="WORKER_EXIT")
        elif result["status"] != "HCCL_PASS_UB_UNCONFIRMED":
            result.update(status="FAIL", error="worker exited without successful result")
        peer = result.get("peer", {})
        if local["boot_id"] and peer.get("boot_id"):
            result["different_host_boot_ids"] = local["boot_id"] != peer["boot_id"]
        ids = (local["reported_pod_id"], peer.get("reported_pod_id"))
        result["same_reported_pod_id"] = ids[0] == ids[1] if all(ids) else None
        evidence(out)
    result.setdefault("local", local)
    result["ub_domain_confirmed"] = None  # 不凭EID前缀、HCCL成功或日志关键词做物理域认证。
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"STATUS={result['status']}", f"HOST={local['host']} NODE_RANK={a.node_rank} DEVICE={a.device}",
             f"DIFFERENT_HOST_BOOT_IDS={result.get('different_host_boot_ids')}",
             f"SAME_REPORTED_POD_ID={result.get('same_reported_pod_id')}", "UB_DOMAIN=UNCONFIRMED",
             "仅测试每机选中一张卡；HCCL成功不代表MC2/16卡可用，也不证明实际走UB。",
             "wall计时含Python提交及设备同步，非纯链路时延/带宽；请结合topology及实际通道日志。"]
    if result.get("different_host_boot_ids") is False:
        lines.append("WARNING: 两端boot_id相同，本次不能作为跨主机验证。")
    lines.extend(f"{t['op']} bytes={t['bytes']} correct={t['correct']} "
                 f"wall_p50_us={t['wall_p50_us']:.3f} wall_mean_us={t['wall_mean_us']:.3f}" for t in result["tests"])
    if result.get("error"):
        lines.append(f"FAILED_PHASE={result.get('failed_phase')}\n"+result["error"][-3000:])
    (out / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"UB_PROBE_REPORT {out}/summary.txt", flush=True)
    return 1 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
