#!/usr/bin/env python3
"""采样运行中真实 Pool 的 DU 线程；不启动重放程序，不采网络 Poll 线程。"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


def select_workers(text, live_tids, wanted=None):
    workers = {}
    for line in text.splitlines():
        if "CPU_PLACEMENT role=du " not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        tid, worker = int(fields["tid"]), int(fields["worker"])
        if tid in live_tids:
            workers[worker] = tid
    selected = sorted(workers) if wanted is None else wanted
    if not selected or any(w not in workers for w in selected):
        raise ValueError("找不到所选 worker 的活跃 TID；确认已建链且使用当前 Pool 日志")
    if len(set(selected)) != len(selected):
        raise ValueError("worker 列表重复")
    return {w: workers[w] for w in selected}


def run(cmd, output=None):
    command = shlex.join([str(x) for x in cmd])
    print("REPRODUCE_COMMAND: "+command+(f" > {shlex.quote(str(output))}" if output else ""), flush=True)
    if output:
        with output.open("w") as f:
            subprocess.run(cmd, stdout=f, check=True)
    else:
        subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, help="当前 urma_mock_pool PID")
    parser.add_argument("--pool-log", type=Path, help="含 CPU_PLACEMENT 的当前 Pool 日志")
    parser.add_argument("--workers", help="worker 编号，如 0,15,16,31；默认全部 DU worker")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--frequency", type=int, default=999)
    parser.add_argument("--event", default="cycles:u")
    parser.add_argument("--perf", default="perf")
    parser.add_argument("--output", type=Path, default=Path("pool_du_perf"))
    parser.add_argument("--symbol", help="仅 annotate 指定完整符号；可先从 report.txt 查找")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/"target.json"
    data = args.output/"perf.data"
    if not args.report_only:
        if args.pid is None or args.pid<=0 or not args.pool_log or args.seconds<=0 or args.frequency<=0:
            parser.error("采样需要 --pid、--pool-log，seconds/frequency 必须为正")
        if data.exists() or manifest.exists():
            parser.error("输出目录已有采样；换目录或使用 --report-only")
        process = Path("/proc")/str(args.pid)
        if process.joinpath("comm").read_text().strip() != "urma_mock_pool":
            parser.error("PID 不是 urma_mock_pool")
        live = {int(p.name) for p in process.joinpath("task").iterdir()}
        wanted = [int(w) for w in args.workers.split(",")] if args.workers else None
        selected = select_workers(args.pool_log.read_text(), live, wanted)
        target = dict(pid=args.pid, workers=selected, binary=str(process.joinpath("exe").resolve()),
                      event=args.event, frequency=args.frequency)
        manifest.write_text(json.dumps(target, ensure_ascii=False, indent=2)+"\n")
        tids = ",".join(str(t) for t in selected.values())
        print(f"POOL_DU_PERF_TARGET pid={args.pid} workers={selected}", flush=True)
        print("开始采样；请在另一终端运行/继续客户端 workload，避免只录到空闲忙轮询。", flush=True)
        run([args.perf, "record", "-o", str(data), "-t", tids, "-e", args.event,
             "-F", str(args.frequency), "--sample-cpu", "--call-graph", "fp",
             "--", "sleep", str(args.seconds)])
    else:
        target = json.loads(manifest.read_text())
    tids = ",".join(str(t) for t in target["workers"].values())
    report = [args.perf, "report", "-i", str(data), "--stdio", "--tid", tids,
              "--no-children", "--show-nr-samples", "--percentage", "relative"]
    run(report+["--sort", "pid,dso,symbol"], args.output/"report.txt")
    run(report+["--sort", "pid,dso,srcline,symbol"], args.output/"source_report.txt")
    annotate = [args.perf, "annotate", "-i", str(data), "--stdio", "--source",
                "--percent-type", "local-period", "--dsos", "urma_mock_pool"]
    if args.symbol:
        annotate += ["--symbol", args.symbol]
    run(annotate, args.output/"annotate.txt")
    print(f"POOL_DU_PERF_OK output={args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        print(f"POOL_DU_PERF_ERROR: {e}", file=sys.stderr)
        sys.exit(1)
