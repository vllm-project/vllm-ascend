#!/usr/bin/env python3
"""无序TopK的纯union微基准：构建、运行、CSV及中文表格汇总。"""
import argparse
import csv
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = {
    "std_rows_pairwise": "每路 std::sort＋两两归并",
    "std_rows_fourway": "每路 std::sort＋四路归并",
    "vq_rows_pairwise": "每路 VQSort＋两两归并",
    "std_flat_union": "合并 std::sort＋去重",
    "vq_flat_union": "合并 VQSort＋去重",
    "radix2_union": "两轮 radix＋去重",
    "radix3_union": "三轮 radix＋去重",
    "bitmap_union": "单张 bitmap＋枚举",
}


def command(args):
    print("$ " + shlex.join(map(str, args)), flush=True)


def number(text):
    text = text.strip().lower()
    return int(text[:-1]) * {"k": 1024, "m": 1024**2}[text[-1]] if text[-1:] in ("k", "m") else int(text)


def cpu_list(spec, workers):
    if spec == "none":
        return []
    if not hasattr(os, "sched_getaffinity"):
        if spec != "auto":
            raise ValueError("非Linux平台请使用 --cpus auto 或 none；不会执行绑核")
        return []
    allowed = set(os.sched_getaffinity(0))
    if spec == "auto":
        # 每个物理核选一个允许的逻辑CPU；这不是NUMA最优放置策略。
        selected, seen = [], set()
        for cpu in sorted(allowed):
            base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            package = (base / "physical_package_id").read_text().strip()
            core = (base / "core_id").read_text().strip()
            die = (base / "die_id").read_text().strip() if (base / "die_id").exists() else "0"
            key = (package, die, core)
            if key not in seen:
                selected.append(cpu)
                seen.add(key)
        selected = selected[:workers]
    else:
        selected = []
        for part in spec.split(","):
            span, _, stride = part.partition(":")
            if "-" in span:
                lo, hi = map(int, span.split("-", 1))
                selected.extend(range(lo, hi + 1, int(stride or "1")))
            else:
                selected.append(int(span))
    if len(selected) != workers or len(set(selected)) != workers:
        raise ValueError(f"需要恰好{workers}个不同CPU，实际选择{selected}；可显式使用 --cpus none")
    if not set(selected) <= allowed:
        raise ValueError("选中的CPU不在当前进程允许的affinity集合中")
    return selected


def show_table(rows, workers, unions, capacities, metric):
    for union in unions:
        print(f"\nBS32 / MTP3=4 query / Top2048 / union={union} / workers={workers}")
        print(f"整批{metric}，单位μs；括号是32 worker理想线性值，不是服务器实测预测。")
        print("| 算法 | " + " | ".join(f"{c // 1024}K范围" if c < 1024**2 else f"{c // 1024**2}M范围" for c in capacities) + " |")
        print("|---|" + "---:|" * len(capacities))
        for alg, label in LABELS.items():
            cells = []
            for capacity in capacities:
                row = next(r for r in rows if int(r["capacity"]) == capacity and int(r["union"]) == union and r["algorithm"] == alg)
                value = float(row[f"batch_{metric}_us"])
                ideal = value * workers / 32
                cells.append(f"{value:.1f}（÷{32 / workers:g}≈{ideal:.1f}）" if workers < 32 else f"{value:.1f}（32 worker实测）")
            print("| " + label + " | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=32)
    parser.add_argument("--cpus", default="auto", help="auto每物理核选一个；none不绑核；或4-66:2/逗号列表")
    parser.add_argument("--cache", choices=("cold", "warm"), default="cold")
    parser.add_argument("--evict-mib", type=int, default=1024, help="cold每轮全体worker合计扫描的MiB，不是每线程容量")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--capacities", default="128k,512k,2m")
    parser.add_argument("--unions", default="3072", help="可使用2500,3072,4000")
    parser.add_argument("--simd", choices=("auto", "neon"), default="auto")
    parser.add_argument("--metric", choices=("p50", "p95"), default="p50")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--build-dir", type=Path, default=ROOT / "tmp/sort-union/build")
    parser.add_argument("--highway-source", type=Path, help="离线源码目录；建议固定到README中的commit")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--csv", type=Path, help="默认写入仓库tmp/sort-union下的带时间戳CSV")
    args = parser.parse_args()
    capacities = [number(x) for x in args.capacities.split(",")]
    unions = [int(x) for x in args.unions.split(",")]
    if not capacities or any(c not in (131072, 524288, 2097152) for c in capacities) or len(set(capacities)) != len(capacities):
        parser.error("capacities支持128k/512k/2m，不可重复")
    if not unions or any(u < 2048 or u > 8192 for u in unions) or len(set(unions)) != len(unions):
        parser.error("union必须在2048至8192之间且不可重复")
    if args.warmup < 0 or args.iterations < 1 or args.jobs < 1 or args.evict_mib < 1:
        parser.error("warmup须非负，iterations/jobs/evict-mib须为正数")
    try:
        cpus = cpu_list(args.cpus, args.workers)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    build = args.build_dir.resolve()
    if not args.no_build:
        configure = ["cmake", "-S", str(HERE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"]
        if args.highway_source:
            configure.append(f"-DSORT_UNION_HIGHWAY_SOURCE_DIR={args.highway_source.resolve()}")
        command(configure)
        subprocess.run(configure, check=True)
        compile_cmd = ["cmake", "--build", str(build), "--target", "sort_union_bench", "-j", str(args.jobs)]
        command(compile_cmd)
        subprocess.run(compile_cmd, check=True)
    evict = args.evict_mib if args.cache == "cold" else 0
    print(f"\nINPUT unsorted, BS32×4×2048 INT32=1MiB/批；16批合成输入轮换；cpus={cpus or '未绑定'}")
    print(f"CACHE={args.cache}, 全体evict={evict}MiB/轮；缓存扰动不计入算法时间，输入读取/算法所需复制计入。")
    if evict:
        print("cold是近似缓存驱逐，不是仅TopK冷缓存保证；请按目标CPU的共享缓存大小调整evict-mib。")
    native = [str(build / "sort_union_bench"), str(args.workers), str(args.warmup), str(args.iterations), str(evict),
              ",".join(map(str, cpus)), ",".join(map(str, capacities)), ",".join(map(str, unions)), args.simd]
    command(native)
    output = args.csv or ROOT / "tmp/sort-union" / f"results-{time.time_ns()}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with output.open("w", newline="") as result:
        proc = subprocess.Popen(native, stdout=subprocess.PIPE, text=True)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                result.write(line)
                result.flush()
                rows.append(line)
            code = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if code:
        raise RuntimeError(f"测试失败，exit={code}；部分结果保留在{output}")
    parsed = list(csv.DictReader(rows))
    if len(parsed) != len(capacities) * len(unions) * len(LABELS) or any(r["correct"] != "1" for r in parsed):
        raise RuntimeError("结果不完整或正确性检查失败")
    print("HIGHWAY target=" + ",".join(sorted({r["highway_target"] for r in parsed})))
    show_table(parsed, args.workers, unions, capacities, args.metric)
    print(f"\nSORT_UNION_OK cases={len(parsed)} CSV={output}")
    if args.workers != 32:
        print("括号值=实测×workers/32；未计入跨机器单核差异、额外调度或带宽竞争。")


if __name__ == "__main__":
    main()
