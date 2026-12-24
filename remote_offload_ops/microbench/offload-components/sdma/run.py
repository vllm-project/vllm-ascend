# SPDX-License-Identifier: Apache-2.0
"""运行 Host SDMA H2D 原子基准，校验逐轮数据并生成性能报告。"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[3]
TOKEN_BYTES = 656
BATCHES = (1, 4, 8, 16, 24, 32)
REPLIES = ("ready_write", "serial", "pipeline")
MODES = ("h2d", "gather", *REPLIES)
# 每行依次指定 BS、每请求 Miss、主 Worker 数、分段 KiB、测试模式。
MATRICES = {
    "smoke": ([16], [400], [7], [512], MODES),
    "basic": (BATCHES, [100, 400, 1000], [7], [512], MODES),
    "full": (BATCHES, [100, 200, 300, 400, 500, 1000], [7], [512, 1024, 2048, 4096], REPLIES),
    "workers": ([16], [400], [1, 2, 4, 7, 8, 16], [512], ("gather", "serial", "pipeline")),
}


class Case(NamedTuple):
    bs: int
    misses: int
    workers: int
    chunk_kib: int
    mode: str

    @property
    def payload(self):
        return self.bs * self.misses * TOKEN_BYTES


def cpu_list(value):
    cpus = [int(cpu) for cpu in value.split(",")]
    if min(cpus) < 0 or len(set(cpus)) != len(cpus):
        raise argparse.ArgumentTypeError("CPU 编号必须非负且不重复")
    return cpus


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "tmp/sdma-build/sdma_bench")
    parser.add_argument("--output", type=Path, help="新的结果目录，正式运行时必填")
    parser.add_argument("--baseline", type=Path, default=ROOT / "prof/c6a-c6b-c7-new/c7-matrix.md")
    parser.add_argument("--sweep", action="store_true", help="同一 BS 和线程配置下批量运行回包用例")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令，不访问设备或创建目录")
    parser.add_argument("--matrix", choices=MATRICES, default="smoke")
    parser.add_argument("--mode", nargs="+", choices=MODES)
    for name in ("bs", "misses", "workers", "chunk-kib"):
        parser.add_argument("--" + name, type=int, nargs="+")
    parser.add_argument("--cpus", type=cpu_list, default=[], help="逗号分隔的主 Worker 核号")
    parser.add_argument("--sibling-cpus", type=cpu_list, default=[], help="与主 Worker 一一配对的 Helper 核号")
    parser.add_argument("--runtime-cpu", type=int, help="初始化 ACL 和设备时使用的逻辑 CPU")
    parser.add_argument("--submit-cpu", type=int, help="设备初始化后提交 H2D 的逻辑 CPU")
    parser.add_argument("--source-capacity", type=int, default=131072)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=300, help="单用例超时秒数，含初始化和校验")
    args = parser.parse_args()
    if not args.dry_run and (not args.output or args.output.exists() or not args.binary.is_file()):
        parser.error("请提供可用的 --binary 和尚不存在的 --output 目录")
    if min(args.device, args.warmup) < 0 or min(args.iterations, args.timeout) < 1:
        parser.error("设备号和预热轮数须非负，正式轮数和超时须为正")
    if not 8192 <= args.source_capacity <= 262144 or args.source_capacity % 128:
        parser.error("源容量须在 8192 到 262144 之间且为 128 的倍数")
    if len(args.cpus) != len(args.sibling_cpus) or set(args.cpus) & set(args.sibling_cpus):
        parser.error("请提供等长、互不重叠的主核和兄弟核列表")
    cases = build_cases(args, parser)
    if args.runtime_cpu is not None or args.submit_cpu is not None:
        pair = (args.runtime_cpu, args.submit_cpu)
        if None in pair or min(pair) < 0 or pair[0] == pair[1]:
            parser.error("--runtime-cpu 和 --submit-cpu 需同时指定两个不同的非负核号")
        for case in cases:
            if case.workers and not args.cpus:
                parser.error("分开绑核时需显式指定 Gather 的 --cpus 和 --sibling-cpus")
            if set(pair).intersection(args.cpus[:case.workers] + args.sibling_cpus[:case.workers]):
                parser.error("初始化和提交线程不能与 Gather 线程使用同一逻辑 CPU")
    if args.sweep and any(case.mode not in REPLIES for case in cases):
        parser.error("--sweep 仅适用于 ready_write、serial、pipeline")
    return args, cases


def build_cases(args, parser):
    """用命令行指定的维度覆盖预设矩阵，并按首次出现顺序去重。"""
    batches, misses, workers, chunks, modes = MATRICES[args.matrix]
    cases = {}
    for bs, miss, mode in itertools.product(args.bs or batches, args.misses or misses, args.mode or modes):
        if not 1 <= bs <= 32 or not 0 <= miss <= 2048:
            parser.error("需要 BS 1..32，每请求 Miss 0..2048")
        if mode == "h2d" and not miss:
            parser.error("零 Miss 没有连续 Payload，请显式选择 gather 或回包模式")
        # 无关维度用 0 占位，避免扫描分段或线程数时重复运行相同的基线。
        counts = (args.workers or workers) if mode != "h2d" else [0]
        segmented = mode in REPLIES
        sizes = (args.chunk_kib or chunks) if segmented else [0]
        for count, size in itertools.product(counts, sizes):
            if mode != "h2d" and not 1 <= count <= (16 if bs <= 16 else 32):
                parser.error("每组最多 16 个主 Worker")
            if args.cpus and len(args.cpus) < count:
                parser.error("绑核列表长度不足以覆盖最大 Worker 数")
            if segmented and size != 512 and (size % 1024 or not 1024 <= size <= 65536):
                parser.error("分段支持 512 KiB 或 1..64 整数 MiB")
            cases[Case(bs, miss, count, size, mode)] = None
    return list(cases)


def command(args, case):
    cmd = [str(args.binary.resolve()), "--mode", case.mode, "--device", str(args.device),
           "--warmup", str(args.warmup), "--iterations", str(args.iterations), "--samples", "1"]
    if args.submit_cpu is not None:
        cmd += ["--runtime-cpu", str(args.runtime_cpu), "--submit-cpu", str(args.submit_cpu)]
    if case.mode == "h2d":
        return cmd + ["--bytes", str(case.payload)]
    cmd += ["--bs", str(case.bs), "--workers", str(case.workers), "--source-capacity", str(args.source_capacity)]
    if case.mode != "sweep":
        cmd += ["--misses", str(case.misses)]
    if case.chunk_kib:
        cmd += ["--chunk-kib", str(case.chunk_kib)]
    if args.cpus:
        for option, cpus in [("--cpus", args.cpus), ("--sibling-cpus", args.sibling_cpus)]:
            cmd += [option, ",".join(map(str, cpus[:case.workers]))]
    return cmd


def batches(args, cases):
    """默认逐项隔离。显式启用 sweep 时，仅同一 BS 和线程配置的回包共享只读资源。"""
    if not args.sweep:
        for case in cases:
            yield [case], command(args, case), None
        return
    groups = {}
    for case in cases:
        groups.setdefault((case.bs, case.workers), []).append(case)
    for group in groups.values():
        group.sort(key=lambda c: (c.misses, c.chunk_kib, REPLIES.index(c.mode)))
        cmd = command(args, group[0]._replace(mode="sweep", chunk_kib=0))
        data = "".join(f"{c.mode} {c.misses} {c.chunk_kib}\n" for c in group)
        yield group, cmd, data


def parse_batch(stdout, args, cases):
    """原生程序在一项校验完成后输出汇总行。按汇总行切分，逐项核对参数和样本。"""
    results = []
    block = []
    for line in stdout.splitlines():
        if line.startswith("sample="):
            block.append(line)
        elif line.startswith("mode="):
            if len(results) >= len(cases):
                raise ValueError("多余的用例汇总")
            block.append(line)
            results.append(parse_result("\n".join(block), args, cases[len(results)]))
            block.clear()
    if block or len(results) != len(cases):
        raise ValueError(f"用例输出不完整，收到 {len(results)}/{len(cases)} 项")
    return results


def write_c7(output, results):
    """沿用历史文件的键、十进制有效带宽和六位有效数字。每次运行只有一个独立 repeat。"""
    lines = []
    for case, row in results.items():
        if (case.mode not in REPLIES or case.workers != 7 or int(row["source_capacity"]) != 131072
                or not case.misses):
            continue
        key = f"b{case.bs}_m{case.misses}"
        name = f"c7_{key}_pipeline_{key}_k{case.chunk_kib * 1024}_{case.mode}"
        lines.append(f"C7 {name} effective_GBps mean={row['effective_GBps']:.6g} repeat_std= repeats=1/1 status=ok")
    if lines:
        (output / "c7-matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_baseline(path):
    """历史文件只有有效带宽，保留成功项，耗时在匹配后按 Payload 换算。"""
    speeds = {}
    if not path.is_file():
        return speeds
    pattern = re.compile(r"pipeline_b(\d+)_m(\d+)_k(\d+)_(ready_write|serial|pipeline) effective_GBps mean=(\S+)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if not match or "status=ok" not in line.split():
            continue
        bs, miss, size, mode, speed = match.groups()
        try:
            speed = float(speed)
        except ValueError:
            continue
        if int(size) % 1024 or not math.isfinite(speed) or speed <= 0:
            continue
        key = Case(int(bs), int(miss), 7, int(size) // 1024, mode)
        if key in speeds:
            raise ValueError(f"历史对照重复 {key}")
        speeds[key] = speed
    return speeds


def probe(*cmd):
    """环境采集失败时保留原因，精简容器缺少诊断工具也可运行。"""
    try:
        return subprocess.check_output(cmd, cwd=ROOT, timeout=10, stderr=subprocess.STDOUT,
                                       text=True, errors="replace").strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable ({error})"


def environment(args, baseline):
    cann = os.getenv("ASCEND_HOME_PATH")
    info = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "cwd": os.getcwd(),
        "binary": str(args.binary.resolve()), "sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "revision": probe("git", "rev-parse", "HEAD"), "changes": probe("git", "status", "--short"),
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu": probe("lscpu"), "numa": probe("lscpu", "-e=CPU,NODE,SOCKET,CORE,ONLINE"),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "npu": probe("npu-smi", "info"), "driver": probe("cat", "/usr/local/Ascend/driver/version.info"),
        "cann_home": cann, "cann_version": "unavailable", "device": args.device, "seed": 41,
        "visible_devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES"), "tmpdir": os.getenv("TMPDIR"),
        "baseline": str(args.baseline.resolve()), "baseline_cases": len(baseline),
    }
    if cann:
        home = Path(cann).resolve()
        info["cann_path"] = str(home)
        for file in [home / "version.cfg", home / "version.info", *home.glob("*/ascend_toolkit_install.info")]:
            if file.is_file():
                info["cann_version"] = probe("cat", str(file))
                break
    return info


def parse_result(stdout, args, case):
    """一轮丢失或最终校验失败时整组作废，防止把部分输出误当成有效结果。"""
    samples = []
    summaries = []
    for line in stdout.splitlines():
        if line.startswith(("sample=", "mode=")):
            fields = dict(item.split("=", 1) for item in line.split())
            (samples if "sample" in fields else summaries).append(fields)
    if len(summaries) != 1 or len(samples) != args.iterations:
        raise ValueError(f"收到 {len(summaries)} 条汇总和 {len(samples)}/{args.iterations} 条样本")
    result = summaries[0]
    expected = dict(mode=case.mode, device=args.device, bytes=case.payload, warmup=args.warmup,
                    iterations=args.iterations, verified=1)
    if case.workers:
        expected.update(bs=case.bs, misses=case.misses, workers=case.workers,
                        helpers=case.workers, source_capacity=args.source_capacity)
    if case.chunk_kib:
        expected["chunk_kib"] = case.chunk_kib
        transferred = case.payload + int(result["metadata_bytes"]) + int(result["completion_bytes"])
        expected["h2d_bytes"] = transferred
    for key, value in expected.items():
        if result.get(key) != str(value):
            raise ValueError(f"{key} 预期 {value}，实际 {result.get(key)}")
    if int(result["buffer_bytes"]) < case.payload:
        raise ValueError("Buffer 小于 Payload")

    required = {"sample", "elapsed_us"}
    if case.mode == "gather":
        required.add("worker_us")
    elif case.mode in REPLIES:
        required.update(("first_post_us", "first_submit_us", "last_gather_observed_us", "early_submit"))
    for index, row in enumerate(samples):
        if row.keys() != required:
            raise ValueError(f"第 {index} 轮字段不匹配 {row.keys() ^ required}")
        if int(row["sample"]) != index or any(not math.isfinite(float(x)) or float(x) < 0 for x in row.values()):
            raise ValueError(f"第 {index} 轮序号或计时无效")
        if float(row["elapsed_us"]) <= 0:
            raise ValueError(f"第 {index} 轮耗时为零")
    return result, samples


def summarize(case, result, samples, baseline):
    times = sorted(float(row["elapsed_us"]) for row in samples)
    mean = statistics.mean(times)
    # 最近秩法。分位数取实际样本，不在两个尾延迟之间插值。
    percentiles = {f"p{p}_us": times[math.ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)}
    reference = {"h2d": "mean_us", "gather": "frozen_to_ready_mean_us"}.get(case.mode, "total_mean_us")
    if not math.isclose(mean, float(result[reference]), abs_tol=0.000501):
        raise ValueError("逐轮均值与基准汇总不一致")
    speed = case.payload / mean / 1000
    input_kind = "contiguous" if case.mode == "h2d" else "frozen"
    row = dict(case._asdict(), input=input_kind,
               transport="shared_sdma" if case.mode != "gather" else "none", samples=len(times),
               payload_bytes=case.payload, mean_us=mean, effective_GBps=speed, **percentiles)
    for name in NATIVE_FIELDS:
        if name in result:
            row[name] = result[name]
    if case.mode == "h2d":
        row["h2d_bytes"] = case.payload
    if case in baseline:
        historical = baseline[case]
        estimated = case.payload / historical / 1000
        row.update(urma_GBps=historical, urma_estimated_us=estimated,
                   delta_us=mean - estimated, bandwidth_gain_pct=(speed / historical - 1) * 100)
    return row


SAMPLE_FIELDS = "sample elapsed_us worker_us first_post_us first_submit_us last_gather_observed_us early_submit".split()
NATIVE_FIELDS = ("device warmup helpers groups affinity source_capacity chunk_tokens segments buffer_bytes "
                 "metadata_bytes completion_bytes h2d_bytes gather_mean_us h2d_mean_us early_submit_iterations verified").split()
SUMMARY_FIELDS = [*Case._fields, "input", "transport", "samples", "payload_bytes", *NATIVE_FIELDS,
                  "mean_us", "p50_us", "p95_us", "p99_us", "effective_GBps", "pipeline_gain_pct",
                  "urma_GBps", "urma_estimated_us", "delta_us", "bandwidth_gain_pct", "command"]


def write_csv(path, columns, rows, mode="w"):
    header = mode == "w" or not path.exists()
    with path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_report(output, results, failures, baseline):
    """只配对本次运行中其他参数完全相同的串行与流水结果，与参数输入顺序无关。"""
    lines = ["# Host SDMA H2D 性能测试", "",
             f"校验通过 {len(results)} 项，失败 {failures} 项，载入历史对照 {len(baseline)} 项。",
             "仅同口径的原子回包项匹配 URMA 历史数据。历史时延由有效带宽换算，"
             "差值为本次减历史，负数代表本次更快。空白表示未匹配或不适用。", "",
             "|BS|Miss|Worker|KiB|模式|样本|均值 μs|P95 μs|GB/s|流水收益 %|历史 μs|差值 μs|带宽变化 %|",
             "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for case, row in results.items():
        serial = results.get(case._replace(mode="serial"))
        if case.mode == "pipeline" and serial:
            row["pipeline_gain_pct"] = (1 - row["mean_us"] / serial["mean_us"]) * 100
        metrics = ["mean_us", "p95_us", "effective_GBps", "pipeline_gain_pct", "urma_estimated_us",
                   "delta_us", "bandwidth_gain_pct"]
        cells = [str(case.bs), str(case.misses), str(case.workers or ""), str(case.chunk_kib or ""),
                 case.mode, str(row["samples"])]
        cells.extend(f"{row[key]:.3f}" if key in row else "" for key in metrics)
        lines.append("|" + "|".join(cells) + "|")
    write_c7(output, results)
    write_csv(output / "summary.csv", SUMMARY_FIELDS, results.values())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args, cases = parse_args()
    jobs = list(batches(args, cases))
    if args.dry_run:
        for _, cmd, data in jobs:
            print(shlex.join(cmd) + (" <<'CASES'\n" + data + "CASES" if data else ""))
        return 0

    baseline = read_baseline(args.baseline) if args.source_capacity == 131072 else {}
    if not baseline:
        print("历史对照缺失或源容量不同，跳过历史比较", file=sys.stderr)
    output = args.output
    output.mkdir(parents=True)
    metadata = json.dumps(environment(args, baseline), ensure_ascii=False, indent=2)
    (output / "environment.json").write_text(metadata + "\n", encoding="utf-8")
    raw = output / "samples.csv"
    failed = output / "failures.csv"
    raw_fields = [*Case._fields, *SAMPLE_FIELDS]
    failure_fields = [*Case._fields, "reason", "command"]
    write_csv(raw, raw_fields, [])
    write_csv(failed, failure_fields, [])
    results = {}
    failures = 0
    for index, (group, cmd, data) in enumerate(jobs, 1):
        invocation = shlex.join(cmd)
        if data:
            filename = f"cases-{index}.txt"
            (output / filename).write_text(data, encoding="utf-8")
            invocation += " < " + shlex.quote(str(output / filename))
        print(f"[{index}/{len(jobs)}] {invocation}", flush=True)
        try:
            process = subprocess.run(cmd, input=data, capture_output=True, text=True, errors="replace", timeout=args.timeout)
            if process.returncode or "failed during cleanup" in process.stderr:
                # Worker 拓扑日志很长，优先保留基准程序给出的错误原因。
                lines = (process.stderr or process.stdout).strip().splitlines()
                errors = [line for line in lines if line.startswith("sdma_bench:") or "failed during cleanup" in line]
                message = " ".join(errors or lines[-2:])[-1500:]
                raise ValueError(f"exit={process.returncode} {message}")
            parsed = parse_batch(process.stdout, args, group)
            rows = [summarize(case, result, samples, baseline)
                    for case, (result, samples) in zip(group, parsed)]
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as error:
            failures += len(group)
            print(f"失败 {error}", file=sys.stderr)
            write_csv(failed, failure_fields, (dict(c._asdict(), reason=str(error), command=invocation)
                                              for c in group), "a")
            continue

        # 保留实际 CPU 落点，便于区分指定绑核与操作系统调度的结果。
        with (output / "placement.log").open("a", encoding="utf-8") as log:
            log.write(invocation + "\n")
            for line in (process.stdout + "\n" + process.stderr).splitlines():
                if line.startswith("CPU_PLACEMENT "):
                    log.write(line + "\n")
        for case, row, (_, samples) in zip(group, rows, parsed):
            write_csv(raw, raw_fields, (dict(case._asdict(), **sample) for sample in samples), "a")
            results[case] = dict(row, command=invocation)
    write_report(output, results, failures, baseline)
    print(f"通过 {len(results)}，失败 {failures}，报告见 {output / 'report.md'}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
