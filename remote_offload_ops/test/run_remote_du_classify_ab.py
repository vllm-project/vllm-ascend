"""DU A/B：真实连续状态，支持 W1 和 C2/W32；layout suite 同时比较 Commit 成本。"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import shlex
import subprocess


def percentile(values, p):
    values = sorted(values)
    return values[int((len(values) - 1) * p)]


def group_metrics(rows):
    groups, steps = defaultdict(list), {}
    for row in rows:
        groups[tuple(row[k] for k in ("trial", "step", "layer", "group"))].append(row)
        steps[(row["trial"], row["step"])] = float(row["step_wall_us"])
    maxima = {key: max(float(r["classify_us"]) for r in group) for key, group in groups.items()}
    values = {
        "group_classify_max": list(maxima.values()),
        "group_prepare_max": [max(float(r["prepare_us"]) for r in group) for group in groups.values()],
        "group_wall": [float(group[0]["group_wall_us"]) for group in groups.values()],
        "step_wall": list(steps.values()),
    }
    for field in ("allocate", "commit"):
        if f"{field}_us" in rows[0]:
            values[f"group_{field}_max"] = [max(float(r[f"{field}_us"]) for r in group)
                                             for group in groups.values()]
    for g in sorted({key[-1] for key in groups}):
        values[f"g{g}_classify_max"] = [value for key, value in maxima.items() if key[-1] == g]
    metrics = {f"{field}_{label}_us": round(percentile(data, p), 3)
               for field, data in values.items() for p, label in ((0.5, "p50"), (0.95, "p95"))}
    return metrics, maxima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--binary", default=str(Path(__file__).with_name("remote_du_replay")))
    affinity = parser.add_mutually_exclusive_group()
    affinity.add_argument("--worker-cpu", type=int, default=-1, help="W1 绑核简写")
    affinity.add_argument("--cpus", default="", help="按 worker 顺序排列的 CPU ID，逗号分隔")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--concurrency", type=int, choices=(1, 2), default=1)
    parser.add_argument("--suite", choices=("full", "finalists", "registers", "layout", "validation", "sentinel"), default="full",
                        help="sentinel 比较最终归并/residency 边界；validation 比较逐 token 校验；layout 比较 resident 标记及 SoA；registers 比较局部状态和 head 保留")
    parser.add_argument("--commit-detail", action="store_true", help="额外拆分 Commit；全部 case 同时启用，计时本身有开销")
    parser.add_argument("--classify-detail", action="store_true", help="拆分 marks 清零、MergePair 和 residency 匹配；默认关闭")
    parser.add_argument("--main-cpu", type=int, default=-1)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--prefetch-distance", type=int, default=32)
    parser.add_argument("--output", help="默认按 concurrency/workers 命名")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 * args.concurrency:
        parser.error("workers 必须在 1..16*concurrency 之间")
    if args.worker_cpu >= 0 and args.workers != 1:
        parser.error("多 worker 请使用 --cpus")
    cpus = args.cpus or (str(args.worker_cpu) if args.worker_cpu >= 0 else "")
    if cpus and len(cpus.split(",")) != args.workers:
        parser.error("--cpus 数量必须等于 --workers")
    if args.main_cpu >= 0 and not cpus:
        parser.error("指定 --main-cpu 时必须同时指定 --cpus 或 --worker-cpu，防止继承单核掩码")
    target = Path(args.output or ("classify_ab_w1" if args.workers == args.concurrency == 1
                                 else f"classify_ab_c{args.concurrency}_w{args.workers}"))
    target.mkdir(parents=True, exist_ok=True)
    cases = [(f"{a}_{p}", a, p) for a in ("baseline", "unrolled", "pairwise")
             for p in ("none", "residency", "marks")]
    if args.suite == "finalists":
        cases = [case for case in cases if case[0] in ("baseline_none", "pairwise_none", "pairwise_marks")]
    elif args.suite == "registers":
        cases = [(f"{a}_marks", a, "marks") for a in ("pairwise", "pairwise_local", "pairwise_heads")]
    elif args.suite == "layout":
        cases = [("pairwise_marks", "pairwise", "marks"), ("pairwise_none", "pairwise", "none")]
        cases += [(f"{a}_{p}", a, p) for a in ("pairwise_rank", "pairwise_soa") for p in ("none", "marks")]
    elif args.suite == "validation":
        cases = [(f"{a}_{p}", a, p) for p in ("none", "marks") for a in ("pairwise", "pairwise_unchecked")]
    elif args.suite == "sentinel":
        cases = [(f"{a}_{p}", a, p) for p in ("none", "marks")
                 for a in ("pairwise_unchecked", "pairwise_merge_sentinel", "pairwise_sentinel")]
    reference_case, reference_algorithm, reference_prefetch = cases[0]
    cases.append((f"{reference_algorithm}_repeat", reference_algorithm, reference_prefetch))
    results, summaries, baseline = [], [], {}
    baseline_groups = {}
    key_fields = ("trial", "step", "layer", "group", "request")
    for name, algorithm, prefetch in cases:
        output = target / f"{name}.csv"
        cmd = [args.binary, "--capture", args.capture, "--workers", str(args.workers),
               "--concurrency", str(args.concurrency),
               "--requests", str(args.requests), "--layers", str(args.layers),
               "--warmup-steps", str(args.warmup_steps), "--trials", str(args.trials),
               "--classify-algorithm", algorithm, "--classify-prefetch", prefetch,
               "--prefetch-distance", str(args.prefetch_distance), "--csv", str(output),
               "--main-cpu", str(args.main_cpu)]
        if cpus:
            cmd += ["--cpus", cpus]
        if args.commit_detail:
            cmd += ["--commit-detail"]
        if args.classify_detail:
            cmd += ["--classify-detail"]
        print("REPRODUCE_COMMAND: " + shlex.join(cmd), flush=True)
        run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (target / f"{name}.log").write_text(run.stdout)
        print(run.stdout, end="", flush=True)
        result = dict(case=name, algorithm=algorithm, prefetch=prefetch,
                      reference_case=reference_case,
                      commit_detail=int(args.commit_detail),
                      classify_detail=int(args.classify_detail),
                      prefetch_distance=args.prefetch_distance, workers=args.workers, concurrency=args.concurrency,
                      status="ok" if run.returncode == 0 else "failed")
        if run.returncode == 0:
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            current = {tuple(r[k] for k in key_fields): float(r["classify_us"]) for r in rows}
            metrics, current_groups = group_metrics(rows)
            result.update(metrics)
            if name == reference_case:
                baseline = current
                baseline_groups = current_groups
            fields = ["classify", "allocate", "prepare", "commit"]
            if args.commit_detail:
                fields += ["compact_merge", "owners_update", "finalize"]
            if args.classify_detail:
                fields += ["marks_clear", "merge01", "merge23", "merge_pairs", "resident_match",
                           "classify_parts", "classify_residual"]
            for field in fields:
                values = [float(r[f"{field}_us"]) for r in rows]
                for p, label in ((0.5, "p50"), (0.95, "p95"), (1, "max")):
                    result[f"{field}_{label}_us"] = round(percentile(values, p), 3)
            if args.classify_detail:
                total = sum(float(r["classify_us"]) for r in rows)
                for field in ("marks_clear", "merge_pairs", "resident_match"):
                    result[f"{field}_share_pct"] = round(100 * sum(float(r[f"{field}_us"]) for r in rows) / total, 3) if total else 0
            if current.keys() == baseline.keys():
                delta = [current[k] - baseline[k] for k in current]
                result["paired_classify_delta_p50_us"] = round(percentile(delta, 0.5), 3)
                result["paired_classify_delta_p95_us"] = round(percentile(delta, 0.95), 3)
                result["paired_classify_speedup_p50"] = round(
                    percentile([baseline[k] / current[k] for k in current], 0.5), 4)
            if current_groups.keys() == baseline_groups.keys():
                delta = [current_groups[k] - baseline_groups[k] for k in current_groups]
                for p, label in ((0.5, "p50"), (0.95, "p95")):
                    result[f"paired_group_classify_max_delta_{label}_us"] = round(percentile(delta, p), 3)
        summary = "CLASSIFY_AB_RESULT " + " ".join(f"{k}={v}" for k, v in result.items())
        print(summary, flush=True)
        summaries.append(summary)
        results.append(result)
    with (target / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    print("\nCLASSIFY_AB_PERFORMANCE_SUMMARY", flush=True)
    print("\n".join(summaries))
    return int(any(r["status"] != "ok" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
