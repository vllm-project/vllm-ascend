"""真实 Pool DU fixture 的分阶段 CPU 矩阵；CSV 不保存命令。"""
import argparse
import csv
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--binary", default=str(Path(__file__).with_name("remote_du_replay")))
    parser.add_argument("--cpus", default="", help="32 个不同物理核的 CPU ID，逗号分隔")
    parser.add_argument("--main-cpu", type=int, default=-1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--output", default="remote_du_results")
    args = parser.parse_args()
    cpus = args.cpus.split(",") if args.cpus else []
    if cpus and len(cpus) < 32:
        parser.error("完整矩阵需要至少 32 个 CPU；单独案例可直接运行 remote_du_replay")
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    cases = [
        ("a_hot", 1, 1, 1, 1, []),
        ("b_layers", 1, 4, 1, 1, []),
        ("c_serial", 32, 4, 1, 1, []),
        ("d_g16", 32, 4, 16, 1, []),
        ("d_copy", 32, 4, 16, 1, ["--copy-topk"]),
        ("d_first_touch", 32, 4, 16, 1, ["--worker-first-touch"]),
        ("d_optimized", 32, 4, 16, 1, ["--optimized"]),
        ("d_commit_detail", 32, 4, 16, 1, ["--commit-detail"]),
        ("e_g32", 32, 4, 32, 2, []),
        ("e_optimized", 32, 4, 32, 2, ["--optimized"]),
    ]
    results = []
    summaries = []
    for name, requests, layers, workers, concurrency, extra in cases:
        cmd = [args.binary, "--capture", args.capture, "--requests", str(requests),
               "--layers", str(layers), "--workers", str(workers), "--concurrency", str(concurrency),
               "--warmup-steps", str(args.warmup_steps), "--trials", str(args.trials),
               "--main-cpu", str(args.main_cpu), "--csv", str(target / f"{name}.csv"), *extra]
        if cpus:
            cmd += ["--cpus", ",".join(cpus[:workers])]
        print("REPRODUCE_COMMAND: " + shlex.join(cmd), flush=True)
        run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (target / f"{name}.log").write_text(run.stdout)
        print(run.stdout, end="", flush=True)
        row = dict(case=name, requests=requests, layers=layers, workers=workers,
                   concurrency=concurrency, status="ok" if run.returncode == 0 else "failed")
        for line in run.stdout.splitlines():
            if line.startswith("REMOTE_DU_REPLAY_OK "):
                row.update(item.split("=", 1) for item in line.split()[1:])
        summary = "REMOTE_DU_RESULT " + " ".join(f"{k}={v}" for k, v in row.items())
        print(summary, flush=True)
        summaries.append(summary)
        results.append(row)
    fields = list(dict.fromkeys(key for row in results for key in row))
    with (target / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print("\nREMOTE_DU_PERFORMANCE_SUMMARY", flush=True)
    print("\n".join(summaries), flush=True)
    return int(any(row["status"] != "ok" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
