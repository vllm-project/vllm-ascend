# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Run the PP1 DFlash2 serving experiment on an A3 host."""

import argparse
import csv
import importlib.util
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

MODES = ("ar", "fixed3", "fixed5", "fixed7", "av3", "av7")
WORKER = "vllm_ascend.models.qwen4_exp.av_experiment.AVExperimentWorker"
METRICS = {
    "num_drafts": "spec_decode_num_drafts",
    "num_draft_tokens": "spec_decode_draft_tokens",
    "num_accepted_tokens": "spec_decode_accepted_tokens",
    "num_verified_tokens": "spec_decode_verified_tokens",
}
CLI = [sys.executable, "-m", "vllm.entrypoints.cli.main"]
BUDGET = re.compile(
    r"Adaptive verification budget: requests=(\d+), scheduled_drafts=(\d+), admitted_drafts=(\d+), "
    r"padded_tokens=(\d+), graph_mode=([^,]+), actual_tokens=(\d+), graph_reqs=(\S+)"
)


def serve_command(args, mode):
    cmd = [
        *CLI,
        "serve",
        args.model,
        "--served-model-name",
        "qwen4-av",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--trust-remote-code",
        "--quantization",
        "ascend",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "2",
        "--pipeline-parallel-size",
        "1",
        "--enable-expert-parallel",
        "--block-size",
        "2048",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(max(args.concurrency)),
        "--max-num-batched-tokens",
        str(args.max_batch_tokens),
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--gpu-memory-utilization",
        str(args.memory),
        "--engram-config",
        json.dumps({"cpu_offload": True, "dp_shared_memory": False}),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}),
        "--additional-config",
        json.dumps(
            {
                "enable_shared_expert_dp": True,
                "multistream_overlap_shared_expert": True,
                "enable_fused_mc2": 0,
                "ascend_compilation_config": {"enable_static_kernel": False, "enable_super_kernel": False},
            }
        ),
    ]
    if mode != "ar":
        adaptive = mode.startswith("av")
        cmd += [
            "--speculative-config",
            json.dumps(
                {
                    "method": "dflash",
                    "model": args.draft,
                    "num_speculative_tokens": int(mode[-1]),
                    "enable_adaptive_verification": adaptive,
                    "use_local_argmax_reduction": False,
                }
            ),
        ]
        if adaptive:
            cmd += ["--worker-cls", WORKER]
    if args.profile_dir:
        cmd += [
            "--profiler-config",
            json.dumps(
                {
                    "profiler": "torch",
                    "torch_profiler_dir": str(args.profile_dir.resolve()),
                    "torch_profiler_with_stack": False,
                }
            ),
        ]
    return cmd


def env_for_server(debug):
    return {
        **os.environ,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_LOGGING_LEVEL": "DEBUG" if debug else "INFO",
    }


def read_url(port, path):
    with urlopen(f"http://127.0.0.1:{port}/{path}", timeout=5) as response:
        return response.read().decode()


@contextmanager
def server(args, mode, root, debug=False):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    root.mkdir(parents=True, exist_ok=False)
    cmd = serve_command(args, mode)
    (root / "command.json").write_text(json.dumps(cmd, indent=2))
    with (root / "server.log").open("w") as log:
        process = subprocess.Popen(
            cmd, env=env_for_server(debug), stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + args.start_timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited ({process.returncode}); see {log.name}")
                try:
                    read_url(args.port, "health")
                except (URLError, TimeoutError):
                    time.sleep(2)
                else:
                    break
            else:
                raise TimeoutError(f"Server did not become ready; see {log.name}")
            yield
        finally:
            # The experiment owns this process group, including spawned workers.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            # A worker can survive its parent exiting. This group was created
            # by start_new_session and belongs exclusively to this run.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


def counters(raw):
    result = Counter()
    for line in raw.splitlines():
        if line.startswith("#") or not line:
            continue
        match = re.match(r"vllm:spec_decode_(\w+)_total(?:\{[^}]*\})?\s+(\S+)", line)
        if match and match[1] in METRICS:
            result[match[1]] += float(match[2])
    return dict(result)


def bench_command(args, concurrency, length, count, seed, root, name):
    return [
        *CLI,
        "bench",
        "serve",
        "--backend",
        "openai",
        "--endpoint",
        "/v1/completions",
        "--base-url",
        f"http://127.0.0.1:{args.port}",
        "--model",
        "qwen4-av",
        "--tokenizer",
        args.model,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(length),
        "--random-output-len",
        str(args.output_len),
        "--random-range-ratio",
        "0",
        "--num-prompts",
        str(count),
        # The service has passed /health and the separate warmup has exercised
        # inference. Skip the CLI's extra completion for timed measurements.
        "--ready-check-timeout-sec",
        "0" if name == "measure" else "600",
        "--seed",
        str(seed),
        "--max-concurrency",
        str(concurrency),
        "--request-rate",
        "inf",
        "--temperature",
        "0",
        "--ignore-eos",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,95,99",
        "--save-result",
        "--result-dir",
        str(root),
        "--result-filename",
        name + ".json",
    ]


def run_bench(args, concurrency, length, count, seed, root, name):
    cmd = bench_command(args, concurrency, length, count, seed, root, name)
    with (root / (name + ".log")).open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.bench_timeout)
    data = json.loads((root / (name + ".json")).read_text())
    if data["completed"] != count or data.get("failed", 0):
        raise RuntimeError(f"Incomplete benchmark: {root / name}")
    return data


def measured_counters(mode, data, before, after):
    """Use the pinned bench CLI's own timed-window counters.

    External snapshots also contain any readiness/warmup traffic and are
    preserved for debugging. The upstream JSON is bounded by its measurement.
    """
    if mode == "ar":
        return {}
    old, new = counters(before), counters(after)
    if not set(METRICS).issubset(new) or any(new[key] < old.get(key, 0) for key in METRICS):
        raise RuntimeError("Missing or reset speculative Prometheus counters")
    missing = [field for field in METRICS.values() if field not in data]
    if missing:
        raise RuntimeError(f"Benchmark lacks timed speculative counts: {missing}; check the pinned vLLM revision")
    delta = {key: data[field] for key, field in METRICS.items()}
    drafted, verified, accepted = (
        delta[key] for key in ("num_draft_tokens", "num_verified_tokens", "num_accepted_tokens")
    )
    if not (0 <= accepted <= verified <= drafted and drafted > 0 and delta["num_drafts"] > 0):
        raise RuntimeError(f"Invalid or empty speculative counts: {delta}")
    return delta


def benchmark(args, root):
    rows = []
    for mode in args.modes:
        for concurrency in args.concurrency:
            for length in args.input_lengths:
                for rep in range(args.repeats):
                    case = root / mode / f"c{concurrency}-i{length}-r{rep}"
                    # Restart per measurement to reset estimator and cost calibration.
                    with server(args, mode, case):
                        run_bench(
                            args,
                            concurrency,
                            length,
                            max(args.warmup, concurrency),
                            args.seed + rep + 10000,
                            case,
                            "warmup",
                        )
                        before = read_url(args.port, "metrics")
                        data = run_bench(args, concurrency, length, args.requests, args.seed + rep, case, "measure")
                        after = read_url(args.port, "metrics")
                        (case / "metrics-before.prom").write_text(before)
                        (case / "metrics-after.prom").write_text(after)
                        delta = measured_counters(mode, data, before, after)
                        drafts = delta.get("num_draft_tokens", 0)
                        verified = delta.get("num_verified_tokens")
                        row = {
                            "mode": mode,
                            "concurrency": concurrency,
                            "input_len": length,
                            "repeat": rep,
                            **{
                                key: data[key]
                                for key in (
                                    "completed",
                                    "total_output_tokens",
                                    "output_throughput",
                                    "mean_ttft_ms",
                                    "p99_ttft_ms",
                                    "median_ttft_ms",
                                    "p95_ttft_ms",
                                    "median_tpot_ms",
                                    "p95_tpot_ms",
                                    "p99_tpot_ms",
                                    "median_itl_ms",
                                    "p95_itl_ms",
                                )
                            },
                            "draft_tokens": delta.get("num_draft_tokens"),
                            "verified_tokens": delta.get("num_verified_tokens"),
                            "verified_fraction": verified / drafts if drafts and verified is not None else None,
                            "acceptance_of_verified": delta.get("num_accepted_tokens", 0) / verified
                            if verified
                            else None,
                            "accepted_tokens": delta.get("num_accepted_tokens"),
                            "acceptance_rate": delta.get("num_accepted_tokens", 0) / drafts if drafts else None,
                            "draft_rounds": delta.get("num_drafts"),
                            "accepted_per_round": delta.get("num_accepted_tokens", 0) / delta["num_drafts"]
                            if delta.get("num_drafts")
                            else None,
                        }
                        rows.append(row)
                        write_csv(root / "runs.csv", rows)
                    print(row, flush=True)
    grouped = []
    for mode in args.modes:
        for c in args.concurrency:
            for length in args.input_lengths:
                group = [r for r in rows if (r["mode"], r["concurrency"], r["input_len"]) == (mode, c, length)]
                summary = {"mode": mode, "concurrency": c, "input_len": length}
                for key in (
                    "output_throughput",
                    "median_tpot_ms",
                    "p95_tpot_ms",
                    "median_ttft_ms",
                    "p95_ttft_ms",
                    "p95_itl_ms",
                ):
                    values = [r[key] for r in group]
                    summary[key + "_median"] = statistics.median(values)
                    summary[key + "_stdev"] = statistics.stdev(values) if len(values) > 1 else 0
                grouped.append(summary)
    write_csv(root / "summary.csv", grouped)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def diagnostic(args, root):
    for mode in args.modes:
        if not mode.startswith("av"):
            continue
        case = root / mode
        with server(args, mode, case, debug=True):
            run_bench(
                args, max(args.concurrency), max(args.input_lengths), args.requests, args.seed, case, "diagnostic"
            )
        rows = []
        for line in (case / "server.log").read_text(errors="replace").splitlines():
            match = BUDGET.search(line)
            if match:
                reqs, scheduled, admitted, padded, graph_mode, actual, graph_reqs = match.groups()
                rows.append(
                    dict(
                        log_prefix=line[: match.start()],
                        requests=int(reqs),
                        scheduled=int(scheduled),
                        admitted=int(admitted),
                        padded=int(padded),
                        graph_mode=graph_mode,
                        actual_tokens=int(actual),
                        graph_reqs=graph_reqs,
                    )
                )
        write_csv(case / "steps.csv", rows)
        if not rows:
            raise RuntimeError(f"No AV budget records in {case / 'server.log'}")
        if not any(0 < row["admitted"] < row["scheduled"] for row in rows):
            print(f"{mode}: no partial budgets observed in this diagnostic workload", flush=True)
        print(f"{mode}: {len(rows)} rank-local budget records", flush=True)


def check_installation():
    """Detect stale editable installations before loading an NPU model."""
    repo = Path(__file__).resolve().parents[3]
    expected = (repo / ".github/vllm-main-verified.commit").read_text().strip()
    paths = {}
    for name in ("vllm", "vllm_ascend"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"{name} is unavailable in {sys.executable}")
        paths[name] = Path(spec.origin).resolve()
    if paths["vllm_ascend"] != repo / "vllm_ascend" / "__init__.py":
        raise RuntimeError(f"Install this PR checkout in editable mode; found {paths['vllm_ascend']}")
    source = paths["vllm"].parent.parent
    if (source / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != expected:
            raise RuntimeError(f"vLLM checkout {revision} does not match verified revision {expected}")
    else:
        print(f"Cannot verify vLLM commit from {paths['vllm']}; confirm it was built from {expected}", flush=True)
    return {name: str(path) for name, path in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "bench", "diagnostic"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--model", default="Eco-Tech/Qwen4-35B-A3B-w4a8c8")
    parser.add_argument("--draft", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    parser.add_argument("--port", type=int, default=18440)
    parser.add_argument("--input-lengths", nargs="+", type=int, default=[1024, 8192])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-batch-tokens", type=int, default=4096)
    parser.add_argument("--memory", type=float, default=0.9)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-timeout", type=int, default=2400)
    parser.add_argument("--bench-timeout", type=int, default=7200)
    parser.add_argument("--output-dir", type=Path, default=Path("qwen4-av-results"))
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG for a manually launched service")
    parser.add_argument("--profile-dir", type=Path, help="Enable the torch profiler for a manually launched service")
    args = parser.parse_args()
    if min(*args.input_lengths, *args.concurrency, args.requests, args.warmup, args.repeats, args.output_len) <= 0:
        parser.error("lengths, concurrency, requests and repeats must be positive")
    if max(args.input_lengths) + args.output_len > args.max_model_len:
        parser.error("max-model-len must cover the longest input plus output")
    if (
        len(set(args.modes)) != len(args.modes)
        or len(set(args.concurrency)) != len(args.concurrency)
        or len(set(args.input_lengths)) != len(args.input_lengths)
    ):
        parser.error("duplicate modes, concurrency or input lengths")
    if args.start_timeout <= 0 or args.bench_timeout <= 0:
        parser.error("timeouts must be positive")
    if args.action != "serve" and args.requests < max(args.concurrency):
        parser.error("requests must cover maximum concurrency")
    if args.action == "diagnostic" and not any(mode.startswith("av") for mode in args.modes):
        parser.error("diagnostic requires at least one AV mode")
    installed_paths = check_installation()
    if args.action == "serve":
        if len(args.modes) != 1:
            parser.error("serve requires one mode")
        cmd = serve_command(args, args.modes[0])
        os.execvpe(cmd[0], cmd, env_for_server(args.debug))
    if args.profile_dir:
        parser.error("profile-dir is only for a manually launched serve action")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(
        json.dumps({**vars(args), "installed_paths": installed_paths}, default=str, indent=2)
    )
    with (root / "environment.txt").open("w") as stream:
        for command in (
            ["git", "rev-parse", "HEAD"],
            [sys.executable, "-m", "pip", "show", "vllm", "vllm-ascend", "torch", "torch-npu"],
            ["npu-smi", "info"],
        ):
            try:
                result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=30)
                stream.write(f"{command!r} (exit {result.returncode})\n{result.stdout}{result.stderr}\n")
            except (OSError, subprocess.TimeoutExpired) as exc:
                stream.write(f"{command!r}: {exc}\n")
    (benchmark if args.action == "bench" else diagnostic)(args, root)


if __name__ == "__main__":
    main()
