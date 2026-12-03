#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sweep an existing VQ2A8 server with vllm bench serve; report measured output TPS.

Topology arguments describe the server; they do not reconfigure or verify it.
Run with the server's vLLM environment. --dry-run needs only Python's stdlib.
"""

import csv
import json
import shlex
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

# Keep the public script entry point and imported names for existing callers.
from tools.tests import vq2a8_benchmark_common as common  # noqa: E402
from tools.tests.vq2a8_benchmark_common import (  # noqa: E402, F401
    CLIENT_CONCURRENCY_FIELDS,
    LATENCY_FIELDS,
    MAX_LOCAL_SEQUENCES,
    REPO_ROOT,
    REQUEST_WAVES,
    attach_runtime_context,
    client_concurrency_metrics,
    client_metadata,
    requests_per_trial,
    runtime_contract,
    summarize,
    validate_result,
    write_json,
)


def parse_args(argv=None, *, timeout_help="Wall timeout in seconds for each bench subprocess"):
    return common.parse_args(argv, timeout_help=timeout_help, description=__doc__)


def validate_artifact_record(artifacts):
    return common.validate_artifact_record(artifacts)


def runtime_context(args):
    return common.runtime_context(args, opener=urlopen)


def bench_command(args, concurrency, result_path):
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--base-url",
        args.base_url,
        "--endpoint",
        "/v1/completions",
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer,
        "--tokenizer-mode",
        args.tokenizer_mode,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(args.input_len),
        "--random-output-len",
        str(args.output_len),
        "--random-range-ratio",
        "0",
        "--random-prefix-len",
        "0",
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(concurrency),
        "--num-prompts",
        str(requests_per_trial(args, concurrency)),
        "--num-warmups",
        str(args.num_warmups),
        "--temperature",
        "0",
        "--ignore-eos",
        "--seed",
        str(args.seed),
        "--percentile-metrics",
        "ttft,tpot,e2el",
        "--metric-percentiles",
        "50,90,99",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(result_path.parent),
        "--result-filename",
        result_path.name,
    ]


def main(argv=None):
    args = parse_args(argv)
    try:
        context = None if args.dry_run else runtime_context(args)
    except (OSError, ValueError) as error:
        print(f"Runtime record check failed: {error}", file=sys.stderr)
        return 1
    prefix = f"tp{args.tp}-dp{args.dp}-ep{args.ep_size}-b{args.max_num_seqs}"
    if args.dry_run:
        directory = args.result_dir.resolve() / f"{prefix}-dry-run"
    else:
        args.result_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=prefix + "-", dir=args.result_dir)).resolve()
    print(f"Declared TP={args.tp} DP={args.dp} EP={args.ep_size}; global sequence cap={args.global_sequence_cap}")
    requests_by_concurrency = {concurrency: requests_per_trial(args, concurrency) for concurrency in args.concurrency}
    print(
        f"Requests per trial by concurrency={requests_by_concurrency}; "
        f"warmups per trial={args.num_warmups}; repeats={args.repeats}"
    )
    if max(args.concurrency) > args.global_sequence_cap:
        print("Client concurrency exceeds declared sequence capacity: this includes server queuing.")
    if not args.dry_run:
        if context is not None:
            (directory / "service-runtime.json").write_bytes(context["raw_record"])
            write_json(directory / "models.json", context["models"])
        write_json(
            directory / "manifest.json",
            {
                "created_utc": datetime.now(UTC).isoformat(),
                "declared_server_and_workload": {
                    key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                },
                "client_environment": client_metadata(),
                "requests_by_concurrency": requests_by_concurrency,
                "metric_definitions": {
                    "qps": "Completed requests / formal benchmark duration; alias of request_throughput.",
                    "requested_concurrency": "Client semaphore limit, not measured concurrent requests.",
                    "client_concurrency_mean": "Sum of send-to-last-token latencies / formal benchmark duration.",
                    "client_concurrency_peak": "Maximum overlap of [send, last-token) intervals, without time buckets.",
                    "client_concurrency_scope": "Includes server queuing; excludes client semaphore queue and warmup.",
                },
                "scope": "Measured output TPS for this workload; topology is user-declared, not remotely verified.",
            },
        )
    runs = []
    for repeat in range(1, args.repeats + 1):
        for concurrency in args.concurrency:
            result_path = directory / f"c{concurrency}-r{repeat}.json"
            command = bench_command(args, concurrency, result_path)
            print(shlex.join(command), flush=True)
            if args.dry_run:
                continue
            run = {
                "concurrency": concurrency,
                "num_prompts": requests_per_trial(args, concurrency),
                "num_warmups": args.num_warmups,
                "repeat": repeat,
                "valid": False,
                "result_file": result_path.name,
            }
            try:
                with result_path.with_suffix(".log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if context is not None:
                    if not isinstance(result, dict) or result.get("model_id") != args.model:
                        raise ValueError("Benchmark model_id does not match the verified served model")
                    run["model_path"] = context["model_path"]
                run.update(validate_result(result, args, concurrency))
                run["valid"] = True
                actual = (
                    f"{run['client_concurrency_mean']:.3f}/{run['client_concurrency_peak']} (mean/peak)"
                    if run["client_concurrency_status"] == "measured"
                    else "unavailable"
                )
                print(
                    f"Requested C={concurrency} repeat={repeat}: output TPS={run['output_throughput']:.3f}; "
                    f"QPS={run['qps']:.3f}; measured client concurrency={actual}",
                    flush=True,
                )
            except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
                run["error"] = f"{type(error).__name__}: {error}"
                print(f"Benchmark stopped: {run['error']}; inspect {result_path.with_suffix('.log')}", file=sys.stderr)
            runs.append(run)
            report = attach_runtime_context(summarize(args, runs), context)
            write_json(directory / "summary.json", report)
            if not run["valid"]:
                return 1
    if args.dry_run:
        return 0
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["by_concurrency"][0]))
        writer.writeheader()
        writer.writerows(report["by_concurrency"])
    peak = report["peak_measured"]
    print(f"Peak measured median output TPS={peak['median_output_throughput']:.3f} at C={peak['concurrency']}")
    print(f"Results: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
