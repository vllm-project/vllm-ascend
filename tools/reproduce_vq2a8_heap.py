# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce MRV2 heap crashes with official prefix_repetition requests."""

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

from tools.tests.vq2a8_benchmark_common import validate_result, write_json

SCENARIOS = {
    "direct16k": (16384,),
    "4k-then16k": (4096, 16384),
    "64k": (65536,),
    "128k-p90": (131072,),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for this client run")
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), default="direct16k")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--decode-tokens", type=int, default=1024, help="16K/64K/128K output length; 4K uses 2048")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per benchmark subprocess")
    parser.add_argument("--require-mixed", action="store_true", help="fail if not every rank observes 1+8191")
    parser.add_argument("--dry-run", action="store_true", help="print commands without HTTP or device execution")
    args = parser.parse_args(argv)
    if any(not 1 <= value <= 64 for value in args.concurrencies):
        parser.error("concurrencies must be in [1,64]")
    if not 1 <= args.decode_tokens <= 1024 or args.timeout <= 0:
        parser.error("decode-tokens must be in [1,1024] and timeout must be positive")
    return args


def load_runtime(args):
    record = json.loads(args.runtime_record.read_text())
    if not record.get("diagnostics"):
        raise ValueError("Server must be started with --diagnostics-dir")
    expected = {
        "tensor_parallel_size": 4,
        "data_parallel_size": 1,
        "expert_parallel_size": 4,
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 64,
        "enable_prefix_caching": args.scenario == "128k-p90",
        "block_size": 32,
    }
    for key, value in expected.items():
        if record["serving_config"][key] != value:
            raise ValueError(f"Server setting mismatch: {key}; expected {value}")
    if record["serving_config"]["max_model_len"] < max(SCENARIOS[args.scenario]) + args.decode_tokens:
        raise ValueError("Server context limit is too small")
    return record


def bench_command(record, directory, *, prefix, suffix, output_tokens, count, concurrency, seed):
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        f"http://127.0.0.1:{record['port']}",
        "--endpoint",
        "/v1/completions",
        "--model",
        record["model_path"],
        "--served-model-name",
        "vq2a8",
        "--tokenizer",
        record["model_path"],
        "--tokenizer-mode",
        "deepseek_v4",
        "--dataset-name",
        "prefix_repetition",
        "--prefix-repetition-num-prefixes",
        "1",
        "--prefix-repetition-prefix-len",
        str(prefix),
        "--prefix-repetition-suffix-len",
        str(suffix),
        "--prefix-repetition-output-len",
        str(output_tokens),
        "--num-prompts",
        str(count),
        "--max-concurrency",
        str(concurrency),
        "--seed",
        str(seed),
        "--disable-shuffle",
        "--temperature",
        "0",
        "--ignore-eos",
        "--extra-body",
        '{"add_special_tokens":false}',
        "--request-rate",
        "inf",
        "--num-warmups",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,95,99",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(directory),
        "--result-filename",
        "result.json",
    ]


def plan(args, record):
    points = []
    for input_tokens in SCENARIOS[args.scenario]:
        prefix = 117964 if args.scenario == "128k-p90" else 0
        for concurrency in args.concurrencies:
            case = f"{input_tokens // 1024}k-c{concurrency}"
            seed = 20261121 + input_tokens + concurrency
            for warmup in (True, False):
                name = f"{case}-warmup" if warmup else case
                count = 1 if warmup else concurrency * 4
                output_tokens = 1 if warmup else (2048 if input_tokens == 4096 else args.decode_tokens)
                suffix = (0 if prefix else input_tokens) if warmup else input_tokens - prefix
                directory = args.output / name
                points.append(
                    {
                        "case": name,
                        "warmup": warmup,
                        "input_tokens": prefix + suffix,
                        "output_tokens": output_tokens,
                        "num_prompts": count,
                        "concurrency": 1 if warmup else concurrency,
                        "directory": str(directory),
                        "command": bench_command(
                            record,
                            directory,
                            prefix=prefix,
                            suffix=suffix,
                            output_tokens=output_tokens,
                            count=count,
                            concurrency=1 if warmup else concurrency,
                            seed=seed,
                        ),
                    }
                )
    return points


def read_json_http(base_url, endpoint, method="GET"):
    with urlopen(Request(base_url + endpoint, method=method), timeout=30) as response:
        return json.load(response)


def trace_coverage(directory, offsets):
    """Count observations only from this client run, excluding older traffic."""
    ranks = {}
    for path in sorted(directory.glob("rank*-pid*.jsonl")):
        with path.open("rb") as stream:
            stream.seek(offsets.get(str(path), 0))
            lines = stream.readlines()
        if not lines:
            continue
        row = {"mixed_steps": 0, "prefill_steps": 0, "decode_steps": 0, "last_event": None}
        for line_index, line in enumerate(lines):
            if not line.endswith(b"\n"):
                continue  # A worker may still be writing the final line.
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if line_index == 0 and offsets.get(str(path), 0):
                    continue  # Initial offset may have landed inside an in-flight write.
                raise
            row["last_event"] = event
            if event["phase"] != "execute_model" or event["event"] != "begin":
                continue
            row["mixed_steps"] += int(event.get("mixed_1_8191", False))
            requests = event.get("requests", [])
            if requests:
                row["decode_steps"] += int(all((r["output"] or 0) > 0 for r in requests))
                row["prefill_steps"] += int(all(not r["output"] for r in requests))
        ranks[path.name] = row
    return ranks


def execute_point(point, timeout):
    directory = Path(point["directory"])
    directory.mkdir()
    (directory / "command.txt").write_text(shlex.join(point["command"]) + "\n")
    with (directory / "bench.log").open("w") as stream:
        result = subprocess.run(point["command"], stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"{point['case']} exited {result.returncode}; see {directory / 'bench.log'}")
    result = json.loads((directory / "result.json").read_text())
    validate_result(
        result,
        SimpleNamespace(num_prompts=point["num_prompts"], output_len=point["output_tokens"]),
        point["concurrency"],
    )
    if any(length != point["input_tokens"] for length in result["input_lens"]):
        raise ValueError(f"{point['case']}: input length mismatch")
    if result.get("total_input_tokens") != point["num_prompts"] * point["input_tokens"]:
        raise ValueError(f"{point['case']}: total input token mismatch")
    return {"completed": result["completed"], "failed": result["failed"]}


def run(args, record, points):
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "service-runtime.json").write_text(json.dumps(record, indent=2) + "\n")
    diagnostics = Path(record["diagnostics"]["directory"])
    offsets = {str(path): path.stat().st_size for path in diagnostics.glob("rank*-pid*.jsonl")}
    summary = {
        "status": "running",
        "scenario": args.scenario,
        "points": [],
        "rank_traces": {},
        "diagnostics": str(diagnostics),
        "started_ns": time.time_ns(),
        "performance_valid": False,
    }
    summary_path = args.output / "summary.json"

    def publish():
        summary["rank_traces"] = trace_coverage(diagnostics, offsets)
        rows = list(summary["rank_traces"].values())
        summary["mixed_observed_on_all_ranks"] = len(rows) == 4 and all(row["mixed_steps"] for row in rows)
        write_json(summary_path, summary)

    publish()
    base_url = f"http://127.0.0.1:{record['port']}"
    try:
        models = read_json_http(base_url, "/v1/models")["data"]
        if not any(model["id"] == "vq2a8" and model.get("root") == record["model_path"] for model in models):
            raise ValueError("Wrong server model")
        for point in points:
            row = {key: value for key, value in point.items() if key != "command"}
            row["status"] = "running"
            summary["points"].append(row)
            publish()
            if point["warmup"]:
                reset = read_json_http(base_url, "/reset_prefix_cache", "POST")
                if reset.get("success") is not True:
                    raise RuntimeError("Cache reset failed; previous requests must finish first")
            print(f"Running {point['case']}; log: {point['directory']}/bench.log", flush=True)
            row.update(execute_point(point, args.timeout), status="passed")
            publish()
        if args.require_mixed and not summary["mixed_observed_on_all_ranks"]:
            raise RuntimeError("Requests passed, but 1+8191 was not observed on all four ranks")
        summary["status"] = "passed"
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        if summary["points"] and summary["points"][-1]["status"] == "running":
            summary["points"][-1]["status"] = "failed"
        raise
    finally:
        publish()
        print(f"Summary: {summary_path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    try:
        record = load_runtime(args)
        points = plan(args, record)
        if args.dry_run:
            for point in points:
                print(shlex.join(point["command"]))
        else:
            run(args, record, points)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
