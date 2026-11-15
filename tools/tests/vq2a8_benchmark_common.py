# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared benchmark contracts, timing and evidence; no engine imports or CLI execution."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

MAX_LOCAL_SEQUENCES = 64
REQUEST_WAVES = 4
LATENCY_FIELDS = ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms", "p99_e2el_ms")
CLIENT_CONCURRENCY_FIELDS = ("client_concurrency_mean", "client_concurrency_peak")
REPO_ROOT = Path(__file__).resolve().parents[2]


def runtime_contract():
    # Read the packaged, stdlib-only contract without initializing the plugin.
    path = REPO_ROOT / "vllm_ascend/quantization/vq2a8_gs32_runtime.py"
    spec = importlib.util.spec_from_file_location("vq2a8_gs32_runtime_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OPERATOR_NAME, module.OPERATOR_SCHEMA


def validate_artifact_record(artifacts):
    """Check recorded identity only; server paths need not exist on this client."""
    if not isinstance(artifacts, dict):
        raise ValueError("runtime-record requires artifacts from the current server startup")
    if artifacts.get("scope") != "registered_operator_and_visible_artifacts":
        raise ValueError("runtime-record artifacts must describe registered_operator_and_visible_artifacts")
    if not isinstance(artifacts.get("opp"), list):
        raise ValueError("runtime-record requires an explicit opp artifact list")
    for artifact in (artifacts.get("extension"), *artifacts["opp"]):
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str) or not artifact["path"].strip():
            raise ValueError("runtime-record requires extension/OPP artifact paths")
        validate_sha256(artifact.get("sha256"), "artifact")


def validate_sha256(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"runtime-record requires {label} SHA256 identities")


def validate_operator_record(operator, *, contract=None):
    name, schema = (contract or runtime_contract)()
    if not isinstance(operator, dict) or operator.get("name") != name or operator.get("schema") != schema:
        raise ValueError("runtime-record operator/schema does not match the installed mixed FFN contract")


def validate_execution_record(execution):
    if not isinstance(execution, dict) or type(execution.get("enforce_eager")) is not bool:
        raise ValueError("runtime-record requires an execution object with boolean enforce_eager")
    sizes = execution.get("capture_sizes")
    if not isinstance(sizes, list) or any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError("runtime-record capture_sizes must be a list of positive integers")
    if execution["enforce_eager"]:
        if execution.get("cudagraph_mode") != "NONE" or sizes:
            raise ValueError("runtime-record eager execution requires NONE and no capture sizes")
    elif execution.get("cudagraph_mode") != "FULL_DECODE_ONLY" or not sizes or sizes != sorted(set(sizes)):
        raise ValueError("runtime-record graph execution requires FULL_DECODE_ONLY and increasing capture sizes")


def parse_args(argv=None, *, timeout_help="Wall timeout in seconds for each bench subprocess", description=None):
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8003")
    parser.add_argument("--model", default="vq2a8", help="Served model name")
    parser.add_argument("--tokenizer", required=True, help="Local model/tokenizer path on the benchmark host")
    parser.add_argument("--tokenizer-mode", default="deepseek_v4")
    parser.add_argument("--parallel-mode", choices=("tp-ep", "dp-ep"), default="tp-ep")
    parser.add_argument("--ep-size", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument(
        "--max-num-seqs", type=int, default=64, help="Per-engine server setting, not client concurrency"
    )
    parser.add_argument("--concurrency", type=int, nargs="+", help="Default: powers of two through DP * max-num-seqs")
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument(
        "--num-prompts", type=int, help="Fixed count at every concurrency; default: 4 * current concurrency"
    )
    parser.add_argument(
        "--num-warmups", type=int, default=1, help="Fixed warmup request count per trial; 0 disables explicit warmup"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=7200, help=timeout_help)
    parser.add_argument("--max-p99-ttft-ms", type=float, help="Optional latency ceiling for the separate SLO peak")
    parser.add_argument("--max-p99-tpot-ms", type=float, help="Optional latency ceiling for the separate SLO peak")
    parser.add_argument("--result-dir", type=Path, default=Path("benchmark-results/vq2a8-throughput"))
    parser.add_argument("--note", default="", help="Record hardware, CANN, checkpoint/build IDs and server settings")
    parser.add_argument(
        "--require-concurrency-trace",
        action="store_true",
        help="Reject results without per-request timestamps for measured client concurrency",
    )
    parser.add_argument(
        "--runtime-record",
        type=Path,
        help="Server startup JSON from serve_vq2a8.py; verify model root against /v1/models and preserve it",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without loading vLLM, sending or writing"
    )
    args = parser.parse_args(argv)
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.path not in ("", "/") or url.query or url.fragment:
        parser.error("--base-url must be an HTTP(S) origin, without /v1, query or fragment")
    args.base_url = args.base_url.rstrip("/")
    if args.parallel_mode == "dp-ep" and args.ep_size not in (2, 4, 8):
        parser.error("dp-ep requires EP=DP=2, 4 or 8, TP=1")
    if not 1 <= args.max_num_seqs <= MAX_LOCAL_SEQUENCES:
        parser.error("--max-num-seqs must be in [1, 64]")
    args.tp = args.ep_size if args.parallel_mode == "tp-ep" else 1
    args.dp = args.ep_size if args.parallel_mode == "dp-ep" else 1
    args.global_sequence_cap = args.dp * args.max_num_seqs
    if args.concurrency is None:
        args.concurrency = []
        value = 1
        while value < args.global_sequence_cap:
            args.concurrency.append(value)
            value *= 2
        args.concurrency.append(args.global_sequence_cap)
    if min(args.concurrency) < 1 or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("--concurrency requires distinct positive integers")
    args.concurrency.sort()
    if args.num_prompts is not None and args.num_prompts < max(args.concurrency):
        parser.error("--num-prompts must be >= the largest concurrency")
    if args.num_warmups < 0:
        parser.error("--num-warmups must be >=0")
    if args.input_len < 1 or args.output_len < 2 or args.repeats < 1 or args.seed < 0:
        parser.error("Require input-len >=1, output-len >=2, repeats >=1 and seed >=0")
    if not args.model.strip() or not args.tokenizer.strip() or not args.tokenizer_mode.strip():
        parser.error("Model, tokenizer and tokenizer-mode cannot be empty")
    for name in ("timeout", "max_p99_ttft_ms", "max_p99_tpot_ms"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    return args


def requests_per_trial(args, concurrency):
    return args.num_prompts if args.num_prompts is not None else REQUEST_WAVES * concurrency


def client_concurrency_metrics(result, num_prompts, concurrency, *, required=False):
    """Measure send-to-last-token overlap, excluding the client semaphore queue.

    Mean concurrency is the integral of active requests divided by the formal
    benchmark duration, including its fill/drain phases. It includes server
    queuing and is not the number of sequences executing on the NPU.
    """
    metrics = {
        "requested_concurrency": concurrency,
        "client_concurrency_status": "unavailable",
        "client_concurrency_source": None,
        "client_concurrency_mean": None,
        "client_concurrency_peak": None,
    }

    def timestamps(name, values, count):
        if (
            not isinstance(values, list)
            or len(values) != count
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values)
        ):
            raise ValueError(f"{name} must contain {count} finite nonnegative times in seconds")
        return values

    starts = timestamps("start_times", result["start_times"], num_prompts) if "start_times" in result else None
    latencies = timestamps("latencies", result["latencies"], num_prompts) if "latencies" in result else None
    source = "start_times+latencies"
    if latencies is None and "ttfts" in result and "itls" in result:
        ttfts = timestamps("ttfts", result["ttfts"], num_prompts)
        itls = result["itls"]
        if not isinstance(itls, list) or len(itls) != num_prompts or any(not isinstance(row, list) for row in itls):
            raise ValueError(f"itls must contain {num_prompts} per-request time lists")
        try:
            latencies = [
                ttft + math.fsum(timestamps("itls", intervals, len(intervals))) for ttft, intervals in zip(ttfts, itls)
            ]
        except OverflowError as error:
            raise ValueError("Concurrency trace durations must be finite") from error
        source = "start_times+ttfts+itls"
    if starts is None or latencies is None:
        if required:
            raise ValueError("Measured client concurrency requires start_times and latencies (or ttfts and itls)")
        return metrics

    ends = [start + latency for start, latency in zip(starts, latencies)]
    if any(not math.isfinite(end) or end <= start for start, end in zip(starts, ends)):
        raise ValueError("Concurrency trace must have finite, positive request durations")
    duration = result["duration"]
    span = max(ends) - min(starts)
    if span > duration and not math.isclose(span, duration, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Concurrency trace extends beyond the benchmark duration")
    # Ends sort before starts at the same timestamp: intervals are [start, end).
    events = sorted([(start, 1) for start in starts] + [(end, -1) for end in ends])
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    if peak > concurrency:
        raise ValueError("Measured client concurrency exceeds the requested concurrency limit")
    metrics.update(
        client_concurrency_status="measured",
        client_concurrency_source=source,
        client_concurrency_mean=math.fsum(latency / duration for latency in latencies),
        client_concurrency_peak=peak,
    )
    return metrics


def validate_result(result, args, concurrency):
    """Fail closed: a zero process exit code does not establish successful requests."""
    if not isinstance(result, dict):
        raise ValueError("Benchmark result must be a JSON object")
    num_prompts = requests_per_trial(args, concurrency)
    expected_counts = {
        "completed": num_prompts,
        "failed": 0,
        "total_output_tokens": num_prompts * args.output_len,
    }
    for key, expected in expected_counts.items():
        if type(result.get(key)) is not int or result[key] != expected:
            raise ValueError(f"{key} must equal {expected}, got {result.get(key)!r}")
    lengths = result.get("output_lens")
    if (
        not isinstance(lengths, list)
        or len(lengths) != num_prompts
        or any(type(length) is not int or length != args.output_len for length in lengths)
    ):
        raise ValueError("output_lens must contain the requested output length for every request")
    inputs = result.get("input_lens")
    if (
        not isinstance(inputs, list)
        or len(inputs) != num_prompts
        or any(type(length) is not int or length < 1 for length in inputs)
    ):
        raise ValueError("Missing positive per-request input_lens")
    errors = result.get("errors")
    if not isinstance(errors, list) or len(errors) != num_prompts or any(errors):
        raise ValueError("Detailed benchmark errors must be empty for every request")
    metrics = {}
    for key in ("duration", "output_throughput", "request_throughput", *LATENCY_FIELDS):
        value = result.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or invalid finite nonnegative metric: {key}")
        metrics[key] = value
    if metrics["duration"] <= 0 or metrics["output_throughput"] <= 0:
        raise ValueError("Duration and output throughput must be positive")
    if not math.isclose(
        metrics["output_throughput"], result["total_output_tokens"] / metrics["duration"], rel_tol=1e-5
    ):
        raise ValueError("Output throughput disagrees with total_output_tokens / duration")
    if not math.isclose(metrics["request_throughput"], num_prompts / metrics["duration"], rel_tol=1e-5):
        raise ValueError("Request throughput disagrees with completed / duration")
    metrics["qps"] = metrics["request_throughput"]
    metrics.update(
        client_concurrency_metrics(
            result,
            num_prompts,
            concurrency,
            required=getattr(args, "require_concurrency_trace", False),
        )
    )
    return {**metrics, **expected_counts, "min_input_tokens": min(inputs), "max_input_tokens": max(inputs)}


def summarize(args, runs):
    groups = []
    for concurrency in args.concurrency:
        valid = [run for run in runs if run["concurrency"] == concurrency and run["valid"]]
        row = {
            "concurrency": concurrency,
            "requested_concurrency": concurrency,
            "num_prompts": requests_per_trial(args, concurrency),
            "valid_repeats": len(valid),
            "eligible": len(valid) == args.repeats,
            "client_concurrency_measured_repeats": 0,
            "median_client_concurrency_mean": None,
            "median_client_concurrency_peak": None,
        }
        if valid:
            for key in ("output_throughput", "request_throughput", "qps", *LATENCY_FIELDS):
                row[f"median_{key}"] = statistics.median(run[key] for run in valid)
            measured = [run for run in valid if run.get("client_concurrency_status") == "measured"]
            row["client_concurrency_measured_repeats"] = len(measured)
            # Do not present an incomplete subset of repetitions as comparable.
            if len(measured) == len(valid):
                for key in CLIENT_CONCURRENCY_FIELDS:
                    row[f"median_{key}"] = statistics.median(run[key] for run in measured)
            # Require every repetition to meet the supplied latency ceiling.
            row["meets_slo"] = all(
                (args.max_p99_ttft_ms is None or run["p99_ttft_ms"] <= args.max_p99_ttft_ms)
                and (args.max_p99_tpot_ms is None or run["p99_tpot_ms"] <= args.max_p99_tpot_ms)
                for run in valid
            )
        groups.append(row)
    complete = len(runs) == len(args.concurrency) * args.repeats and all(run["valid"] for run in runs)
    candidates = [row for row in groups if row["eligible"]] if complete else []
    slo_requested = args.max_p99_ttft_ms is not None or args.max_p99_tpot_ms is not None
    return {
        "complete": complete,
        "peak_measured": max(candidates, key=lambda row: row["median_output_throughput"], default=None),
        "peak_measured_with_slo": max(
            [row for row in candidates if row["meets_slo"]] if slo_requested else [],
            key=lambda row: row["median_output_throughput"],
            default=None,
        ),
        "by_concurrency": groups,
        "runs": runs,
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def client_metadata():
    versions = {}
    for package in ("vllm", "vllm-ascend", "torch", "torch-npu"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"python": sys.version, "packages": versions, "repository_head": revision}


def read_runtime_record(record_path):
    """Validate startup configuration and artifacts before any HTTP request."""
    raw = record_path.read_bytes()
    record = json.loads(raw)
    if (
        not isinstance(record, dict)
        or type(record.get("schema_version")) is not int
        or record.get("schema_version") != 2
        or record.get("status") != "preflight_passed"
    ):
        raise ValueError("runtime-record must be a schema 2 preflight_passed server startup record; restart the server")
    if record.get("device_execution_verified") is not False:
        raise ValueError("runtime-record is startup evidence and cannot verify device execution")
    if record.get("quantization") != "vq2a8" or any(key.startswith("gs32_") for key in record):
        raise ValueError("runtime-record requires quantization=vq2a8 without legacy GS32 runtime options")
    validate_operator_record(record.get("operator"))
    validate_execution_record(record.get("execution"))
    if not isinstance(record.get("model_path"), str) or not record["model_path"].strip():
        raise ValueError("runtime-record must include model_path")
    validate_artifact_record(record.get("artifacts"))
    hashes = record.get("model_files_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("runtime-record requires model_files_sha256")
    for name in ("config.json", "model.safetensors.index.json"):
        validate_sha256(hashes.get(name), name)
    return record, raw


def match_runtime_record(record_path, model_id, snapshot):
    """Match supplied startup identity to an already queried model snapshot."""
    record, raw = read_runtime_record(record_path)
    return _match_runtime_record(record, raw, model_id, snapshot)


def _match_runtime_record(record, raw, model_id, snapshot):
    models = snapshot.get("data") if isinstance(snapshot, dict) else None
    if not isinstance(models, list):
        raise ValueError("/v1/models did not return a model list")
    matches = [model for model in models if isinstance(model, dict) and model.get("id") == model_id]
    if len(matches) != 1 or matches[0].get("root") != record["model_path"]:
        raise ValueError("runtime-record model_path must match the unique served model root from /v1/models")
    return {
        "record": record,
        "raw_record": raw,
        "models": snapshot,
        "model_path": record["model_path"],
        "source": {
            "kind": "server_startup_record",
            "file": "service-runtime.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "models_snapshot": "models.json",
            "match": "requested and benchmark model_id == service id; root == startup model_path",
            "scope": "Startup configuration and artifact identity; not live HTTP proof of kernel execution.",
        },
    }


def runtime_context(args, *, opener=None):
    """Match startup metadata without asserting live device execution."""
    if args.runtime_record is None:
        return None
    record, raw = read_runtime_record(args.runtime_record)
    with (opener or urlopen)(args.base_url + "/v1/models", timeout=30) as response:
        snapshot = json.load(response)
    return _match_runtime_record(record, raw, args.model, snapshot)


def attach_runtime_context(report, context):
    if context is None:
        return report
    report["model_path"] = context["model_path"]
    report["model_path_source"] = {"kind": "service_models_snapshot", "file": "models.json"}
    report["server_runtime"] = context["record"]
    report["server_runtime_source"] = context["source"]
    for row in report["by_concurrency"]:
        row["model_path"] = context["model_path"]
    return report


def sse_data(lines):
    """Decode data events, including multiline JSON and keepalive comments."""
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        raise ValueError("Truncated SSE event")
