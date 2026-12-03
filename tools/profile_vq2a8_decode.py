#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile one real decode iteration, or measure warmed decode-only throughput.

Run as ``python -m tools.profile_vq2a8_decode`` from the repository root.
The in-process engine is explicitly stepped; TP workers still use multiprocessing.
No HTTP timing window, dummy forward, or persistent framework patch is used.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import random
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from tools import serve_vq2a8 as serve

BASELINE_MODEL = "/mnt/share/g00872988/DeepSeek-V4-Flash-0731"
VQ2A8_MODEL = BASELINE_MODEL + "-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero"
MAX_GENERATED_TOKENS = 1024
MAX_WARMUP_STEPS = MAX_GENERATED_TOKENS - 2
PROMPT_VOCAB_LIMIT = 10000
DEFAULT_DECODE_STEPS = 128
PROFILE_KV_CACHE_MIB = 16384
REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    # Both modes share the real-model engine configuration; only their measurement
    # windows and default KV sizing differ. Preserve the existing profile defaults.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("profile", "throughput"), default="profile")
    parser.add_argument("--variant", choices=("baseline", "vq2a8"), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--devices", default="4,5,6,7", help="Physical NPU IDs; TP=EP=device count, DP=1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--input-tokens", type=int, default=1024)
    parser.add_argument("--warmup-decode-steps", type=int, default=8)
    parser.add_argument(
        "--decode-steps", type=int, help="Throughput mode only: measured steps per repeat (default: 128)"
    )
    parser.add_argument("--repeats", type=int, help="Throughput mode only: fresh request batches (default: 1)")
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=263168)
    parser.add_argument(
        "--kv-cache-mib",
        type=int,
        help="Fixed KV MiB/worker; defaults to 16384 in profile mode, automatic in throughput mode",
    )
    parser.add_argument(
        "--memory-fraction", type=float, default=0.9, help="Total device memory budget for automatic KV sizing"
    )
    parser.add_argument(
        "--dsa-overlap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overlap DSA work on auxiliary streams (baseline default: on; VQ2A8 default: off)",
    )
    parser.add_argument(
        "--shared-expert-overlap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overlap shared expert work (baseline default: on; unsupported for VQ2A8)",
    )
    parser.add_argument("--output-dir", type=Path, help="New directory; refuses to mix with an existing run")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without importing vLLM or using NPUs")
    args = parser.parse_args(argv)
    if args.mode == "profile":
        if args.decode_steps is not None or args.repeats is not None:
            parser.error("--decode-steps and --repeats require --mode throughput")
        if args.kv_cache_mib is None:
            args.kv_cache_mib = PROFILE_KV_CACHE_MIB
    args.decode_steps = DEFAULT_DECODE_STEPS if args.decode_steps is None else args.decode_steps
    args.repeats = 1 if args.repeats is None else args.repeats
    if args.repeats < 1 or args.decode_steps < 1:
        parser.error("require repeats >= 1 and decode-steps >= 1")
    if args.mode == "throughput" and args.warmup_decode_steps + args.decode_steps + 1 >= MAX_GENERATED_TOKENS:
        parser.error(f"warmup-decode-steps + decode-steps + 1 must be less than {MAX_GENERATED_TOKENS}")
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0,1]")
    if args.dsa_overlap is None:
        args.dsa_overlap = args.variant == "baseline"
    if args.shared_expert_overlap is None:
        args.shared_expert_overlap = args.variant == "baseline"
    if args.variant == "vq2a8" and args.shared_expert_overlap:
        parser.error("VQ2A8 does not support --shared-expert-overlap; keep --no-shared-expert-overlap")
    entries = [entry.strip() for entry in args.devices.split(",")]
    if any(not entry.isdecimal() for entry in entries):
        parser.error("--devices must be comma-separated nonnegative NPU IDs")
    entries = [str(int(entry)) for entry in entries]
    if len(entries) not in (1, 2, 4, 8) or len(set(entries)) != len(entries):
        parser.error("--devices must contain 1, 2, 4 or 8 distinct IDs")
    args.devices = ",".join(entries)
    args.num_devices = len(entries)
    if not 1 <= args.batch_size <= args.max_num_seqs <= serve.MAX_NUM_SEQS:
        parser.error("require 1 <= batch-size <= max-num-seqs <= 64")
    if not 1 <= args.warmup_decode_steps < MAX_WARMUP_STEPS:
        parser.error(f"--warmup-decode-steps must be in [1,{MAX_WARMUP_STEPS - 1}]")
    if args.input_tokens < 1 or args.input_tokens + MAX_GENERATED_TOKENS > args.max_model_len:
        parser.error(f"require input-tokens >= 1 and max-model-len >= input-tokens + {MAX_GENERATED_TOKENS}")
    if args.max_num_batched_tokens < args.max_num_seqs or (args.kv_cache_mib is not None and args.kv_cache_mib <= 0):
        parser.error("require max-num-batched-tokens >= max-num-seqs and kv-cache-mib > 0")
    args.model = args.model or Path(BASELINE_MODEL if args.variant == "baseline" else VQ2A8_MODEL)
    args.output_dir = args.output_dir or (
        REPO_ROOT
        / f"benchmark-results/decode-{args.mode}"
        / f"{datetime.now():%Y%m%d_%H%M%S_%f}-{args.variant}-tp{args.num_devices}-b{args.batch_size}"
    )
    return args


def launch_environment(args):
    # Existing launcher variables, scoped to this standalone profiling process.
    return {
        "ASCEND_RT_VISIBLE_DEVICES": args.devices,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_PROC_BIND": "false",
        "HCCL_BUFFSIZE": "1024",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "TMPDIR": "/tmp",
        "VLLM_RPC_BASE_PATH": "/tmp",
    }


def engine_options(args):
    sizes = serve.decode_capture_sizes(args.max_num_seqs)
    additional = {
        "ascend_compilation_config": {"enable_npugraph_ex": False},
        "enable_cpu_binding": True,
        "multistream_overlap_shared_expert": args.shared_expert_overlap,
        "multistream_dsv4_dsa_overlap": args.dsa_overlap,
    }
    if args.variant == "vq2a8":
        additional.update(
            enable_flashcomm1=False,
            mix_placement=False,
        )
    options = {
        "model": str(args.model.resolve()),
        "dtype": "auto" if args.variant == "baseline" else "bfloat16",
        "load_format": "safetensors",
        "tokenizer_mode": "deepseek_v4",
        "tensor_parallel_size": args.num_devices,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "distributed_executor_backend": "mp" if args.num_devices > 1 else "uni",
        "enable_expert_parallel": args.num_devices > 1,
        "expert_placement_strategy": "linear",
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.memory_fraction,
        "block_size": 32,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "enforce_eager": False,
        "speculative_config": None,
        "generation_config": "vllm",
        "seed": 0,
        "disable_log_stats": True,
        "compilation_config": {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": sizes,
            "max_cudagraph_capture_size": sizes[-1],
            "cudagraph_num_of_warmups": 1,
        },
        "additional_config": additional,
    }
    if args.kv_cache_mib is not None:
        options["kv_cache_memory_bytes"] = args.kv_cache_mib * 1024**2
    if args.variant == "vq2a8":
        options["quantization"] = "vq2a8"
        if args.num_devices > 1:
            options["all2all_backend"] = "flashinfer_all2allv"
    return options


def request_snapshot(scheduler):
    return {
        req_id: {
            "prompt_tokens": request.num_prompt_tokens,
            "computed_tokens": request.num_computed_tokens,
            "output_tokens": request.num_output_tokens,
            "preemptions": request.num_preemptions,
        }
        for req_id, request in scheduler.requests.items()
    }


def ready_for_decode(scheduler, expected_ids, warmup_steps):
    state = request_snapshot(scheduler)
    if set(state) != expected_ids:
        raise RuntimeError("A request finished/disappeared before capture; reduce batch/input or warmup length.")
    if any(item["preemptions"] for item in state.values()):
        raise RuntimeError("KV preemption occurred; increase KV cache or reduce batch/input before profiling.")
    return (
        not scheduler.waiting
        and len(scheduler.running) == len(expected_ids)
        and all(
            item["computed_tokens"] >= item["prompt_tokens"] and item["output_tokens"] >= warmup_steps + 1
            for item in state.values()
        )
    )


@contextmanager
def decode_guard(scheduler, expected_ids, steps=1):
    """Inspect the actual schedule before dispatch; restore this instance afterward."""
    original = scheduler.schedule
    captured = []

    def schedule(*args, **kwargs):
        if len(captured) >= steps:
            raise RuntimeError(f"More than {steps} scheduler iterations in the decode window")
        before = request_snapshot(scheduler)
        output = original(*args, **kwargs)
        scheduled = output.num_scheduled_tokens
        if (
            set(scheduled) != expected_ids
            or output.total_num_scheduled_tokens != len(expected_ids)
            or any(count != 1 for count in scheduled.values())
            or output.scheduled_new_reqs
            or output.scheduled_spec_decode_tokens
            or set(before) != expected_ids
            or any(
                item["computed_tokens"] < item["prompt_tokens"] or item["output_tokens"] < 1 or item["preemptions"]
                for item in before.values()
            )
            or any(request.num_preemptions for request in scheduler.requests.values())
        ):
            raise RuntimeError("Capture rejected: expected a complete, unpreempted batch with one decode token/request")
        captured.append({"num_scheduled_tokens": dict(scheduled), "before": before})
        return output

    scheduler.schedule = schedule
    try:
        yield captured
    finally:
        scheduler.schedule = original


def start_worker_profiler(worker, trace_dir):
    # Lazy import: runs inside each worker, including multiprocessing daemons.
    import torch_npu

    if worker.profiler is not None or getattr(worker, "_decode_profiler", None) is not None:
        raise RuntimeError("A worker profiler already exists; refusing overlapping profiling sessions")
    profiler_api = torch_npu.profiler
    profiler = profiler_api.profile(
        activities=[profiler_api.ProfilerActivity.CPU, profiler_api.ProfilerActivity.NPU],
        schedule=profiler_api.schedule(wait=0, warmup=0, active=1, repeat=1),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        experimental_config=profiler_api._ExperimentalConfig(
            export_type=profiler_api.ExportType.Text,
            profiler_level=profiler_api.ProfilerLevel.Level1,
            aic_metrics=profiler_api.AiCMetrics.PipeUtilization,
            data_simplification=True,
        ),
        on_trace_ready=profiler_api.tensorboard_trace_handler(
            trace_dir, worker_name=f"rank{worker.rank}", analyse_flag=False
        ),
    )
    # Keep separate from worker.profiler: its iteration hook runs BEFORE forward.
    worker._decode_profiler = profiler
    profiler.start()
    return {
        "rank": worker.rank,
        "running": not profiler.stopped and profiler.current_action == profiler_api.ProfilerAction.RECORD_AND_SAVE,
    }


def stop_worker_profiler(worker):
    import torch_npu

    profiler = getattr(worker, "_decode_profiler", None)
    if profiler is None:
        return {"rank": worker.rank, "saved": False}
    try:
        # Advance the PROFILER after the single model step. RECORD_AND_SAVE ->
        # NONE finalizes raw data without parsing it or running another forward.
        try:
            profiler.step()
        finally:
            profiler.stop()
        return {
            "rank": worker.rank,
            "saved": profiler.stopped
            and profiler.step_num == 1
            and profiler.current_action == torch_npu.profiler.ProfilerAction.NONE,
        }
    finally:
        del worker._decode_profiler


def prepare_decode(engine, batch_size, warmup_steps):
    core = engine.engine_core.engine_core
    if core.batch_queue is not None or core.vllm_config.scheduler_config.async_scheduling:
        raise RuntimeError("Decode measurement requires synchronous scheduling without a batch queue")
    scheduler = core.scheduler
    expected_ids = set(scheduler.requests)
    if len(expected_ids) != batch_size:
        raise RuntimeError("Not all profiling requests reached the in-process scheduler")
    for step in range(MAX_WARMUP_STEPS):
        if ready_for_decode(scheduler, expected_ids, warmup_steps):
            break
        engine.step()
    else:
        raise RuntimeError("Warmup did not reach a complete decode batch within the step limit")
    return core, expected_ids, step


def capture_decode(engine, batch_size, warmup_steps, num_devices, trace_dir):
    core, expected_ids, step = prepare_decode(engine, batch_size, warmup_steps)
    scheduler = core.scheduler

    executor = core.model_executor
    executor.collective_rpc("synchronize_device")
    try:
        states = executor.collective_rpc(start_worker_profiler, args=(str(trace_dir),))
        if {state["rank"] for state in states} != set(range(num_devices)) or not all(s["running"] for s in states):
            raise RuntimeError("Profiler did not start on every TP rank")
        with decode_guard(scheduler, expected_ids) as captured:
            engine.step()
            executor.collective_rpc("synchronize_device")
    finally:
        stopped = executor.collective_rpc(stop_worker_profiler)

    if {state["rank"] for state in stopped} != set(range(num_devices)) or not all(s["saved"] for s in stopped):
        raise RuntimeError("Profiler did not finish its single-step cycle on every TP rank")

    after = request_snapshot(scheduler)
    if len(captured) != 1 or set(after) != expected_ids:
        raise RuntimeError("Expected exactly one captured decode iteration and no completed requests")
    before = captured[0]["before"]
    if any(
        after[key]["output_tokens"] != before[key]["output_tokens"] + 1
        or after[key]["computed_tokens"] != before[key]["computed_tokens"] + 1
        or after[key]["preemptions"]
        for key in expected_ids
    ):
        raise RuntimeError("Capture failed verification: each request must advance by exactly one decode token")
    return {
        "captured_decode_steps": 1,
        "actual_batch_size": len(expected_ids),
        "unprofiled_engine_steps": step,
        "worker_profiler_states": states,
        "worker_profiler_stop_states": stopped,
        **captured[0],
        "after": after,
    }


def measure_decode(engine, batch_size, warmup_steps, steps, *, clock=time.perf_counter):
    """Time complete decode steps, including host submission and the final worker sync."""
    core, expected_ids, warmup_engine_steps = prepare_decode(engine, batch_size, warmup_steps)
    before = request_snapshot(core.scheduler)
    core.model_executor.collective_rpc("synchronize_device")
    with decode_guard(core.scheduler, expected_ids, steps=steps) as captured:
        started = clock()
        for _ in range(steps):
            engine.step()
        core.model_executor.collective_rpc("synchronize_device")
        duration = clock() - started
    after = request_snapshot(core.scheduler)
    if (
        len(captured) != steps
        or set(after) != expected_ids
        or any(
            after[key]["computed_tokens"] != before[key]["computed_tokens"] + steps
            or after[key]["output_tokens"] != before[key]["output_tokens"] + steps
            or after[key]["preemptions"]
            for key in expected_ids
        )
    ):
        raise RuntimeError("Decode measurement rejected: batch changed or token progress differs from measured steps")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Decode duration must be finite and positive")
    tokens = sum(after[key]["output_tokens"] - before[key]["output_tokens"] for key in expected_ids)
    return {
        "duration_s": duration,
        "decode_steps": steps,
        "actual_batch_size": len(expected_ids),
        "decode_output_tokens": tokens,
        "decode_output_throughput": tokens / duration,
        "mean_decode_step_ms": duration * 1000 / steps,
        "prefill_and_warmup_engine_steps": warmup_engine_steps,
        "before": before,
        "after": after,
    }


def measure_repeats(engine, prompts, params, args, report):
    # Reuse the loaded model, but reset requests/KV positions for each repeat.
    # Prefix caching is disabled, so each batch has its own untimed prefill.
    report["runs"] = []
    for repeat in range(1, args.repeats + 1):
        request_ids = []
        try:
            for index, prompt in enumerate(prompts):
                request_id = f"throughput-{repeat}-{index}"
                engine.add_request(request_id, {"prompt_token_ids": prompt}, params)
                request_ids.append(request_id)
            result = measure_decode(engine, args.batch_size, args.warmup_decode_steps, args.decode_steps)
            report["runs"].append({"repeat": repeat, **result})
            print(
                f"DECODE_THROUGHPUT repeat={repeat} batch={result['actual_batch_size']} "
                f"steps={result['decode_steps']} decode TPS={result['decode_output_throughput']:.2f}",
                flush=True,
            )
        finally:
            engine.abort_request(request_ids)
    report["median_decode_output_throughput"] = statistics.median(
        run["decode_output_throughput"] for run in report["runs"]
    )


def make_prompts(config, args):
    # Identical token IDs for both models; exclude declared BOS/EOS/PAD. No tokenizer
    # decoding/encoding round trip that could change the requested input length.
    special = set()
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        values = config.get(key)
        special.update(values if isinstance(values, list) else [values])
    candidates = [token for token in range(min(config["vocab_size"], PROMPT_VOCAB_LIMIT)) if token not in special]
    if not candidates:
        raise ValueError("No usable prompt token IDs in model config")
    rng = random.Random(0)
    return [[rng.choice(candidates) for _ in range(args.input_tokens)] for _ in range(args.batch_size)]


def trace_directories(output_dir, num_devices):
    directories = sorted(path for path in (output_dir / "traces").glob("**/*_ascend_pt") if path.is_dir())
    if len(directories) != num_devices:
        raise RuntimeError("Expected one Ascend profiler trace directory per TP rank; inspect profiler export logs")
    return directories


def verify_trace_exports(output_dir, num_devices):
    directories = trace_directories(output_dir, num_devices)
    traces = [path / "ASCEND_PROFILER_OUTPUT/trace_view.json" for path in directories]
    if any(not path.is_file() or path.stat().st_size == 0 for path in traces):
        raise RuntimeError("Missing/empty trace_view.json: profiler export/analysis did not complete on every rank")
    return [str(path.resolve()) for path in traces]


def analyse_trace_exports(output_dir, num_devices):
    if multiprocessing.current_process().daemon:
        raise RuntimeError("Offline trace analysis must run outside daemon workers")
    directories = trace_directories(output_dir, num_devices)
    # Analysis may spawn subprocesses; only call after the engine has shut down.
    from torch_npu.profiler.profiler import analyse

    for directory in directories:
        print(f"DECODE_PROFILE_ANALYSE={directory}", flush=True)
        analyse(str(directory.resolve()))
    # torch_npu can log analysis errors without raising, so verify every export.
    return verify_trace_exports(output_dir, num_devices)


def run(args, report):
    # Lazy imports keep --help/--dry-run and unit tests independent of NPU packages.
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.executor import Executor

    serve.check_native_dependencies()
    if args.variant == "vq2a8":
        preflight = serve.parse_args(
            [
                "--model",
                str(args.model),
                "--ep-size",
                str(args.num_devices),
                "--max-num-seqs",
                str(args.max_num_seqs),
                "--max-model-len",
                str(args.max_model_len),
                "--max-num-batched-tokens",
                str(args.max_num_batched_tokens),
                "--memory-fraction",
                str(args.memory_fraction),
                *(["--kv-cache-mib", str(args.kv_cache_mib)] if args.kv_cache_mib is not None else []),
                "--no-dspark",
                "--dsa-overlap" if args.dsa_overlap else "--no-dsa-overlap",
            ]
        )
        serve.build_command(preflight)
        from tools.tests.vq2a8_benchmark_common import runtime_contract

        name, schema = runtime_contract()
        report["operator"] = {"name": name, "schema": schema}
        report["artifacts"] = serve.check_gs32_dependencies()
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    prompts = make_prompts(config, args)
    report["model_config_sha256"] = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    report["prompt_token_ids_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    report["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "torch-npu", "vllm")}
    vllm_config = EngineArgs(**report["engine_options"]).create_engine_config()
    # Unlike a server's busy loop, InprocClient only executes when step() is called.
    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=Executor.get_class(vllm_config),
        log_stats=False,
        multiprocess_mode=False,
    )
    try:
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=MAX_GENERATED_TOKENS, detokenize=False)
        if args.mode == "throughput":
            measure_repeats(engine, prompts, params, args, report)
            return
        for index, prompt in enumerate(prompts):
            engine.add_request(f"profile-{index}", {"prompt_token_ids": prompt}, params)
        report.update(
            capture_decode(
                engine,
                args.batch_size,
                args.warmup_decode_steps,
                args.num_devices,
                (args.output_dir / "traces").resolve(),
            )
        )
        report["capture_status"] = "complete"
    finally:
        engine.engine_core.shutdown()


def main(argv=None):
    args = parse_args(argv)
    report = {
        "status": "planned",
        "mode": args.mode,
        "variant": args.variant,
        "scope": (
            "Warmed fixed-batch engine decode throughput without profiler, prefill, HTTP or detokenization"
            if args.mode == "throughput"
            else "One real offline decode iteration per TP rank; not an HTTP TPOT benchmark"
        ),
        "devices": args.devices,
        "requested_batch_size": args.batch_size,
        "input_tokens": args.input_tokens,
        "warmup_decode_steps": args.warmup_decode_steps,
        "engine_options": engine_options(args),
        "environment": launch_environment(args),
    }
    if args.mode == "throughput":
        report.update(
            decode_steps=args.decode_steps,
            repeats=args.repeats,
            timing_scope=(
                "Host wall time for engine.step() calls after all requests finish prefill and decode warmup; "
                "includes scheduling checks, model execution, communication, sampling "
                "and final worker synchronization. "
                "Initial worker synchronization, prefill, warmup, model load and graph capture are excluded."
            ),
            decode_output_throughput_definition=(
                "Sum of verified generated-token deltas across the batch / measured decode wall time in seconds; "
                "tokens are counted once, not once per TP rank"
            ),
        )
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") != "0":
        raise ValueError("Unset ASCEND_LAUNCH_BLOCKING before profiling normal asynchronous operator execution")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.update(report["environment"])
    report["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    report["worktree"] = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True)
    report["status"] = "running"
    summary = args.output_dir / "summary.json"
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    marker = "DECODE_THROUGHPUT" if args.mode == "throughput" else "DECODE_PROFILE"
    print(f"{marker}_DIR={args.output_dir.resolve()}", flush=True)
    try:
        run(args, report)
        if args.mode == "profile":
            report["analysis_status"] = "running"
            summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report["trace_files"] = analyse_trace_exports(args.output_dir, args.num_devices)
            report["analysis_status"] = "complete"
        report["status"] = "complete"
    except BaseException as error:
        if report.get("analysis_status") == "running":
            report["analysis_status"] = "failed"
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{marker}_STATUS={report['status']} SUMMARY={summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
