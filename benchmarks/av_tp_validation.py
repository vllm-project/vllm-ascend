# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Compare AV OFF/ON in separate processes using the same pure-TP workload.

Run in a matching vLLM Ascend NPU environment, for example:
    python benchmarks/av_tp_validation.py --av off --label baseline --output off.json
    python benchmarks/av_tp_validation.py --av on --label candidate --output on.json

The caller should set the existing upstream
VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=1024 for both runs. Startup,
graph capture, AV cost profiling, warmup and statistics are outside timing.
Cost curves and acceptance probabilities are left unchanged.

Use --token-trace trace.json to save every measured iteration's output token
IDs per request after its timed generate call. Trace collection and the final
trace-file write are outside timing; warmup and diagnostic outputs are excluded.
Proposed draft tokens include drafts not verified by the target. The verified
counter measures actual draft verification, so verified/proposed is retention,
not the draft acceptance rate (accepted/proposed).

--diagnose registers a worker extension for named diagnostic RPCs. Use it in
a separate diagnostic process; formal performance runs should omit the flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

TASKS = (
    "Explain how to investigate a slow database query, with concrete examples.",
    "Write a Python function that merges overlapping intervals and explain it.",
    "Compare solar and wind power for a small town, including their limitations.",
    "Describe how to plan a reliable backup and recovery process for a team.",
)
CONTEXT = (
    "A research team is preparing practical guidance for readers with varied experience. "
    "The guidance should use clear language, state assumptions, and include examples. "
    "Consider accuracy, resource costs, and how to check that each proposed step works. "
)
SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens",
    "vllm:spec_decode_num_verified_tokens",
)
MAX_NUM_SEQS = 32
MAX_MODEL_LEN = 2048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/share/weight/DeepSeek-V4-Flash-w8a8-mtp")
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--av", choices=("off", "on"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-trace", type=Path, help="Save complete output token IDs outside timed generation")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8])
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--diagnose", action="store_true", help="Run one untimed AV diagnostic batch after measurement")
    args = parser.parse_args()
    if args.tp < 1 or not all(1 <= size <= MAX_NUM_SEQS for size in args.batch_sizes):
        parser.error(f"--tp must be positive and --batch-sizes must be in [1, {MAX_NUM_SEQS}]")
    if min(args.input_len, args.output_len, args.iterations) < 1 or args.warmup < 0:
        parser.error("lengths and iterations must be positive; warmup must be nonnegative")
    if args.input_len + args.output_len > MAX_MODEL_LEN:
        parser.error(f"input-len + output-len must not exceed max_model_len={MAX_MODEL_LEN}")
    if args.token_trace is not None and args.token_trace.resolve() == args.output.resolve():
        parser.error("--token-trace and --output must use different paths")
    return args


def make_prompts(tokenizer: Any, count: int, length: int) -> list[dict[str, Any]]:
    context = tokenizer.encode(CONTEXT, add_special_tokens=False)
    prompts = []
    for index in range(count):
        ending = f"\nTask {index + 1}: {TASKS[index % len(TASKS)]}\nAnswer in detail:\n"
        suffix = tokenizer.encode(ending, add_special_tokens=False)
        if len(suffix) >= length:
            raise ValueError("--input-len is too short to preserve the task ending")
        prefix_length = length - len(suffix)
        prefix = (context * (prefix_length // len(context) + 1))[:prefix_length]
        prompts.append({"prompt_token_ids": prefix + suffix})
    return prompts


def counters(llm: Any) -> dict[str, int]:
    try:
        metrics = llm.get_metrics()
    except (AttributeError, NotImplementedError, RuntimeError) as error:
        print(f"Speculative counters unavailable: {error}", flush=True)
        return {}
    values = {}
    for metric in metrics:
        if metric.name in SPEC_COUNTERS:
            values[metric.name] = values.get(metric.name, 0) + int(metric.value)
    return values


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def set_diagnostic_logging(worker: Any, enable: bool) -> None:
    # Imported in the worker after distributed initialization, not during spawn.
    from vllm.distributed import get_world_group

    if get_world_group().rank_in_group != 0:
        return
    logger = logging.getLogger("vllm.logger")
    if enable:
        if hasattr(worker, "_av_diagnostic_logging_state"):
            return
        handlers = {}
        current = logger
        while current is not None:
            for handler in current.handlers:
                handlers.setdefault(handler, handler.level)
            current = current.parent
        worker._av_diagnostic_logging_state = (logger.level, handlers)
        logger.setLevel(logging.DEBUG)
        for handler in handlers:
            handler.setLevel(logging.DEBUG)
    else:
        state = getattr(worker, "_av_diagnostic_logging_state", None)
        if state is None:
            return
        level, handlers = state
        logger.setLevel(level)
        for handler, level in handlers.items():
            handler.setLevel(level)
        del worker._av_diagnostic_logging_state


class AVDiagnosticWorkerExtension:
    def set_av_diagnostic_logging(self, enable: bool) -> None:
        set_diagnostic_logging(self, enable)


def main() -> None:
    args = parse_args()
    # Import only in the entry process; --help does not require vLLM or NPU libraries.
    from vllm import LLM, SamplingParams

    engine = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": False,
        "quantization": "ascend",
        "tokenizer_mode": "deepseek_v4",
        "block_size": 128,
        "attention_config": {"indexer_kv_dtype": "int8"},
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
        "speculative_config": {
            "method": "mtp",
            "num_speculative_tokens": 5,
            "enable_adaptive_verification": args.av == "on",
        },
        "seed": 0,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": 4096,
        "disable_log_stats": False,
    }
    if args.diagnose:
        engine["worker_extension_cls"] = f"{Path(__file__).stem}.AVDiagnosticWorkerExtension"
    llm = LLM(**engine)
    prompts = make_prompts(llm.get_tokenizer(), max(args.batch_sizes), args.input_len)
    sampling = SamplingParams(temperature=0, ignore_eos=True, max_tokens=args.output_len, detokenize=False)
    report = {
        "label": args.label,
        "model": args.model,
        "tp": args.tp,
        "av": args.av,
        "engine": engine,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "results": [],
    }
    token_trace = None
    if args.token_trace is not None:
        token_trace = {
            "label": args.label,
            "model": args.model,
            "tp": args.tp,
            "av": args.av,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "batches": [],
        }
    for batch_size in args.batch_sizes:
        batch = prompts[:batch_size]
        for _ in range(args.warmup):
            llm.generate(batch, sampling, use_tqdm=False)
        before = counters(llm)
        latencies, actual_tokens = [], 0
        output_hashes = []
        batch_trace = None
        if token_trace is not None:
            batch_trace = {
                "batch_size": batch_size,
                "prompt_token_sha256": hashlib.sha256(json.dumps(batch).encode()).hexdigest(),
                "prompt_token_ids": [prompt["prompt_token_ids"] for prompt in batch],
                "iterations": [],
            }
            token_trace["batches"].append(batch_trace)
        for iteration in range(args.iterations):
            start = time.perf_counter()
            outputs = llm.generate(batch, sampling, use_tqdm=False)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)
            if len(outputs) != batch_size:
                raise RuntimeError(f"Expected {batch_size} requests, received {len(outputs)}")
            traced_requests = [] if batch_trace is not None else None
            for output in outputs:
                if len(output.outputs) != 1 or len(output.outputs[0].token_ids) != args.output_len:
                    raise RuntimeError("Generation did not return the requested output token count")
                actual_tokens += len(output.outputs[0].token_ids)
                if iteration == 0:
                    payload = json.dumps(list(output.outputs[0].token_ids)).encode()
                    output_hashes.append(hashlib.sha256(payload).hexdigest())
                if traced_requests is not None:
                    token_ids = list(output.outputs[0].token_ids)
                    traced_requests.append(
                        {
                            "request_index": len(traced_requests),
                            "request_id": output.request_id,
                            "token_ids": token_ids,
                            "output_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
                        }
                    )
            if batch_trace is not None:
                batch_trace["iterations"].append({"iteration": iteration, "requests": traced_requests})
        after = counters(llm)
        delta = {name: after[name] - before[name] for name in after.keys() & before.keys()}
        drafts, proposed, accepted = (delta.get(name, 0) for name in SPEC_COUNTERS[:3])
        verified = delta.get(SPEC_COUNTERS[3])
        result = {
            "batch_size": batch_size,
            "latencies_s": latencies,
            "p50_latency_s": percentile(latencies, 0.5),
            "p90_latency_s": percentile(latencies, 0.9),
            "actual_output_tokens": actual_tokens,
            "output_tokens_per_s": actual_tokens / sum(latencies),
            "spec_counter_deltas": delta,
            "mean_acceptance_length": 1 + accepted / drafts if drafts else None,
            "draft_acceptance_rate": accepted / proposed if proposed else None,
            "proposed_draft_tokens": delta.get(SPEC_COUNTERS[1]),
            "accepted_draft_tokens": delta.get(SPEC_COUNTERS[2]),
            "actual_verified_draft_tokens": verified,
            "verified_to_proposed_ratio": verified / proposed if verified is not None and proposed else None,
            "first_iteration_output_sha256": output_hashes,
            "prompt_token_sha256": hashlib.sha256(json.dumps(batch).encode()).hexdigest(),
        }
        report["results"].append(result)
        print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)
    if token_trace is not None:
        args.token_trace.parent.mkdir(parents=True, exist_ok=True)
        args.token_trace.write_text(json.dumps(token_trace, indent=2) + "\n", encoding="utf-8")
        print(f"Saved token trace {args.token_trace}", flush=True)
    if args.diagnose and args.av == "on":
        print("AV_DIAGNOSTIC_BEGIN", flush=True)
        try:
            llm.collective_rpc("set_av_diagnostic_logging", args=(True,))
            llm.generate(prompts[: args.batch_sizes[0]], sampling, use_tqdm=False)
        finally:
            llm.collective_rpc("set_av_diagnostic_logging", args=(False,))
            print("AV_DIAGNOSTIC_END", flush=True)


if __name__ == "__main__":
    main()
