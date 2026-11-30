#!/usr/bin/env python3
"""Offline prefill-only / decode-only performance baseline benchmark for vLLM (Ascend NPU).

This script mirrors the cann-recipes-infer scheme: everything is driven by a
YAML config file, so prefill/decode single-side service baselines can be
measured offline without launching a server.

Modes (selected by ``test_mode`` / ``skip_prefill`` / ``max_new_tokens``):

* ``prefill_only`` (skip_prefill=false, max_new_tokens=1)
    Prefill runs normally; max_new_tokens=1 makes the decode loop empty.
    The baseline is prefill latency / prefill throughput (TTFT based).

* ``decode_only`` (skip_prefill=true)
    The DecodeBenchConnector fills the KV cache with dummy values, so each
    request enters decode directly with a fake KV history of
    ``input_max_len`` tokens (prefill compute is fully skipped, like the
    recipes' zero-filled KDA/MLA caches). Generated text is garbage; only
    decode timing is meaningful.

* ``decode_shared_prefix``
    Online-equivalent prefix sharing: one real prefill populates the prefix
    cache, then the measured batch (identical prompts) hits the shared
    blocks and decodes at FULL ``input_max_len`` context with only ~1
    private block per request -> full-concurrency decode without the
    batch_size x input_max_len KV cost. Requires enable_prefix_caching.

* ``full``
    Normal prefill + decode; both phases are reported separately.

Usage:
    python3 vllm_infer.py --config config/kimi_k3_prefill_only_8p.yaml
    python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml \
        --batch-size 16 --input-max-len 4096 --max-new-tokens 128
"""

import argparse
import copy
import json
import os
import statistics
import sys
import time
from datetime import datetime

# Make decode_bench_shared.py (custom KV connector module passed via
# kv_connector_module_path) importable in this process and in spawned
# EngineCore/worker child processes.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_PROMPT = (
    "An attention function can be described as mapping a query and a set of "
    "key-value pairs to an output, where the query, keys, values, and output "
    "are all vectors. The output is"
)

DEFAULT_CONFIG = {
    "model_name": "kimi_k3",
    "model_path": "",
    "draft_model_path": "",  # set to enable speculative decoding
    "devices": "0,1,2,3,4,5,6,7",
    "test_mode": "auto",  # auto | prefill_only | decode_only | full
    "output_dir": "results",
    "warmup": False,  # run one unmeasured warmup round before the test
    "env": {},  # env vars applied before vllm import (e.g. VLLM_USE_V2_MODEL_RUNNER)
    "engine_config": {},  # free-form kwargs passed to vllm.LLM(...)
    "speculative_config": {  # used only when draft_model_path is set
        "method": "dspark",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": None,  # default: tensor_parallel_size
    },
    "decode_bench": {  # DecodeBenchConnector options (decode_only mode)
        "fill_mean": 0.015,
        "fill_std": 0.0,
    },
    "data_config": {
        "dataset": "default",  # "default" or path to .txt / .json ({"text": ...})
        "input_max_len": 8192,
        "max_new_tokens": 1,  # 1 => prefill-only
        "batch_size": 8,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 1024,
        "ignore_eos": True,  # guarantee max_new_tokens decode steps
    },
}


def deep_update(base, override):
    """Recursively merge ``override`` into ``base`` (dicts only)."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = deep_update(copy.deepcopy(DEFAULT_CONFIG), user_cfg)

    data = cfg["data_config"]
    if not cfg["model_path"]:
        raise ValueError("model_path must be set in the config file")

    # Resolve test mode.
    mode = cfg["test_mode"]
    if mode == "auto":
        mode = (
            "decode_only"
            if user_cfg.get("skip_prefill")
            else ("prefill_only" if data["max_new_tokens"] == 1 else "full")
        )
    cfg["test_mode"] = mode
    cfg = resolve_mode(cfg)

    print(
        f"[config] test_mode={mode} skip_prefill={mode == 'decode_only'} "
        f"model={cfg['model_path']} draft={cfg['draft_model_path'] or 'none'} "
        f"input_max_len={data['input_max_len']} "
        f"max_new_tokens={data['max_new_tokens']} batch_size={data['batch_size']}"
    )
    return cfg


def resolve_mode(cfg):
    """Validate test_mode and apply the mode's max_new_tokens constraints."""
    mode = cfg["test_mode"]
    if mode not in ("prefill_only", "decode_only", "decode_shared_prefix", "full"):
        raise ValueError(f"invalid test_mode: {mode}")
    data = cfg["data_config"]
    if mode == "prefill_only" and data["max_new_tokens"] != 1:
        data["max_new_tokens"] = 1
        print("[config] prefill_only mode: force max_new_tokens=1")
    if mode in ("decode_only", "decode_shared_prefix") and data["max_new_tokens"] < 2:
        data["max_new_tokens"] = 256
        print(f"[config] {mode} mode: force max_new_tokens>=2 (256)")
    return cfg


def load_seed_text(dataset):
    """Load the seed prompt text used to build fixed-length token inputs."""
    if dataset in ("default", "", None):
        return DEFAULT_PROMPT
    if dataset.endswith(".json"):
        with open(dataset, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "text" in payload:
            return payload["text"]
        if isinstance(payload, list) and payload:
            return payload[0].get("text", str(payload[0]))
        raise ValueError(f"unsupported json dataset format: {dataset}")
    with open(dataset, encoding="utf-8") as f:
        return f.read().strip()


def build_token_prompts(tokenizer, seed_text, input_max_len, batch_size):
    """Build batch_size prompts of exactly input_max_len token ids each."""
    ids = tokenizer.encode(seed_text)
    if not ids:
        raise ValueError("seed prompt tokenized to 0 tokens")
    repeats = (input_max_len + len(ids) - 1) // len(ids)
    prompt_ids = (ids * repeats)[:input_max_len]
    print(f"[data] seed prompt {len(ids)} tokens -> tiled to {len(prompt_ids)} tokens x {batch_size} requests")
    return {"prompt_token_ids": list(prompt_ids)}


def build_llm_kwargs(cfg):
    """Assemble vllm.LLM kwargs from engine_config + mode-specific additions."""
    data = cfg["data_config"]
    engine = dict(cfg["engine_config"])
    engine.setdefault("model", cfg["model_path"])
    engine.setdefault("trust_remote_code", True)
    engine.setdefault("seed", data["seed"])
    engine.setdefault("gpu_memory_utilization", 0.9)
    engine.setdefault("max_num_seqs", max(data["batch_size"], 8))
    engine.setdefault("enable_prefix_caching", False)
    engine.setdefault("max_model_len", data["input_max_len"] + data["max_new_tokens"] + 512)

    tp = engine.get("tensor_parallel_size", 1)
    if tp > 1:
        engine.setdefault("distributed_executor_backend", "mp")
        engine.setdefault("enable_expert_parallel", True)

    # LLM() forces disable_log_stats=True unless explicitly overridden, which
    # stops IterationStats from filling queued/scheduled/first/last token
    # timestamps -> all per-request phase metrics would read 0.
    engine.setdefault("disable_log_stats", False)

    if cfg["draft_model_path"]:
        if not os.path.isdir(cfg["draft_model_path"]):
            # e.g. /mnt/share11 not mounted: degrade instead of crashing so the
            # non-spec baseline still runs; numbers then exclude spec decoding.
            print(
                f"[engine] WARNING: draft_model_path "
                f"{cfg['draft_model_path']} is not accessible, "
                f"speculative decoding is DISABLED for this run"
            )
            cfg["draft_model_path"] = ""
        else:
            spec = dict(cfg["speculative_config"])
            spec.setdefault("model", cfg["draft_model_path"])
            if spec.get("draft_tensor_parallel_size") is None:
                spec["draft_tensor_parallel_size"] = tp
            engine["speculative_config"] = spec
            print(f"[engine] speculative decoding enabled: {spec}")

    if cfg["test_mode"] == "decode_only":
        # Prefill is skipped: DecodeBenchConnector dummy-fills the KV cache so
        # requests enter decode directly with a fake input_max_len history.
        # The shared subclass (decode_bench_shared.py) additionally enables
        # intra-wave prefix sharing for hybrid (FA + KDA/Mamba-align) models:
        # without it the align-mode mamba blocks carry no hashes, the hybrid
        # prefix lookup collapses to 0, and identical requests each hold a
        # full ISL copy of the KV -- overflowing the pool and splitting the
        # batch into waves (observed 268.8 s vs ~80 s for bs45/ISL131072).
        bench = cfg["decode_bench"]
        engine["kv_transfer_config"] = {
            "kv_connector": "DecodeBenchSharedConnector",
            "kv_connector_module_path": "decode_bench_shared",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "fill_mean": bench["fill_mean"],
                "fill_std": bench["fill_std"],
            },
        }
    if cfg["test_mode"] == "decode_shared_prefix":
        # Online-equivalent prefix sharing: one real prefill populates the
        # prefix cache; the measured batch then hits the shared blocks and
        # decodes at full input_max_len context with only ~1 private block
        # per request. NOTE: a kv_connector's external blocks bypass the
        # block hash table, so dummy-fill + prefix_caching would NOT dedup.
        if not engine.get("enable_prefix_caching"):
            engine["enable_prefix_caching"] = True
            print("[engine] decode_shared_prefix mode: force enable_prefix_caching=True")
    if (
        cfg["test_mode"] in ("decode_only", "decode_shared_prefix")
        and "compilation_config" not in engine
        and not engine.get("enforce_eager")
    ):
        spec_tokens = 0
        if cfg["draft_model_path"]:
            spec_tokens = cfg["speculative_config"].get("num_speculative_tokens", 0)
        sizes = sorted({1, 2, 4, 8, 16, 32, data["batch_size"], data["batch_size"] + spec_tokens})
        engine["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": sizes,
        }
    return engine


def extract_request_metrics(output):
    """Pull per-request phase timings (seconds) from a RequestOutput."""
    m = output.metrics
    gen_tokens = len(output.outputs[0].token_ids) if output.outputs else 0
    prompt_tokens = len(output.prompt_token_ids or [])
    if m is not None and m.first_token_ts > 0 and m.scheduled_ts > 0:
        prefill_t = m.first_token_ts - m.scheduled_ts
        decode_t = (m.last_token_ts - m.first_token_ts) if m.last_token_ts > 0 else 0.0
        queued_ts, scheduled_ts = m.queued_ts, m.scheduled_ts
        first_ts, last_ts = m.first_token_ts, m.last_token_ts
    else:  # timestamps unavailable -> degenerate single-value fallback
        prefill_t = decode_t = 0.0
        queued_ts = scheduled_ts = first_ts = last_ts = 0.0

    spec = None
    if output.outputs and output.outputs[0].spec_decode_metrics is not None:
        s = output.outputs[0].spec_decode_metrics
        hist = list(s.histogram)
        accepted = sum(j * c for j, c in enumerate(hist))
        steps = sum(hist)
        spec = {
            "num_draft_tokens": s.num_draft_tokens,
            "accepted_draft_tokens": accepted,
            "verify_steps": steps,
            "accept_rate": accepted / s.num_draft_tokens if s.num_draft_tokens else 0.0,
            "avg_accept_len": accepted / steps + 1 if steps else 1.0,
        }
    return {
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "prefill_time": prefill_t,
        "decode_time": decode_t,
        "queued_ts": queued_ts,
        "scheduled_ts": scheduled_ts,
        "first_token_ts": first_ts,
        "last_token_ts": last_ts,
        "spec": spec,
    }


def summarize(outputs, cfg, wall_time):
    """Aggregate per-request metrics into the mode-specific baseline report."""
    data = cfg["data_config"]
    reqs = [extract_request_metrics(o) for o in outputs]
    mode = cfg["test_mode"]
    batch = data["batch_size"]

    total_prompt_tokens = sum(r["prompt_tokens"] for r in reqs)
    total_gen_tokens = sum(r["gen_tokens"] for r in reqs)
    prefill_times = [r["prefill_time"] for r in reqs if r["prefill_time"] > 0]
    decode_times = [r["decode_time"] for r in reqs if r["gen_tokens"] > 1]

    report = {
        "mode": mode,
        "batch_size": batch,
        "input_max_len": data["input_max_len"],
        "max_new_tokens": data["max_new_tokens"],
        "total_prompt_tokens": total_prompt_tokens,
        "total_gen_tokens": total_gen_tokens,
        "wall_time_s": wall_time,
        "engine_window_s": None,
        "requests": reqs,
    }

    valid_ts = [r for r in reqs if r["last_token_ts"] > 0]
    if valid_ts:
        t_start = min(r["queued_ts"] if r["queued_ts"] else r["scheduled_ts"] for r in valid_ts)
        t_end = max(r["last_token_ts"] for r in valid_ts)
        report["engine_window_s"] = t_end - t_start

    if prefill_times and mode not in ("decode_only", "decode_shared_prefix"):
        # Prefill-only / full: prefill latency + throughput.
        window = None
        if valid_ts:
            window = max(r["first_token_ts"] for r in valid_ts) - min(r["scheduled_ts"] for r in valid_ts)
        report["prefill"] = {
            "latency_ms_mean": statistics.mean(prefill_times) * 1000,
            "latency_ms_min": min(prefill_times) * 1000,
            "latency_ms_max": max(prefill_times) * 1000,
            "ttft_ms_mean": statistics.mean(prefill_times) * 1000,
            "window_s": window,
            "throughput_tok_s_window": (total_prompt_tokens / window if window and window > 0 else None),
            "throughput_tok_s_sum": (total_prompt_tokens / sum(prefill_times) if sum(prefill_times) > 0 else None),
        }

    if decode_times:
        # Decode: per-token latency over the (gen_tokens - 1) decode steps.
        per_token = [r["decode_time"] / (r["gen_tokens"] - 1) for r in reqs if r["gen_tokens"] > 1]
        window = None
        if valid_ts:
            window = max(r["last_token_ts"] for r in valid_ts) - min(r["first_token_ts"] for r in valid_ts)
        report["decode"] = {
            "steps_measured": data["max_new_tokens"] - 1,
            "per_token_ms_mean": statistics.mean(per_token) * 1000,
            "per_token_ms_min": min(per_token) * 1000,
            "per_token_ms_max": max(per_token) * 1000,
            "window_s": window,
            "throughput_tok_s_window": ((total_gen_tokens - batch) / window if window and window > 0 else None),
            "tpot_ms_mean": statistics.mean(per_token) * 1000,
        }
        if mode in ("decode_only", "decode_shared_prefix") and valid_ts:
            # Full decode window including the first step that runs over the
            # dummy-filled (decode_only) or prefix-shared (decode_shared_prefix)
            # input_max_len KV history.
            full_window = max(r["last_token_ts"] for r in valid_ts) - min(r["scheduled_ts"] for r in valid_ts)
            incl_first = [full_window / r["gen_tokens"] for r in valid_ts]
            report["decode"].update(
                {
                    "steps_measured_full": data["max_new_tokens"],
                    "window_full_s": full_window,
                    "per_token_ms_incl_first_mean": statistics.mean(incl_first) * 1000,
                    "throughput_tok_s_full_window": (total_gen_tokens / full_window if full_window > 0 else None),
                }
            )

    specs = [r["spec"] for r in reqs if r["spec"]]
    if specs:
        drafted = sum(s["num_draft_tokens"] for s in specs)
        accepted = sum(s["accepted_draft_tokens"] for s in specs)
        steps = sum(s["verify_steps"] for s in specs)
        report["speculative"] = {
            "draft_tokens": drafted,
            "accepted_draft_tokens": accepted,
            "verify_steps": steps,
            "accept_rate": accepted / drafted if drafted else 0.0,
            "avg_accept_len": accepted / steps + 1 if steps else 1.0,
        }
    return report


def print_report(report):
    mode = report["mode"]
    print("\n" + "=" * 72)
    print(
        f" Benchmark result: {mode}  "
        f"(bs={report['batch_size']}, isl={report['input_max_len']}, "
        f"osl={report['max_new_tokens']})"
    )
    print("=" * 72)
    print(f" total prompt tokens : {report['total_prompt_tokens']}")
    print(f" total gen tokens    : {report['total_gen_tokens']}")
    print(f" wall time           : {report['wall_time_s']:.3f} s")
    if report["engine_window_s"] is not None:
        print(f" engine window       : {report['engine_window_s']:.3f} s")

    if "prefill" in report:
        p = report["prefill"]
        print(
            f" [prefill] latency mean/min/max : "
            f"{p['latency_ms_mean']:.1f} / {p['latency_ms_min']:.1f} / "
            f"{p['latency_ms_max']:.1f} ms"
        )
        if p["window_s"]:
            print(f" [prefill] batch window         : {p['window_s']:.3f} s")
        if p["throughput_tok_s_window"]:
            print(f" [prefill] throughput (window)  : {p['throughput_tok_s_window']:.1f} tok/s")
        if p["throughput_tok_s_sum"]:
            print(f" [prefill] throughput (sum)     : {p['throughput_tok_s_sum']:.1f} tok/s")

    if "decode" in report:
        d = report["decode"]
        print(
            f" [decode]  per-token latency mean/min/max : "
            f"{d['per_token_ms_mean']:.2f} / {d['per_token_ms_min']:.2f} / "
            f"{d['per_token_ms_max']:.2f} ms/token"
        )
        if d["window_s"]:
            print(f" [decode]  batch window                   : {d['window_s']:.3f} s")
        if d["throughput_tok_s_window"]:
            print(f" [decode]  throughput (window)            : {d['throughput_tok_s_window']:.1f} tok/s")
        if "per_token_ms_incl_first_mean" in d:
            print(
                f" [decode]  per-token latency incl. 1st step: "
                f"{d['per_token_ms_incl_first_mean']:.2f} ms/token "
                f"(window {d['window_full_s']:.3f} s, "
                f"throughput {d['throughput_tok_s_full_window']:.1f} tok/s)"
            )

    if "speculative" in report:
        s = report["speculative"]
        print(f" [spec]    accept rate  : {s['accept_rate']:.4f}")
        print(f" [spec]    accept length: {s['avg_accept_len']:.4f}")
    print("=" * 72 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="vllm offline prefill/decode benchmark")
    parser.add_argument("--config", type=str, required=True, help="YAML config file (see config/*.yaml)")
    parser.add_argument("--model", type=str, default=None, help="override model_path")
    parser.add_argument(
        "--draft-model", type=str, default=None, help="override draft_model_path (empty string to disable)"
    )
    parser.add_argument("--tp", type=int, default=None, help="override tensor_parallel_size")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--input-max-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="alias: --max-new-token")
    parser.add_argument("--max-new-token", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--skip-prefill", action="store_true", default=None, help="force decode-only mode")
    parser.add_argument("--no-skip-prefill", dest="skip_prefill", action="store_false")
    parser.add_argument("--profile", action="store_true", help="enable torch profiler around the measured run")
    parser.add_argument("--dry-run", action="store_true", help="validate config / engine args without loading weights")
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def apply_cli_overrides(cfg, args):
    if args.model:
        cfg["model_path"] = args.model
    if args.draft_model is not None:
        cfg["draft_model_path"] = args.draft_model
    if args.tp is not None:
        cfg["engine_config"]["tensor_parallel_size"] = args.tp
    data = cfg["data_config"]
    if args.batch_size:
        data["batch_size"] = args.batch_size
    if args.input_max_len:
        data["input_max_len"] = args.input_max_len
    tokens = args.max_new_tokens if args.max_new_tokens is not None else args.max_new_token
    if tokens is not None:
        data["max_new_tokens"] = tokens
        if cfg["test_mode"] == "auto":
            cfg["test_mode"] = "prefill_only" if tokens == 1 else "full"
    if args.skip_prefill is not None:
        cfg["test_mode"] = (
            "decode_only" if args.skip_prefill else ("prefill_only" if data["max_new_tokens"] == 1 else "full")
        )
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    cfg = resolve_mode(cfg)
    return cfg


def run_prefix_caching_pass(llm, prompt, cfg):
    """decode_shared_prefix phase A: prefill the shared prompt once so its
    blocks land in the prefix cache; the measured batch then hits the shared
    KV and decodes at full context with only private tail/gen blocks."""
    from vllm import SamplingParams

    data = cfg["data_config"]
    sampling = SamplingParams(
        temperature=data["temperature"],
        top_p=data["top_p"],
        top_k=data["top_k"] if data["top_k"] > 0 else -1,
        seed=data["seed"],
        max_tokens=1,
        ignore_eos=data["ignore_eos"],
    )
    print(
        f"[run] prefix-warmup: 1 request x {data['input_max_len']} input tokens, max_tokens=1 (populates prefix cache)"
    )
    start = time.perf_counter()
    llm.generate([prompt], sampling, use_tqdm=False)
    wall = time.perf_counter() - start
    print(f"[run] prefix-warmup finished in {wall:.3f} s ({data['input_max_len'] / wall:.0f} tok/s one-shot prefill)")
    return wall


def run_benchmark(llm, prompt, cfg, measured=True):
    from vllm import SamplingParams

    data = cfg["data_config"]
    sampling = SamplingParams(
        temperature=data["temperature"],
        top_p=data["top_p"],
        top_k=data["top_k"] if data["top_k"] > 0 else -1,
        seed=data["seed"],
        max_tokens=data["max_new_tokens"],
        ignore_eos=data["ignore_eos"],
    )
    prompts = [prompt] * data["batch_size"]
    label = "measured" if measured else "warmup"
    print(
        f"[run] {label}: {data['batch_size']} requests x "
        f"{data['input_max_len']} input tokens, "
        f"max_new_tokens={data['max_new_tokens']}"
    )
    if measured and cfg.get("_profile"):
        llm.start_profile()
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    wall = time.perf_counter() - start
    if measured and cfg.get("_profile"):
        llm.stop_profile()
    print(f"[run] {label} finished in {wall:.3f} s")
    return outputs, wall


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    cfg["_profile"] = args.profile

    # NPU / distributed env must be set before importing vllm.
    for key, value in (cfg.get("env") or {}).items():
        os.environ.setdefault(str(key), str(value))
    # NOTE: spawn is required: config resolution / mm warmup in this process
    # initializes the NPU runtime, and any later fork() (EngineCore process,
    # TP workers) would fail with "Cannot re-initialize NPU in forked
    # subprocess". spawn also re-imports this script in children, which is
    # safe thanks to the __main__ guard.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "3600")
    os.environ.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "3000")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = cfg["devices"]
    if args.profile:
        os.environ.setdefault("VLLM_TORCH_PROFILER_DIR", "./vllm_profile")

    llm_kwargs = build_llm_kwargs(cfg)
    print(f"[engine] LLM kwargs: {json.dumps(llm_kwargs, ensure_ascii=False, default=str)}")

    if args.dry_run:
        # Validate all engine args through vllm's own config resolution
        # (model config, kv_transfer_config, compilation_config, ...) without
        # loading weights or claiming NPU memory.
        from vllm.engine.arg_utils import EngineArgs

        engine_cfg = EngineArgs(**llm_kwargs).create_engine_config()
        print("[dry-run] engine config resolved OK:")
        print(f"  model            : {engine_cfg.model_config.model}")
        print(f"  max_model_len    : {engine_cfg.model_config.max_model_len}")
        print(f"  max_num_batched_tokens: {engine_cfg.scheduler_config.max_num_batched_tokens}")
        print(f"  max_num_seqs     : {engine_cfg.scheduler_config.max_num_seqs}")
        print(
            f"  tp / ep          : {engine_cfg.parallel_config.tensor_parallel_size}"
            f" / {engine_cfg.parallel_config.enable_expert_parallel}"
        )
        spec_cfg = engine_cfg.speculative_config
        spec_label = "none"
        if spec_cfg and spec_cfg.num_speculative_tokens:
            spec_label = f"{spec_cfg.method} (n={spec_cfg.num_speculative_tokens})"
        print(
            f"  kv_connector     : "
            f"{engine_cfg.kv_transfer_config.kv_connector if engine_cfg.kv_transfer_config else None}"
        )
        print(f"  speculative      : {spec_label}")
        print("[dry-run] OK")
        return

    import torch
    import torch_npu  # noqa: F401
    from vllm import LLM

    torch.manual_seed(cfg["data_config"]["seed"])

    llm = LLM(**llm_kwargs)

    seed_text = load_seed_text(cfg["data_config"]["dataset"])
    prompt = build_token_prompts(
        llm.get_tokenizer(), seed_text, cfg["data_config"]["input_max_len"], cfg["data_config"]["batch_size"]
    )

    if cfg["warmup"]:
        run_benchmark(llm, prompt, cfg, measured=False)

    if cfg["test_mode"] == "decode_shared_prefix":
        cfg["_prefix_warmup_s"] = run_prefix_caching_pass(llm, prompt, cfg)

    outputs, wall = run_benchmark(llm, prompt, cfg, measured=True)
    report = summarize(outputs, cfg, wall)
    if cfg.get("_prefix_warmup_s") is not None:
        report["prefix_warmup_s"] = cfg["_prefix_warmup_s"]
    print_report(report)

    # Persist results.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(
        cfg["output_dir"],
        f"{cfg['model_name']}_{cfg['test_mode']}_isl{cfg['data_config']['input_max_len']}"
        f"_bs{cfg['data_config']['batch_size']}_osl{cfg['data_config']['max_new_tokens']}_{ts}",
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, indent=2, ensure_ascii=False, default=str)
    print(f"[result] saved to {out_dir}/result.json")

    tp = llm_kwargs.get("tensor_parallel_size", 1)
    if tp > 1:
        try:
            clean_up()
        except Exception as exc:  # frontend may not own the dist groups (=1)
            print(f"[cleanup] skipped: {exc}")


def clean_up():
    import gc

    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    destroy_model_parallel()
    destroy_distributed_environment()
    gc.collect()
    import torch

    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
