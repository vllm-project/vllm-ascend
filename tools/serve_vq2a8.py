#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve DeepSeek-V4 VQ2A8 through the standard quantization and MoE pipeline."""

# Avoid importing the installed Ascend package or tools/bisect during preflight.
# ruff: noqa: E402
import os
import sys

if __name__ == "__main__":
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import hashlib
import importlib.metadata
import json
import math
import shlex
import subprocess
from pathlib import Path

from tools.vq2a8_source_contract import source_contract

DEFAULT_CONTEXT = 128
PREFILL_CHUNK_TOKENS = 128
MAX_NUM_SEQS = 64
DP_EP_SIZES = (2, 4, 8)
DSPARK_SPECULATIVE_TOKENS = 5


def parse_args(argv=None):
    """Parse model, parallelism, memory, graph, and optional DSpark launch settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--moe-comm-method",
        choices=("auto", "allgather"),
        default="auto",
        help="GS32 MoE communication: auto retains MC2 selection; allgather skips MC2 initialization and keeps EP",
    )
    parser.add_argument("--enforce-eager", action="store_true", help="Run the same full FFN without decode graphs")
    parser.add_argument(
        "--enable-quantization-checks",
        action="store_true",
        help="Enable per-forward VQ numerical diagnostics and validity checks (default: disabled)",
    )
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable asynchronous scheduling; default is synchronous scheduling",
    )
    parser.add_argument(
        "--dsa-overlap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to DSA attention multistream overlap (MRV2, TP mode, no DSpark); default off",
    )
    parser.add_argument(
        "--dspark",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable DSpark using MODEL/dspark by default; --no-dspark selects the ordinary-decode baseline",
    )
    parser.add_argument(
        "--dspark-model",
        type=Path,
        help="Original DeepSeek-V4 FP8 checkpoint or repacked draft directory; also enables DSpark (MRV2 only)",
    )
    parser.add_argument(
        "--dspark-draft-basis",
        type=Path,
        help="Explicit original-to-target orthogonal basis safetensors for a rotated VQ2A8 target",
    )
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        help="DSpark proposal count; requires --dspark or --dspark-model and supports 5 (default when enabled)",
    )
    parser.add_argument(
        "--parallel-mode",
        choices=("tp-ep", "dp-ep"),
        default="tp-ep",
        help="tp-ep shards ordinary layers; dp-ep replicates them across MRV2 engines (EP2/EP4/EP8)",
    )
    parser.add_argument(
        "--ep-size",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help="total whole-expert parallel ranks; the selected parallel mode determines TP or DP placement",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        help="default 128; longer contexts use chunked prefill; decode graphs are enabled unless eager",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help=(
            "scheduler token budget; defaults to max(max_num_seqs * query_width,min(max_model_len,128)); DSpark width=6"
        ),
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=1,
        help="maximum sequences per engine in [1,64]; DP multiplies the total; graph batches above one require MRV2",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable DeepSeek-V4 prefix reuse; actual hits are constrained by compressed-cache block alignment",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        choices=(32, 128),
        default=128,
        help="physical KV page size; DeepSeek-V4 C128 prefix hits align to block_size * 128 input tokens",
    )
    parser.add_argument(
        "--enable-log-stats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable vLLM statistics collection for /metrics and measured cache/concurrency reporting",
    )
    parser.add_argument(
        "--enable-prompt-tokens-details",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include cached prompt-token counts in API usage details for prefix-cache measurement",
    )
    parser.add_argument(
        "--kv-cache-mib",
        type=int,
        default=None,
        help="optional fixed KV cache MiB per worker; overrides automatic sizing from --memory-fraction",
    )
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.9,
        help="fraction of total device memory budgeted for model execution; remaining budget is used for KV cache",
    )
    parser.add_argument(
        "--reserve-gib",
        type=float,
        default=16.0,
        help="validation ceiling for --kv-cache-mib; does not reserve memory or estimate draft/graph memory",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument(
        "--runtime-record", type=Path, help="save resolved serving configuration and native artifact hashes"
    )
    parser.add_argument(
        "--tokenizer-mode",
        choices=("auto", "deepseek_v4"),
        help="optional chat tokenizer override; omitted by default",
    )
    parser.add_argument(
        "--reasoning-parser",
        choices=("deepseek_v4",),
        help="separate reasoning from final answers; thinking mode is selected per request",
    )
    parser.add_argument(
        "--enable-auto-tool-choice", action="store_true", help="Enable DeepSeek V4 tool calls for agent evaluation"
    )
    parser.add_argument(
        "--profile-dir", type=Path, help="enable vLLM's Torch profiler controls for a separate trace run"
    )
    parser.add_argument("--diagnostics-dir", type=Path, help="opt in to per-worker MRV2 crash diagnostics")
    parser.add_argument(
        "--diagnostics-sync",
        action="store_true",
        help="synchronize diagnostic stages and check device block metadata; changes timing, not for benchmarks",
    )
    parser.add_argument(
        "--diagnostics-gather",
        choices=("triton", "torch"),
        default="triton",
        help="gather implementation for diagnostic A/B runs; torch requires --diagnostics-dir",
    )
    check_mode = parser.add_mutually_exclusive_group()
    check_mode.add_argument("--dry-run", action="store_true")
    check_mode.add_argument(
        "--check-native-only",
        action="store_true",
        help="check model bindings and the installed mixed FFN operator without loading weights or executing kernels",
    )
    return parser.parse_args(argv)


def decode_capture_sizes(max_num_seqs, num_speculative_tokens=0):
    """Cover every batch with powers of two and an exact final bucket."""
    if type(max_num_seqs) is not int or not 1 <= max_num_seqs <= MAX_NUM_SEQS:
        raise ValueError(f"max_num_seqs must be an integer in [1,{MAX_NUM_SEQS}].")
    if type(num_speculative_tokens) is not int or num_speculative_tokens not in (0, DSPARK_SPECULATIVE_TOKENS):
        raise ValueError("GS32 supports non-speculative decoding or DSpark with 5 speculative tokens.")
    query_width = num_speculative_tokens + 1
    sizes = []
    size = 1
    while size < max_num_seqs:
        sizes.append(size * query_width)
        size *= 2
    return [*sizes, max_num_seqs * query_width]


def dspark_config(args):
    """Keep original draft assets separate from the compressed target checkpoint."""
    if args.dspark is False and (args.dspark_model is not None or args.num_speculative_tokens is not None):
        raise ValueError("--no-dspark conflicts with --dspark-model or --num-speculative-tokens.")
    draft_path = args.dspark_model
    if args.dspark and draft_path is None:
        draft_path = args.model / "dspark"
    if draft_path is None:
        if args.num_speculative_tokens is not None:
            raise ValueError("--num-speculative-tokens requires --dspark-model or --dspark.")
        return None
    count = DSPARK_SPECULATIVE_TOKENS if args.num_speculative_tokens is None else args.num_speculative_tokens
    if count != DSPARK_SPECULATIVE_TOKENS:
        raise ValueError("GS32 DSpark currently requires --num-speculative-tokens 5.")
    if not draft_path.is_dir():
        raise ValueError(
            f"DSpark draft directory not found: {draft_path}. "
            "Create it with tools/repack_vq2a8_dspark.py or pass --dspark-model ORIGINAL."
        )
    model = draft_path.resolve(strict=True)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config", {})
    if (
        config.get("model_type") != "deepseek_v4"
        or config.get("dspark_block_size") != DSPARK_SPECULATIVE_TOKENS
        or not isinstance(quantization, dict)
        or quantization.get("quant_method") != "fp8"
        or not (model / "model.safetensors.index.json").is_file()
    ):
        raise ValueError(
            "--dspark-model must select a local original DeepSeek-V4 FP8 checkpoint with dspark_block_size=5 "
            "and a weight index."
        )
    if model == args.model.resolve():
        raise ValueError("--dspark-model must be separate from the VQ2A8 target checkpoint.")
    return {
        "method": "dspark",
        "model": str(model),
        "num_speculative_tokens": count,
        "enforce_eager": False,
    }


def build_command(args):
    """Validate model assets and execution limits, then build the vLLM serve command."""
    contract = source_contract()
    if args.parallel_mode == "dp-ep" and args.ep_size not in DP_EP_SIZES:
        raise ValueError("GS32 dp-ep requires --ep-size 2, 4 or 8.")
    tp_size = args.ep_size if args.parallel_mode == "tp-ep" else 1
    dp_size = args.ep_size if args.parallel_mode == "dp-ep" else 1
    context = DEFAULT_CONTEXT if args.max_model_len is None else args.max_model_len
    if context < 1:
        raise ValueError("Standard serving requires max_model_len >=1.")
    speculation = dspark_config(args)
    if args.diagnostics_sync and args.diagnostics_dir is None:
        raise ValueError("--diagnostics-sync requires --diagnostics-dir.")
    if args.diagnostics_gather != "triton" and args.diagnostics_dir is None:
        raise ValueError("--diagnostics-gather torch requires --diagnostics-dir.")
    if args.diagnostics_dir is not None and (speculation is not None or args.async_scheduling or args.profile_dir):
        raise ValueError("Diagnostics require synchronous scheduling, no DSpark and no Torch profiler.")
    if args.diagnostics_dir is not None and args.parallel_mode != "tp-ep":
        raise ValueError("Diagnostics currently require --parallel-mode tp-ep.")
    if args.dsa_overlap and (dp_size != 1 or speculation is not None):
        raise ValueError("--dsa-overlap requires TP mode with DP=1 and no DSpark.")
    speculative_tokens = speculation["num_speculative_tokens"] if speculation is not None else 0
    capture_sizes = decode_capture_sizes(args.max_num_seqs, speculative_tokens)
    decode_tokens = args.max_num_seqs * (speculative_tokens + 1)
    token_budget = (
        max(decode_tokens, min(context, PREFILL_CHUNK_TOKENS))
        if args.max_num_batched_tokens is None
        else args.max_num_batched_tokens
    )
    if token_budget < 1:
        raise ValueError("max_num_batched_tokens must be positive.")
    if token_budget < decode_tokens:
        raise ValueError("max_num_batched_tokens must be >= max_num_seqs * (num_speculative_tokens + 1).")
    chunked_prefill = context > DEFAULT_CONTEXT or token_budget < context
    if not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1:
        raise ValueError("memory_fraction must be finite and in (0,1].")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 1:
        raise ValueError("reserve_gib must be finite and >=1.")
    if args.kv_cache_mib is not None and (args.kv_cache_mib <= 0 or args.kv_cache_mib > args.reserve_gib * 1024):
        raise ValueError("Positive KV cache allocation must fit inside reserve_gib.")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be in [1,65535].")
    model = args.model.resolve(strict=True)
    if not (model / "config.json").is_file():
        raise ValueError("Model config.json is required.")
    additional = {
        "enable_flashcomm1": False,
        "mix_placement": False,
        "multistream_overlap_shared_expert": False,
        "multistream_dsv4_dsa_overlap": args.dsa_overlap,
    }
    if args.moe_comm_method != "auto":
        additional["vq2a8_moe_comm_method"] = args.moe_comm_method
    if args.diagnostics_dir is not None:
        additional["vq2a8_diagnostics"] = {
            "directory": str(args.diagnostics_dir.resolve()),
            "synchronize": args.diagnostics_sync,
        }
        if args.diagnostics_gather != "triton":
            additional["vq2a8_diagnostics"]["gather_backend"] = args.diagnostics_gather
    if getattr(args, "enable_quantization_checks", False):
        additional["vq2a8"] = {"enable_quantization_checks": True}
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config", {})
    folded = contract["validate_source_config"](quantization)
    contract["validate_folded_speculation"](quantization, speculation)
    if folded and (model / "rotation_config.json").exists():
        contract["validate_rotation_config"](json.loads((model / "rotation_config.json").read_text(encoding="utf-8")))
    if not (model / "model.safetensors.index.json").is_file():
        raise ValueError("Select a GS32 source-v3 checkpoint with independently named expert tensors.")
    if args.dspark_draft_basis is not None:
        additional["dspark_draft_basis"] = str(args.dspark_draft_basis.resolve(strict=True))
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--served-model-name",
        "vq2a8",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--load-format",
        "safetensors",
        "--tensor-parallel-size",
        str(tp_size),
        "--data-parallel-size",
        str(dp_size),
        "--pipeline-parallel-size",
        "1",
        "--distributed-executor-backend",
        "mp" if args.ep_size > 1 else "uni",
        "--enforce-eager",
        "--compilation-config",
        json.dumps({"mode": 0, "cudagraph_mode": "NONE"}),
        "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
        "--enable-prefix-caching" if args.enable_prefix_caching else "--no-enable-prefix-caching",
        "--enable-chunked-prefill" if chunked_prefill else "--no-enable-chunked-prefill",
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-model-len",
        str(context),
        "--max-num-batched-tokens",
        str(token_budget),
        "--block-size",
        str(args.block_size),
        "--gpu-memory-utilization",
        str(args.memory_fraction),
        "--seed",
        "0",
        "--disable-log-stats",
        "--generation-config",
        "vllm",
        "--additional-config",
        json.dumps(additional),
    ]
    if args.kv_cache_mib is not None:
        command.extend(["--kv-cache-memory-bytes", str(args.kv_cache_mib * 1024**2)])
    if args.diagnostics_dir is not None:
        command.extend(["--worker-cls", "vllm_ascend.worker.v2.diagnostic_worker.DiagnosticNPUWorker"])
    if args.enable_log_stats:
        command.remove("--disable-log-stats")
    if args.enable_prompt_tokens_details:
        command.append("--enable-prompt-tokens-details")
    if dp_size > 1:
        command.extend(
            ["--data-parallel-size-local", str(dp_size), "--data-parallel-backend", "mp", "--api-server-count", "1"]
        )
    command.extend(["--quantization", "vq2a8"])
    if speculation is not None:
        command.extend(["--speculative-config", json.dumps(speculation)])
    if args.tokenizer_mode is not None:
        command.extend(["--tokenizer-mode", args.tokenizer_mode])
    if args.reasoning_parser is not None:
        command.extend(["--reasoning-parser", args.reasoning_parser])
    if args.enable_auto_tool_choice:
        command.extend(["--enable-auto-tool-choice", "--tool-call-parser", "deepseek_v4"])
    if args.ep_size > 1:
        command.extend(
            [
                "--enable-expert-parallel",
                "--expert-placement-strategy",
                "linear",
                "--all2all-backend",
                "flashinfer_all2allv",
            ]
        )
    if not args.enforce_eager:
        command.remove("--enforce-eager")
        command[command.index("--compilation-config") + 1] = json.dumps(
            {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": capture_sizes,
                "max_cudagraph_capture_size": capture_sizes[-1],
                "cudagraph_num_of_warmups": 1,
            }
        )
        additional["ascend_compilation_config"] = {"enable_npugraph_ex": False}
        command[command.index("--additional-config") + 1] = json.dumps(additional)
    if args.profile_dir is not None:
        command.extend(
            [
                "--profiler-config",
                json.dumps(
                    {
                        "profiler": "torch",
                        "torch_profiler_dir": str(args.profile_dir.resolve()),
                        "torch_profiler_with_stack": False,
                    }
                ),
            ]
        )
    return command


def check_native_dependencies():
    """Check A5 model bindings before loading weights; this does not execute kernels."""
    # Keep CANN/vLLM initialization out of argument parsing and --dry-run.
    from vllm_ascend.models.deepseek_v4.native_ops import require_deepseek_v4_native_ops

    return require_deepseek_v4_native_ops()


def check_gs32_dependencies():
    """Check the installed ACLNN binding without executing a model."""
    import torch

    from vllm_ascend.quantization.vq2a8_gs32_runtime import runtime_artifacts

    return runtime_artifacts(torch)


def runtime_record(args, artifacts, command):
    """Record selected server settings, not a claim of kernel execution or API readiness."""

    def value(option):
        return command[command.index(option) + 1]

    tp_size = int(value("--tensor-parallel-size"))
    dp_size = int(value("--data-parallel-size"))
    serving_config = {
        "enable_quantization_checks": getattr(args, "enable_quantization_checks", False),
        "async_scheduling": "--async-scheduling" in command,
        "multistream_dsv4_dsa_overlap": args.dsa_overlap,
        "max_model_len": int(value("--max-model-len")),
        "max_num_seqs": int(value("--max-num-seqs")),
        "max_num_batched_tokens": int(value("--max-num-batched-tokens")),
        "enable_chunked_prefill": "--enable-chunked-prefill" in command,
        "enable_prefix_caching": "--enable-prefix-caching" in command,
        "enable_log_stats": "--disable-log-stats" not in command,
        "enable_prompt_tokens_details": "--enable-prompt-tokens-details" in command,
        "enable_auto_tool_choice": "--enable-auto-tool-choice" in command,
        "block_size": int(value("--block-size")),
        "kv_cache_memory_bytes": (
            int(value("--kv-cache-memory-bytes")) if "--kv-cache-memory-bytes" in command else None
        ),
        "gpu_memory_utilization": float(value("--gpu-memory-utilization")),
        "tensor_parallel_size": tp_size,
        "data_parallel_size": dp_size,
        "expert_parallel_size": tp_size * dp_size if "--enable-expert-parallel" in command else 1,
        "moe_comm_method": json.loads(value("--additional-config")).get("vq2a8_moe_comm_method", "auto"),
    }
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    from tools.tests.vq2a8_benchmark_common import runtime_contract
    from vllm_ascend import envs as ascend_envs

    operator_name, operator_schema = runtime_contract()
    compilation = json.loads(value("--compilation-config"))
    versions = {}
    for package in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton", "triton-ascend"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    record = {
        "schema_version": 2,
        "status": "preflight_passed",
        "model_path": str(args.model.resolve()),
        "quantization": "vq2a8",
        "operator": {"name": operator_name, "schema": operator_schema},
        "execution": {
            "enforce_eager": "--enforce-eager" in command,
            "cudagraph_mode": compilation["cudagraph_mode"],
            "capture_sizes": compilation.get("cudagraph_capture_sizes", []),
        },
        "server_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "host": args.host,
        "port": args.port,
        "serving_config": serving_config,
        "artifacts": artifacts,
        "versions": versions,
        "launcher_python": sys.executable,
        "distributed_environment": ascend_envs.hccl_runtime_environment(),
        "diagnostics": json.loads(value("--additional-config")).get("vq2a8_diagnostics"),
        "model_files_sha256": {
            name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors.index.json")
        },
        "device_execution_verified": False,
    }
    if args.runtime_record is not None:
        args.runtime_record.parent.mkdir(parents=True, exist_ok=True)
        args.runtime_record.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("VQ2A8_RUNTIME=" + json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main(argv=None):
    args = parse_args(argv)
    try:
        runner = os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
        if runner not in ("0", "1"):
            raise ValueError("VLLM_USE_V2_MODEL_RUNNER must be 0 (MRV1) or 1 (MRV2).")
        if args.parallel_mode == "dp-ep" and runner != "1":
            raise ValueError("GS32 dp-ep requires MRV2 (VLLM_USE_V2_MODEL_RUNNER=1).")
        if (args.dspark or args.dspark_model is not None) and runner != "1":
            raise ValueError("GS32 DSpark requires MRV2 (VLLM_USE_V2_MODEL_RUNNER=1).")
        if args.dsa_overlap and runner != "1":
            raise ValueError("--dsa-overlap requires MRV2 (VLLM_USE_V2_MODEL_RUNNER=1).")
        if args.diagnostics_dir is not None and runner != "1":
            raise ValueError("--diagnostics-dir requires MRV2 (VLLM_USE_V2_MODEL_RUNNER=1).")
        command = build_command(args)
        if not args.enforce_eager and args.max_num_seqs > 1 and runner != "1":
            raise ValueError("GS32 full_graph with max_num_seqs >1 requires MRV2 (VLLM_USE_V2_MODEL_RUNNER=1).")
        if args.dry_run:
            print(shlex.join(["env", f"VLLM_USE_V2_MODEL_RUNNER={runner}", *command]))
        else:
            extension = check_native_dependencies()
            artifacts = check_gs32_dependencies()
            runtime_record(args, artifacts, command)
            if args.check_native_only:
                print(
                    f"VQ2A8_NATIVE_CHECK=PASS extension={extension} enforce_eager={args.enforce_eager} "
                    "(registration only; no device execution)"
                )
            else:
                os.execv(command[0], command)
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Resolve repository modules without putting tools ahead of dependencies.
    sys.path[0] = str(Path(__file__).resolve().parents[1])
    raise SystemExit(main())
