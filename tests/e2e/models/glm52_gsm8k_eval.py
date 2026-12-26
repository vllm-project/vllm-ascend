#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run GSM8K against a real GLM-5.2 checkpoint with an isolated vLLM server."""

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import requests

RUNTIME_ENV_KEYS = (
    "LCCL_DETERMINISTIC",
    "HCCL_DETERMINISTIC",
    "HCCL_BUFFSIZE",
    "PYTORCH_NPU_ALLOC_CONF",
    "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
)


def server_command(args):
    return [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        "glm52",
        "--trust-remote-code",
        "--quantization",
        "ascend",
        "--tensor-parallel-size",
        str(args.tp),
        "--data-parallel-size",
        str(args.dp),
        "--pipeline-parallel-size",
        str(args.pp),
        "--prefill-context-parallel-size",
        str(args.pcp),
        "--decode-context-parallel-size",
        str(args.dcp),
        "--enable-expert-parallel",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--kv-cache-memory-bytes",
        str(args.kv_cache_bytes),
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--attention_config.indexer_kv_dtype",
        args.indexer_kv_dtype,
        "--seed",
        "42",
        "--additional-config",
        json.dumps({"enable_fused_mc2": 0, "enable_mlapo": not args.disable_mlapo}),
        "--enforce-eager",
    ]


def eval_command(args, output=None):
    model_args = ",".join(
        (
            "model=glm52",
            f"base_url=http://127.0.0.1:{args.port}/v1/completions",
            f"tokenizer={args.model}",
            "tokenizer_backend=huggingface",
            "tokenized_requests=False",
            "trust_remote_code=True",
            f"num_concurrent={args.num_concurrent}",
            f"max_length={args.max_model_len}",
            f"max_gen_toks={args.max_gen_toks}",
            "seed=42",
            "timeout=900",
        )
    )
    command = [
        "lm_eval",
        "run",
        "--model",
        "local-completions",
        "--model_args",
        model_args,
        "--tasks",
        "gsm8k",
        "--num_fewshot",
        str(args.num_fewshot),
        "--output_path",
        str(args.output if output is None else output),
        "--log_samples",
        "--seed",
        "42",
        "--gen_kwargs",
        f"max_gen_toks={args.max_gen_toks},temperature=0,do_sample=false",
    ]
    if args.limit is not None:
        command += ["--limit", str(args.limit)]
    if args.apply_chat_template:
        command += ["--apply_chat_template"]
    return command


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited before readiness with status {process.returncode}")
        try:
            response = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            response.raise_for_status()
            models = response.json()
            if any(item["id"] == "glm52" for item in models["data"]):
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError("Server readiness timed out")


def metric_summary(output):
    result_files = sorted(output.rglob("results*.json"), key=lambda path: path.stat().st_mtime)
    if not result_files:
        raise FileNotFoundError(f"No lm-eval result JSON under {output}")
    result_path = result_files[-1]
    results = json.loads(result_path.read_text())["results"]["gsm8k"]
    for metric in ("exact_match,strict-match", "exact_match,flexible-extract"):
        score = results.get(metric)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ValueError(f"Missing or invalid GSM8K {metric} in {result_path}: {score!r}")
    return result_path, {
        "strict_match": results["exact_match,strict-match"],
        "flexible_extract": results["exact_match,flexible-extract"],
        "strict_match_stderr": results.get("exact_match_stderr,strict-match"),
        "flexible_extract_stderr": results.get("exact_match_stderr,flexible-extract"),
    }


def _stop_owned_server(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def persist_report_and_stop_server(output, report, process):
    try:
        output.write_text(json.dumps(report, indent=2))
    finally:
        _stop_owned_server(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--pcp", type=int, default=1)
    parser.add_argument("--dcp", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--kv-cache-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--kv-cache-dtype", choices=("int8", "auto"), default="auto")
    parser.add_argument("--indexer-kv-dtype", choices=("int8", "bf16"), default="bf16")
    parser.add_argument("--disable-mlapo", action="store_true")
    parser.add_argument("--num-fewshot", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-concurrent", type=int, default=8)
    parser.add_argument("--max-gen-toks", type=int, default=512)
    parser.add_argument("--startup-timeout", type=int, default=2400)
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    command = server_command(args)
    # Keep results for each invocation separate even if --output is reused.
    eval_output = Path(tempfile.mkdtemp(prefix="lm-eval-", dir=args.output))
    lm_eval_command = eval_command(args, eval_output)
    report = {
        "model": args.model,
        "tp": args.tp,
        "dp": args.dp,
        "pp": args.pp,
        "pcp": args.pcp,
        "dcp": args.dcp,
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "num_concurrent": args.num_concurrent,
        "max_gen_toks": args.max_gen_toks,
        "apply_chat_template": args.apply_chat_template,
        "server_command": command,
        "lm_eval_command": lm_eval_command,
        "runtime_env": {key: os.environ.get(key) for key in RUNTIME_ENV_KEYS},
        "completed": False,
    }

    with socket.socket() as port_check:
        port_check.bind(("127.0.0.1", args.port))

    with (args.output / "serve.log").open("w") as serve_log:
        process = subprocess.Popen(command, stdout=serve_log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            started = time.monotonic()
            wait_ready(process, args.port, args.startup_timeout)
            report["startup_seconds"] = time.monotonic() - started
            print("SERVER_READY", flush=True)
            with (args.output / "lm_eval.log").open("w") as eval_log:
                eval_process = subprocess.run(
                    lm_eval_command,
                    stdout=eval_log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=args.startup_timeout + 7200,
                )
            report["lm_eval_returncode"] = eval_process.returncode
            if eval_process.returncode != 0:
                raise RuntimeError(f"lm-eval failed with status {eval_process.returncode}")
            result_path, metrics = metric_summary(eval_output)
            report["result_file"] = str(result_path)
            report["metrics"] = metrics
            report["completed"] = True
            print(json.dumps(metrics, sort_keys=True), flush=True)
        finally:
            persist_report_and_stop_server(args.output / "run.json", report, process)


if __name__ == "__main__":
    main()
