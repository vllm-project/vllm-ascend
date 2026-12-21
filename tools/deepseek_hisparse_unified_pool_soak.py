# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a long-running sparse-attention DeepSeek unified-pool validation."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIRECTORY:
    sys.path.pop(0)


PREFIX_LENGTH = 256
PREFIX_COUNT = 8
REQUESTS_PER_ITERATION = 2


def make_prefix(prefix_id: int) -> str:
    tokens = [f"t{(prefix_id * 31 + index) % 800 + 10}" for index in range(PREFIX_LENGTH)]
    return " ".join(tokens)


def make_prompts(iteration: int) -> list[str]:
    prefix = make_prefix(iteration % PREFIX_COUNT)
    suffix_base = 900 + (iteration % 100)
    return [f"{prefix} t{suffix_base}", f"{prefix} t{suffix_base + 1}"]


def run_soak(model_path: str, iterations: int, report_every: int) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        load_format="dummy",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        block_size=128,
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=REQUESTS_PER_ITERATION,
        gpu_memory_utilization=0.4,
        enforce_eager=True,
        enable_prefix_caching=True,
        attention_config={
            "indexer_kv_dtype": "bf16",
            "hisparse_config": {"eager_host_mirror": True},
        },
        kv_transfer_config={
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": 0.1},
        },
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=2)
    latencies: list[float] = []
    prompt_tokens = set()
    started = time.monotonic()

    for iteration in range(iterations):
        prompts = make_prompts(iteration)
        request_started = time.monotonic()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        latencies.append(time.monotonic() - request_started)
        if len(outputs) != REQUESTS_PER_ITERATION:
            raise AssertionError(f"expected two DeepSeek outputs, got {len(outputs)}")
        for output in outputs:
            token_count = len(output.prompt_token_ids)
            prompt_tokens.add(token_count)
            if token_count != PREFIX_LENGTH + 1:
                raise AssertionError(f"unexpected prompt length {token_count}")
            if not output.outputs or not output.outputs[0].text:
                raise AssertionError("DeepSeek sparse request returned empty output")
        if iteration == 0 or (iteration + 1) % report_every == 0:
            elapsed = time.monotonic() - started
            print(
                f"DEEPSEEK_HISPARSE_SOAK_PROGRESS iteration={iteration + 1} "
                f"requests={(iteration + 1) * REQUESTS_PER_ITERATION} elapsed={elapsed:.2f}s",
                flush=True,
            )

    elapsed = time.monotonic() - started
    print(
        f"DEEPSEEK_HISPARSE_SOAK_RESULT PASS iterations={iterations} "
        f"requests={iterations * REQUESTS_PER_ITERATION} prompt_tokens={sorted(prompt_tokens)} "
        f"first_batch_latency={latencies[0]:.2f}s last_batch_latency={latencies[-1]:.2f}s elapsed={elapsed:.2f}s",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/inputs/deepseek-v32-mini")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--report-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations <= 0 or args.report_every <= 0:
        raise ValueError("--iterations and --report-every must be positive")
    os.environ.setdefault("VLLM_VERSION", "0.35.0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    run_soak(args.model, args.iterations, args.report_every)


if __name__ == "__main__":
    main()
