# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-weight TP4 tests for chunk boundaries, cache hits and recovery.

Opt in with --vq2a8-model. Each case runs in a fresh child process; these are
correctness/diagnostic tests, not throughput measurements.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.nightly.test_vq2a8_gs32_ep import runner_options, variant_environment
from tests.e2e.nightly.test_vq2a8_gs32_full_graph import CHILD_TIMEOUT_SECONDS, REPO_ROOT
from tools.reproduce_vq2a8_heap import trace_coverage

MODULE_NAME = "tests.e2e.nightly.test_vq2a8_heap_diagnostics"
OUTPUT_TOKENS = 10
PREFIX_TOKENS = 117964
CAPTURE_SIZES = (1, 2, 4, 8, 16, 32, 64)


def run_case(model, directory, input_tokens):
    # Device imports must remain inside the isolated child.
    from vllm import SamplingParams

    from tests.e2e.conftest import VllmRunner

    prefix_cache = input_tokens == 131072
    traces = directory / "traces"
    options = runner_options("full_graph", 4)
    options.pop("worker_extension_cls")
    options.pop("kv_cache_memory_bytes")
    options.update(
        worker_cls="vllm_ascend.worker.v2.diagnostic_worker.DiagnosticNPUWorker",
        max_model_len=136192,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
        block_size=32,
        gpu_memory_utilization=0.8,
        enable_chunked_prefill=True,
        enable_prefix_caching=prefix_cache,
    )
    options["compilation_config"].update(cudagraph_capture_sizes=list(CAPTURE_SIZES), max_cudagraph_capture_size=64)
    options["additional_config"]["vq2a8_diagnostics"] = {"directory": str(traces), "synchronize": True}
    report = {"status": "running", "input_tokens": input_tokens, "requests": []}
    sampling = SamplingParams(
        temperature=0, max_tokens=OUTPUT_TOKENS, min_tokens=OUTPUT_TOKENS, ignore_eos=True, seed=0, logprobs=1
    )
    with VllmRunner(str(model), **options) as runner:
        llm = runner.model
        tokens = llm.get_tokenizer().encode("请解释计算机如何执行程序。", add_special_tokens=False)
        assert tokens

        def prompt(length):
            return (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]

        def generate(prompts):
            results = llm.generate([{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False)
            assert len(results) == len(prompts)
            for result, ids in zip(results, prompts, strict=True):
                assert result.finished and list(result.prompt_token_ids) == ids
                completion = result.outputs[0]
                assert len(completion.token_ids) == OUTPUT_TOKENS
                assert completion.logprobs is not None
                assert all(
                    math.isfinite(values[token].logprob)
                    for token, values in zip(completion.token_ids, completion.logprobs, strict=True)
                )
                report["requests"].append(
                    {
                        "input_tokens": len(ids),
                        "output_tokens": len(completion.token_ids),
                        "cached_tokens": result.num_cached_tokens,
                    }
                )
            (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            return results

        before = generate([prompt(127)])[0].outputs[0].token_ids
        if prefix_cache:
            generate([prompt(PREFIX_TOKENS)])
        prompts = [prompt(input_tokens), prompt(input_tokens)]
        # Keep the shared prefix but make suffixes independent.
        prompts[1][-1] = tokens[0] if prompts[0][-1] != tokens[0] else tokens[-1]
        results = generate(prompts)
        if prefix_cache:
            assert all((result.num_cached_tokens or 0) > 0 for result in results), "Prefix reuse was not observed"
        after = generate([prompt(127)])[0].outputs[0].token_ids
        assert list(before) == list(after), "Short-request recovery changed output"
        coverage = trace_coverage(traces, {})
        assert len(coverage) == 4, "Missing rank diagnostics"
        if input_tokens == 16384:
            assert all(row["mixed_steps"] > 0 for row in coverage.values()), "1+8191 shape not exercised"
        report.update(status="passed", rank_traces=coverage)
        (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


@pytest.mark.parametrize("input_tokens", (16384, 65536, 131072), ids=("16k-mixed", "64k", "128k-p90"))
def test_tp4_heap_diagnostics(request, tmp_path, input_tokens):
    model = request.config.getoption("--vq2a8-model", default=None)
    if not model:
        pytest.skip("Pass --vq2a8-model to run real-weight TP4 diagnostics on 950DT")
    command = [
        sys.executable,
        "-u",
        "-m",
        MODULE_NAME,
        "--model",
        str(Path(model).resolve(strict=True)),
        "--output",
        str(tmp_path),
        "--input-tokens",
        str(input_tokens),
    ]
    log = tmp_path / "worker.log"
    with log.open("w") as stream:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env={**variant_environment(os.environ), "VLLM_USE_V2_MODEL_RUNNER": "1"},
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=CHILD_TIMEOUT_SECONDS,
            check=False,
        )
    assert result.returncode == 0, f"Diagnostic run failed; see {log}\n{log.read_text()[-12000:]}"
    assert json.loads((tmp_path / "summary.json").read_text())["status"] == "passed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-tokens", type=int, choices=(16384, 65536, 131072), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run_case(args.model, args.output, args.input_tokens)
