# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Collect deterministic Qwen GDN outputs in separate baseline and compressed processes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def _state_format(worker):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = worker.model_runner
    assert isinstance(runner, NPUModelRunner)
    layers = [layer for layer in runner.model.modules() if isinstance(layer, QwenGatedDeltaNetAttention)]
    formats = {str(layer.kv_cache[1].dtype) for layer in layers}
    assert len(formats) == 1, formats
    return formats.pop(), len(layers)


def _track_full_replay(worker):
    # Test worker only. A successful engine startup can still fall back to
    # eager execution, so check completed replays on every TP rank.
    manager = worker.model_runner.cudagraph_manager
    replay = manager.run_fullgraph
    worker.gdn_replay_count = 0

    def counted(desc):
        result = replay(desc)
        worker.gdn_replay_count += 1
        return result

    manager.run_fullgraph = counted


def _replay_count(worker):
    return worker.gdn_replay_count


def run(args):
    from vllm import LLM, SamplingParams

    model = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        distributed_executor_backend="uni" if args.tp == 1 else "mp",
        enforce_eager=not args.acl_graph,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 4],
        }
        if args.acl_graph
        else {},
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        mamba_ssm_cache_dtype="float32",
        max_model_len=1536,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=args.utilization,
        seed=0,
        additional_config={"enable_gdn_leapquant": args.compressed},
    )
    # Check the active physical format on every worker. A missing dispatch
    # would otherwise make comparisons against the baseline pass trivially.
    signatures = model.collective_rpc(_state_format)
    print("TP worker temporal dtype and GDN layer count", signatures, flush=True)
    assert len(signatures) == args.tp
    for dtype, count in signatures:
        assert count > 0
        assert dtype == ("torch.int32" if args.compressed else "torch.float32")
    params = SamplingParams(temperature=0, max_tokens=35, ignore_eos=True, logprobs=5)
    prompts = [
        "Write a Python function that returns all prime numbers below n.\n",
        "The capital of France is",
        "Count forward. " + "just one " * 185 + "1, 2, 3,",
        "Read this sequence. " + "one two three four five six seven eight " * 115 + "What comes next?",
    ]
    if args.acl_graph:
        model.collective_rpc(_track_full_replay)
    results = []
    for batch in (prompts, [prompts[-1]]):
        for result in model.generate(batch, params, use_tqdm=False):
            out = result.outputs[0]
            row = dict(
                tokens=list(out.token_ids),
                text=out.text,
                cached=result.num_cached_tokens,
                prompt_len=len(result.prompt_token_ids),
                logprobs=[{str(k): v.logprob for k, v in step.items()} for step in out.logprobs],
            )
            print({k: v for k, v in row.items() if k not in ("tokens", "logprobs")}, flush=True)
            results.append(row)
    if args.acl_graph:
        counts = model.collective_rpc(_replay_count)
        print("Completed full decode replays per rank", counts, flush=True)
        assert len(set(counts)) == 1 and min(counts) >= 34
    args.output.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False))


def compare(reference, compressed):
    """Compare top candidates up to the first divergence for each sequence."""
    assert len(reference) == len(compressed) == 5
    assert compressed[-1]["cached"] > 0
    for rows in (reference, compressed):
        for row in rows:
            assert len(row["tokens"]) == len(row["logprobs"]) == 35
    errors = []
    common = []
    for expected, actual in zip(reference, compressed, strict=True):
        assert expected["prompt_len"] == actual["prompt_len"]
        matches = 0
        for t, (a, b) in enumerate(zip(expected["tokens"], actual["tokens"], strict=True)):
            control = expected["logprobs"][t]
            candidate = actual["logprobs"][t]
            assert str(a) in candidate and str(b) in control, (t, a, b)
            errors.append(abs(control[str(a)] - candidate[str(a)]))
            if a != b:
                break
            matches += 1
        common.append(matches)
    mean_error = sum(errors) / len(errors)
    print("Greedy prefix lengths", common, "mean absolute logprob error", mean_error)
    assert max(common) >= 33, "No comparable context after the second flush"
    assert mean_error < 0.1


def run_pair(model, tp=2, utilization=0.55, acl_graph=False):
    with TemporaryDirectory() as tmp:
        runs = []
        for mode in ("baseline", "compressed"):
            path = Path(tmp) / f"{mode}.json"
            command = [
                sys.executable,
                __file__,
                "--model",
                model,
                "--tp",
                str(tp),
                "--utilization",
                str(utilization),
                "--output",
                str(path),
            ]
            # For ACL Graph isolate the execution mode with identical
            # AscendC checkpoints in both processes.
            if mode == "compressed" or acl_graph:
                command.append("--compressed")
                if acl_graph and mode == "compressed":
                    command.append("--acl-graph")
            subprocess.run(command, check=True, env={**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
            runs.append(json.loads(path.read_text()))
        compare(*runs)
        if acl_graph:
            for eager, replay in zip(*runs, strict=True):
                assert eager["tokens"] == replay["tokens"]


@pytest.mark.e2e_model("Qwen/Qwen3.8-27B")
@pytest.mark.parametrize("acl_graph", [False, True])
def test_qwen_gdn_leapquant_tp2(acl_graph):
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("Requires two A5 devices")
    run_pair("Qwen/Qwen3.8-27B", acl_graph=acl_graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--utilization", type=float, default=0.55)
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--acl-graph", action="store_true", help="Compare AscendC decode graph with AscendC eager")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
