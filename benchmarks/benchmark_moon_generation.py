# SPDX-License-Identifier: Apache-2.0
"""Paired offline generation with the installed V2 sampler on one Ascend NPU."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

CASES = [(64, (20,)), (64, (40,)), (64, (128,)), (64, (1, 31, 32, 40, 64, 100, 128)), (1, (20,))]
BYPASS = [(8, (20, 129)), (8, (20, -1))]
STEPS = 40
STATUS_WORDS_PER_ROW = 8
REPEATS = 6


def observer():
    import torch
    import torch_npu
    from torch.utils._python_dispatch import TorchDispatchMode

    class Check(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = []
            self.repairs = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops = torch.ops._C_ascend
            is_moon = func in (ops._moon_device.default, ops._moon_wide.default)
            if is_moon:
                x, k = args[:2]
                p = args[2] if len(args) > 2 else None
                original = x.clone()
            output = func(*args, **(kwargs or {}))
            if is_moon:
                y, state = output
                if not torch.equal(x.view(torch.int32), original.view(torch.int32)):
                    raise RuntimeError("Moon modified the input logits")
                ref = torch_npu.npu_top_k_top_p(original, k=k, p=p)
                if not torch.equal(y.view(torch.int32), ref.view(torch.int32)):
                    raise RuntimeError("Moon output differs from CANN")
                self.calls.append((len(x), 128 if func == ops._moon_wide.default else 31))
                self.repairs += int((state[: len(x) * STATUS_WORDS_PER_ROW : STATUS_WORDS_PER_ROW] == 0).sum().item())
            return output

    return Check()


class MoonBenchmark:
    """In-process worker extension. Preserve the route installed by the worker."""

    def set_moon_benchmark(self, enabled, validate):
        from vllm_ascend.worker.v2.sample.moon_dispatch import MoonRoute

        runner = self.model_runner
        if not hasattr(self, "_benchmark_route"):
            if not isinstance(getattr(runner, "_moon_graphs", None), MoonRoute):
                raise RuntimeError("Moon was not enabled by the worker. Check model, device and installed wheel.")
            self._benchmark_route = runner._moon_graphs
            self._benchmark_check = None
        previous = ([], 0)
        if self._benchmark_check is not None:
            self._benchmark_check.__exit__(None, None, None)
            previous = (self._benchmark_check.calls, self._benchmark_check.repairs)
        runner._moon_graphs = self._benchmark_route if enabled else None
        self._benchmark_check = observer() if validate else None
        if self._benchmark_check is not None:
            self._benchmark_check.__enter__()
        return previous


def generate(llm, prompts, params):
    from vllm.v1.engine.core_client import InprocClient

    client = llm.llm_engine.engine_core
    if not isinstance(client, InprocClient):
        raise RuntimeError("Fixed admission requires the in-process engine")
    with patch.object(
        client.engine_core, "step_fn", side_effect=RuntimeError("Scheduler ran during admission")
    ) as step:
        requests = llm.enqueue(prompts, params, use_tqdm=False)
        step.assert_not_called()
    outputs = llm.wait_for_completion(use_tqdm=False)
    by_id = {out.request_id: out for out in outputs}
    external = [key.split("-", 1)[0] for key in requests]
    if not (len(outputs) == len(set(external)) == len(prompts) == len(requests) and set(external) == set(by_id)):
        raise RuntimeError("Missing or duplicate request ID")
    return [by_id[key] for key in external]


def check_route(batch, keys, enabled, calls):
    limit = 31 if max(keys) <= 31 else 128
    expected = [(batch, limit)] * STEPS if enabled and 1 <= min(keys) <= max(keys) <= 128 else []
    if calls != expected:
        raise RuntimeError(f"Unexpected route for B={batch}, K={keys}, Moon={enabled}: {len(calls)} calls {calls[:3]}")


def pair(llm, batch, keys, rep, first):
    from vllm import SamplingParams

    prompts = [f"Explain the moon phase {i}." for i in range(batch)]
    ids, elapsed = {}, {}
    repairs = None
    for enabled in (first, not first):
        params = [
            SamplingParams(
                top_k=keys[i % len(keys)], top_p=0.95, temperature=1.0, seed=418 + i, ignore_eos=True, max_tokens=STEPS
            )
            for i in range(batch)
        ]
        llm.collective_rpc("set_moon_benchmark", args=(enabled, rep < 0))
        try:
            start = time.perf_counter()
            out = generate(llm, prompts, params)
            elapsed[enabled] = time.perf_counter() - start
        finally:
            calls, count = llm.collective_rpc("set_moon_benchmark", args=(True, False))[0]
        if rep < 0:
            check_route(batch, keys, enabled, calls)
            if enabled:
                repairs = count
        ids[enabled] = [list(o.outputs[0].token_ids) for o in out]
        if len(out) != batch or any(len(row) != STEPS for row in ids[enabled]):
            raise RuntimeError("Incomplete generation")
    if ids[True] != ids[False]:
        raise RuntimeError(f"Token mismatch for B={batch}, K={keys}, repeat={rep}")
    return dict(
        batch=batch,
        keys=keys,
        repeat=rep,
        moon_first=first,
        stock_s=elapsed[False],
        moon_s=elapsed[True],
        repairs=repairs,
        ids_sha256=hashlib.sha256(str(ids[True]).encode()).hexdigest(),
    )


def schedule():
    for rep in range(-1, REPEATS):
        for j, (batch, keys) in enumerate(CASES + BYPASS if rep < 0 else CASES):
            yield batch, keys, rep, bool((rep + j) % 2)


def summarize(records):
    groups = {case: [] for case in CASES}
    for record, expected in zip(records, schedule(), strict=True):
        b, keys, rep, first = expected
        if (record["batch"], tuple(record["keys"]), record["repeat"], record["moon_first"]) != expected:
            raise ValueError(f"Missing or out-of-order pair at {expected}")
        a, c = record["stock_s"], record["moon_s"]
        if not all(math.isfinite(x) and x > 0 for x in (a, c)):
            raise ValueError("Invalid pair duration")
        if rep >= 0:
            groups[b, keys].append((a, c))
    for (batch, keys), pairs in groups.items():
        tokens = batch * STEPS * len(pairs)
        stock = tokens / sum(a for a, _ in pairs)
        moon = tokens / sum(c for _, c in pairs)
        gain = statistics.median(100 * (a / c - 1) for a, c in pairs)
        yield dict(
            batch=batch,
            keys=keys,
            stock_tps=round(stock, 2),
            moon_tps=round(moon, 2),
            paired_gain_pct=round(gain, 2),
            wins=sum(a > c for a, c in pairs),
        )


def run(args, output):
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        TASK_QUEUE_ENABLE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    import torch
    import torch_npu
    import vllm

    import vllm_ascend

    device = torch.npu.get_device_name(0)
    if device not in ("Ascend910B3", "Ascend910_9382"):
        raise RuntimeError(f"No tested configuration for {device}")
    a3 = device == "Ascend910_9382"
    config = dict(
        model=args.model,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=256,
        max_num_seqs=128 if a3 else 64,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.30 if a3 else 0.74,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 16, 64] if a3 else [1, 8, 64],
        },
        generation_config="vllm",
        seed=417,
        worker_extension_cls="benchmark_moon_generation.MoonBenchmark",
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False, "fuse_qknorm_rope": False}},
    )
    if a3:
        config["async_scheduling"] = True
    metadata = dict(
        device=device,
        config=config,
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        vllm=vllm.__version__,
        ascend=getattr(vllm_ascend, "__version__", "unknown"),
    )
    print(json.dumps(metadata), file=output, flush=True)
    llm = vllm.LLM(**config)
    records = []
    try:
        for case in schedule():
            result = pair(llm, *case)
            print(json.dumps(result), file=output, flush=True)
            records.append(result)
    finally:
        llm.llm_engine.engine_core.shutdown()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.5 model directory")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for configuration and pairs")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        records = run(args, output)
        summary = list(summarize(records))
        print(json.dumps({"summary": summary}), file=output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
