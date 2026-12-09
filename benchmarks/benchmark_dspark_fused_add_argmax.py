# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the installed parent's sampler with fused add/argmax on one NPU.

Use --inputs for a torch.save({'a': base_logits, 'b': markov_bias}) snapshot
of one real sequential step. Otherwise --vocab is required and inputs are
synthetic. JSON output distinguishes JIT cache-miss entries from compilation.
This microbenchmark does not measure model serving or request equivalence.
"""

import argparse
import json
import statistics
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_ascend.ops.triton.sample.fused_add_argmax import TwoStageAddArgmax, _finish, _partial
from vllm_ascend.utils import vllm_version_is


@contextmanager
def count_jit_entries():
    """Count this operator's JIT cache-miss entries, including disk-cache hits.

    Instrumentation is benchmark-only and is restored even on failure. A fresh
    process and empty Triton cache are needed to interpret entries as cold
    compilations. These private hooks are specific to the pinned backend.
    """
    counts = Counter()
    originals = [(kernel, kernel._do_compile) for kernel in (_partial, _finish)]
    try:
        for kernel, original in originals:

            def counted(*args, _original=original, _name=kernel.__name__, **kwargs):
                counts[_name] += 1
                return _original(*args, **kwargs)

            kernel._do_compile = counted
        yield counts
    finally:
        for kernel, original in originals:
            kernel._do_compile = original


def latency_us(run, samples, repeats, use_graph):
    for _ in range(5):
        run()
    torch.npu.synchronize()
    graph = None
    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(repeats):
                run()
    timings = []
    try:
        for _ in range(samples):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            if graph is not None:
                graph.replay()
            else:
                for _ in range(repeats):
                    run()
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end) * 1000 / repeats)
        return statistics.median(timings)
    finally:
        if graph is not None:
            torch.npu.synchronize()
            graph.reset()


def make_inputs(args, device):
    if args.inputs:
        snapshot = torch.load(args.inputs, map_location=device, weights_only=True)
        return snapshot["a"], snapshot["b"]
    if args.vocab is None or args.vocab < 1:
        raise ValueError("Provide a positive --vocab or a real --inputs snapshot")
    dtype = getattr(torch, args.dtype)
    # Reproduce the row pitch of base_logits[:, step] and markov_bias.
    owner = torch.randn(max(args.rows), args.steps, args.vocab, device=device, dtype=dtype)
    bias = torch.randn(max(args.rows), args.vocab, device=device, dtype=dtype)
    return owner[:, 0], bias


def make_runners(spec, ws, base, bias, positions, out):
    def baseline():
        ids = spec._sample_logits(base + bias, positions, positions, 0)
        out.copy_(ids)

    def fused():
        ws.run(base, bias, out)

    return baseline, fused


@torch.inference_mode()
def main(args):
    torch.npu.set_device(args.device)
    torch.manual_seed(0)
    device = torch.device("npu", args.device)
    a, b = make_inputs(args, device)
    rows = [a.shape[0]] if args.inputs else args.rows
    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.draft_logits = None
    spec.acceptance_estimator = None
    spec._step_cols = torch.zeros(1, dtype=torch.int32, device=device)
    spec.model = SimpleNamespace(map_draft_to_target=lambda ids: ids)
    print(
        json.dumps(
            {
                "environment": {name: version(name) for name in ("torch", "torch-npu", "triton-ascend", "vllm")},
                "device": torch.npu.get_device_name(args.device),
                "source": args.inputs or "synthetic (not a model/request trace)",
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "a_stride": list(a.stride()),
                "b_stride": list(b.stride()),
                "mode": "graph" if args.graph else "eager",
                "samples": args.samples,
                "repeats": args.repeats,
            }
        ),
        flush=True,
    )
    for block in args.blocks:
        ws = TwoStageAddArgmax(
            a.shape[0],
            a.shape[1],
            device,
            block=block,
            nan_as_neg_inf=not vllm_version_is("0.33.0"),
        )
        with count_jit_entries() as counts:
            startup = None
            for count in rows:
                base, bias = a[:count], b[:count]
                positions = torch.zeros(count, dtype=torch.int64, device=device)
                out_owner = torch.empty(count, args.steps, dtype=torch.int32, device=device)
                out = out_owner[:, 0]

                baseline, fused = make_runners(spec, ws, base, bias, positions, out)

                baseline()
                expected = out.clone()
                fused()
                mismatches = int((out != expected).sum().cpu())
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                baseline_us = latency_us(baseline, args.samples, args.repeats, args.graph)
                fused_us = latency_us(fused, args.samples, args.repeats, args.graph)
                if startup is None:
                    startup = counts.copy()
                print(
                    json.dumps(
                        {
                            "rows": count,
                            "vocab": a.shape[1],
                            "block": block,
                            "compared_ids": count,
                            "mismatched_ids": mismatches,
                            "baseline_add_parent_sampler_copy_us": baseline_us,
                            "fused_two_kernels_us": fused_us,
                            "speedup": baseline_us / fused_us,
                            "jit_entries_cumulative": dict(counts),
                        }
                    ),
                    flush=True,
                )
            print(
                json.dumps(
                    {
                        "block": block,
                        "microbenchmark_startup_jit_entries": dict(startup),
                        "microbenchmark_dynamic_rows_additional_jit_entries": dict(counts - startup),
                        "note": "Not model startup/serving counts; disk-cache lookups may be included.",
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--vocab", type=int)
    parser.add_argument("--inputs", help="Tensor-only snapshot of a real base/bias pair")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--blocks", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if min(*args.rows, args.steps, args.samples, args.repeats) < 1:
        parser.error("rows, steps, samples and repeats must be positive")
    main(args)
