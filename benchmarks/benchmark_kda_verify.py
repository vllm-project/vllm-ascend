# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare native Ascend C Verify with the existing Triton fallback on A5.

Example: python benchmarks/benchmark_kda_verify.py --batch 6 --window 4
This is an operator benchmark, not a model throughput/accuracy evaluation.
Use an idle NPU for an isolated measurement; preserve all samples otherwise.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

from vllm_ascend.ops.ascendc.kda_recoverssm import KDAParallelVerify
from vllm_ascend.ops.ascendc.kda_recoverssm import kda_recoverssm_verify as native_verify
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify as triton_verify


@torch.inference_mode()
def benchmark(args):
    torch.npu.set_device(args.device)
    torch.manual_seed(51133)
    device = torch.device("npu", args.device)
    init_workspace_manager(device)
    batch, heads, window, dim = args.batch, args.heads, args.window, 128
    packed = torch.randn(1, batch * window, 3 * heads, dim, device=device, dtype=torch.bfloat16)
    q, k, v = packed.split(heads, dim=2)
    gate = torch.randn_like(q)
    beta = torch.randn(1, batch * window, heads, device=device, dtype=q.dtype)
    a_log = torch.randn(heads, device=device) * 0.1
    bias = torch.randn(heads * dim, device=device) * 0.1
    state = torch.randn(batch + 1, heads, dim, dim, device=device) * 0.05
    initial_state = state.clone()
    starts = torch.arange(0, (batch + 1) * window, window, device=device, dtype=torch.int32)
    indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    owner = KDAParallelVerify(batch, heads, window, device)
    owner.bind(state, {})
    calls, outputs, compile_seconds = {}, {}, {}
    shape = (batch, heads, window, dim)
    # Each arm owns its Commit records and outputs. Only the temporary native
    # worker workspace is shared; it is consumed entirely within each call.
    for name, entry in (("triton", triton_verify), ("ascendc", native_verify)):
        correction = torch.empty(shape, device=device)
        kg = torch.empty(*shape[:-1], 2 * dim, device=device, dtype=q.dtype)
        decay = torch.empty(shape, device=device, dtype=q.dtype)
        normalized = torch.empty_like(decay)
        out = torch.empty_like(v)
        outputs[name] = out
        positional = (q, k, v, gate, beta, a_log, bias, -5.0, state, correction, kg, starts, indices, window)
        keyword = dict(out=out, decay_cache=decay, normalized_key_cache=normalized, store_raw_gate=False)
        if name == "ascendc":
            keyword["parallel_verify"] = owner

        def invoke(entry=entry, positional=positional, keyword=keyword):
            assert entry(*positional, **keyword) is keyword["out"]

        calls[name] = invoke
        start = time.perf_counter()
        invoke()
        torch.npu.synchronize()
        compile_seconds[name] = time.perf_counter() - start
        for _ in range(20):
            invoke()
    torch.npu.synchronize()
    assert torch.equal(state, initial_state)
    assert all(torch.isfinite(out).all() for out in outputs.values())
    graphs = {}
    for name, invoke in calls.items():
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(args.graph_calls):
                invoke()
        graphs[name] = graph
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    samples = {name: [] for name in calls}
    names = list(calls)
    # Alternate arm order, and keep all samples, including interference.
    for repeat in range(args.samples):
        for name in names[repeat % 2 :] + names[: repeat % 2]:
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(args.replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / (args.graph_calls * args.replays))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    repository = Path(__file__).resolve().parents[1]
    source_roots = (
        repository / "vllm_ascend/ops/ascendc",
        repository / "csrc/attention/kda_recoverssm_verify",
    )
    result = dict(
        batch=batch,
        heads=heads,
        dim=dim,
        window=window,
        graph_calls=args.graph_calls,
        replays=args.replays,
        samples_us=samples,
        median_us=medians,
        compile_seconds=compile_seconds,
        native_latency_change_pct=(medians["ascendc"] / medians["triton"] - 1) * 100,
        torch_version=torch.__version__,
        torch_npu_version=torch_npu.__version__,
        source_sha256={
            str(path.relative_to(repository)): hashlib.sha256(path.read_bytes()).hexdigest()
            for source_root in source_roots
            for path in sorted(source_root.rglob("*"))
            if path.suffix in (".py", ".asc", ".h", ".cpp", ".txt")
        },
    )
    # Retain owners and graph buffers until all device work has completed.
    torch.npu.synchronize()
    reset_workspace_manager()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--window", type=int, choices=(4, 8), default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--graph-calls", type=int, default=50)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.heads, args.samples, args.graph_calls, args.replays) < 1:
        parser.error("all dimensions and timing counts must be positive")
    result = benchmark(args)
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    print(serialized)
