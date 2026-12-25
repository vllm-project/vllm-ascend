# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline gate. Run in the service environment with ASCEND_RT_VISIBLE_DEVICES=6."""

import argparse
import json
import traceback
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops import cannbot_dsl as cbd
from vllm_ascend.ops.cannbot_dsl import outputs
from vllm_ascend.ops.cannbot_dsl.accuracy import check, check_accuracy, inputs, poison, stock
from vllm_ascend.ops.cannbot_dsl.loader import HC_OP, KV_OP, OPS, artifact_path, build


def graph_check(fn, op, width, limit, eps):
    args = inputs(op, width, 16, 0, limit, eps)
    out = outputs(op, args[0], width)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        poison(out)
        fn(*args, *out)
        poison(out)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        fn(*args, *out)
    for seed in (37, 83):
        fresh = inputs(op, width, 16, seed, limit, eps)
        for dst, src in zip(args, fresh):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
        expected = stock(op, fresh)
        previous = None
        for replay in range(2):
            poison(out)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                graph.replay()
            torch.npu.current_stream().wait_stream(stream)
            check(op, out, expected, f"H={width} graph seed={seed} replay={replay}")
            if previous is not None and not all(torch.equal(t.view(torch.uint8), p) for t, p in zip(out, previous)):
                raise AssertionError(f"non-deterministic replay: {op} H={width}")
            previous = [t.view(torch.uint8).clone() for t in out]


def parameter_graph_check(weight, run):
    """Exercise the installed runtime provider after plain-Tensor warmup."""
    cbd.preload_all(warmup=cbd._warmup)
    parameter = torch.nn.Parameter(weight, requires_grad=False)
    base = cbd._as_base_tensor(parameter)
    if type(base) is not torch.Tensor or base.data_ptr() != parameter.data_ptr():
        raise AssertionError("CBD Parameter conversion must alias the same device storage")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = run(parameter)
        if out is None:
            raise AssertionError("CBD runtime wrapper bypassed the preloaded provider")
    with torch.npu.stream(stream):
        poison(out)
        graph.replay()
    torch.npu.current_stream().wait_stream(stream)
    return out


def time_us(call, iterations, replays):
    """Measure device time per captured call, excluding Python provider dispatch."""
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(10):
            call()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        for _ in range(iterations):
            call()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    with torch.npu.stream(stream):
        graph.replay()
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (iterations * replays)


def verify(op, width, options, fn):
    check_accuracy(fn, op, width, options.limit, options.eps)
    graph_check(fn, op, width, options.limit, options.eps)
    for rows in (16, 64):
        args = inputs(op, width, rows, 17, options.limit, options.eps)
        baseline = time_us(partial(stock, op, args), options.iters, options.replays)
        fused = time_us(lambda args=args: fn(*args, *outputs(op, args[0], width)), options.iters, options.replays)
        print(
            f"NPUGraph {op} H={width} T={rows} stock={baseline:.3f}us CBD={fused:.3f}us speedup={baseline / fused:.3f}x"
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Checkpoint config.json for swiglu_limit and rms_norm_eps")
    parser.add_argument("--limit", type=float, default=7.0)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--iters", type=int, default=100, help="Calls captured per graph")
    parser.add_argument("--replays", type=int, default=20, help="Timed graph replays")
    opts = parser.parse_args()
    if opts.config:
        config = json.loads(opts.config.read_text(encoding="utf-8"))
        text = config.get("text_config", config)
        opts.limit = float(text["swiglu_limit"])
        opts.eps = float(text["rms_norm_eps"])
    if opts.limit <= 0 or opts.eps <= 0 or opts.iters <= 0 or opts.replays <= 0:
        parser.error("limit, eps, iters and replays must be positive")
    torch.npu.set_device(0)
    print(
        "Exact SwiGLU and scales, RMSNorm BF16 <=1 ULP at <=1e-4 with co-located FP8 ties, "
        f"device={torch.npu.get_device_name(0)} limit={opts.limit} eps={opts.eps}"
    )
    failures = []
    for op, widths in OPS.items():
        if op in (HC_OP, KV_OP):
            continue  # Requires the separate Wave S2 HC operator gate.
        for width in widths:
            path = artifact_path(op, width)
            print(f"Checking {path}", flush=True)
            try:
                build(op, width, partial(verify, op, width, opts))
                if op == "rmsnorm_mxquant":
                    args = inputs(op, width, 16, 37, opts.limit, opts.eps)
                    out = parameter_graph_check(args[1], partial(cbd.maybe_rmsnorm_mxquant, args[0], eps=args[2]))
                    check(op, out, stock(op, args), f"H={width} Parameter graph")
            except Exception:
                traceback.print_exc()
                failures.append(path.name)
            else:
                print(f"PASS {path}", flush=True)
    if failures:
        raise SystemExit(f"FAILED {failures}")


if __name__ == "__main__":
    main()
