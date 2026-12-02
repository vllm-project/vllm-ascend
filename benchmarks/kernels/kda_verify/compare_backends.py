# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare unfused and TileLang QKV-to-O paths on identical examples and a single NPU."""

import argparse
import gc
import json
import statistics
from pathlib import Path

import torch
import torch_npu
from support.fused import WEIGHT_REUSE_BATCHES, FusedMiddle
from support.inputs import Config, make_inputs
from support.native import Native
from support.timing import capture, paired

# Reference peaks used for the GLM5Next verification benchmark.
BF16_FLOPS_PER_SECOND = 432e12
HBM_BYTES_PER_SECOND = 4e12
PROJECTION_FLOPS_PER_TOKEN = 2 * (4096 * 24896 + 2 * 128 * 8192 + 8192 * 4096)
TOLERANCES = {
    "output": (0.025, 0.002),
    "cache": (0, 0),
    "correction": (1e-4, 1e-6),
    "kg": (0.01, 0.0001),
    "norm": (0.025, 0.002),
    "checkpoint": (0, 0),
}


def model_utilization(
    batch,
    latency_us,
    *,
    fused,
    tokens=6,
    projection_rows=None,
    output_rows=None,
    batch_gates=False,
    bandwidth=HBM_BYTES_PER_SECOND,
):
    """Estimate logical traffic. Actual HBM traffic requires device counters."""
    rows = batch * tokens
    weights = 275_481_088
    state_and_history = 64 * 128 * 128 * 4 + (tokens + 5) * 3 * 8192 * 2
    tensors = tokens * (4 * 24896 + 4 * 8192 + 4 * 4096 + 4 * 8192 + 4 * 8192)
    logical_bytes = weights + batch * (state_and_history + tensors + 4)
    if not fused:
        logical_bytes += 8 + batch * (9 * tokens * 4 * 8192 + 16)
    if fused and projection_rows is None:
        projection_rows = 54 if tokens in (6, 8) and batch in (6, 7, 8) else rows
    if fused and projection_rows > rows:
        logical_bytes += 4 * rows * 4096
    if fused and output_rows is not None and output_rows > rows:
        logical_bytes += 4 * rows * 8192
    # Two materialized BF16 gates, each written and read once.
    gate_bytes = 2 * 2 * 2 * rows * 8192 if fused and batch_gates else 0
    seconds = latency_us * 1e-6
    mfu = 100 * PROJECTION_FLOPS_PER_TOKEN * rows / (BF16_FLOPS_PER_SECOND * seconds)
    mbu = 100 * logical_bytes / (bandwidth * seconds)
    path_mbu = 100 * (logical_bytes + gate_bytes) / (bandwidth * seconds)
    return {
        "mfu_pct": mfu,
        "logical_mbu_pct": path_mbu,
        "sum_points": mfu + path_mbu,
        "fixed_work_mbu_pct": mbu,
        "fixed_work_sum_points": mfu + mbu,
    }


def observe(n, output):
    return {
        "output": output,
        "cache": n.cs,
        "correction": n.correction[1:],
        "kg": n.kg[1:],
        "norm": n.normalized,
        "checkpoint": n.state,
    }


def validate(n, output, expected, reference_state):
    result = {}
    for key, actual in observe(n, output).items():
        target = reference_state if key == "checkpoint" else expected[key]
        rtol, atol = TOLERANCES[key]
        torch.testing.assert_close(
            actual,
            target,
            rtol=rtol,
            atol=atol,
            msg=lambda msg, key=key: key + " " + msg,
        )
        if key != "checkpoint":
            result[key] = (actual.float() - target.float()).abs().max().item()
    return result


def run_batch(b, args):
    c = Config(batch=b, tokens=args.tokens)
    n = Native(c, make_inputs(c, device="npu", seed=args.seed + b))
    n.cs_base[1:, 3:] = torch.randn_like(n.cs_base[1:, 3:]) * 0.25
    paths = {"unfused": n, "tilelang": FusedMiddle(n, tuned=True, reuse_weights=True)}
    checks = []
    state = n.state.clone()
    lengths = list(dict.fromkeys((1, min(2, c.tokens), c.tokens)))
    for accept in lengths + (["mixed"] if b > 1 else []):
        if accept == "mixed":
            n.accepted.copy_(torch.arange(b, device="npu", dtype=torch.int32) % c.tokens + 1)
        else:
            n.accepted.fill_(accept)
        n.reset()
        ref = {k: v.clone() for k, v in observe(n, n()).items() if k != "checkpoint"}
        n.reset()
        checks.append(
            {
                "accepted": accept,
                "tilelang": validate(n, paths["tilelang"](), ref, state),
            }
        )
    del ref
    n.accepted.fill_(1)
    graphs = {}
    for k, f in paths.items():
        n.reset()
        graphs[k] = capture(f, args.repeat)
    # Change history after capture and poison all public output buffers. This
    # checks that replay recomputes outputs and writes back the state.
    n.accepted.fill_(min(2, c.tokens))
    n.reset()
    # Capture-time allocations are shared within each graph. Compute the native
    # reference by replaying the same number of steps from identical history.
    for _ in range(args.repeat):
        prediction = n()
    ref = {k: v.clone() for k, v in observe(n, prediction).items() if k != "checkpoint"}
    for k, (g, out) in graphs.items():
        n.reset()
        n.correction[1:].fill_(float("nan"))
        n.kg[1:].fill_(float("nan"))
        n.normalized.fill_(float("nan"))
        out.fill_(float("nan"))
        g.replay()
        validate(n, out, ref, state)
    n.accepted.fill_(1)
    n.reset()
    timings = paired([g for g, _ in graphs.values()], args.repeat, samples=args.samples, warmup=5)
    samples = dict(zip(graphs, timings))
    medians = {k: statistics.median(x) for k, x in samples.items()}
    return {
        "batch": b,
        "tilelang_projection_rows": paths["tilelang"].projection_rows,
        "tilelang_batch_gates": paths["tilelang"].batch_gates,
        "tilelang_weight_reuse": b in WEIGHT_REUSE_BATCHES,
        "checks": checks,
        "graph_replay_validated": True,
        "median_us": medians,
        "model_utilization": {
            k: model_utilization(
                b,
                us,
                fused=k == "tilelang",
                tokens=c.tokens,
                bandwidth=args.bandwidth,
                output_rows=paths["tilelang"].output_rows,
                projection_rows=paths["tilelang"].projection_rows,
                batch_gates=paths["tilelang"].batch_gates,
            )
            for k, us in medians.items()
        },
        "samples_us": samples,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="1:80")
    p.add_argument("--tokens", type=int, choices=range(1, 17), default=6)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=83700)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--samples", type=int, default=15)
    args = p.parse_args()
    torch.npu.set_device(0)
    device_name = torch.npu.get_device_name(0)
    args.bandwidth = 1.4e12 if device_name == "Ascend950PR_958b" else HBM_BYTES_PER_SECOND
    torch.set_num_threads(2)
    batches = list(range(1, 81)) if args.batches == "1:80" else [int(k) for k in args.batches.split(",")]
    if args.repeat < 1 or args.samples < 1 or any(not 1 <= b <= 80 for b in batches):
        p.error("repeat and samples must be positive and batches must be in [1, 80]")
    dest = Path(args.out)
    report = {
        "tokens_per_request": args.tokens,
        "seed": args.seed,
        "repeat": args.repeat,
        "samples": args.samples,
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "reference_peaks": {
            "device": device_name,
            "bf16_flops_per_second": BF16_FLOPS_PER_SECOND,
            "hbm_bytes_per_second": args.bandwidth,
        },
        "rows": [],
    }
    for b in batches:
        row = run_batch(b, args)
        report["rows"].append(row)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(dest)
        print(b, row["median_us"], flush=True)
        gc.collect()
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
