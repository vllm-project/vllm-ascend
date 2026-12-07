# SPDX-License-Identifier: Apache-2.0
"""Compare identical HC token rows at different batch sizes, without a model.

Run with --native-only on an unmodified build; omit it after building the
fixed-K operator. Prints exact mismatches, relative L2, and median op latency.
"""

import argparse
import json
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import bootstrap_custom_op_env

OUTPUT_NAMES = ("y", "post", "comb", "pre")


def make_inputs(max_tokens, hidden_size, seed, premix):
    generator = torch.Generator().manual_seed(seed)
    # Repeat the same row so both batch size and row position can be varied.
    row = torch.randn(4, hidden_size, generator=generator).bfloat16()
    x = row.unsqueeze(0).expand(max_tokens, -1, -1).contiguous().npu()
    weights = (torch.randn(24, 4 * hidden_size, generator=generator) / (4 * hidden_size) ** 0.5).npu()
    scale = torch.tensor([1.0, 1.0, 1.0]).npu()
    base = torch.randn(24, generator=generator).npu()
    pre_mix = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(max_tokens, -1).contiguous().npu() if premix else None
    return x, weights, scale, base, pre_mix


def run_op(op, inputs, tokens):
    x, weights, scale, base, pre_mix = inputs
    return op(
        x[:tokens],
        weights,
        scale,
        base,
        None if pre_mix is None else pre_mix[:tokens],
        hc_mult=4,
        hc_sinkhorn_iters=20,
        norm_eps=1e-20,
        hc_eps=1e-6,
    )


def difference(actual, reference):
    actual, reference = actual.float(), reference.float()
    delta = actual - reference
    return {
        "different_elements": int(torch.count_nonzero(delta)),
        "elements": actual.numel(),
        "max_abs": float(delta.abs().max()),
        "relative_l2": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference).clamp_min(1e-30)),
    }


def latency(op, inputs, tokens, repeats):
    for _ in range(5):
        run_op(op, inputs, tokens)
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        outputs = run_op(op, inputs, tokens)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), tuple(value.cpu() for value in outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192, 896, 33, 32, 6, 1])
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--no-premix", action="store_true")
    parser.add_argument(
        "--require-fixed",
        action="store_true",
        help="Require exact outputs for M>32 (known small-M comb difference excluded)",
    )
    args = parser.parse_args()
    if min(args.tokens) <= 0 or args.hidden_size <= 0 or args.repeats <= 0:
        parser.error("tokens, hidden-size and repeats must be positive")
    torch.npu.set_device(args.device)
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    inputs = make_inputs(max(args.tokens), args.hidden_size, args.seed, not args.no_premix)
    policies = {"adaptive": torch.ops._C_ascend.npu_hc_pre_v3}
    if not args.native_only:
        policies["fixed_k"] = torch.ops._C_ascend.npu_hc_pre_fixed_k
    baseline = None
    for policy, op in policies.items():
        _, reference = latency(op, inputs, max(args.tokens), args.repeats)
        if baseline is None:
            baseline = reference
        for tokens in args.tokens:
            elapsed, outputs = latency(op, inputs, tokens, args.repeats)
            compared = list(outputs)
            stats = {
                name: difference(value, ref[-1:].expand_as(value))
                for name, value, ref in zip(OUTPUT_NAMES, compared, reference)
            }
            same_batch = run_op(op, inputs, tokens)
            repeat_exact = all(torch.equal(a, b.cpu()) for a, b in zip(outputs, same_batch))
            print(
                json.dumps(
                    {
                        "policy": policy,
                        "tokens": tokens,
                        "hidden_size": args.hidden_size,
                        "median_ms": elapsed,
                        "repeat_exact": repeat_exact,
                        "vs_same_policy_large_M": stats,
                        "vs_adaptive_large_M": {
                            name: difference(value, ref[-1:].expand_as(value))
                            for name, value, ref in zip(OUTPUT_NAMES, compared, baseline)
                        },
                    }
                ),
                flush=True,
            )
            if args.require_fixed and policy == "fixed_k" and tokens > 32:
                assert repeat_exact and all(value["different_elements"] == 0 for value in stats.values()), stats


if __name__ == "__main__":
    main()
