# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A/B the projected ViT RoPE path, optionally through its FIA consumer."""

import argparse
import json
import statistics
import time
from functools import partial
from types import SimpleNamespace

import torch
import torch_npu

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41VisionAttention
from vllm_ascend.ops.rotary_embedding import AscendApplyRotaryEmb


def original(qkv, cos, sin, rotate):
    q, k, v = (x.view(-1, 16, 64) for x in qkv.chunk(3, dim=-1))
    q, k = rotate(torch.stack((q, k)), cos, sin).unbind()
    return q, k, v


def run_fia(run, lengths):
    q, k, v = run()
    return (
        torch_npu.npu_fused_infer_attention_score(
            q,
            k.contiguous(),
            v.contiguous(),
            num_heads=16,
            num_key_value_heads=16,
            input_layout="TND",
            scale=0.125,
            actual_seq_lengths=lengths,
            actual_seq_lengths_kv=lengths,
        )[0],
    )


def measure_us(run, iterations):
    start = time.perf_counter_ns()
    for _ in range(iterations):
        run()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / iterations / 1000


def capture(run):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    graph.replay()
    return graph.replay, output


def stats(samples):
    p95 = sorted(samples)[(95 * len(samples) + 99) // 100 - 1]
    return dict(mean=statistics.mean(samples), median=statistics.median(samples), p95=p95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[127, 512, 1024, 2048, 4096])
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--stage", choices=["rope", "fia"], nargs="+", default=["rope", "fia"])
    parser.add_argument("--mode", choices=["eager", "graph"], nargs="+", default=["eager", "graph"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()
    if min(*args.tokens, args.rounds, args.pairs, args.iterations) < 1:
        parser.error("Sample counts and token counts must be positive")

    torch.npu.set_device(0)
    gen = torch.Generator().manual_seed(796)
    rope = AscendApplyRotaryEmb.__new__(AscendApplyRotaryEmb)
    rope.enable_fp32_compute = True
    rope.is_neox_style = True
    owner = SimpleNamespace(hidden_size=1024, n_heads=16, head_dim=64, apply_rotary_emb=rope.forward_oot)
    for tokens in args.tokens:
        qkv = torch.randn(tokens, 3072, generator=gen).to(device="npu", dtype=getattr(torch, args.dtype))
        angles = torch.randn(tokens, 32, generator=gen)
        cos, sin = angles.cos().npu(), angles.sin().npu()
        baseline = partial(original, qkv, cos, sin, rope.forward_oot)
        candidate = partial(DeepseekV41VisionAttention._rotate_projected_qkv, owner, qkv, cos, sin)
        for stage in args.stage:
            lengths = [tokens // 2, tokens] if tokens > 1 else [tokens]
            runs = (
                (baseline, candidate)
                if stage == "rope"
                else (partial(run_fia, baseline, lengths), partial(run_fia, candidate, lengths))
            )
            for mode in args.mode:
                outputs = [run() for run in runs]
                if mode == "graph":
                    measured, outputs = zip(*(capture(run) for run in runs))
                else:
                    measured = runs
                for expected, actual in zip(*outputs):
                    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                for run in measured:
                    measure_us(run, 24)
                for round_index in range(args.rounds):
                    samples = ([], [])
                    for pair in range(args.pairs):
                        first = (pair + round_index) % 2
                        for variant in (first, 1 - first):
                            samples[variant].append(measure_us(measured[variant], args.iterations))
                    old, new = map(stats, samples)
                    print(
                        json.dumps(
                            dict(
                                device=torch.npu.get_device_name(),
                                dtype=args.dtype,
                                tokens=tokens,
                                stage=stage,
                                mode=mode,
                                round=round_index + 1,
                                pairs=args.pairs,
                                iterations=args.iterations,
                                baseline_us=old,
                                candidate_us=new,
                                median_reduction_pct=100 * (1 - new["median"] / old["median"]),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
