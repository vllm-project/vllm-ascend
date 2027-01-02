# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json
import random
import statistics
import time
from collections.abc import Callable

import torch
import torch_npu

from vllm_ascend.attention.dsa_attn_kv_plan import get_dsa_attn_kv_plan
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op


def baseline(slots, block_size):
    valid = slots >= 0
    invalid = torch.full_like(slots, -1)
    block_idx = torch.where(valid, torch.div(slots, block_size, rounding_mode="floor"), invalid)
    offset = torch.where(valid, slots % block_size, invalid)
    return torch.stack([block_idx, offset], dim=-1).to(torch.int32)


def capture(step: Callable[[], None], repeats: int) -> torch.npu.NPUGraph:
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        for _ in range(repeats):
            step()
    return graph


def paired_timings(steps, graphs, rounds, pairs, repeats, rng):
    results = []
    for round_no in range(rounds):
        for mode in ("eager", "aclgraph"):
            timings = [[], []]
            for _ in range(pairs):
                first = rng.randrange(2)
                for index in (first, 1 - first):
                    start = time.perf_counter_ns()
                    if mode == "eager":
                        for _ in range(repeats):
                            steps[index]()
                    else:
                        graphs[index].replay()
                    torch.npu.synchronize()
                    timings[index].append((time.perf_counter_ns() - start) / (repeats * 1000))
            results.append(
                {
                    "round": round_no + 1,
                    "mode": mode,
                    "baseline_median_us": statistics.median(timings[0]),
                    "candidate_median_us": statistics.median(timings[1]),
                    "baseline_p95_us": statistics.quantiles(timings[0], n=20, method="inclusive")[18],
                    "candidate_p95_us": statistics.quantiles(timings[1], n=20, method="inclusive")[18],
                }
            )
    return results


def benchmark_case(plan, slots_cpu, block_size, args, rng):
    slots = slots_cpu.npu()
    expected = baseline(slots_cpu, block_size)
    outputs = [torch.empty_like(expected, device=slots.device) for _ in range(2)]

    def baseline_step():
        outputs[0].copy_(baseline(slots, block_size))

    def candidate_step():
        outputs[1].copy_(plan.format_dsa_slot_mapping(slots, block_size))

    steps = (baseline_step, candidate_step)
    for step, output in zip(steps, outputs):
        for _ in range(20):
            step()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    graphs = [capture(step, args.repeats) for step in steps]
    slots.copy_(slots_cpu.roll(1))
    for graph, output in zip(graphs, outputs):
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected.roll(1, dims=0), rtol=0, atol=0)
    return paired_timings(steps, graphs, args.rounds, args.pairs, args.repeats, rng)


def main():
    parser = argparse.ArgumentParser(description="Compare DSA slot formatting including the SWA metadata buffer copy.")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if args.rounds < 1 or args.pairs < 2 or args.repeats < 1:
        parser.error("Provide at least one round, two pairs and one repeat")
    torch.npu.set_device(0)
    if not get_current_hardware_profile().supports(HardwareCapability.DSA_FUSED_SLOT_FORMAT):
        parser.error("An Atlas A2 device is required")
    assert enable_custom_op()
    plan = get_dsa_attn_kv_plan(None)
    generator = torch.Generator().manual_seed(20261215)
    rng = random.Random(20261215)
    cases = []
    for dtype in (torch.int32, torch.int64):
        for tokens in (1, 32, 128, 512, 4096, 16384):
            block_size = 128
            slots_cpu = torch.randint(0, 4_194_304, (tokens,), dtype=dtype, generator=generator)
            slots_cpu[10::11] = -1
            samples = benchmark_case(plan, slots_cpu, block_size, args, rng)
            cases.append({"dtype": str(dtype), "tokens": tokens, "block_size": block_size, "samples": samples})
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "pairs_per_round": args.pairs,
                "repeats_per_sample": args.repeats,
                "bit_exact": True,
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
