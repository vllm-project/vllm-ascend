# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare Min-P scalar and vector maximum reduction on an idle NPU."""

import argparse
import json
import statistics
import time

import torch
import torch_npu
from vllm.triton_utils import triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.worker.v2.sample.min_p import _min_p_kernel, apply_min_p


def apply_scalar_min_p(logits, mapping, min_p):
    rows, vocab = logits.shape
    _min_p_kernel[(min(rows, get_vectorcore_num()),)](
        logits,
        logits,
        logits.stride(0),
        mapping,
        min_p,
        vocab,
        rows,
        BLOCK_SIZE=min(triton.next_power_of_2(vocab), 8192),
        VECTOR_REDUCTION=False,
        multibuffer=False,
    )


def summarize(values):
    return {
        "median_us": statistics.median(values),
        "mean_us": statistics.mean(values),
        "p95_us": statistics.quantiles(values, n=20, method="inclusive")[18],
    }


def benchmark(rows, vocab, mixed, mode, rounds, pairs, repeats):
    source = torch.randn(rows, vocab, device="npu")
    mapping = torch.arange(rows - 1, -1, -1, device="npu", dtype=torch.int32)
    min_p = torch.full((rows,), 0.12, device="npu")
    if mixed:
        min_p[::2] = 0.0
    outputs = [source.clone(), source.clone()]
    operators = [apply_scalar_min_p, apply_min_p]
    graphs = []
    calls = []
    for op, output in zip(operators, outputs):
        for _ in range(5):
            op(output, mapping, min_p)
        torch.npu.synchronize()
        if mode == "graph":
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for _ in range(repeats):
                    op(output, mapping, min_p)
            graphs.append(graph)
            calls.append(graph.replay)
        else:

            def run(op=op, output=output):
                for _ in range(repeats):
                    op(output, mapping, min_p)

            calls.append(run)

    for output, call in zip(outputs, calls):
        output.copy_(source)
        call()
    torch.npu.synchronize()
    assert torch.equal(*outputs), "Scalar and vector outputs differ"

    records = []
    for round_idx in range(rounds):
        samples = [[], []]
        for pair in range(pairs):
            order = (0, 1) if (round_idx + pair) % 2 == 0 else (1, 0)
            for i in order:
                outputs[i].copy_(source)
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                calls[i]()
                torch.npu.synchronize()
                samples[i].append((time.perf_counter_ns() - start) / repeats / 1e3)
        assert torch.equal(*outputs)
        record = {
            "rows": rows,
            "vocab": vocab,
            "mixed": mixed,
            "mode": mode,
            "round": round_idx + 1,
            "baseline": summarize(samples[0]),
            "candidate": summarize(samples[1]),
            "baseline_samples_us": samples[0],
            "candidate_samples_us": samples[1],
        }
        records.append(record)
        print({k: v for k, v in record.items() if not k.endswith("samples_us")}, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", default="min_p_benchmark.json")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(91)
    init_device_properties_triton()
    assert get_current_hardware_profile().supports(HardwareCapability.MIN_P_VECTOR_REDUCTION)
    cases = [
        (1, 32000, False),
        (1, 102400, False),
        (1, 151936, False),
        (4, 151936, True),
        (16, 151936, False),
        (32, 151936, True),
        (96, 102400, False),
        (1, 262144, False),
    ]
    results = []
    for rows, vocab, mixed in cases:
        for mode in ("eager", "graph"):
            results.extend(benchmark(rows, vocab, mixed, mode, args.rounds, args.pairs, args.repeats))
    data = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": triton.__version__,
        "rounds": args.rounds,
        "pairs": args.pairs,
        "repeats": args.repeats,
        "results": results,
    }
    with open(args.output, "w") as output:
        json.dump(data, output, indent=2)


if __name__ == "__main__":
    main()
