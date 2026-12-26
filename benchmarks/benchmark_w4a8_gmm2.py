# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare W4A8 GMM2 with native grouped matmul on one A3 NPU.

Run with --min-speedup 1.0 to fail on a median latency regression. Both
graphs include the same activation copy because native MSD modifies X.
"""

import argparse
import statistics

import torch
import torch_npu

from vllm_ascend.utils import enable_custom_op


def _routes(experts: int, valid: int, active: int) -> torch.Tensor:
    """Distribute rows among experts spread over the entire local shard."""
    counts = torch.zeros(experts, dtype=torch.long)
    ids = torch.linspace(0, experts - 1, active).round().long()
    counts[ids] = valid // active
    counts[ids[: valid % active]] += 1
    return counts.npu()


def _capture(fn, stream):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        for _ in range(16):
            y = fn()
    for _ in range(5):
        graph.replay()
    torch.npu.synchronize()
    return graph, y


@torch.inference_mode()
def measure(m: int, k: int, n: int, e: int, valid: int, active: int) -> float:
    counts = _routes(e, valid, active)
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8).npu()
    packed = torch.randint(-128, 128, (e, k, n // 2), dtype=torch.int8).npu()
    w = torch_npu.npu_format_cast(packed, 29).view(torch.int32).contiguous()
    s = (0.001 + torch.rand(e, 1, n) * 0.006).view(torch.int32).long().npu()
    b = torch.randn(e, n).npu()
    q = torch.rand(m).mul_(0.02).npu()

    def native():
        return torch_npu.npu_grouped_matmul(
            x=[x.clone()],
            weight=[w],
            scale=[s],
            bias=[b],
            per_token_scale=[q],
            group_list=counts,
            group_list_type=1,
            group_type=0,
            split_item=2,
            output_dtype=torch.bfloat16,
        )[0]

    def indexed():
        return torch.ops._C_ascend.w4a8_gmm2(x.clone(), w, s, b, q, counts)

    stream = torch.npu.Stream()
    pairs = [_capture(fn, stream) for fn in (native, indexed)]
    torch.testing.assert_close(pairs[0][1][:valid].cpu(), pairs[1][1][:valid].cpu(), rtol=0, atol=0)
    timings: list[list[float]] = [[], []]
    for i in range(12):
        for j in (i % 2, 1 - i % 2):
            graph = pairs[j][0]
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                graph.replay()
            end.record()
            torch.npu.synchronize()
            timings[j].append(start.elapsed_time(end) * 1000 / (16 * 20))
    base, fast = map(statistics.median, timings)
    print(
        f"{m=:2} {k=:4} {n=:4} {e=:3} {valid=:2} {active=:2} "
        f"native={base:.2f}us indexed={fast:.2f}us speedup={base / fast:.2f}x"
    )
    return base / fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-speedup", type=float, default=0.0)
    args = parser.parse_args()
    enable_custom_op()
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # Capacity, K, N, local experts, valid rows, active experts.
    cases = [
        (8, 512, 1024, 32, 4, 3),
        (16, 1024, 3072, 64, 8, 6),
        (32, 512, 2048, 128, 16, 10),
        (32, 512, 2048, 128, 32, 1),
        (32, 512, 2048, 128, 32, 32),
        (32, 1024, 4096, 128, 16, 10),
        (32, 1024, 4096, 128, 32, 32),
    ]
    ratios = [measure(*case) for case in cases]
    if min(ratios) < args.min_speedup:
        raise SystemExit(f"worst speedup {min(ratios):.2f}x is below {args.min_speedup}x")


if __name__ == "__main__":
    main()
