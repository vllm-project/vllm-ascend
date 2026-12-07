# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark grouped_matmul_swiglu_quant latency inside an NPU graph.

``grouped_matmul_swiglu_quant`` fuses MoE expert GEMM1 + SwiGLU + act-quant
into one custom op. Profiling of DeepSeek-V4-Flash-0731-w8a8 TP=8 on A2
(910B) shows GroupedMatmulSwigluQuant at 7.70% of total device time — the
single largest quantization-op cost.

The bare ``npu_grouped_matmul`` (GroupedMatmul, 5.74% in profiling) is not
covered here: its W8A8 WeightNz kernel requires expert weights loaded from
a real checkpoint with the FRACTAL_NZ storage layout, which cannot be
reproduced from a freshly-allocated int8 tensor in a standalone benchmark.
That baseline is left for a future benchmark driven by real checkpoint
weights.

Run: python benchmarks/benchmark_quant_moe_gmm_ops.py
Times exclude compilation, graph capture and host tensor allocation.
"""

import argparse
import json
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

# enable internal format + vllm-ascend custom ops (mirrors the op tests)
torch_npu.npu.config.allow_internal_format = True
enable_custom_op()


def graph_latency_us(fn, *args, batch: int = 32, repeats: int = 20) -> float:
    """Capture ``fn(*args)`` into an NPU graph and time replays.

    Pattern copied from ``benchmarks/quantize_indexer_query.py``.
    """
    for _ in range(3):
        fn(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        for _ in range(batch):
            output = fn(*args)
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (batch * repeats))
    del output
    return statistics.median(samples)


def generate_group_list(E: int, M: int) -> torch.Tensor:
    """Build a non-decreasing expert boundary list whose last value equals M.

    The ``test_grouped_matmul_swiglu_quant.py`` helper used random increments
    that rarely summed to M for large M/E ratios, so the rescale branch never
    ran and the last expert covered almost no rows. Here we draw per-expert
    counts summing to M and take their cumulative sum, guaranteeing every row
    is assigned to an expert.
    """
    counts = torch.randint(1, max(2, M // E * 2 + 1), (E,))
    counts = counts * M // counts.sum()
    # Fix rounding drift so the total is exactly M.
    counts[-1] += M - int(counts.sum().item())
    return torch.cumsum(counts, dim=0).to(torch.int64)


def make_swiglu_quant_inputs(
    M: int, K: int, N: int, E: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Construct grouped_matmul_swiglu_quant inputs.

    Mirrors ``test_grouped_matmul_swiglu_quant.py:135-152``: x is ``(M, K)``
    int8, weight is ``(E, K, N)`` int8 NZ-cast then packed to quint4x2,
    weight_scale is ``(E, 1, N)`` reinterpreted as int64, pertoken_scale is
    ``(M,)`` float32, group_list is non-decreasing, bias is ``(E, N)`` float32.
    Tensors are allocated directly on the NPU to avoid CPU-to-NPU copies, and
    the scale reinterpretation is done in PyTorch (no NumPy roundtrip).
    """
    x = torch.randint(-5, 5, (M, K), dtype=torch.int8, device="npu")
    weight_ori = torch.randint(-5, 5, (E, K, N), dtype=torch.int8, device="npu")
    weight_nz = torch_npu.npu_format_cast(weight_ori.to(torch.float32), 29)
    pack_weight = torch_npu.npu_quantize(weight_nz, torch.tensor([1.0], device="npu"), None, torch.quint4x2, -1, False)

    weight_scale = torch.randn(E, 1, N, dtype=torch.float32, device="npu")
    # Reinterpret the fp32 scale bits as uint64 in-place (pure PyTorch, no NumPy).
    # Cast via uint32 so negative float32 bit patterns are *zero*-extended into
    # int64 — matching the np.uint32 -> np.int64 packing in the reference test.
    # grouped_matmul_swiglu_quant reads weightScaleGM as uint64_t, so the upper
    # 32 bits must stay clear (a direct int32 -> int64 cast would sign-extend).
    scale_uint64 = weight_scale.view(torch.int32).to(torch.uint32).to(torch.int64)

    pertoken_scale = torch.randn(M, dtype=torch.float32, device="npu")
    group_list = generate_group_list(E, M).npu()
    bias = torch.zeros((E, N), dtype=torch.float32, device="npu").uniform_(-5, 5)
    return x, pack_weight, scale_uint64, pertoken_scale, group_list, bias


def swiglu_quant_fn(
    x: torch.Tensor,
    pack_weight: torch.Tensor,
    bias: torch.Tensor,
    group_list: torch.Tensor,
    scale_uint64: torch.Tensor,
    pertoken_scale: torch.Tensor,
) -> torch.Tensor:
    """Mirrors ``test_grouped_matmul_swiglu_quant.py:158-165``."""
    output, _output_scale, _ = torch.ops._C_ascend.grouped_matmul_swiglu_quant(
        x=x,
        weight=pack_weight,
        bias=bias,
        group_list=group_list,
        weight_scale=scale_uint64,
        x_scale=pertoken_scale,
    )
    return output


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # DSV4-w8a8 TP=8: hidden=4096, moe_intermediate=2048, 256 experts / 8 = 32 local.
    # gmm1: K=hidden=4096, N=2*intermediate=4096.
    parser.add_argument("--tokens", type=int, nargs="+", default=[32, 128, 512, 4096])
    parser.add_argument("--experts", type=int, nargs="+", default=[32])
    parser.add_argument("--moe-k", type=int, nargs="+", default=[4096])
    parser.add_argument("--moe-n", type=int, nargs="+", default=[4096])
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(41)

    for E in args.experts:
        for K in args.moe_k:
            for N in args.moe_n:
                for M in args.tokens:
                    sx, spw, ssu, sps, sgl, sbias = make_swiglu_quant_inputs(M, K, N, E)
                    # Correctness guard: output is the SwiGLU half of N.
                    sout = swiglu_quant_fn(sx, spw, sbias, sgl, ssu, sps)
                    assert sout.shape == (M, N // 2), f"{sout.shape} != ({M}, {N // 2})"

                    sq_us = graph_latency_us(swiglu_quant_fn, sx, spw, sbias, sgl, ssu, sps)
                    print(
                        json.dumps(
                            {
                                "op": "grouped_matmul_swiglu_quant",
                                "M": M,
                                "K": K,
                                "N": N,
                                "E": E,
                                "latency_us": sq_us,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
