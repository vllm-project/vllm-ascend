# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark npu_dequant_swiglu_quant latency inside an NPU graph.

``npu_dequant_swiglu_quant`` fuses dequant -> SwiGLU -> dynamic-quant into
a single custom op. It is the shared-expert post-GEMM epilogue for W8A8
MoE models (DeepSeek-V4/V4.1, Step5, GLM5-Next, MiniMax-M3, Kimi-K3).
Profiling of DeepSeek-V4-Flash-0731-w8a8 TP=8 on A2 (910B) shows
DequantSwigluQuant at 0.46% of total device time.

Run: python benchmarks/benchmark_quant_dequant_swiglu.py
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


# Repro shapes from test_dequant_swiglu_quant.py + DSV4 decode shapes.
# DSV4 shared-expert gate_up has K = 2 * moe_intermediate_size = 2 * 2048 = 4096.
_REPRO_CASES = [
    ([4608, 2048], "large_2048_aligned"),
    ([2, 192], "small_192_misaligned"),
    ([4, 192], "small_192_misaligned_4rows"),
    ([8, 384], "small_384_aligned"),
    ([1, 256], "single_row_256_aligned"),
    ([32, 4096], "dsv4_decode_32x4096"),
    ([128, 4096], "dsv4_decode_128x4096"),
]


def make_dequant_inputs(
    x_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct npu_dequant_swiglu_quant inputs.

    Mirrors ``test_dequant_swiglu_quant.py:67-73``.
    """
    x = torch.randint(-100, 100, x_shape, dtype=torch.int32, device="npu")
    weight_scale = torch.randn(x_shape[1], dtype=torch.float32, device="npu") * 0.1
    activate_scale = torch.randn((x_shape[0], 1), dtype=torch.float32, device="npu") * 0.5
    return x, weight_scale, activate_scale


def dequant_swiglu_quant_fn(
    x: torch.Tensor, weight_scale: torch.Tensor, activate_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._C_ascend.npu_dequant_swiglu_quant(
        x=x,
        weight_scale=weight_scale,
        activation_scale=activate_scale,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        activate_left=True,
        quant_mode=1,
        swiglu_mode=1,
        clamp_limit=0.0,
        glu_alpha=1.0,
        glu_bias=0.0,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(41)

    for x_shape, desc in _REPRO_CASES:
        x, weight_scale, activate_scale = make_dequant_inputs(x_shape)

        # Correctness guard: output is the SwiGLU half of the input dim.
        out, _ = dequant_swiglu_quant_fn(x, weight_scale, activate_scale)
        expected_shape = tuple(x_shape[:-1]) + (x_shape[-1] // 2,)
        assert out.shape == expected_shape, f"{out.shape} != {expected_shape}"

        us = graph_latency_us(dequant_swiglu_quant_fn, x, weight_scale, activate_scale)
        print(
            json.dumps(
                {
                    "op": "npu_dequant_swiglu_quant",
                    "desc": desc,
                    "M": x_shape[0],
                    "K": x_shape[1],
                    "latency_us": us,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
