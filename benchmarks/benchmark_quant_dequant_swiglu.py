# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark npu_dequant_swiglu_quant latency inside an NPU graph.

``npu_dequant_swiglu_quant`` fuses dequant -> SwiGLU -> dynamic-quant into
a single custom op. It is the shared-expert post-GEMM epilogue for W8A8
MoE models (DeepSeek-V4/V4.1, Step5, GLM5-Next, MiniMax-M3, Kimi-K3).
Profiling of DeepSeek-V4-Flash-0731-w8a8 TP=8 on A2 (910B) shows
DequantSwigluQuant at 0.46% of total device time.

Steady-state caveat (per @RuqiuZheng's review): the graph replays the *same*
op on the *same* input/weight buffers 32 times per capture, then replays the
captured graph repeatedly. Data that fits in on-die cache will see a high hit
rate, unlike a real model where each layer alternates between different HBM
resident weights. The numbers here are therefore a *steady-state, data-reuse*
baseline (kernel throughput when cache-warm), not a model-end-to-end proxy.
Pass ``--rotate-weights N`` to instead rotate across N independent weight
sets per replay, which approximates the layer-alternating HBM access pattern.

Run: python benchmarks/benchmark_quant_dequant_swiglu.py
Times exclude compilation, graph capture and host tensor allocation.
"""

import argparse
import contextlib
import json
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

# enable internal format + vllm-ascend custom ops (mirrors the op tests)
torch_npu.npu.config.allow_internal_format = True
enable_custom_op()


def collect_env_metadata(graph_batch: int, repeats: int) -> dict:
    """Hardware/software metadata so a baseline regression can be told apart
    from an environment change (NPU model, CANN/torch_npu version, frequency
    throttling). Per @RuqiuZheng's review."""
    soc = ""
    with contextlib.suppress(Exception):
        soc = str(torch_npu.npu.get_soc_version())
    return {
        "npu_soc_version": soc,
        "torch_npu_version": getattr(torch_npu, "__version__", ""),
        "torch_version": torch.__version__,
        "graph_batch": graph_batch,
        "graph_repeats": repeats,
    }


def graph_latency_us(fn, *args, batch: int = 32, repeats: int = 20) -> float:
    """Capture ``fn(*args)`` into an NPU graph and time replays.

    Pattern copied from ``benchmarks/quantize_indexer_query.py``. This is a
    *cache-warm steady-state* measurement: the same input/weight buffers are
    replayed repeatedly, so on-die cache hits dominate. See the module docstring
    for the caveat.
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


def rotate_latency_us(fn, input_sets: list, batch: int = 32, repeats: int = 20) -> float:
    """Time ``fn`` while rotating across independent input/weight sets.

    Per @RuqiuZheng's review: a single captured graph replays the same buffers
    and sees high cache hit rate, unlike a real model whose layers alternate
    between different HBM-resident weights. This eager variant rotates across
    ``input_sets`` (a list of argument tuples) so each call touches a different
    weight, approximating the layer-alternating HBM access pattern. Use it as a
    contrast to ``graph_latency_us`` to judge data-reuse effects.
    """
    n_sets = len(input_sets)
    # Warmup each set once.
    for args in input_sets:
        fn(*args)
    torch.npu.synchronize()
    total_calls = batch * repeats
    samples = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for i in range(total_calls):
            fn(*input_sets[i % n_sets])
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / total_calls)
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

    Mirrors ``test_dequant_swiglu_quant.py:67-73``. ``weight_scale`` and
    ``activate_scale`` are drawn non-negative (``torch.rand`` scaled to a small
    range) to match real absmax quantization, whose scales are always
    non-negative; negative scales from ``torch.randn`` have no real
    quantization semantics.
    """
    x = torch.randint(-100, 100, x_shape, dtype=torch.int32, device="npu")
    weight_scale = torch.rand(x_shape[1], dtype=torch.float32, device="npu") * 0.1 + 1e-6
    activate_scale = torch.rand((x_shape[0], 1), dtype=torch.float32, device="npu") * 0.5 + 1e-6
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
    # Per @RuqiuZheng: rotate across N independent weight sets to approximate
    # the layer-alternating HBM access pattern (contrast to the cache-warm
    # single-graph steady-state). 0 disables rotation.
    parser.add_argument("--rotate-weights", type=int, default=0,
                        help="number of independent weight sets to rotate across (0=off)")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(41)

    env = collect_env_metadata(graph_batch=32, repeats=20)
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
                    "measure": "graph_steady_state",
                    "latency_us": us,
                    **env,
                }
            ),
            flush=True,
        )

        # Rotating-weights contrast: approximates layer-alternating HBM access.
        if args.rotate_weights > 0:
            input_sets = [make_dequant_inputs(x_shape) for _ in range(args.rotate_weights)]
            rot_us = rotate_latency_us(dequant_swiglu_quant_fn, input_sets)
            print(
                json.dumps(
                    {
                        "op": "npu_dequant_swiglu_quant",
                        "desc": desc,
                        "M": x_shape[0],
                        "K": x_shape[1],
                        "measure": "rotate_weights",
                        "rotate_sets": args.rotate_weights,
                        "latency_us": rot_us,
                        **env,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
