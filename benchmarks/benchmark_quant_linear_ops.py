# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark npu_dynamic_quant and npu_quant_matmul latency inside an NPU graph.

These two operators are the W8A8 dynamic-quant linear hot path: every
quantized linear layer (attention projection, gate_up, down_proj) runs
``npu_dynamic_quant`` then ``npu_quant_matmul``. Profiling of
DeepSeek-V4-Flash-0731-w8a8 TP=8 on A2 (910B) shows QuantBatchMatmulV3
(the CANN kernel behind ``npu_quant_matmul``) at 7.70% and DynamicQuant
at a smaller but non-negligible share of total device time.

Run: python benchmarks/benchmark_quant_linear_ops.py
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
    from an environment change (NPU model, CANN/torch_npu version, dtype,
    weight format). Per @RuqiuZheng's review."""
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
    """Capture ``fn(*args)`` into an NPU graph and time ``replays``.

    Pattern copied from ``benchmarks/quantize_indexer_query.py``: 3 warmup
    calls, graph capture of ``batch`` calls, 3 warmup replays, then 5 samples
    of ``repeats`` replays each, returning the median per-call microseconds.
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
    # Keep the captured outputs alive until timing completes.
    del output
    return statistics.median(samples)


def reference_dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.float().abs().amax(-1) / 127.0).clamp_min_(2.0**-24)
    quantized = (x.float() / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def make_w8a8_inputs(
    M: int, K: int, N: int, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct W8A8 dynamic-quant linear inputs.

    Mirrors ``w8a8_dynamic.py`` process_weights_after_loading (weight is
    ``(N, K)`` int8, transposed to ``(K, N)`` then NZ-cast) and the apply
    flow at ``w8a8_dynamic.py:114-144``.
    """
    x = torch.randn(M, K, dtype=dtype, device="npu")
    # weight stored as (N, K), transposed to (K, N) then NZ-cast (format code 29)
    weight = torch.randint(-127, 127, (N, K), dtype=torch.int8, device="npu")
    weight = weight.transpose(0, 1).contiguous()
    weight = torch_npu.npu_format_cast(weight, 29)
    # Non-negative scale: real absmax quantization scales (absmax/127) are
    # always >= 0; negative scales from torch.randn have no real quantization
    # semantics. Per @RuqiuZheng's review.
    weight_scale = torch.rand(N, dtype=torch.float32, device="npu") * 0.01 + 1e-6
    return x, weight, weight_scale


def dynamic_quant_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)


def quant_matmul_fn(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """End-to-end timing: dynamic_quant + quant_matmul together."""
    quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
    return torch_npu.npu_quant_matmul(
        quantized_x,
        weight,
        weight_scale,
        pertoken_scale=pertoken_scale,
        output_dtype=x.dtype,
    )


def quant_matmul_only_fn(
    quantized_x: torch.Tensor,
    pertoken_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Time ``npu_quant_matmul`` in isolation (inputs pre-quantized)."""
    return torch_npu.npu_quant_matmul(
        quantized_x,
        weight,
        weight_scale,
        pertoken_scale=pertoken_scale,
        output_dtype=output_dtype,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 32, 128, 512, 4096])
    parser.add_argument("--hidden", type=int, nargs="+", default=[4096])
    parser.add_argument("--output-size", type=int, nargs="+", default=[4096, 12288])
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(41)

    env = collect_env_metadata(graph_batch=32, repeats=20)
    for K in args.hidden:
        for M in args.tokens:
            x = torch.randn(M, K, dtype=torch.bfloat16, device="npu")

            # Correctness guard for npu_dynamic_quant (smoke level).
            ref_q, ref_s = reference_dynamic_quant(x)
            act_q, act_s = dynamic_quant_fn(x)
            torch.testing.assert_close(act_q, ref_q, atol=1, rtol=0)
            torch.testing.assert_close(act_s, ref_s, atol=1e-5, rtol=1e-4)

            dyn_quant_us = graph_latency_us(dynamic_quant_fn, x)
            print(
                json.dumps({
                    "op": "npu_dynamic_quant",
                    "M": M,
                    "K": K,
                    "input_dtype": str(torch.bfloat16),
                    "latency_us": dyn_quant_us,
                    **env,
                }),
                flush=True,
            )

            for N in args.output_size:
                x, weight, weight_scale = make_w8a8_inputs(M, K, N)
                # Correctness guard: quant_matmul output shape must be (M, N).
                out = quant_matmul_fn(x, weight, weight_scale)
                assert out.shape == (M, N), f"{out.shape} != ({M}, {N})"

                # Pre-quantize x so npu_quant_matmul can be timed in isolation.
                quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)

                quant_mm_us = graph_latency_us(
                    quant_matmul_only_fn, quantized_x, pertoken_scale, weight, weight_scale, x.dtype
                )
                print(
                    json.dumps(
                        {
                            "op": "npu_quant_matmul",
                            "M": M,
                            "K": K,
                            "N": N,
                            "input_dtype": str(x.dtype),
                            "weight_dtype": str(weight.dtype),
                            "weight_format": "FRACTAL_NZ(29)",
                            "latency_us": quant_mm_us,
                            **env,
                        }
                    ),
                    flush=True,
                )

                # End-to-end timing: dynamic_quant + quant_matmul together.
                e2e_us = graph_latency_us(quant_matmul_fn, x, weight, weight_scale)
                print(
                    json.dumps(
                        {
                            "op": "npu_dynamic_quant+npu_quant_matmul",
                            "M": M,
                            "K": K,
                            "N": N,
                            "input_dtype": str(x.dtype),
                            "weight_dtype": str(weight.dtype),
                            "weight_format": "FRACTAL_NZ(29)",
                            "latency_us": e2e_us,
                            **env,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
