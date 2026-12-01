# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2 dynamic INT8 MMRS versus QuantMatmul + RS on real Qwen shapes.

Run once per topology with ASCEND_RT_VISIBLE_DEVICES selecting two dies.
Alternates baseline/fused order, takes the slower rank and reports medians
over five trials. The baseline reuses its RS output buffer; both paths
include weight-scale conversion where needed, and the dynamic path also
includes activation quantization. This is a repeated-weight microbenchmark,
not an end-to-end model throughput measurement.
"""

import argparse
import json
import os
import pathlib
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu


def _make_functions(x, quantized, token_scale, weight, weight_scale, output, hcom):
    def baseline(prepared):
        q, scale = (quantized, token_scale) if prepared else torch_npu.npu_dynamic_quant(x)
        local = torch_npu.npu_quant_matmul(q, weight, weight_scale, pertoken_scale=scale, output_dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(output, local)
        return output

    def fused(prepared):
        q, scale = (quantized, token_scale) if prepared else torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_mm_reduce_scatter_base(
            q,
            weight,
            hcom,
            2,
            x1_scale=scale.reshape(-1, 1),
            x2_scale=weight_scale.float().reshape(1, -1),
            output_dtype=torch.bfloat16,
            comm_mode="aiv",
        )

    return baseline, fused


def worker(rank, port, label, iterations, formats, token_counts, warmups, output_dir):
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    backend = dist.distributed_c10d._get_default_group()._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(rank)
    rows = []
    torch.manual_seed(123 + rank)
    try:
        for fmt in formats:
            for projection, k in [("o_proj", 3072), ("down_proj", 8704)]:
                weight = torch.randint(-8, 8, (k, 5120), device="npu", dtype=torch.int8)
                weight = torch_npu.npu_format_cast(weight, fmt)
                assert torch_npu.get_npu_format(weight) == fmt
                weight_scale = torch.linspace(0.01, 0.04, 5120, device="npu").to(torch.bfloat16)
                for tokens in token_counts:
                    x = torch.randn(tokens, k, device="npu", dtype=torch.bfloat16)
                    quantized, token_scale = torch_npu.npu_dynamic_quant(x)
                    output = torch.empty((tokens // 2, 5120), device="npu", dtype=torch.bfloat16)

                    baseline, fused = _make_functions(x, quantized, token_scale, weight, weight_scale, output, hcom)

                    expected = baseline(True).clone()
                    actual = fused(True)
                    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.125)
                    for prepared in [True, False]:
                        timing = {"baseline": [], "fused": []}
                        device = {"baseline": [], "fused": []}
                        for trial in range(5):
                            order = (
                                [("baseline", baseline), ("fused", fused)]
                                if trial % 2 == 0
                                else [("fused", fused), ("baseline", baseline)]
                            )
                            for name, fn in order:
                                for _ in range(warmups):
                                    fn(prepared)
                                torch.npu.synchronize()
                                dist.barrier()
                                start = torch.npu.Event(enable_timing=True)
                                end = torch.npu.Event(enable_timing=True)
                                start.record()
                                begin = time.perf_counter()
                                for _ in range(iterations):
                                    fn(prepared)
                                end.record()
                                torch.npu.synchronize()
                                wall_ms = (time.perf_counter() - begin) * 1000 / iterations
                                device_ms = start.elapsed_time(end) / iterations
                                measures = torch.tensor([wall_ms, device_ms], device="npu", dtype=torch.float32)
                                dist.all_reduce(measures, op=dist.ReduceOp.MAX)
                                wall_ms, device_ms = measures.cpu().tolist()
                                timing[name].append(wall_ms)
                                device[name].append(device_ms)
                        b, f = (statistics.median(timing[key]) for key in ["baseline", "fused"])
                        bd, fd = (statistics.median(device[key]) for key in ["baseline", "fused"])
                        row = {
                            "topology": label,
                            "visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                            "format": "ND" if fmt == 2 else "NZ",
                            "projection": projection,
                            "M": tokens,
                            "K_local": k,
                            "N": 5120,
                            "path": "prepared_int8" if prepared else "dynamic_quant_included",
                            "baseline_ms": b,
                            "fused_ms": f,
                            "speedup": b / f,
                            "baseline_device_ms": bd,
                            "fused_device_ms": fd,
                            "device_speedup": bd / fd,
                            "wall_samples_ms": timing,
                            "device_samples_ms": device,
                            "iterations": iterations,
                            "warmups": warmups,
                            "trials": 5,
                        }
                        rows.append(row)
                        if rank == 0:
                            (output_dir / f"operator-benchmark-{label}.json").write_text(json.dumps(rows, indent=2))
                            print(
                                json.dumps(
                                    {
                                        key: row[key]
                                        for key in [
                                            "topology",
                                            "format",
                                            "projection",
                                            "M",
                                            "path",
                                            "baseline_ms",
                                            "fused_ms",
                                            "speedup",
                                            "device_speedup",
                                        ]
                                    }
                                ),
                                flush=True,
                            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--port", type=int, default=29538)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--formats", type=int, choices=[2, 29], nargs="+", default=[2, 29])
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path.cwd())
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmups < 0 or any(tokens <= 0 or tokens % 2 for tokens in args.tokens):
        parser.error("iterations must be positive, warmups nonnegative, and TP2 token counts positive and even")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        worker,
        args=(args.port, args.label, args.iterations, args.formats, args.tokens, args.warmups, args.output_dir),
        nprocs=2,
        join=True,
    )
