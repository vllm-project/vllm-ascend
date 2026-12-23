# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure joint QSA preparation on A5 using precomputed BF16 projections.

Run python benchmarks/qsa_joint_projection.py. Times exclude projection GEMMs,
compilation, allocation and capture. The optional chain adds contiguous K/V
materialization and MXFP8 quantization. All variants use the same activations.
"""

import statistics

import torch
import torch_npu

from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import (
    triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

VARIANTS = ("separate", "merged", "planar", "planar_no_payload")
UNROLL = 8
REPLAYS = 10


@torch.inference_mode()
def measure(rows: int, quantize: bool) -> None:
    torch.manual_seed(23)
    heads, kv_heads, width = 12, 1, 256
    index_heads, index_width = 4, 128

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

    qkv = rand(rows, 2 * (heads + kv_heads) * width)
    q_weight, k_weight = rand(width), rand(width)
    cache = rand(129, 64)
    positions = (torch.arange(3 * (rows + 7), device="npu").reshape(3, rows + 7) - 3)[:, :rows]
    index = rand(rows, (index_heads + 1) * index_width)
    packed = torch.cat((qkv, index), dim=1)
    index_weight = rand(index_width) * 0.05
    gate = torch.empty_like(qkv[:, : heads * width], memory_format=torch.contiguous_format)

    def run(variant):
        separate = variant == "separate"
        outputs = triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out(
            projection=qkv if separate else packed,
            index_projection=index if separate else None,
            planar_kv=variant.startswith("planar"),
            write_index_payload=variant != "planar_no_payload",
            q_weight=q_weight,
            k_weight=k_weight,
            index_q_weight=index_weight,
            cos_sin=cache,
            positions=positions,
            gate_output=gate,
            num_q_heads=heads,
            num_kv_heads=kv_heads,
            head_size=width,
            index_num_q_heads=index_heads,
            index_head_size=index_width,
            eps=1e-6,
            index_eps=1e-6,
            mrope_section=[11, 11, 10],
            rope_dim=64,
        )
        if quantize:
            return [
                torch_npu.npu_dynamic_mx_quant(t.contiguous(), dst_type=torch.float8_e4m3fn)
                for t in outputs[1].unbind(1)
            ]
        return outputs

    graphs = {}
    for variant in VARIANTS:
        for _ in range(4):
            run(variant)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            buffers = [run(variant) for _ in range(UNROLL)]
        graphs[variant] = graph, buffers
        graph.replay()
    torch.npu.synchronize()

    samples = {v: [] for v in VARIANTS}
    for step in range(10):
        for variant in VARIANTS[:: -1 if step % 2 else 1]:
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(REPLAYS):
                graphs[variant][0].replay()
            end.record()
            end.synchronize()
            samples[variant].append(start.elapsed_time(end) * 1000 / (UNROLL * REPLAYS))
    print(rows, quantize, *(round(statistics.median(samples[v]), 3) for v in VARIANTS), flush=True)


if __name__ == "__main__":
    torch.npu.set_device(0)
    init_device_properties_triton()
    print("rows quantize", *VARIANTS, "(median us)")
    for size in (4, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        for chain in (False, True):
            measure(size, chain)
