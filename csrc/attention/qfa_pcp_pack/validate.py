# SPDX-License-Identifier: Apache-2.0
"""Compare packed PCP2 payloads with quantization after BF16 AllGather."""

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


def gather(x):
    output = x.new_empty((2 * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(output, x)
    return output


def validate(n):
    q, k, v = [torch.randn(n, h, 256, dtype=torch.bfloat16).npu() for h in (16, 1, 1)]
    scale = torch.tensor([0.022], device="npu", dtype=torch.float32)
    q_ref, qs_ref = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    k_ref, ks_ref = torch_npu.npu_dynamic_quant(gather(k), dst_type=torch.int8)
    v_ref = torch_npu.npu_quantize(gather(v), scale, None, torch.int8, axis=1, div_mode=True)
    iq, qs, packet = torch.ops.qfa_pcp.pack(q, k, v, scale)
    # Rank-major sections, not interleaved token records.
    ik, iv, ks = gather(packet).view(2, n * 516).split((256 * n, 256 * n, 4 * n), dim=1)
    actual = (
        iq,
        qs,
        ik.contiguous().view(-1, 1, 256),
        iv.contiguous().view(-1, 1, 256),
        ks.contiguous().view(torch.float32).reshape(-1, 1),
    )
    for got, expected in zip(actual, (q_ref, qs_ref.T, k_ref, v_ref, ks_ref)):
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.manual_seed(32 + rank)
    torch.ops.load_library(str(Path(__file__).resolve().parent / "build/libqfa_pcp.so"))
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("Run with two ranks")
        for rows in (1, 17, 32, 47, 48, 49, 1024, 4095, 4096):
            validate(rows)
    finally:
        dist.destroy_process_group()
