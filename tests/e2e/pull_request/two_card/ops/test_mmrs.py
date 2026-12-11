# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-rank INT8 MMRS parity with independent per-rank activation scales."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch_npu
from vllm.utils.network_utils import get_open_port

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.mmrs import SequenceParallelW8A8MMReduceScatterOp
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _run_int8_mmrs(rank: int, world_size: int, port: int, weight_format: int, shape: tuple[int, int, int]) -> None:
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(19 + rank)
        # An odd token count exercises the SP zero-padding contract. Different
        # rank-local inputs/scales catch reduction before dequantization.
        tokens, local_k, hidden = shape
        padding = (-tokens) % world_size
        x = (torch.randn(tokens, local_k, device="npu", dtype=torch.bfloat16) * (rank + 1)).contiguous()
        weight = torch.randint(-8, 8, (local_k, hidden), device="npu", dtype=torch.int8)
        weight = torch_npu.npu_format_cast(weight, weight_format)
        assert torch_npu.get_npu_format(weight) == weight_format
        weight_scale = torch.linspace(0.01, 0.04, hidden, device="npu").to(torch.bfloat16) * (rank + 1)
        quantized, token_scale = torch_npu.npu_dynamic_quant(x)
        local = torch_npu.npu_quant_matmul(
            quantized, weight, weight_scale, pertoken_scale=token_scale, output_dtype=torch.bfloat16
        )
        local = F.pad(local, (0, 0, 0, padding))
        expected = torch.empty(((tokens + padding) // world_size, hidden), device="npu", dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(expected, local)
        backend = dist.distributed_c10d._get_default_group()._get_backend(torch.device("npu"))
        actual = torch_npu.npu_mm_reduce_scatter_base(
            F.pad(quantized, (0, 0, 0, padding)),
            weight,
            backend.get_hccl_comm_name(rank),
            world_size,
            x1_scale=F.pad(token_scale.reshape(-1, 1), (0, 0, 0, padding), value=1.0),
            x2_scale=weight_scale.float().reshape(1, -1),
            output_dtype=torch.bfloat16,
            comm_mode="aiv",
        )
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.125)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("weight_format", [ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ], ids=["ND", "NZ"])
@pytest.mark.parametrize(
    "shape", [(17, 256, 256), (257, 3072, 5120), (256, 8704, 5120)], ids=["padding", "qwen-o-proj", "qwen-down-proj"]
)
def test_int8_mmrs_matches_quant_matmul_and_reduce_scatter(weight_format: int, shape: tuple[int, int, int]) -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_INT8):
        pytest.skip("INT8 MMRS requires A2/A3")
    if not SequenceParallelW8A8MMReduceScatterOp._int8_interface_available():
        pytest.skip("torch_npu does not expose the INT8 MMRS interface")
    mp.spawn(_run_int8_mmrs, args=(2, get_open_port(), weight_format, shape), nprocs=2, join=True)
