# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 INT8 AGMM with distinct rank-local inputs, weights and scales."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.utils.network_utils import get_open_port

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops import agmm
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _run_agmm(rank, world_size, port, weight_format, shape):
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(71 + rank)
        local_m, hidden, local_n = shape
        x = torch.randn(local_m, hidden, device="npu", dtype=torch.bfloat16) * (rank + 1)
        if rank == world_size - 1:
            x[-1].zero_()  # SP padding row must remain at the end of the gathered layout.
        gathered = torch.empty((local_m * world_size, hidden), device="npu", dtype=x.dtype)
        dist.all_gather_into_tensor(gathered, x)
        weight = torch.randint(-8, 8, (hidden, local_n), device="npu", dtype=torch.int8)
        weight = torch_npu.npu_format_cast(weight, weight_format)
        assert torch_npu.get_npu_format(weight) == weight_format
        weight_scale = torch.linspace(0.01, 0.04, local_n, device="npu").to(torch.bfloat16) * (rank + 1)
        full_q, full_scale = torch_npu.npu_dynamic_quant(gathered)
        expected = torch_npu.npu_quant_matmul(
            full_q,
            weight,
            weight_scale,
            pertoken_scale=full_scale,
            output_dtype=x.dtype,
        )
        q, scale = torch_npu.npu_dynamic_quant(x)
        backend = dist.distributed_c10d._get_default_group()._get_backend(torch.device("npu"))
        actual, gathered_q = agmm.DeviceOperator.npu_all_gather_base_mm(
            q,
            weight,
            backend.get_hccl_comm_name(rank),
            world_size,
            x1_scale=scale.reshape(-1, 1),
            x2_scale=weight_scale.float().reshape(1, -1),
            output_dtype=x.dtype,
            gather_output=True,
            comm_mode="aiv",
        )
        torch.testing.assert_close(gathered_q, full_q, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.125)
        # Exercise the production projection too: real activation quantization,
        # loaded weight layout, native scale gathering and output dtype.
        scheme = agmm.AscendW8A8DynamicLinearMethod()
        layer = SimpleNamespace(
            custom_op=None,
            gather_output=False,
            disable_tp=False,
            bias=None,
            skip_bias_add=False,
            return_bias=True,
            prefix="model.layers.3.self_attn.qkv_proj",
            output_size_per_partition=local_n,
            weight=weight,
            weight_scale=weight_scale,
            quant_method=SimpleNamespace(quant_method=scheme, apply=scheme.apply),
        )
        group = SimpleNamespace(
            world_size=world_size, rank_in_group=rank, device_group=dist.distributed_c10d._get_default_group()
        )
        config = SimpleNamespace(
            lora_config=None,
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
        )
        key = "model.layers.3.self_attn.attn"
        context = SimpleNamespace(attn_metadata={key: SimpleNamespace(num_prefills=1, num_decodes=0)})
        with (
            patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
            patch.object(agmm, "get_current_vllm_config", return_value=config),
            patch.object(agmm, "is_forward_context_available", return_value=True),
            patch.object(agmm, "get_forward_context", return_value=context),
            patch.object(agmm, "sp_all_gather", side_effect=AssertionError("unexpected unfused AG")),
        ):
            projection = agmm.SequenceParallelW8A8AllGatherMMOp(layer, key)
            projected, bias = projection.apply(x)
        assert bias is None
        torch.testing.assert_close(projected, expected, rtol=0.02, atol=0.125)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("weight_format", [ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ], ids=["ND", "NZ"])
@pytest.mark.parametrize(
    "shape", [(9, 256, 256), (129, 5120, 7168)], ids=["padding", "qkv"]
)
def test_int8_agmm_matches_gather_then_quant_matmul(weight_format, shape):
    if not get_current_hardware_profile().supports(HardwareCapability.ALL_GATHER_MM_INT8):
        pytest.skip("INT8 AGMM requires A2/A3")
    if not agmm.SequenceParallelW8A8AllGatherMMOp._int8_interface_available():
        pytest.skip("torch_npu does not expose the INT8 AGMM interface")
    mp.spawn(_run_agmm, args=(2, get_open_port(), weight_format, shape), nprocs=2, join=True)
