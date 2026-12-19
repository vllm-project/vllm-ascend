# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops import collective_matmul as cm


def _check_collectives(rank, world_size, rendezvous):
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(minutes=3)
    )
    try:
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank, device_group=dist.group.WORLD)
        with torch.inference_mode():
            for dtype in (torch.float16, torch.bfloat16):
                for width in (256, 1024):
                    torch.manual_seed(1024 + rank)
                    local = torch.randn(8, width, device="npu", dtype=dtype) / 8
                    layer = ColumnParallelLinear.__new__(ColumnParallelLinear)
                    torch.nn.Module.__init__(layer)
                    layer.custom_op = None
                    layer.gather_output = layer.skip_bias_add = False
                    layer.return_bias = True
                    layer.bias = None
                    layer.quant_method = UnquantizedLinearMethod()
                    layer.weight = torch.nn.Parameter(torch.randn(128, width, device="npu", dtype=dtype) / 8)
                    gathered = torch.empty(8 * world_size, width, device="npu", dtype=dtype)
                    dist.all_gather_into_tensor(gathered, local)
                    order = torch.arange(gathered.shape[0] - 1, -1, -1, device="npu")
                    expected = gathered.float() @ layer.weight.float().t()
                    # Spies delegate to real device operators and prove the fused path ran.
                    with patch.object(
                        cm.torch_npu, "npu_all_gather_base_mm", wraps=cm.torch_npu.npu_all_gather_base_mm
                    ) as ag:
                        actual = cm.gather_and_project(layer, local, group, restore_idx=order)
                        assert ag.call_count == 1
                    tolerance = 2**-9 if dtype == torch.float16 else 2**-6
                    torch.testing.assert_close(actual.float(), expected[order], rtol=tolerance, atol=tolerance)
                    expected = gathered[order].float() @ layer.weight.float().t()
                    dist.all_reduce(expected)
                    expected = expected.chunk(world_size)[rank]
                    with patch.object(
                        cm.DeviceOperator,
                        "npu_mm_reduce_scatter_base",
                        wraps=cm.DeviceOperator.npu_mm_reduce_scatter_base,
                    ) as rs:
                        actual = cm.try_matmul_reduce_scatter(layer, gathered, group, indices=order)
                        assert rs.call_count == 1
                    assert actual is not None
                    torch.testing.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)
                    torch.npu.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="AIV projection requires A3")
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_glm_collective_matmul(world_size, tmp_path):
    """Exercise real HCCL collectives; each rank has different input and weights."""
    if torch.npu.device_count() < world_size:
        pytest.skip(f"Requires {world_size} NPU devices")
    mp.spawn(_check_collectives, args=(world_size, (tmp_path / "hccl").as_uri()), nprocs=world_size, join=True)
