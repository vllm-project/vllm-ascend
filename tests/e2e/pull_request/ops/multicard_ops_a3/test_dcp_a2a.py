# SPDX-License-Identifier: Apache-2.0

import random
import traceback
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dcp import dcp_a2a
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

enable_custom_op()


def _reference_merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(lse)
    safe_lse = lse.masked_fill(~finite, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(safe_lse, dim=0), nan=0.0)
    safe_output = torch.where(finite.unsqueeze(-1), output.float(), 0.0)
    return (safe_output * weights.unsqueeze(-1)).sum(0).to(output.dtype)


@torch.inference_mode()
def _worker(rank: int, world_size: int, port: int, result_queue: mp.SimpleQueue) -> None:
    dcp_group = None
    try:
        torch_npu.npu.set_device(rank)
        init_device_properties_triton()
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="hccl",
        )
        dcp_group = init_model_parallel_group(
            [list(range(world_size))],
            local_rank=rank,
            backend="hccl",
            group_name="dcp_a2a_test",
            use_device_communicator=False,
        )

        for scatter_dim in (0, 1):
            torch.manual_seed(2026 + scatter_dim)
            num_tokens, num_heads, head_dim = (4, 4, 96) if scatter_dim == 0 else (3, 8, 128)
            sender_outputs = torch.randn(
                world_size,
                num_tokens,
                num_heads,
                head_dim,
                dtype=torch.bfloat16,
                device="npu",
            )
            sender_lses = torch.randn(
                world_size,
                num_tokens,
                num_heads,
                1,
                dtype=torch.float32,
                device="npu",
            )
            sender_lses += torch.arange(world_size, dtype=torch.float32, device="npu").view(-1, 1, 1, 1)

            actual = torch.ops.vllm.dcp_a2a_fused(
                sender_outputs[rank].contiguous(),
                sender_lses[rank].contiguous(),
                world_size,
                scatter_dim,
                dcp_group.unique_name,
            )

            if scatter_dim == 0:
                local_tokens = num_tokens // world_size
                token_slice = slice(rank * local_tokens, (rank + 1) * local_tokens)
                expected = _reference_merge(
                    sender_outputs[:, token_slice],
                    sender_lses[:, token_slice, :, 0],
                )
            else:
                local_heads = num_heads // world_size
                head_slice = slice(rank * local_heads, (rank + 1) * local_heads)
                expected = _reference_merge(
                    sender_outputs[:, :, head_slice],
                    sender_lses[:, :, head_slice, 0],
                )

            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            # Deferred communication returns all history shards; current KV
            # is supplied once after the stream join.
            recv = torch.ops.vllm.dcp_a2a_fused(
                sender_outputs[rank].float(),
                sender_lses[rank].contiguous(),
                world_size,
                scatter_dim,
                dcp_group.unique_name,
                defer_combine=True,
            )
            local = torch.full_like(expected, 2.0, dtype=torch.float32)
            local_lse = torch.zeros((*expected.shape[:2], 1), device="npu")
            combined = dcp_a2a.fused_dcp_lse_combine(
                recv,
                head_dim,
                scatter_dim,
                local_output=local,
                local_lse=local_lse,
            )
            history = sender_outputs[:, token_slice] if scatter_dim == 0 else sender_outputs[:, :, head_slice]
            history_lse = sender_lses[:, token_slice] if scatter_dim == 0 else sender_lses[:, :, head_slice]
            expected_combined = _reference_merge(
                torch.cat((history.float(), local.unsqueeze(0))),
                torch.cat((history_lse, local_lse.unsqueeze(0)))[..., 0],
            )
            torch.testing.assert_close(combined, expected_combined, atol=1e-4, rtol=1e-4)
            torch.distributed.barrier(group=dcp_group.device_group)

        result_queue.put(None)
    except Exception:
        result_queue.put(traceback.format_exc())
    finally:
        if dcp_group is not None:
            dcp_group.destroy()
        destroy_distributed_environment()


def test_registered_dcp_a2a_fused_multi_rank() -> None:
    world_size = 2
    mp.set_start_method("fork", force=True)
    result_queue = mp.SimpleQueue()
    port = 29_501 + random.randint(0, 10_000)
    processes = [
        mp.Process(
            target=_worker,
            args=(rank, world_size, port, result_queue),
        )
        for rank in range(world_size)
    ]

    for process in processes:
        process.start()
    results = [result_queue.get() for _ in processes]
    for process in processes:
        process.join()

    assert all(process.exitcode == 0 for process in processes)
    assert results == [None] * world_size, "\n".join(result for result in results if result is not None)


@torch.inference_mode()
def _check_glm_pcp_agmm(rank, world_size, rendezvous):
    torch.npu.set_device(rank)
    from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

    from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention

    dist.init_process_group(
        "hccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(minutes=3)
    )
    try:
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank, device_group=dist.group.WORLD)
        projection = ColumnParallelLinear.__new__(ColumnParallelLinear)
        torch.nn.Module.__init__(projection)
        projection.gather_output = False
        projection.bias = None
        projection.quant_method = UnquantizedLinearMethod()
        layer = SimpleNamespace(in_proj_qkvbfg_a=projection, pcp_group=group, _finish_input_projection=lambda x: x)
        torch.manual_seed(1024 + rank)
        dtype = torch.bfloat16
        tolerance = 2**-6
        for width in (256, 1024):
            local = torch.randn(8, width, device="npu", dtype=dtype) / 8
            projection.weight = torch.randn(128, width, device="npu", dtype=dtype) / 8
            gathered = torch.empty(8 * world_size, width, device="npu", dtype=dtype)
            dist.all_gather_into_tensor(gathered, local)
            order = torch.arange(gathered.shape[0] - 1, -1, -1, device="npu")
            expected = (gathered.float() @ projection.weight.float().t())[order]
            with patch.object(torch_npu, "npu_all_gather_base_mm", wraps=torch_npu.npu_all_gather_base_mm) as ag:
                actual = Glm5NextLinearAttention._pcp_input_projection(layer, local, order)
                ag.assert_called_once()
            torch.testing.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_glm_pcp_agmm(world_size, tmp_path):
    """Check GLM PCP AGMM with distinct inputs and weights on each rank."""
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("PCP AGMM requires Ascend A2 or A3")
    if torch.npu.device_count() < world_size:
        pytest.skip(f"Requires {world_size} NPU devices")
    mp.spawn(_check_glm_pcp_agmm, args=(world_size, (tmp_path / "hccl").as_uri()), nprocs=world_size, join=True)
