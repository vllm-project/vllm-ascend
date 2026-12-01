# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for CP numerical gates launched with torchrun."""

import os

import pytest
import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.utils import bootstrap_custom_op_env

WORLD = int(os.environ.get("WORLD_SIZE", "1"))


@pytest.fixture(scope="module")
def distributed():
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    init_workspace_manager(torch.device("npu", local_rank))
    init_distributed_environment(WORLD, rank, "env://", local_rank, "hccl")
    yield local_rank
    torch.npu.synchronize()
    dist.barrier()
    destroy_distributed_environment()


@pytest.fixture(scope="module", params=[1, 2])
def groups(distributed, request):
    tp = request.param
    if WORLD // tp < 2:
        pytest.skip("this topology needs at least two PCP ranks")
    grid = torch.arange(WORLD).reshape(-1, tp)
    result = []
    for name, ranks in (("qsa_tp", grid.tolist()), ("qsa_pcp", grid.T.tolist())):
        group = init_model_parallel_group(ranks, distributed, "hccl", use_device_communicator=False, group_name=name)
        # The standard communicator uses real HCCL without requiring a model's
        # MoE/quantized-all-reduce configuration for this operator-only gate.
        group.device_communicator = DeviceCommunicatorBase(
            group.cpu_group, group.device, group.device_group, group.unique_name
        )
        result.append(group)
    yield result
    torch.npu.synchronize()
    for group in reversed(result):
        group.destroy()


def paged_cache(values, world, rank, interleave, block_size=128):
    length, heads, width = values.shape
    owned = [p for p in range(length) if p // interleave % world == rank]
    capacity = max(sum(p // interleave % world == r for p in range(length)) for r in range(world))
    pages = max(1, (capacity + block_size - 1) // block_size)
    pages_per_interleave = max(1, interleave // block_size)
    pages = (pages + pages_per_interleave - 1) // pages_per_interleave * pages_per_interleave
    table = torch.arange(pages, 0, -1, dtype=torch.int32, device="npu").view(1, -1)
    cache = torch.zeros((pages + 1) * 2, block_size, heads, width, dtype=values.dtype, device="npu")[::2]
    local = torch.arange(len(owned), device="npu")
    cache[table[0, local // block_size].long(), local % block_size] = values[owned]
    return cache, table


def _force_chunk_budget(monkeypatch, budget):
    from vllm_ascend.attention.context_parallel import kv_chunk_utils

    workspace = torch.empty(budget, dtype=torch.uint8, device="npu")
    monkeypatch.setattr(kv_chunk_utils, "KV_CHUNK_WORKSPACE_BYTES", budget)
    monkeypatch.setattr(kv_chunk_utils, "kv_chunk_workspace", lambda: workspace)


def _assert_bf16_accuracy(actual, expected, label):
    # The repository's BF16 criterion is 99% within 2^-6 mixed tolerance,
    # with a maximum absolute error of 1, including near-zero outputs.
    error = (actual.cpu().float() - expected.cpu().float()).abs()
    passing = (error <= 2**-6 * (1 + expected.cpu().float().abs())).float().mean().item()
    maximum = error.max().item()
    print(f"{label}: pass_rate={passing:.8f}, max_abs_error={maximum:.8f}", flush=True)
    assert passing >= 0.99 and maximum <= 1
