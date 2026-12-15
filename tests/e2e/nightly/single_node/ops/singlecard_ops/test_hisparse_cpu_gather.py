# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CPU pack + DMA mover and the kernel must land the same bytes.

``HiSparseNPUOps(..., cpu_gather=True)`` serves the prefill gather with
``libgather_row_cpu.so`` and falls back to ``gather_rows_kernel`` for any plan it
cannot stage. The switch may change latency, never the resulting cache, and these
cases pin that down: dense compact and two-run plans are staged by the CPU, a plan
whose written slots are scattered (more runs than the descriptor budget) and a
padded block stride are rejected and served by the kernel.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

ROWS = 512
WIDTH = 256
BLOCK = 8
BLOCKS = ROWS // BLOCK


@pytest.fixture(autouse=True)
def _require_arch22():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires the arch22 gather kernel")


def _plan(shape, seed=0):
    """A prefill staging plan: compact destinations plus a keep mask."""
    generator = torch.Generator().manual_seed(seed)
    source = torch.arange(ROWS, dtype=torch.int32, device="npu").reshape(ROWS, 1)
    destination = torch.arange(ROWS, dtype=torch.int32, device="npu").reshape(ROWS, 1)
    if shape == "full":
        keep = torch.ones((ROWS, 1), dtype=torch.bool)
    elif shape == "tail":
        # One trailing gap: the written slots form two runs.
        keep = torch.arange(ROWS).reshape(ROWS, 1) < ROWS - 32
    else:
        # Scattered holes: one run per kept row, far past the descriptor budget.
        keep = torch.rand((ROWS, 1), generator=generator) >= 0.25
    return source, destination, keep.to(torch.int32).npu()


def _hot(padded):
    if padded:
        # Padded block stride: one DMA would rewrite the inter-block padding, so
        # the staged path must refuse the plan.
        return torch.full((BLOCKS, 2, BLOCK, WIDTH), 0x5A, dtype=torch.uint8, device="npu")[:, 1]
    return torch.full((BLOCKS, BLOCK, WIDTH), 0x5A, dtype=torch.uint8, device="npu")


def _cache_bytes(cache):
    return cache.reshape(-1).view(torch.uint8)


@pytest.mark.parametrize(
    "name,padded,shape,expect_staged",
    [
        ("dense compact", False, "full", True),
        ("dense two runs", False, "tail", True),
        ("dense scattered", False, "scatter", False),
        ("padded block stride", True, "full", False),
    ],
)
def test_cpu_gather_matches_the_kernel(name, padded, shape, expect_staged):
    generator = torch.Generator().manual_seed(7)
    host = allocate_mapped_host((ROWS, WIDTH), torch.uint8)
    host.copy_(torch.randint(0, 256, (ROWS, WIDTH), generator=generator, dtype=torch.uint8))
    mapping = host._hisparse_registration
    source, destination, mask = _plan(shape)
    try:
        kernel_ops = HiSparseNPUOps(mapping)
        cpu_ops = HiSparseNPUOps(mapping, cpu_gather=True)
        expected, actual = _hot(padded), _hot(padded)

        kernel_ops.hisparse_gather_plan(host, expected, source, destination, mask)
        staged = cpu_ops._cpu_gather(
            host,
            actual,
            source,
            destination,
            None,
            mask,
            None,
            None,
            WIDTH,
            BLOCK,
            ROWS,
            actual.stride(0) * actual.element_size(),
        )
        if not staged:
            # Exactly what the production dispatch does after a refusal.
            cpu_ops.hisparse_gather_plan(host, actual, source, destination, mask)
        torch.npu.synchronize()

        assert staged is expect_staged, f"{name}: staged={staged}, expected {expect_staged}"
        assert torch.equal(_cache_bytes(actual), _cache_bytes(expected)), f"{name}: staged bytes differ from the kernel"
    finally:
        mapping.close()
