# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Fused chunked batch-copy Triton kernel for Ascend EPLB row copies."""

from collections.abc import Iterator, Sequence

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

BYTES_PER_UINT64 = 8
# 4096 * 8B = 32 KB per tile fits Ascend 128 KB / 192 KB UB with ping-pong buffering.
_BLOCK_ELEMS = 4096
_BLOCK_BYTES = _BLOCK_ELEMS * BYTES_PER_UINT64
_CHUNKS_PER_CORE = 2
_MAX_CHUNKS = 512


@triton.jit
def _batch_copy_u64_kernel(
    descriptors,
    BLOCK_ELEMS: tl.constexpr,
):
    """Copy one 8-byte aligned chunk per program using uint64 vector loads/stores."""
    pid = tl.program_id(0)

    # One base pointer keeps the JIT alignment key independent of the row count.
    count = tl.num_programs(0)
    src_addr = tl.load(descriptors + pid)
    dst_addr = tl.load(descriptors + count + pid)
    n_elems = tl.load(descriptors + 2 * count + pid)

    # Keep pointer_type casts outside the copy loop so triton-ascend's
    # PtrOffsetInfo::AxisInfo analysis can track loop induction offsets.
    src_ptr = src_addr.to(tl.pointer_type(tl.uint64))
    dst_ptr = dst_addr.to(tl.pointer_type(tl.uint64))

    offsets = tl.arange(0, BLOCK_ELEMS)
    for i in range(0, n_elems, BLOCK_ELEMS):
        mask = (i + offsets) < n_elems
        data = tl.load(src_ptr + i + offsets, mask=mask)
        tl.store(dst_ptr + i + offsets, data, mask=mask)


def can_launch_triton_copy_rows() -> bool:
    """Return whether the Ascend Triton batch row copy kernel can run here."""
    return HAS_TRITON and get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)


def _resolve_vectorcore_num() -> int:
    try:
        return int(get_vectorcore_num())
    except AssertionError:
        init_device_properties_triton()
        return int(get_vectorcore_num())


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def partition_u64_chunks(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    nbytes: Sequence[int],
    num_vectorcores: int,
) -> tuple[list[int], list[int], list[int]]:
    """Split 8-byte aligned copy blocks into balanced chunks across vector cores.

    Small tensors stay as a single chunk while large expert rows are divided on
    ``_BLOCK_BYTES`` boundaries so all available vector cores participate in a
    single kernel launch.
    """
    if not src_ptrs:
        return [], [], []

    total_bytes = sum(nbytes)
    if total_bytes == 0:
        return [], [], []

    num_tasks = len(src_ptrs)
    cores = max(1, num_vectorcores)
    if num_tasks >= _MAX_CHUNKS:
        return (
            list(src_ptrs),
            list(dst_ptrs),
            [size // BYTES_PER_UINT64 for size in nbytes],
        )

    target_chunks = min(_MAX_CHUNKS, max(num_tasks, cores * _CHUNKS_PER_CORE))
    raw_chunk_bytes = (total_bytes + target_chunks - 1) // target_chunks
    chunk_bytes = max(_BLOCK_BYTES, _align_up(raw_chunk_bytes, _BLOCK_BYTES))
    chunk_srcs: list[int] = []
    chunk_dsts: list[int] = []
    chunk_elems: list[int] = []
    for row, offset, count in iter_u64_chunks(nbytes, chunk_bytes):
        chunk_srcs.append(src_ptrs[row] + offset)
        chunk_dsts.append(dst_ptrs[row] + offset)
        chunk_elems.append(count)
    return chunk_srcs, chunk_dsts, chunk_elems


def iter_u64_chunks(nbytes: Sequence[int], chunk_bytes: int) -> Iterator[tuple[int, int, int]]:
    """Yield the row, byte offset and uint64 count without crossing allocation boundaries."""
    for row, size in enumerate(nbytes):
        for offset in range(0, size, chunk_bytes):
            yield row, offset, min(chunk_bytes, size - offset) // BYTES_PER_UINT64


def launch_triton_copy_rows(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    nbytes: Sequence[int],
    device: torch.device,
) -> None:
    """Copy all 8-byte aligned ``(src_ptr, dst_ptr, nbytes)`` blocks in one launch."""
    chunk_srcs, chunk_dsts, chunk_elems = partition_u64_chunks(
        src_ptrs,
        dst_ptrs,
        nbytes,
        _resolve_vectorcore_num(),
    )
    if not chunk_srcs:
        return
    packed_cpu = torch.tensor(
        (chunk_srcs, chunk_dsts, chunk_elems),
        dtype=torch.int64,
        device="cpu",
        pin_memory=PIN_MEMORY and device.type != "cpu",
    )
    launch_packed_copy_rows(packed_cpu, device)


def launch_packed_copy_rows(descriptors: torch.Tensor, device: torch.device) -> None:
    """Upload contiguous source, destination and uint64 count tables together."""
    packed = descriptors.to(device=device, non_blocking=True)
    _batch_copy_u64_kernel[(packed.numel() // 3,)](packed, BLOCK_ELEMS=_BLOCK_ELEMS)
