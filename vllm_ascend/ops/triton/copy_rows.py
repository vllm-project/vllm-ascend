# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Fused chunked batch-copy Triton kernel for Ascend EPLB row copies."""

from collections.abc import Sequence

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import is_310p

BYTES_PER_UINT64 = 8
# 4096 * 8B = 32 KB per tile fits Ascend 128 KB / 192 KB UB with ping-pong buffering.
_BLOCK_ELEMS = 4096
_BLOCK_BYTES = _BLOCK_ELEMS * BYTES_PER_UINT64
_CHUNKS_PER_CORE = 2
_MAX_CHUNKS = 512


@triton.jit
def _batch_copy_u64_kernel(
    src_ptrs,
    dst_ptrs,
    n_elems_arr,
    BLOCK_ELEMS: tl.constexpr,
):
    """Copy one 8-byte aligned chunk per program using uint64 vector loads/stores."""
    pid = tl.program_id(0)

    src_addr = tl.load(src_ptrs + pid)
    dst_addr = tl.load(dst_ptrs + pid)
    n_elems = tl.load(n_elems_arr + pid)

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
    return bool(HAS_TRITON and not is_310p())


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
    for src, dst, size in zip(src_ptrs, dst_ptrs, nbytes):
        if size <= 0:
            continue
        if size <= chunk_bytes:
            chunk_srcs.append(src)
            chunk_dsts.append(dst)
            chunk_elems.append(size // BYTES_PER_UINT64)
            continue
        offset = 0
        while offset < size:
            part = min(chunk_bytes, size - offset)
            chunk_srcs.append(src + offset)
            chunk_dsts.append(dst + offset)
            chunk_elems.append(part // BYTES_PER_UINT64)
            offset += part

    return chunk_srcs, chunk_dsts, chunk_elems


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
    num_chunks = len(chunk_srcs)
    if num_chunks == 0:
        return

    # Pack all three int64 tables into one host tensor so metadata reaches the
    # device in a single async H2D copy. Explicitly pin device="cpu" so an
    # ambient default device cannot redirect host table construction.
    packed_cpu = torch.tensor(
        chunk_srcs + chunk_dsts + chunk_elems,
        dtype=torch.int64,
        device="cpu",
    )
    if PIN_MEMORY and device.type != "cpu":
        packed_cpu = packed_cpu.pin_memory()
    packed_dev = packed_cpu.to(device=device, non_blocking=True)

    src_dev = packed_dev[:num_chunks]
    dst_dev = packed_dev[num_chunks : 2 * num_chunks]
    elems_dev = packed_dev[2 * num_chunks :]

    _batch_copy_u64_kernel[(num_chunks,)](
        src_dev,
        dst_dev,
        elems_dev,
        BLOCK_ELEMS=_BLOCK_ELEMS,
    )
