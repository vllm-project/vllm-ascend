# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rank-local transfer plans for uniform M2N shards."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import torch
from vllm.distributed.weight_transfer.m2n_common import REPLICATE, M2NLayout, resolve_layout, validate_layout

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


@dataclass(frozen=True)
class TransferPiece:
    peer: int
    local_slice: tuple[slice, ...]


def _rank_regions(
    layout: M2NLayout, shape: tuple[int, ...]
) -> tuple[tuple[int, ...], dict[tuple[int, ...], list[int]]]:
    """Group ranks with identical logical shards by their global origin."""
    mesh, placements = resolve_layout(layout.mesh, layout.placements)
    local_shape = validate_layout(mesh, placements, shape, "HCCL M2N layout")
    regions: dict[tuple[int, ...], list[int]] = {}
    for index in range(mesh.size):
        origin = [0] * len(shape)
        for coordinate, dim in zip(divmod(index, mesh.dims[1]), placements):
            if dim != REPLICATE:
                origin[dim] = coordinate * local_shape[dim]
        regions.setdefault(tuple(origin), []).append(mesh.start_rank + index)
    return local_shape, regions


def _sender_offset(intersections: list[tuple[int, int, int]], replicas: int, param_index: int) -> int:
    """Keep equal-sized tiles on stable peers only if every replica gets the same count."""
    if replicas == 1 or not intersections:
        return 0
    counts = [0] * replicas
    for first, size, elements in intersections:
        if elements != intersections[0][2]:
            return param_index
        # Complete cycles contribute equally, including for nonadjacent tiles.
        for i in range(size % replicas):
            counts[(first + i) % replicas] += 1
    return 0 if min(counts) == max(counts) else param_index


def plan_rank_transfers(
    shape: tuple[int, ...],
    source: M2NLayout,
    destination: M2NLayout,
    rank: int,
    *,
    param_index: int = 0,
) -> tuple[TransferPiece, ...]:
    """Intersect logical shards and pick one source replica per destination tile."""
    if max(source.mesh.start_rank, destination.mesh.start_rank) < min(
        source.mesh.start_rank + source.mesh.size, destination.mesh.start_rank + destination.mesh.size
    ):
        raise ValueError("HCCL M2N source and destination meshes overlap")
    src_shape, src_regions = _rank_regions(source, shape)
    dst_shape, dst_regions = _rank_regions(destination, shape)
    sending = source.mesh.start_rank <= rank < source.mesh.start_rank + source.mesh.size
    if sending:
        src_regions = {origin: ranks for origin, ranks in src_regions.items() if rank in ranks}
    elif not destination.mesh.start_rank <= rank < destination.mesh.start_rank + destination.mesh.size:
        raise ValueError(f"Rank {rank} is outside both HCCL M2N meshes")

    pieces = []
    for src_origin, src_ranks in src_regions.items():
        # Derive the policy from all overlaps, retaining slices only for this rank.
        intersections = []
        local = []
        for dst_index, (dst_origin, dst_ranks) in enumerate(dst_regions.items()):
            if not sending and rank not in dst_ranks and len(src_ranks) == 1:
                continue
            start = tuple(map(max, src_origin, dst_origin))
            stop = tuple(
                min(src + src_size, dst + dst_size)
                for src, src_size, dst, dst_size in zip(src_origin, src_shape, dst_origin, dst_shape)
            )
            if any(lo >= hi for lo, hi in zip(start, stop)):
                continue
            first = dst_index * len(dst_ranks)
            if len(src_ranks) > 1:
                intersections.append((first, len(dst_ranks), prod(hi - lo for lo, hi in zip(start, stop))))
            if not sending and rank not in dst_ranks:
                continue
            origin = src_origin if sending else dst_origin
            local_slice = tuple(slice(lo - base, hi - base) for lo, hi, base in zip(start, stop, origin))
            local.append((first, dst_ranks, local_slice))

        offset = _sender_offset(intersections, len(src_ranks), param_index)
        for first, dst_ranks, local_slice in local:
            for replica, dst_rank in enumerate(dst_ranks):
                src_rank = src_ranks[(offset + first + replica) % len(src_ranks)]
                if sending and rank == src_rank:
                    pieces.append(TransferPiece(dst_rank, local_slice))
                elif not sending and rank == dst_rank:
                    pieces.append(TransferPiece(src_rank, local_slice))
    return tuple(sorted(pieces, key=lambda piece: piece.peer))


def transfer_parameter(
    group: PyHcclCommunicator,
    stream: torch.npu.Stream,
    tensor: torch.Tensor,
    pieces: tuple[TransferPiece, ...],
    *,
    send: bool,
    keepalive: list[torch.Tensor],
    sync: bool = True,
) -> None:
    """Transfer an ND-format parameter. Contiguity alone does not establish NPU format.

    The caller retains keepalive through a successful drain, including after
    synchronous errors. Empty plans submit nothing and leave prior work to
    the session's drain.
    """
    if keepalive is None:
        raise ValueError("HCCL transfer requires keepalive")
    if not pieces:
        return

    current_stream = torch.npu.current_stream(tensor.device)
    if stream != current_stream:
        stream.wait_stream(current_stream)

    with torch.npu.stream(stream):
        buffers: list[tuple[int, torch.Tensor]] = []
        staged: list[tuple[torch.Tensor, torch.Tensor]] = []
        # DP replicas read the same immutable slice. Stage it once per call.
        send_buffers: dict[tuple[tuple[int | None, int | None, int | None], ...], torch.Tensor] = {}
        for piece in pieces:
            view = tensor[piece.local_slice]
            if view.is_contiguous():
                buffer = view
            elif send:
                key = tuple((s.start, s.stop, s.step) for s in piece.local_slice)
                if key not in send_buffers:
                    send_buffers[key] = view.contiguous()
                buffer = send_buffers[key]
            else:
                buffer = view.new_empty(view.shape)
                staged.append((view, buffer))
            buffers.append((piece.peer, buffer))
        keepalive.append(tensor)
        keepalive.extend(send_buffers.values())
        keepalive.extend(buffer for _, buffer in staged)
        # Raw HCCL pointers are invisible to PyTorch's allocator. Keep tensors
        # alive through the stream drain, including when HCCL reports an error.
        try:
            group.batch_send_recv(buffers, send=send, stream=stream)
            if not send:
                for view, buffer in staged:
                    view.copy_(buffer)
        finally:
            if sync:
                stream.synchronize()
