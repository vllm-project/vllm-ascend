# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rank-local transfer plans for uniform M2N shards."""

from __future__ import annotations

from dataclasses import dataclass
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


def plan_rank_transfers(
    shape: tuple[int, ...],
    source: M2NLayout,
    destination: M2NLayout,
    rank: int,
    *,
    param_index: int = 0,
) -> tuple[TransferPiece, ...]:
    """Intersect logical shards and pick one source replica per destination tile."""
    src_shape, src_regions = _rank_regions(source, shape)
    dst_shape, dst_regions = _rank_regions(destination, shape)
    sending = source.mesh.start_rank <= rank < source.mesh.start_rank + source.mesh.size
    if sending:
        src_regions = {origin: ranks for origin, ranks in src_regions.items() if rank in ranks}
    elif not destination.mesh.start_rank <= rank < destination.mesh.start_rank + destination.mesh.size:
        raise ValueError(f"Rank {rank} is outside both HCCL M2N meshes")

    pieces = []
    for dst_index, (dst_origin, dst_ranks) in enumerate(dst_regions.items()):
        if not sending and rank not in dst_ranks:
            continue
        # Give each (destination shard, replica) a distinct ordinal before
        # rotating the source replicas across parameters.
        sender_offset = param_index + dst_index * len(dst_ranks)
        for src_origin, src_ranks in src_regions.items():
            start = tuple(max(src, dst) for src, dst in zip(src_origin, dst_origin))
            stop = tuple(
                min(src + src_size, dst + dst_size)
                for src, src_size, dst, dst_size in zip(src_origin, src_shape, dst_origin, dst_shape)
            )
            if any(lo >= hi for lo, hi in zip(start, stop)):
                continue
            local_origin = src_origin if sending else dst_origin
            local_slice = tuple(slice(lo - base, hi - base) for lo, hi, base in zip(start, stop, local_origin))
            if not sending:
                replica = dst_ranks.index(rank)
                src_rank = src_ranks[(sender_offset + replica) % len(src_ranks)]
                pieces.append(TransferPiece(src_rank, local_slice))
                continue
            for replica, dst_rank in enumerate(dst_ranks):
                if rank == src_ranks[(sender_offset + replica) % len(src_ranks)]:
                    pieces.append(TransferPiece(dst_rank, local_slice))
    return tuple(sorted(pieces, key=lambda piece: piece.peer))


def transfer_parameter(
    group: PyHcclCommunicator,
    stream: torch.npu.Stream,
    tensor: torch.Tensor,
    pieces: tuple[TransferPiece, ...],
    *,
    send: bool,
    sync: bool = True,
    keepalive: list[torch.Tensor] | None = None,
) -> None:
    """Transfer one parameter. Stage only views that are not contiguous.

    The caller retains ``keepalive`` until a successful stream drain, including
    when a synchronous transfer raises.
    """
    if not sync and keepalive is None:
        raise ValueError("asynchronous HCCL transfer requires keepalive")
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
        if keepalive is not None:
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
