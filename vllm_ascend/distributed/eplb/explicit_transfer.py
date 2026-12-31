# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Execution helpers for policy-provided explicit migration plans."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch_npu
from vllm.distributed.eplb.rebalance_execute import TransferMetadata
from vllm.logger import logger

from vllm_ascend.distributed.eplb.eplb_communicator import _is_raw_byte_copy_view, _npu_storage_format
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, SWAP_BLOCKS_D2D, is_internal_npu_format, swap_blocks_batch_copy

_NZ_C0_16 = 50
_FIELDS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _compact(tensor: torch.Tensor) -> bool:
    return (
        tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor.untyped_storage().nbytes() == tensor.nbytes
    )


def _byte_rows(weight: torch.Tensor) -> torch.Tensor:
    # Keep the NZ allocation alive but give EPLB independent ND metadata.
    slots = weight.size(0)
    width = weight.nbytes // slots
    core = torch_npu._C
    storage = core._construct_storage_from_data_pointer(weight.data_ptr(), weight.device, weight.nbytes)
    if storage._cdata == weight.untyped_storage()._cdata:
        raise ValueError("EPLB byte rows need independent storage metadata")
    alias = core._construct_NPU_Tensor_From_Storage_And_Metadata(
        {
            "size": (slots, width),
            "stride": (width, 1),
            "dtype": torch.uint8,
            "storage_offset": 0,
            "npu_format": ACL_FORMAT_FRACTAL_ND,
        },
        storage,
    )
    if torch_npu.get_npu_format(alias) != ACL_FORMAT_FRACTAL_ND or torch_npu.get_npu_format(weight) != _NZ_C0_16:
        raise ValueError("Invalid EPLB NZ byte alias")
    return alias


class PackedExpertRows(list[torch.Tensor]):
    """Keep each non-owning ND alias bound to its original allocation."""

    def __init__(self, layer: Any, owners: tuple[torch.Tensor, ...], views: Sequence[torch.Tensor]):
        self.layer = layer
        self.owners = owners
        self.layout = [(t.shape, t.dtype, torch_npu.get_npu_format(t), t.data_ptr()) for t in owners]
        super().__init__([_byte_rows(owners[0]), _byte_rows(owners[1]), *views[2:]])
        self.validate()

    def validate(self) -> None:
        for name, owner, row, layout in zip(_FIELDS, self.owners, self, self.layout, strict=True):
            if (
                getattr(self.layer, name, None) is not owner
                or not _compact(owner)
                or (owner.shape, owner.dtype, torch_npu.get_npu_format(owner), owner.data_ptr()) != layout
                or row.data_ptr() != owner.data_ptr()
                or row.device != owner.device
                or row.dtype != torch.uint8
                or row.shape != (owner.size(0), owner.nbytes // owner.size(0))
                or not _compact(row)
                or is_internal_npu_format(row)
            ):
                raise RuntimeError("Packed EPLB weights changed, register the layer again")


def register_packed_rows(model: Any) -> None:
    """Bind only verified stacked NZ layers after vLLM's dtype views."""
    core = getattr(torch_npu, "_C", None)
    names = ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    if not all(callable(getattr(core, name, None)) for name in names):
        return
    if len(model.moe_layers) != len(model.expert_weights):
        return
    seen: set[int] = set()
    for idx, (runner, views) in enumerate(zip(model.moe_layers, model.expert_weights, strict=True)):
        layer = getattr(runner, "routed_experts", runner)
        if len(views) != len(_FIELDS) or getattr(layer, "_deepgemm_mega_moe", None) is None:
            continue
        owners = tuple(getattr(layer, name, None) for name in _FIELDS)
        if any(
            not isinstance(w, torch.Tensor)
            or not isinstance(v, torch.Tensor)
            or w.device.type != "npu"
            or w.device != owners[0].device
            or not w.numel()
            or not w.ndim
            or w.size(0) != getattr(layer, "local_num_experts", None)
            or w.element_size() != 1
            or not _compact(w)
            or v.data_ptr() != w.data_ptr()
            or v.device != w.device
            or v.nbytes != w.nbytes
            for w, v in zip(owners, views, strict=True)
        ):
            continue
        if any(
            w.dtype != torch.uint8
            or w.ndim != 3
            or torch_npu.get_npu_format(w) != _NZ_C0_16
            or w.size(1) % 16
            or w.size(2) % 16
            for w in owners[:2]
        ) or any(is_internal_npu_format(w) for w in owners[2:]):
            continue
        if owners[0].data_ptr() in seen:
            raise ValueError("EPLB cannot migrate two layers sharing packed expert storage")
        seen.add(owners[0].data_ptr())
        model.expert_weights[idx] = PackedExpertRows(layer, owners, views)


def _can_batch_local_rows(weight: torch.Tensor, buffer: torch.Tensor) -> bool:
    """Only copy complete, tightly packed NPU rows with matching physical layouts."""
    if (
        weight.device.type != "npu"
        or weight.dtype != torch.uint8
        or not weight.numel()
        or weight.shape != buffer.shape
        or weight.dtype != buffer.dtype
        or weight.device != buffer.device
    ):
        return False
    if not _compact(weight) or not _compact(buffer):
        return False
    fmt = _npu_storage_format(weight)
    if fmt is None or fmt != _npu_storage_format(buffer) or weight.data_ptr() == buffer.data_ptr():
        return False
    # The wrapper opts stacked weights into byte copies. Their flattened
    # scales can share the batch when both views have a linear layout.
    if _is_raw_byte_copy_view(weight):
        return weight.ndim == 3 and _is_raw_byte_copy_view(buffer)
    return weight.ndim == 2 and fmt == ACL_FORMAT_FRACTAL_ND


def _copy_rows(
    weights: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    buffers: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    moves: list[tuple[int, int]],
    *,
    commit: bool = False,
) -> None:
    """Group changed blocks on the caller's stream, reversing direction at commit."""
    if not moves:
        return
    packed = isinstance(weights, PackedExpertRows)
    stacked = packed or any(_is_raw_byte_copy_view(w) for w in weights)
    src_ptrs: list[int] = []
    dst_ptrs: list[int] = []
    sizes: list[int] = []
    for weight, buffer in zip(weights, buffers):
        if (
            stacked
            and isinstance(weight, torch.Tensor)
            and isinstance(buffer, torch.Tensor)
            and _can_batch_local_rows(weight, buffer)
        ):
            # Resolve bases for this transfer only. Weights and buffers can be replaced.
            src, dst = weight.data_ptr(), buffer.data_ptr()
            if commit:
                src, dst = dst, src
            row_bytes = weight.nbytes // len(weight)
            for src_slot, dst_slot in moves:
                src_ptrs.append(src + src_slot * row_bytes)
                dst_ptrs.append(dst + dst_slot * row_bytes)
                sizes.append(row_bytes)
        else:
            if packed or commit:
                raise RuntimeError("Packed EPLB row layout changed during transfer")
            for src_slot, dst_slot in moves:
                buffer[dst_slot].copy_(weight[src_slot], non_blocking=True)
    swap_blocks_batch_copy(src_ptrs, dst_ptrs, sizes, SWAP_BLOCKS_D2D)


def _transfer_rows(
    tensors: Sequence[torch.Tensor | Sequence[torch.Tensor]], slot: int, packed: bool
) -> list[torch.Tensor]:
    rows = [t[slot] for t in tensors]
    if packed:
        # Gloo retains these exact slices until execute(). Mark the slices,
        # since indexing a plain ND tensor does not preserve its attributes.
        for row in rows:
            setattr(row, "_eplb_raw_byte_copy", True)  # noqa: B010
    return rows


@dataclass(slots=True)
class _PackedTransfer(TransferMetadata):
    """Only explicit plans provide one source for every destination slot."""

    weights: PackedExpertRows
    buffers: list[tuple[torch.Tensor, int]]
    layer: int


def packed_model_state(base: Any) -> type:
    """Keep the installed Ascend map, event and routing lifecycle intact."""

    class PackedModelState(base):
        def _move_to_workspace(self, ep_rank: int) -> None:
            result = self.pending_result
            metadata = getattr(result, "transfer_metadata", None)
            if not isinstance(metadata, _PackedTransfer):
                return super()._move_to_workspace(ep_rank)

            weights = self.model.expert_weights[result.layer_idx]
            buffers = self.communicator.expert_buffer_for_layer(result.layer_idx)
            if (
                result.layer_idx != metadata.layer
                or weights is not metadata.weights
                or len(buffers) != len(metadata.buffers)
                or any(b is not saved or b.data_ptr() != ptr for b, (saved, ptr) in zip(buffers, metadata.buffers))
            ):
                raise RuntimeError("Packed EPLB layer or receive buffer replaced before commit")
            weights.validate()
            rows = np.flatnonzero(~metadata.is_unchanged).tolist()
            _copy_rows(weights, buffers, [(row, row) for row in rows], commit=True)
            if rows:
                logger.info_once("EPLB applied a batched commit to packed NZ experts through ND byte rows.")

            # All changed rows are live. Leave no pending copies for the parent,
            # which publishes the new maps before it signals buffer reuse.
            result.transfer_metadata = replace(metadata, is_unchanged=np.ones_like(metadata.is_unchanged))
            try:
                return super()._move_to_workspace(ep_rank)
            finally:
                result.transfer_metadata = metadata

    return PackedModelState


def stage_explicit_layer_transfer(
    old_layer_indices: torch.Tensor,
    new_layer_indices: torch.Tensor,
    source_rank_ids: np.ndarray,
    source_slot_ids: np.ndarray,
    expert_weights: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    expert_weight_buffers: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    ep_group: Any,
    communicator: Any,
    stream: torch.Stream | None = None,
    layer_idx: int = 0,
) -> TransferMetadata:
    """Stage one layer using its exact ``[ranks, slots]`` source plan.

    Old and new indices are flattened ``[ranks * slots]`` CPU tensors for a
    dense, equal-capacity placement with no rank-local duplicate experts. The
    source arrays index the old placement. Weight and buffer sequences are
    non-empty and aligned; each pair has ``slots`` expert tensors with matching
    shape, dtype, and device at each slot. Mappings, source coordinates, and
    buffer schemas are validated before any copy or transfer is registered.
    Callers must validate the policy's complete plan separately. This function
    stages data into buffers and returns metadata for the current rank; live
    weights are not committed here.
    """
    if old_layer_indices.device.type != "cpu" or new_layer_indices.device.type != "cpu":
        raise ValueError("explicit EPLB layer mappings must be CPU tensors")
    old = old_layer_indices.numpy()
    new = new_layer_indices.numpy()
    if (
        old.ndim != 1
        or new.shape != old.shape
        or old.size == 0
        or not np.issubdtype(old.dtype, np.integer)
        or not np.issubdtype(new.dtype, np.integer)
        or np.any(old < 0)
        or np.any(new < 0)
    ):
        raise ValueError("explicit EPLB layer mappings must be aligned non-empty non-negative integer vectors")

    num_ranks = ep_group.size()
    ep_rank = ep_group.rank()
    if num_ranks < 1 or not 0 <= ep_rank < num_ranks:
        raise ValueError("explicit EPLB transfer received an invalid EP group rank or size")
    if old.size % num_ranks:
        raise ValueError("explicit EPLB mapping size must divide evenly across EP ranks")

    slots_per_rank = old.size // num_ranks
    source_ranks = np.asarray(source_rank_ids)
    source_slots = np.asarray(source_slot_ids)
    expected_shape = (num_ranks, slots_per_rank)
    if (
        source_ranks.shape != expected_shape
        or source_slots.shape != expected_shape
        or not np.issubdtype(source_ranks.dtype, np.integer)
        or not np.issubdtype(source_slots.dtype, np.integer)
    ):
        raise ValueError("explicit EPLB source plans must be integer [ranks, slots] arrays")
    if (
        np.any(source_ranks < 0)
        or np.any(source_ranks >= num_ranks)
        or np.any(source_slots < 0)
        or np.any(source_slots >= slots_per_rank)
    ):
        raise ValueError("explicit EPLB source plan contains an out-of-range coordinate")
    if len(expert_weights) != len(expert_weight_buffers) or not expert_weights:
        raise ValueError("EPLB expert weights and buffers must be non-empty and aligned")
    for weight, buffer in zip(expert_weights, expert_weight_buffers):
        if (
            (isinstance(weight, torch.Tensor) and weight.ndim == 0)
            or (isinstance(buffer, torch.Tensor) and buffer.ndim == 0)
            or len(weight) != slots_per_rank
            or len(buffer) != slots_per_rank
        ):
            raise ValueError("each EPLB expert weight and buffer pair must have the same slot-aligned schema")
        # Stacked tensors have a uniform row schema. Avoid dispatching a
        # tensor subclass operation for every slot, including unchanged ones.
        stacked = isinstance(weight, torch.Tensor) and isinstance(buffer, torch.Tensor)
        pairs = ((weight, buffer),) if stacked else zip(weight, buffer)
        for source_row, buffer_row in pairs:
            if (
                not isinstance(source_row, torch.Tensor)
                or not isinstance(buffer_row, torch.Tensor)
                or source_row.shape != buffer_row.shape
                or source_row.dtype != buffer_row.dtype
                or source_row.device != buffer_row.device
            ):
                raise ValueError("each EPLB expert weight and buffer pair must have the same slot-aligned schema")

    old_placement = old.reshape(expected_shape)
    new_placement = new.reshape(expected_shape)
    if not np.array_equal(old_placement[source_ranks, source_slots], new_placement):
        raise RuntimeError("explicit EPLB source plan does not own every target expert")

    is_unchanged = np.zeros(slots_per_rank, dtype=np.bool_)
    is_received_locally = np.zeros(slots_per_rank, dtype=np.bool_)
    recv_primary_mask = np.zeros(slots_per_rank, dtype=np.bool_)
    recv_expert_ids = np.full(slots_per_rank, -1, dtype=np.int64)
    recv_dst_rows = np.full(slots_per_rank, -1, dtype=np.int32)
    recv_count = 0
    packed_buffers: list[tuple[torch.Tensor, int]] = []
    if isinstance(expert_weights, PackedExpertRows):
        expert_weights.validate()
        for weight, buffer in zip(expert_weights, expert_weight_buffers, strict=True):
            if not isinstance(buffer, torch.Tensor) or not _can_batch_local_rows(weight, buffer):
                raise RuntimeError("Invalid receive buffer for packed EPLB weights")
            packed_buffers.append((buffer, buffer.data_ptr()))
    packed = bool(packed_buffers)
    communicator.set_transfer_context(old, layer_idx)
    destination_ranks = (ep_rank,) if getattr(communicator, "receiver_initiated", False) else range(num_ranks)

    local_moves: list[tuple[int, int]] = []
    with stream if stream is not None else nullcontext():
        for dst_rank in destination_ranks:
            for dst_slot in range(slots_per_rank):
                expert = int(new_placement[dst_rank, dst_slot])
                src_rank = int(source_ranks[dst_rank, dst_slot])
                src_slot = int(source_slots[dst_rank, dst_slot])
                if src_rank == dst_rank:
                    if ep_rank == dst_rank:
                        is_received_locally[dst_slot] = True
                        is_unchanged[dst_slot] = src_slot == dst_slot
                        if src_slot != dst_slot:
                            local_moves.append((src_slot, dst_slot))
                    continue
                if ep_rank == src_rank:
                    communicator.add_send(_transfer_rows(expert_weights, src_slot, packed), dst_rank, expert)
                if ep_rank == dst_rank:
                    communicator.add_recv(_transfer_rows(expert_weight_buffers, dst_slot, packed), src_rank, expert)
                    recv_primary_mask[dst_slot] = True
                    recv_expert_ids[recv_count] = expert
                    recv_dst_rows[recv_count] = dst_slot
                    recv_count += 1

        _copy_rows(expert_weights, expert_weight_buffers, local_moves)
    communicator.execute()
    fields = (is_unchanged, is_received_locally, recv_primary_mask, recv_count, recv_expert_ids, recv_dst_rows)
    if isinstance(expert_weights, PackedExpertRows):
        return _PackedTransfer(*fields, expert_weights, packed_buffers, layer_idx)
    return TransferMetadata(*fields)
