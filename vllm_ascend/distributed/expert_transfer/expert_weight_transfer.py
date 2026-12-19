# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3

# Destination, source, physical byte count and ACL direction.
CopyRecord = tuple[int, int, int, int]


def copy_physical(dst, src, nbytes: int, direction: int, *, dst_offset=0, src_offset=0) -> None:
    """Synchronous loading only. The caller fences producers before reading native storage."""
    import acl  # type: ignore[import-not-found]

    if nbytes <= 0 or min(src_offset, dst_offset) < 0:
        raise ValueError("invalid expert copy range")
    for tensor, offset in ((src, src_offset), (dst, dst_offset)):
        storage = tensor.untyped_storage()
        start = tensor.data_ptr() - storage.data_ptr() + offset
        if start < 0 or start + nbytes > storage.nbytes():
            raise ValueError("expert copy exceeds physical storage")
    error = acl.rt.memcpy(dst.data_ptr() + dst_offset, nbytes, src.data_ptr() + src_offset, nbytes, direction)
    if error:
        kind = "device-to-host" if direction == ACL_MEMCPY_DEVICE_TO_HOST else "device-to-device"
        raise RuntimeError(f"expert preparation {kind} copy failed: ACL error {error}")


def verify_physical(expected, target, offset, scratch):
    """Compare the native bytes with a bounded, reusable D2H buffer at load time."""
    for start in range(0, target.numel(), scratch.numel()):
        count = min(scratch.numel(), target.numel() - start)
        host = scratch[:count]
        copy_physical(host, expected, count, ACL_MEMCPY_DEVICE_TO_HOST, src_offset=offset + start)
        if not host.equal(target[start : start + count]):
            raise RuntimeError(f"expert split failed byte verification at offset {offset + start}")


def submit_acl(records: list[CopyRecord], stream, *, stream_handle=None) -> None:
    """Enqueue a coalesced native batch. The owning pool fences any partial failure."""
    import acl  # type: ignore[import-not-found]

    if not records:
        return
    handle = stream.npu_stream if stream_handle is None else stream_handle
    for dst, src, size, direction in records:
        error = acl.rt.memcpy_async(dst, size, src, size, direction, handle)
        if error:
            kind = "host" if direction == ACL_MEMCPY_HOST_TO_DEVICE else "device"
            raise RuntimeError(f"asynchronous expert {kind} copy failed: ACL error {error}")


class TorchExpertTransfer:
    """Batch native expert copies on the caller's stream, fencing before publication."""

    @staticmethod
    def copy_experts(
        adapter,
        host_store,
        destination_weights,
        expert_loads,
        device,
        *,
        resident_weights=None,
        resident_loads=(),
        stream=None,
    ) -> None:
        if not expert_loads and not resident_loads:
            return
        if resident_loads and resident_weights is None:
            raise ValueError("resident weights are required for device-to-device expert copies")
        is_npu = torch.device(device).type == "npu"
        if is_npu:
            copy_parameters = TorchExpertTransfer._copy_parameters(
                host_store, destination_weights, expert_loads, resident_weights, resident_loads
            )
            synchronize = stream is None
            stream = stream if stream is not None else torch.npu.current_stream(device)
            try:
                submit_acl(copy_parameters, stream)
            except BaseException:
                # A failed partial batch must be drained before the pool can be reused.
                stream.synchronize()
                raise
            if synchronize:
                stream.synchronize()
            return

        # CPU contract tests use the exact scheme without NPU native storage.
        for expert_id, slot in expert_loads:
            expert_weights = adapter.load_experts(host_store, (expert_id,), device)
            for name, tensor in expert_weights.items():
                destination_weights[name][slot].copy_(tensor[0])
        if resident_loads:
            for source_slot, destination_slot in resident_loads:
                for name, tensor in resident_weights.items():
                    destination_weights[name][destination_slot].copy_(tensor[source_slot])

    @staticmethod
    def _copy_parameters(host_store, destination_weights, expert_loads, resident_weights, resident_loads):
        parameters: list[CopyRecord] = []
        for name, prepared in host_store.prepared.items():
            target = destination_weights[name]
            if target.storage_offset() or target.shape[0] * prepared.expert_bytes > target.untyped_storage().nbytes():
                raise ValueError(f"invalid destination storage for {name}")
            destination = target.data_ptr()
            expert_bytes = prepared.expert_bytes
            copies = []
            for expert_id, slot in expert_loads:
                chunk, row = prepared.source_chunk(expert_id)
                copies.append((slot, chunk.data_ptr() + row * expert_bytes, ACL_MEMCPY_HOST_TO_DEVICE, chunk))
            if resident_loads:
                resident = resident_weights[name]
                if resident.storage_offset() or resident.shape[0] * expert_bytes > resident.untyped_storage().nbytes():
                    raise ValueError(f"invalid resident storage for {name}")
                if any(not 0 <= src < resident.shape[0] for src, _ in resident_loads):
                    raise ValueError(f"invalid resident row for {name}")
                source = resident.data_ptr()
                copies.extend(
                    (dst, source + src * expert_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, resident)
                    for src, dst in resident_loads
                )
            previous_source = None
            for slot, source, direction, allocation in copies:
                if not 0 <= slot < target.shape[0]:
                    raise ValueError(f"invalid destination row for {name}")
                destination_ptr = destination + slot * expert_bytes
                # Merge only adjacent slots within one source allocation and tensor.
                if (
                    allocation is previous_source
                    and parameters[-1][0] + parameters[-1][2] == destination_ptr
                    and parameters[-1][1] + parameters[-1][2] == source
                    and parameters[-1][3] == direction
                ):
                    dst, src, size, _ = parameters[-1]
                    parameters[-1] = (dst, src, size + expert_bytes, direction)
                else:
                    parameters.append((destination_ptr, source, expert_bytes, direction))
                previous_source = allocation
        return parameters
