# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


def expert_row_bytes(tensor: torch.Tensor, rows: int) -> int:
    """Physical bytes per expert, including NZ padding."""
    size = tensor.untyped_storage().nbytes()
    if rows <= 0 or tensor.shape[0] != rows or tensor.storage_offset() or not size or size % rows:
        raise ValueError("invalid native expert storage")
    return size // rows


def tensor_layout(tensor: torch.Tensor, row_bytes: int | None) -> tuple:
    """Compare the native layout independently of the number of expert slots."""
    fmt = None
    if tensor.device.type == "npu":
        import torch_npu

        fmt = torch_npu.get_npu_format(tensor)
    return tensor.shape[1:], tensor.stride(), tensor.dtype, tensor.device, fmt, row_bytes


class LocalExpertCopyPlan:
    """Validated native row addresses for one fixed VMM view and pinned local store.

    The VMM owner holds the plan and drops it before unmapping the view. Only the
    expert-to-slot assignment changes between decode steps.
    """

    def __init__(self, host_store, weights):
        if not weights or set(host_store.prepared) != set(weights):
            raise ValueError("expert copy requires a complete prepared native tensor bundle")
        self.host_store = host_store
        self.weights = weights
        self.num_experts = host_store.num_experts
        self.num_slots = next(iter(weights.values())).shape[0]
        self.fields = []
        for name, tensor in weights.items():
            field = host_store.prepared[name]
            size = field.expert_bytes
            if expert_row_bytes(tensor, self.num_slots) != size:
                raise ValueError("incompatible destination expert layout")
            base = tensor.data_ptr()
            destinations = tuple(base + i * size for i in range(self.num_slots))
            sources: list[tuple[int, torch.Tensor]] = []
            for chunk in (field.data, *field.extra_data):
                if not chunk.is_pinned() or not chunk.is_contiguous() or chunk.nbytes != len(chunk) * size:
                    raise ValueError("VMM expert H2D requires pinned native rows matching the field layout")
                start = chunk.data_ptr()
                sources.extend((start + row * size, chunk) for row in range(len(chunk)))
            if len(sources) != self.num_experts:
                raise ValueError("inconsistent source expert count in copy plan")
            self.fields.append((name, tensor, field, size, destinations, sources))

    def matches(self, host_store, weights):
        if self.host_store is not host_store or self.weights is not weights:
            return False
        prepared = host_store.prepared
        return len(weights) == len(prepared) == len(self.fields) and all(
            weights.get(name) is tensor and prepared.get(name) is field for name, tensor, field, _, _, _ in self.fields
        )

    def parameters(self, loads):
        written = set()
        for expert, slot in loads:
            if type(expert) is not int or not 0 <= expert < self.num_experts:
                raise ValueError("invalid local expert ID")
            if type(slot) is not int or not 0 <= slot < self.num_slots or slot in written:
                raise ValueError("invalid or duplicate expert destination slot")
            written.add(slot)
        records: list[tuple[int, int, int, int]] = []
        for _, _, _, size, destinations, sources in self.fields:
            previous = None
            prev_src = prev_dst = 0
            for expert, slot in loads:
                src, allocation = sources[expert]
                dst = destinations[slot]
                if allocation is previous and src == prev_src + size and dst == prev_dst + size:
                    start_dst, start_src, length, direction = records[-1]
                    records[-1] = (start_dst, start_src, length + size, direction)
                else:
                    records.append((dst, src, size, ACL_MEMCPY_HOST_TO_DEVICE))
                previous, prev_src, prev_dst = allocation, src, dst
        return records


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
        copy_plan: LocalExpertCopyPlan | None = None,
    ) -> None:
        if not expert_loads and not resident_loads:
            return
        if resident_loads and resident_weights is None:
            raise ValueError("resident weights are required for device-to-device expert copies")
        is_npu = torch.device(device).type == "npu"
        if is_npu:
            # Keep ACL optional for disabled offload and CPU-only tests.
            import acl  # type: ignore[import-not-found]

            if copy_plan is not None and not resident_loads and copy_plan.matches(host_store, destination_weights):
                copy_parameters = copy_plan.parameters(expert_loads)
            else:
                copy_parameters = TorchExpertTransfer._copy_parameters(
                    host_store, destination_weights, expert_loads, resident_weights, resident_loads
                )
            synchronize = stream is None
            stream = stream if stream is not None else torch.npu.current_stream(device)
            try:
                for dst_ptr, src_ptr, expert_bytes, direction in copy_parameters:
                    error = acl.rt.memcpy_async(
                        dst_ptr, expert_bytes, src_ptr, expert_bytes, direction, stream.npu_stream
                    )
                    if error:
                        kind = "host" if direction == ACL_MEMCPY_HOST_TO_DEVICE else "device"
                        raise RuntimeError(f"asynchronous expert {kind} copy failed: ACL error {error}")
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
        parameters: list[tuple[int, int, int, int]] = []
        for name, prepared in host_store.prepared.items():
            destination = destination_weights[name].untyped_storage().data_ptr()
            expert_bytes = prepared.expert_bytes
            copies = []
            for expert_id, slot in expert_loads:
                chunk, row = prepared.source_chunk(expert_id)
                copies.append((slot, chunk.data_ptr() + row * expert_bytes, ACL_MEMCPY_HOST_TO_DEVICE, chunk))
            if resident_loads:
                resident = resident_weights[name]
                source = resident.untyped_storage().data_ptr()
                copies.extend(
                    (dst, source + src * expert_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, resident)
                    for src, dst in resident_loads
                )
            previous_source = None
            for slot, source, direction, allocation in copies:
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
