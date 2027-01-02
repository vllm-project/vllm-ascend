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


def _copy_runs(loads, source_rows, chunk_rows=0):
    """Group adjacent source and destination rows without crossing a host allocation."""
    runs: list[tuple[int, int, int]] = []
    for src, dst in loads:
        if not 0 <= src < source_rows:
            raise ValueError("invalid source expert ID")
        if runs:
            start, slot, count = runs[-1]
            if src == start + count and dst == slot + count and (not chunk_rows or src % chunk_rows):
                runs[-1] = (start, slot, count + 1)
                continue
        runs.append((src, dst, 1))
    return runs


class LocalExpertCopyPlan:
    """Fixed addresses owned by one binding and its VMM view until shutdown."""

    def __init__(self, host_store, weights):
        self.num_experts = host_store.num_experts
        # HostExpertStore partitions all weights and scales at identical expert IDs.
        self.chunk_rows = len(next(iter(host_store.prepared.values())).data)
        self.fields = []
        for name, tensor in weights.items():
            field = host_store.prepared[name]
            size = field.expert_bytes
            base = tensor.data_ptr()
            destinations = tuple(base + i * size for i in range(tensor.shape[0]))
            sources: list[int] = []
            for chunk in (field.data, *field.extra_data):
                start = chunk.data_ptr()
                sources.extend(start + row * size for row in range(len(chunk)))
            self.fields.append((size, destinations, sources))

    def parameters(self, loads):
        runs = _copy_runs(loads, self.num_experts, self.chunk_rows)
        return [
            (destinations[slot], sources[expert], count * size, ACL_MEMCPY_HOST_TO_DEVICE)
            for size, destinations, sources in self.fields
            for expert, slot, count in runs
        ]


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

            if copy_plan is not None and not resident_loads:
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
        first = next(iter(host_store.prepared.values()))
        host_runs = _copy_runs(expert_loads, first.num_experts, len(first.data))
        device_runs = (
            _copy_runs(resident_loads, next(iter(resident_weights.values())).shape[0]) if resident_loads else []
        )
        parameters: list[tuple[int, int, int, int]] = []
        for name, prepared in host_store.prepared.items():
            dst = destination_weights[name].untyped_storage().data_ptr()
            size = prepared.expert_bytes
            for expert, slot, count in host_runs:
                chunk, row = prepared.source_chunk(expert)
                parameters.append(
                    (dst + slot * size, chunk.data_ptr() + row * size, count * size, ACL_MEMCPY_HOST_TO_DEVICE)
                )
            if device_runs:
                src = resident_weights[name].untyped_storage().data_ptr()
                for row, slot, count in device_runs:
                    parameters.append((dst + slot * size, src + row * size, count * size, ACL_MEMCPY_DEVICE_TO_DEVICE))
        return parameters
