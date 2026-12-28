# SPDX-License-Identifier: Apache-2.0
"""Stable NZ and scale views for eager decode and graph replay.

Each layer maps private resident pages followed by the same scratch pages.
Only one layer consumes scratch at a time. Mapping is a loading operation.
See vllm-project/vllm-ascend#26729 for the related static prefill design.
"""

from __future__ import annotations

import torch
from vllm.utils.math_utils import round_up

from .expert_weight_transfer import ACL_MEMCPY_DEVICE_TO_DEVICE, expert_row_bytes, tensor_layout


def _acl(op, *args):
    result = op(*args)
    value, error = result if isinstance(result, tuple) else (None, result)
    if error:
        raise RuntimeError(f"expert VMM {op.__name__} failed: ACL error {error}")
    return value


class VMMExpertStorage:
    """Own the model mappings. All weight views expire at close()."""

    def __init__(self, device, layout):
        import acl  # type: ignore[import-not-found]

        self.rt = acl.rt
        self.device = device
        # aclrtPhysicalMemProp: NONE, PINNED, ACL_HBM_MEM_HUGE, DEVICE.
        self.prop = dict(handleType=0, allocationType=0, memAttr=4, location=dict(id=device.index, type=1), reserve=0)
        self.grain = _acl(self.rt.mem_get_allocation_granularity, self.prop, 0)
        if not self.grain:
            raise RuntimeError("invalid expert VMM allocation granularity")
        self.addresses: list[int] = []
        self.handles: list[int] = []
        self.mappings: list[int] = []
        self.tails: dict[str, int] = {}
        self.params: list[tuple[torch.nn.Parameter, dict[str, torch.Tensor], str]] = []
        self.layout = layout

    def _allocate(self, size):
        # ACL cannot reclaim the caching allocator's retired staging tensors.
        handle, error = self.rt.malloc_physical(size, self.prop, 0)
        if error == 207001:  # ACL_ERROR_RT_MEMORY_ALLOCATION
            torch.npu.empty_cache()
            handle = _acl(self.rt.malloc_physical, size, self.prop, 0)
        elif error:
            raise RuntimeError(f"expert VMM malloc_physical failed: ACL error {error}")
        self.handles.append(handle)
        return handle

    def _map(self, address, size, handle):
        _acl(self.rt.map_mem, address, size, 0, handle, 0)
        self.mappings.append(address)

    def _view(self, addr, template, rows, layout):
        import torch_npu

        # Reconstruct the physical NZ/scale base first, then restore the native
        # transpose. The allocator's trailing alignment is outside the storage.
        transposed = not template.is_contiguous()
        base = template.transpose(1, 2) if transposed else template
        if not base.is_contiguous():
            raise ValueError("unsupported strided expert weight layout")
        # torch_npu assigns NCHW when constructing a 4D tensor. Recreate the
        # original 3D ND storage of MXFP scales before restoring their view.
        *_, fmt, row_bytes = layout
        scale_shape = base.shape[2:] if base.ndim == 4 and fmt == torch_npu.Format.ND else None
        if scale_shape:
            base = base.flatten(2)
        size = rows * row_bytes
        metadata = dict(
            size=torch.Size((rows, *base.shape[1:])),
            stride=base.stride(),
            dtype=base.dtype,
            data_ptr=addr,
            device=self.device,
            nbytes=size,
            storage_offset=0,
            npu_format=fmt,
            layout=base.layout,
            memory_format=torch.contiguous_format,
            requires_grad=False,
        )
        storage = torch_npu._C._construct_storage_from_data_pointer(addr, self.device, size)
        view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)
        if scale_shape:
            view = view.unflatten(2, scale_shape)
        if transposed:
            view = view.transpose(1, 2)
        if view.data_ptr() != addr or tensor_layout(view, expert_row_bytes(view, rows)) != layout:
            raise ValueError("expert VMM view changed the native weight layout")
        return view

    def bind(self, binding, layer=None):
        resident, rows, count = binding.resident, binding.num_slots, binding.num_experts
        weights = {}
        for name, prefix in resident.items():
            layout = self.layout[name]
            *_, fmt, row_bytes = layout
            if prefix.device != self.device or expert_row_bytes(prefix, rows) != row_bytes:
                raise ValueError("resident expert storage does not match the prepared host weights")
            if fmt in (0, 2) and prefix.stride(0) * prefix.element_size() != row_bytes:
                raise ValueError("expert weights must be storage-major along dimension zero")
            # Round up the private prefix. Any padding before the shared
            # tail is temporary too, so invalidate the pool on every borrow.
            nbytes = rows * row_bytes
            cut = round_up(nbytes, self.grain)
            size = round_up(count * row_bytes, self.grain)
            addr = _acl(self.rt.reserve_mem_address, size, 0, 0, 0)
            self.addresses.append(addr)
            self._map(addr, cut, self._allocate(cut))
            if size > cut:
                if name not in self.tails:
                    self.tails[name] = self._allocate(size - cut)
                self._map(addr + cut, size - cut, self.tails[name])
            weights[name] = self._view(addr, prefix, count, layout)
            if layer is not None:
                # Copy the resident weights including NZ padding, excluding page alignment.
                _acl(self.rt.memcpy, addr, nbytes, prefix.data_ptr(), nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE)
                param = getattr(layer, name)
                view = self._view(addr, prefix, rows, layout)
                param.data = view
                resident[name] = view
                self.params.append((param, resident, name))
        return weights

    def close(self):
        """Release the model's mappings after all graph and eager work has stopped."""
        # Track individual bindings so a partially loaded layer is cleaned up too.
        while self.params:
            param, resident, name = self.params[-1]
            if param.data_ptr() == resident[name].data_ptr():
                param.data = torch.empty(0, device=param.device, dtype=param.dtype)
            del resident[name]
            self.params.pop()

        # Unmap every alias before freeing the shared physical pages.
        self.tails.clear()
        with torch.npu.device(self.device):
            for op, items in (
                (self.rt.unmap_mem, self.mappings),
                (self.rt.free_physical, self.handles),
                (self.rt.release_mem_address, self.addresses),
            ):
                while items:
                    _acl(op, items[-1])
                    items.pop()
