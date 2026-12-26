# SPDX-License-Identifier: Apache-2.0
"""Stable NZ and scale views for a single-worker V4.1 graph.

Each layer maps private resident pages followed by the same scratch pages.
Only one layer consumes scratch at a time. Mapping is a loading operation.
See vllm-project/vllm-ascend#26729 for the related static prefill design.
"""

from __future__ import annotations

import weakref

import torch

ACL_MEMCPY_DEVICE_TO_DEVICE = 3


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
        raise RuntimeError(f"expert preparation device-to-device copy failed: ACL error {error}")


def _native_layout(tensor):
    """Compare physical expert rows, including NZ padding and transposed scale strides."""
    fmt = None
    if tensor.device.type == "npu":
        import torch_npu

        fmt = torch_npu.get_npu_format(tensor)
    rows = tensor.shape[0]
    size = tensor.untyped_storage().nbytes()
    if tensor.storage_offset() or not rows or not size or size % rows:
        raise ValueError("invalid native expert storage")
    per_expert = size // rows
    if fmt in (None, 0, 2) and rows > 1 and tensor.stride(0) * tensor.element_size() != per_expert:
        raise ValueError("expert weights must be storage-major along dimension zero")
    return tuple(tensor.shape[1:]), tuple(tensor.stride()), tensor.dtype, fmt, per_expert


def _acl(op, *args):
    result = op(*args)
    value, error = result if isinstance(result, tuple) else (None, result)
    if error:
        raise RuntimeError(f"expert VMM {op.__name__} failed: ACL error {error}")
    return value


class VMMExpertStorage:
    """Own all mappings for one model, including partially initialized layers."""

    def __init__(self, device):
        import acl  # type: ignore[import-not-found]

        self.rt = acl.rt
        self.device = device
        self.device_context = torch.npu.device
        # aclrtPhysicalMemProp: NONE, PINNED, ACL_HBM_MEM_HUGE, DEVICE.
        self.prop = dict(handleType=0, allocationType=0, memAttr=4, location=dict(id=device.index, type=1), reserve=0)
        self.grain = _acl(self.rt.mem_get_allocation_granularity, self.prop, 0)
        if not self.grain:
            raise RuntimeError("invalid expert VMM allocation granularity")
        self.addresses: list[int] = []
        self.handles: list[int] = []
        self.physical_bytes = 0
        self.mappings: list[int] = []
        self.tails: dict[str, int] = {}
        self.params: list[tuple] = []
        self.layout: tuple | None = None
        self.aliases = 0
        self.closed = False

    def _allocate(self, size):
        # ACL cannot reclaim the caching allocator's retired staging tensors.
        handle, error = self.rt.malloc_physical(size, self.prop, 0)
        if error == 207001:  # ACL_ERROR_RT_MEMORY_ALLOCATION
            torch.npu.empty_cache()
            handle = _acl(self.rt.malloc_physical, size, self.prop, 0)
        elif error:
            raise RuntimeError(f"expert VMM malloc_physical failed: ACL error {error}")
        self.handles.append(handle)
        self.physical_bytes += size
        return handle

    def _map(self, address, size, handle):
        _acl(self.rt.map_mem, address, size, 0, handle, 0)
        self.mappings.append(address)

    def _view(self, addr, template, rows, row_bytes):
        import torch_npu

        # Reconstruct the physical NZ/scale base first, then restore the native
        # transpose. The allocator's trailing alignment is outside the storage.
        transposed = not template.is_contiguous()
        base = template.transpose(1, 2) if transposed else template
        if not base.is_contiguous():
            raise ValueError("unsupported strided expert weight layout")
        # torch_npu assigns NCHW when constructing a 4D tensor. Recreate the
        # original 3D ND storage of MXFP scales before restoring their view.
        fmt = torch_npu.get_npu_format(base)
        scale_shape = base.shape[2:] if base.ndim == 4 and fmt == torch_npu.Format.ND else None
        if scale_shape:
            base = base.flatten(2)
        size = rows * row_bytes
        metadata = dict(
            size=torch.Size((rows, *base.shape[1:])),
            stride=base.stride(),
            dtype=base.dtype,
            data_ptr=addr,
            device=base.device,
            nbytes=size,
            storage_offset=0,
            npu_format=fmt,
            layout=base.layout,
            memory_format=torch.contiguous_format,
            requires_grad=False,
        )
        storage = torch_npu._C._construct_storage_from_data_pointer(addr, base.device, size)
        view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)
        # A detached Parameter or a saved operator input can outlive the pool.
        weakref.finalize(view.untyped_storage(), self._drop_alias).atexit = False
        self.aliases += 1
        if scale_shape:
            view = view.unflatten(2, scale_shape)
        if transposed:
            view = view.transpose(1, 2)
        if view.data_ptr() != addr or view.shape[0] != rows or _native_layout(view) != _native_layout(template):
            raise ValueError("expert VMM view changed the native weight layout")
        return view

    def bind(self, resident, count, layer=None):
        # Prefill buffer 0 and each Decode view use different private prefixes.
        # The common suffix starts at a page boundary, not necessarily a row.
        rows = next(iter(resident.values())).shape[0]
        if not 0 < rows < count or any(t.shape[0] != rows for t in resident.values()):
            raise ValueError("inconsistent expert counts for VMM binding")
        layout = (rows, count, {k: _native_layout(t) for k, t in resident.items()})
        if self.layout is None:
            self.layout = layout
        if self.layout != layout or any(t.device != self.device for t in resident.values()):
            raise ValueError("shared expert slots require identical layouts")
        weights = {}
        g = self.grain
        for name, prefix in resident.items():
            stride = layout[2][name][-1]
            # Round up the private prefix. Any padding before the shared
            # tail is temporary too, so invalidate the pool on every borrow.
            cut = (rows * stride + g - 1) // g * g
            size = (count * stride + g - 1) // g * g
            if size > cut and name not in self.tails:
                self.tails[name] = self._allocate(size - cut)
            addr = _acl(self.rt.reserve_mem_address, size, 0, 0, 0)
            self.addresses.append(addr)
            self._map(addr, cut, self._allocate(cut))
            if size > cut:
                self._map(addr + cut, size - cut, self.tails[name])
            weights[name] = self._view(addr, prefix, count, stride)
            if layer is not None:
                copy_physical(weights[name], prefix, rows * stride, ACL_MEMCPY_DEVICE_TO_DEVICE)
                param = getattr(layer, name)
                param.data = self._view(addr, prefix, rows, stride)
                self.params.append((weakref.ref(param), addr))
                resident[name] = param.data
        return weights

    def _drop_alias(self):
        self.aliases -= 1
        if self.closed and not self.aliases:
            self._release()

    def close(self):
        for ref, addr in self.params:
            param = ref()
            if param is not None and param.data_ptr() == addr:
                param.data = torch.empty(0, device=param.device, dtype=param.dtype)
        self.params.clear()
        self.closed = True
        if not self.aliases:
            self._release()

    def _release(self):
        # All aliases must be unmapped before freeing any shared handle.
        with self.device_context(self.device):
            for op, items in (
                (self.rt.unmap_mem, self.mappings),
                (self.rt.free_physical, self.handles),
                (self.rt.release_mem_address, self.addresses),
            ):
                while items:
                    _acl(op, items[-1])
                    items.pop()
