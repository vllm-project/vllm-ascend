# SPDX-License-Identifier: Apache-2.0
"""Two permanent NPU views per layer. Only the physical suffixes rotate."""

import weakref

import torch
from vllm.utils.math_utils import round_up

from .expert_weight_transfer import ACL_MEMCPY_DEVICE_TO_DEVICE, copy_physical


def native_layout(tensor):
    import torch_npu

    rows = tensor.shape[0]
    stride, remainder = divmod(tensor.untyped_storage().nbytes(), rows)
    fmt = torch_npu.get_npu_format(tensor) if tensor.device.type == "npu" else None
    if tensor.storage_offset() or remainder or not stride:
        raise ValueError("invalid native expert storage")
    if fmt in (None, 0, 2) and rows > 1 and tensor.stride(0) * tensor.element_size() != stride:
        raise ValueError("expert weights must be storage-major along dimension zero")
    return tensor.device, tensor.shape[1:], tensor.stride(), tensor.dtype, fmt, stride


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
        # aclrtPhysicalMemProp: NONE, PINNED, ACL_HBM_MEM_HUGE, DEVICE.
        self.prop = dict(handleType=0, allocationType=0, memAttr=4, location=dict(id=device.index, type=1), reserve=0)
        self.grain = _acl(self.rt.mem_get_allocation_granularity, self.prop, 0)
        self.addresses, self.handles, self.mappings = [], [], []
        self.tails: dict[str, tuple] = {}
        self.params: list[tuple] = []
        self.layout = None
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
        return handle

    def _map(self, address, size, handle):
        _acl(self.rt.map_mem, address, size, 0, handle, 0)
        self.mappings.append(address)

    def _view(self, addr, template, rows, row_bytes):
        import torch_npu

        transposed = not template.is_contiguous()
        base = template.transpose(1, 2) if transposed else template
        if not base.is_contiguous():
            raise ValueError("unsupported strided expert weight layout")
        # MXFP scales need their 3D ND base restored first. A fresh 4D tensor defaults to NCHW.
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
        if view.data_ptr() != addr or view.shape[0] != rows or native_layout(view) != native_layout(template):
            raise ValueError("expert VMM view changed the native weight layout")
        return view

    def bind(self, layer, resident, count):
        """Move the resident rows once, before releasing this layer's Torch allocations."""
        rows = next(iter(resident.values())).shape[0]
        layout = {k: native_layout(t) for k, t in resident.items()}
        if self.layout is not None and self.layout != (rows, count, layout):
            raise ValueError("shared expert slots require identical device and native layouts")

        self.layout = (rows, count, layout)
        weights: tuple[dict, dict] = ({}, {})
        for name, prefix in resident.items():
            stride = layout[name][-1]
            cut = round_up(rows * stride, self.grain)
            size = round_up(count * stride, self.grain)
            # Keep the first suffix bytes in the last private page to avoid padding between rows.
            if size > cut and name not in self.tails:
                self.tails[name] = (self._allocate(size - cut), self._allocate(size - cut))
            private = self._allocate(cut)
            for slot, bundle in enumerate(weights):
                addr = _acl(self.rt.reserve_mem_address, size, 0, 0, 0)
                self.addresses.append(addr)
                self._map(addr, cut, private)
                if size > cut:
                    self._map(addr + cut, size - cut, self.tails[name][slot])
                bundle[name] = self._view(addr, prefix, count, stride)
            copy_physical(weights[0][name], prefix, rows * stride, ACL_MEMCPY_DEVICE_TO_DEVICE)
            param = getattr(layer, name)
            param.data = self._view(weights[0][name].data_ptr(), prefix, rows, stride)
            self.params.append((weakref.ref(param), param.data_ptr()))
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
        with torch.npu.device(self.device):
            for op, items in (
                (self.rt.unmap_mem, self.mappings),
                (self.rt.free_physical, self.handles),
                (self.rt.release_mem_address, self.addresses),
            ):
                while items:
                    _acl(op, items[-1])
                    items.pop()
