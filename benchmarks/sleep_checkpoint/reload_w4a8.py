# SPDX-License-Identifier: Apache-2.0
"""Test-only W4A8 adapter for the pinned vLLM layerwise reload implementation."""

import contextlib
import logging

import torch
import torch_npu
from acl.rt import memcpy

log = logging.getLogger("vllm.ascend.ckpt")


def copy_packed(dst, src):
    # W4A8 processes a packed int8 NZ weight into an int32 view. Copy
    # the identical physical layout without invoking a logical dtype cast.
    def layout(t):
        return (
            t.device,
            t.dtype,
            tuple(t.shape),
            tuple(t.stride()),
            t.storage_offset(),
            t.untyped_storage().nbytes(),
            torch_npu.get_npu_format(t),
        )

    before, after = layout(dst), layout(src)
    if (
        before != after
        or dst.device.type != "npu"
        or dst.dtype != torch.int32
        or dst.storage_offset()
        or dst.untyped_storage().nbytes() != dst.numel() * dst.element_size()
        or src.data_ptr() == dst.data_ptr()
    ):
        raise ValueError(("incompatible W4A8 storage", before, after))
    torch.npu.synchronize()
    size = dst.untyped_storage().nbytes()
    chunk = 64 << 20
    for offset in range(0, size, chunk):
        n = min(chunk, size - offset)
        rc = memcpy(dst.data_ptr() + offset, n, src.data_ptr() + offset, n, 3)
        if rc:
            raise RuntimeError(("packed weight copy", offset, n, rc))
    return size


@contextlib.contextmanager
def packed_reload():
    from vllm.model_executor.model_loader.reload import layerwise

    saved = layerwise._copy_and_restore_kernel_tensors
    copied = 0
    total = 0

    def copy_layer(layer, info):
        nonlocal copied, total
        params, buffers = info.kernel_tensors
        names = {"w13_weight", "w2_weight"}
        if not names.issubset(params):
            return saved(layer, info)
        for name in sorted(names):
            total += copy_packed(params[name], getattr(layer, name))
            copied += 1
            if copied <= 2:
                log.warning(
                    "raw NZ copy %s size=%d",
                    name,
                    params[name].untyped_storage().nbytes(),
                )
        for name, param in params.items():
            if name not in names:
                param.data.copy_(getattr(layer, name))
        loaded = {name for name, _ in info.loaded_weights}
        for name, buf in buffers.items():
            if name in layer._buffers and (name not in info.kernel_non_persistent_buffers or name in loaded):
                buf.data.copy_(getattr(layer, name))
        layerwise._place_kernel_tensors(layer, info)

    layerwise._copy_and_restore_kernel_tensors = copy_layer
    try:
        yield
        log.warning("copied %d packed W4A8 blocks, %d bytes", copied, total)
        if not copied:
            raise RuntimeError("W4A8 path not exercised")
    finally:
        layerwise._copy_and_restore_kernel_tensors = saved
