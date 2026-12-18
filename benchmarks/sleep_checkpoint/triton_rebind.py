# SPDX-License-Identifier: Apache-2.0
"""Refresh context-owned Triton Ascend handles in one-device worker processes."""

import functools
import logging
import time
import weakref

log = logging.getLogger("vllm.ascend.ckpt")


_loaded = weakref.WeakSet()


def track_kernels():
    # vLLM freezes the Python heap after warmup. gc.get_objects() omits
    # frozen JIT entries, so enroll them as their handles are initialized.
    from triton.compiler.compiler import CompiledKernel

    init = CompiledKernel._init_handles
    if getattr(init, "_ckpt_tracking", False):
        return

    @functools.wraps(init)
    def tracked(kernel):
        result = init(kernel)
        if kernel.module is not None:
            _loaded.add(kernel)
        return result

    tracked._ckpt_tracking = True
    CompiledKernel._init_handles = tracked


def reload_kernels(device):
    from triton.runtime import driver

    start = time.monotonic()
    if driver.active.get_current_device() != device:
        raise RuntimeError("wrong Triton device")
    # Only touch already-materialized kernels. JIT caches and captured
    # references may point to the same CompiledKernel. Preserve its identity.
    kernels = [k for k in _loaded if k.module is not None]
    replacements = []
    for kernel in kernels:
        meta = kernel.metadata
        module, func, *_ = driver.active.utils.load_binary(
            meta.kernel_name, kernel.kernel, meta.shared, device, meta.mix_mode
        )
        if not module or not func:
            raise RuntimeError(("failed to rebind kernel", meta.kernel_name))
        replacements.append((kernel, module, func))
    for kernel, module, func in replacements:
        kernel.module, kernel.function = module, func
    log.warning(
        "resident device=%d rebound %d Triton kernels including %s in %.4fs",
        device,
        len(kernels),
        sorted({k.name for k in kernels if "apply_write" in k.name}),
        time.monotonic() - start,
    )
