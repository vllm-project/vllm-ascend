# SPDX-License-Identifier: Apache-2.0
"""Legacy K31 loader imports. Runtime state belongs to the model's expert_transfer manager."""

import ctypes
from pathlib import Path

from vllm_ascend.distributed.expert_transfer.expert_offload_utils import loading_policy
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import submit_acl
from vllm_ascend.distributed.expert_transfer.static_policy import RotationCtx, StaticExpertPolicy

ExpertRotationManager = StaticExpertPolicy
maybe_init_expert_rotation_manager = loading_policy


def get_expert_rotation_manager():
    policy = loading_policy()
    if policy is None:
        raise RuntimeError("no static expert weights are being loaded")
    return policy


def has_expert_rotation_manager() -> bool:
    return loading_policy() is not None


def bind_k31_submission(policy, loader_directory, *, bind_copy_threads: bool = False):
    """Flush the A5 Torch host queue before submitting ACL on a borrowed stream."""
    if policy.acl_submit is not submit_acl:
        return
    if bind_copy_threads:
        # Provided by the optional K31 streaming loader example.
        import va0_cpu_affinity as affinity  # type: ignore[import-not-found]

        from vllm_ascend.distributed.expert_transfer.va0_pinned import record

        if policy.options.host_allocator != "va0" or policy.list_layout or not policy.options.prefetch_enabled:
            raise ValueError("dedicated VA0 copy cores require prefetched combined VA0 slots")
        affinity.install(record)
    else:
        affinity = None

    # The same small helper works for VA0, torch pinned memory and memfabric.
    # stream(true) submits pending Torch waits without waiting for DMA.
    library = ctypes.CDLL(str(Path(loader_directory) / "libk31_va0_bound.so"))
    ordered_stream = library.k31_va0_bound_stream
    ordered_stream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    ordered_stream.restype = ctypes.c_int

    def submit(records, stream):
        worker = affinity.active_copy() if affinity is not None else None
        handle = ctypes.c_void_p()
        if ordered_stream(ctypes.byref(handle)):
            raise RuntimeError("unable to acquire the ordered Torch NPU stream")
        if worker is None:
            submit_acl(records, stream, stream_handle=handle.value or 0)
        else:
            worker.submit([(dst, src, size, handle.value, kind) for dst, src, size, kind in records])

    policy.acl_submit = submit


__all__ = [
    "bind_k31_submission",
    "ExpertRotationManager",
    "RotationCtx",
    "get_expert_rotation_manager",
    "has_expert_rotation_manager",
    "maybe_init_expert_rotation_manager",
]
