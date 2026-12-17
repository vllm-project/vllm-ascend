# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for K31 loaders using the VA0 host allocator."""

from pathlib import Path

from vllm_ascend.distributed.expert_transfer.va0_pinned import empty_registered, record
from vllm_ascend.expert_rotation.manager import bind_k31_submission, get_expert_rotation_manager


def install():
    policy = get_expert_rotation_manager()
    if policy.options.host_allocator not in ("va0", "linux_hugetlb_2m"):
        raise ValueError("K31 allocator selection disagrees with expert_offload_config")
    bind_k31_submission(policy, Path(__file__).parent)


__all__ = ["empty_registered", "install", "record"]
