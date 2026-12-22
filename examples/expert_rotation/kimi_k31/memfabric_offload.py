# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the K31 streaming loader."""

from pathlib import Path

from vllm_ascend.distributed.expert_transfer.memfabric import copy_records, record
from vllm_ascend.expert_rotation.manager import bind_k31_submission, get_expert_rotation_manager


def bind_staging(manager, *, megamoe=False):
    manager.bind_staging()


def install():
    policy = get_expert_rotation_manager()
    if policy.options.host_allocator != "memfabric":
        raise ValueError("K31 allocator selection disagrees with expert_offload_config")
    bind_k31_submission(policy, Path(__file__).parent)


__all__ = ["bind_staging", "copy_records", "install", "record"]
