# SPDX-License-Identifier: Apache-2.0
"""Legacy loader check. The fused operator now consumes the pool in moe_comm_method."""

from vllm_ascend.expert_rotation.manager import get_expert_rotation_manager


def install(backend):
    if get_expert_rotation_manager().options.host_allocator != backend:
        raise ValueError("K31 allocator selection disagrees with expert_offload_config")
