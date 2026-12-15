# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext

from vllm.config import VllmConfig

from vllm_ascend.models.inkling2_mini import is_inkling2_mini


def get_model_kv_cache_allocator(vllm_config: VllmConfig):
    """Resolve the model's allocation and view layout override."""
    if is_inkling2_mini(vllm_config):
        from vllm.v1.worker.utils import allocate_kv_cache

        return allocate_kv_cache
    return None


def get_model_graph_replay_context(vllm_config: VllmConfig):
    """Return the per-replay context factory selected for this model."""
    if is_inkling2_mini(vllm_config):
        from vllm_ascend.patch.worker.inkling2_mini.eager import host_metadata_scope

        return host_metadata_scope
    return nullcontext


def get_model_load_context(vllm_config: VllmConfig):
    """Select any model-specific setup needed around construction."""
    if is_inkling2_mini(vllm_config):
        from vllm_ascend.patch.worker.inkling2_mini import model_load_scope

        return model_load_scope(with_dspark=vllm_config.speculative_config is not None)
    return nullcontext()
