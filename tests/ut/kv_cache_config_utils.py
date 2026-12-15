# SPDX-License-Identifier: Apache-2.0
"""KV cache planning entry points across the supported vLLM versions, for tests.

vLLM #71176 replaced ``get_kv_cache_configs`` with ``plan_kv_cache``, which also
returns the scheduler's config, removed ``generate_scheduler_kv_cache_config``
and the private ``_project_kv_cache_groups_to_worker``, and moved the
block-zeroing decision and the pipeline-stage layers into planning.
"""

from collections.abc import Container, Iterable
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace

from vllm.v1.core import kv_cache_planning, kv_cache_utils
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from vllm_ascend.core.kv_cache_compat import KV_CACHE_PLANNED_ACROSS_STAGES


def worker_kv_cache_configs(
    vllm_config,
    layer_configs,
    available_memory,
    global_kv_cache_groups,
) -> list[KVCacheConfig]:
    """Each worker's config, as ``get_kv_cache_configs`` returned before vLLM #71176."""
    plan = getattr(kv_cache_planning, "plan_kv_cache", None)
    if plan is None:
        return kv_cache_planning.get_kv_cache_configs(
            vllm_config, layer_configs, available_memory, global_kv_cache_groups
        )
    _, worker_configs = plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
    return worker_configs


def scheduler_kv_cache_config(worker_config: KVCacheConfig) -> KVCacheConfig:
    """The scheduler's config of the model whose first worker holds ``worker_config``.

    Replaces ``generate_scheduler_kv_cache_config([worker_config])``. Since vLLM
    #71176 the scheduler's config describes the whole model, so a worker's config
    that planning produced contributes the groups it recorded for the model.
    """
    generate = getattr(kv_cache_utils, "generate_scheduler_kv_cache_config", None)
    if generate is not None:
        return generate([worker_config])
    scheduler_config = deepcopy(worker_config)
    if hasattr(scheduler_config, "kv_cache_tensors"):
        as_single_stage(scheduler_config)
        scheduler_config.kv_cache_groups = list(scheduler_config.global_kv_cache_groups)
        scheduler_config.kv_cache_tensors = []
    return scheduler_config


def stage_groups(groups: list[KVCacheGroup], layer_names: Container[str]) -> list[KVCacheGroup]:
    """``groups`` as the pipeline stage holding ``layer_names`` sees them.

    Replaces vLLM's private ``_project_kv_cache_groups_to_worker``.
    """
    if KV_CACHE_PLANNED_ACROSS_STAGES:
        return [group.for_layers(layer_names) for group in groups]
    # Gone since vLLM #71176, so it cannot be imported at module level.
    from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker

    return _project_kv_cache_groups_to_worker(groups, layer_names)


def record_whole_groups(worker_config: KVCacheConfig, whole_groups: list[KVCacheGroup]) -> KVCacheConfig:
    """Record the model's ``whole_groups`` on ``worker_config``, as planning does on a stage's config.

    No-op before vLLM #71176, when the worker's config carried no such record.
    """
    if KV_CACHE_PLANNED_ACROSS_STAGES:
        worker_config.global_kv_cache_groups = tuple(whole_groups)
    return worker_config


def as_single_stage(kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """Complete ``kv_cache_config``, built outside planning, as planning would a one-stage model's.

    Since vLLM #71176, consumers read a config's stage geometry and zeroing
    decision, which planning sets. A config planning produced already records
    the model's whole groups and keeps them; a hand-built one has no stage
    split, so its groups are the whole model's. A no-op before vLLM #71176.
    """
    if not KV_CACHE_PLANNED_ACROSS_STAGES or kv_cache_config.pipeline_stages:
        return kv_cache_config
    device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
    groups = kv_cache_config.kv_cache_groups
    kv_cache_config.global_kv_cache_groups = kv_cache_config.global_kv_cache_groups or tuple(groups)
    kv_cache_config.pipeline_stages = (
        pipeline_stage(
            (
                device_tensors[0].size // kv_cache_config.num_blocks
                if device_tensors and kv_cache_config.num_blocks
                else sum(group.page_size_bytes for group in groups)
            ),
            (name for group in groups for name in group.layer_names),
        ),
    )
    kv_cache_config.needs_kv_cache_zeroing = (
        kv_cache_config.has_mamba_layers or kv_cache_config.has_mixed_precision_kv_cache
    )
    return kv_cache_config


def pipeline_stage(bytes_per_block: int, layers: Iterable[str] = ()):
    """One pipeline stage's KV cache geometry, readable on every supported vLLM version."""
    try:
        from vllm.v1.kv_cache_interface import KVCacheStage
    except ImportError:
        return SimpleNamespace(bytes_per_block=bytes_per_block)
    if any(field.name == "layers" for field in fields(KVCacheStage)):
        return KVCacheStage(bytes_per_block=bytes_per_block, layers=frozenset(layers))
    return KVCacheStage(bytes_per_block=bytes_per_block)
