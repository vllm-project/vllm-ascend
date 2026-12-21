# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Preserve metadata missing from the scheduler's KV cache config.

On v0.35.0 capture PP ownership before the scheduler copies one worker.
On main Mooncake reads the native stage plan, so only Ascend transfer and
speculation metadata need to be propagated.
"""

import functools
from collections.abc import Sequence
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core

from vllm_ascend.utils import vllm_version_is


def collect_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> dict[int, tuple[int, ...]]:
    """Return the PP stages that own each projected KV cache group.

    ``kv_cache_configs`` follows worker rank order. A cache group can be absent
    on a stage because the model has a global-only layer (for example, a PLE
    state or a draft-only cache), not only because the partition is invalid.
    Capture ownership while all worker projections are available, before
    the scheduler loses the per-stage layer information. A list may contain
    repeated complete model worlds (for example, external DP), but a partial
    PP cycle is rejected rather than wrapped onto the wrong stage.
    """
    pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1))
    if pp_size <= 1 or not kv_cache_configs:
        return {}
    stage_size = int(getattr(parallel_config, "tensor_parallel_size", 1)) * int(
        getattr(parallel_config, "prefill_context_parallel_size", 1)
    )
    cycle_size = pp_size * stage_size
    if stage_size <= 0 or len(kv_cache_configs) % cycle_size:
        return {}
    num_groups = len(kv_cache_configs[0].kv_cache_groups)
    if any(len(config.kv_cache_groups) != num_groups for config in kv_cache_configs):
        return {}
    owners: dict[int, list[int]] = {}
    for index, config in enumerate(kv_cache_configs):
        stage = (index // stage_size) % pp_size
        for group_id, group in enumerate(config.kv_cache_groups):
            if group.layer_names and stage not in owners.setdefault(group_id, []):
                owners[group_id].append(stage)
    return {group_id: tuple(stages) for group_id, stages in owners.items()}


def attach_group_owner_stages(
    kv_cache_configs: Sequence[Any],
    parallel_config: Any,
) -> None:
    """Attach the PP owner map to each v0.35.0 worker config."""
    owner_stages = collect_group_owner_stages(kv_cache_configs, parallel_config)
    for config in kv_cache_configs:
        config.pp_group_owner_stages = owner_stages


if vllm_version_is("0.35.0"):
    _OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs

    @functools.wraps(_OriginalGetKVCacheConfigs)
    def _get_kv_cache_configs(vllm_config: Any, *args: Any, **kwargs: Any):
        configs = _OriginalGetKVCacheConfigs(vllm_config, *args, **kwargs)
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        return configs

    _kv_cache_planning.get_kv_cache_configs = _get_kv_cache_configs
    _engine_core.get_kv_cache_configs = _get_kv_cache_configs
else:

    def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        from vllm.v1.core.kv_cache_planning import plan_kv_cache

        scheduler, workers = plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
        # Core builds a separate, tensor-free scheduler config.
        worker = workers[0]
        for field in worker.scheduler_metadata_fields:
            setattr(scheduler, field, getattr(worker, field))
        # Reuse is planned per stage. PP0 can own only independent layers
        # while a later stage needs the pool to restore its shared buffers.
        if len(workers) > 1 and "kv_transfer_config" in worker.scheduler_metadata_fields:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
                get_layerwise_offload_config,
            )
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
                get_layerwise_reuse_backing_bytes,
            )

            # The planner sets this marker for both GVA and block-key stores.
            if get_layerwise_offload_config(worker.kv_transfer_config) is not None:
                for stage in workers:
                    if get_layerwise_reuse_backing_bytes(stage) is not None:
                        scheduler.kv_transfer_config = stage.kv_transfer_config
                        break
        return scheduler, workers

    _engine_core.plan_kv_cache = _plan_kv_cache
