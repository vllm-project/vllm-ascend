# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Preserve metadata missing from the scheduler's KV cache config.

On v0.35.0 capture PP ownership before the scheduler copies one worker.
On main Mooncake reads the native stage plan, so only Ascend transfer and
speculation metadata need to be propagated.
"""

import functools
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import vllm.v1.core.kv_cache_planning as _kv_cache_planning
import vllm.v1.engine.core as _engine_core
from vllm.logger import logger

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


def uses_ascend_store_connector(vllm_config: Any) -> bool:
    """Whether AscendStoreConnector is among the configured KV connectors.

    Mirrors ``patch_mamba_config._using_kv_store`` but without importing that
    module, so this entry point stays usable from the engine process before
    the platform patches are registered.
    """
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return False
    if kv_transfer_config.kv_connector == "AscendStoreConnector":
        return True
    if kv_transfer_config.kv_connector != "MultiConnector":
        return False
    extra_config = kv_transfer_config.kv_connector_extra_config
    connectors = extra_config.get("connectors") if extra_config else None
    return bool(connectors) and any(c.get("kv_connector") == "AscendStoreConnector" for c in connectors)


def enable_store_mamba_prefix_caching(vllm_config: Any, kv_cache_configs: Sequence[Any]) -> None:
    """Align Mamba groups for AscendStore when HBM prefix caching is off.

    AscendStore needs aligned Mamba checkpoints for external prefix reuse even
    when HBM reuse is disabled, and downstream code reads only the group-level
    Mamba params:

    * ``kv_cache_utils.resolve_kv_cache_block_sizes`` would otherwise fall back
      to the scheduler LCM granularity, breaking the per-group
      ``block_size % hash_block_size == 0`` contract;
    * ``ascend_store.pool_scheduler._infer_mamba_groups`` rejects Mamba groups
      without the aligned mode.

    The information is lost before it reaches the group: the Ascend group view
    rebuilds ``manager_config`` from the layer spec via
    ``kv_cache_compat.legacy_manager_config``, and a native ``MambaSpec`` has
    no ``mamba_cache_mode``, so the rebuild yields the default
    ``enable_prefix_caching=False`` no matter what any worker or upstream
    ``MambaBase.get_kv_cache_config`` produced. Patching here, after
    ``get_kv_cache_configs`` has projected the configs for the scheduler and
    every worker, is the single last station that covers all of them.

    Only the flag is flipped; the aligned ``mamba_block_size`` already rides on
    the spec. ``ManagerConfig`` / ``MambaManager.Params`` are frozen, so the
    params are rebuilt with ``dataclasses.replace`` and the group is re-created
    instead of mutated, which keeps the affected config the only new object.
    """
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or cache_config.enable_prefix_caching:
        return
    if not uses_ascend_store_connector(vllm_config):
        return

    from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs

    def _is_mamba_group(group: Any) -> bool:
        spec = group.kv_cache_specs[next(iter(group.kv_cache_specs))]
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        return isinstance(spec, MambaSpec)

    patched: list[tuple[int, int]] = []
    # The list holds the scheduler config plus one config per worker; the
    # scheduler drives block sizing and the workers allocate, so every entry
    # must agree.
    for config_index, config in enumerate(kv_cache_configs):
        groups = list(getattr(config, "kv_cache_groups", ()) or ())
        if not groups:
            continue
        changed = False
        for group_index, group in enumerate(groups):
            manager_config = group.manager_config
            params = manager_config.params
            if (
                not _is_mamba_group(group)
                or not isinstance(params, MambaManager.Params)
                or params.enable_prefix_caching
            ):
                continue
            groups[group_index] = replace(
                group,
                manager_config=replace(
                    manager_config,
                    params=replace(params, enable_prefix_caching=True),
                ),
            )
            patched.append((config_index, group_index))
            changed = True
        if changed:
            config.kv_cache_groups = groups
    if patched:
        logger.debug(
            "AscendStoreConnector active: enabled prefix-caching Mamba params for (config, group) %s.",
            patched,
        )


if vllm_version_is("0.35.0"):
    _OriginalGetKVCacheConfigs = _kv_cache_planning.get_kv_cache_configs

    @functools.wraps(_OriginalGetKVCacheConfigs)
    def _get_kv_cache_configs(vllm_config: Any, *args: Any, **kwargs: Any):
        configs = _OriginalGetKVCacheConfigs(vllm_config, *args, **kwargs)
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        enable_store_mamba_prefix_caching(vllm_config, configs)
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
        return scheduler, workers

    _engine_core.plan_kv_cache = _plan_kv_cache
