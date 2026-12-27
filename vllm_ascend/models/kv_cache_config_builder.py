# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend KV cache planning rules for vLLM's pluggable config builder.

vLLM plans the KV cache in ``vllm.v1.core.kv_cache_planning`` and resolves the
planner through ``Platform.get_kv_cache_config_builder_cls`` (see
``NPUPlatform.get_kv_cache_config_builder_cls``). The builder coordinates model and backend
policies with Core grouping, placement and pool accounting.
"""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
)

from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
from vllm_ascend.attention.kv_cache_interface import (
    get_shared_backing_layers,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    get_layerwise_offload_config,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)
from vllm_ascend.hisparse.layout import get_hisparse_layout
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.common.kv_cache import resolve_cache_model_cls
from vllm_ascend.models.kv_cache_features import (
    _DSparkKVCacheGroup,
    _annotate_dspark_groups,
    _apply_hisparse_ascendstore_admission,
    _attach_transfer_and_speculation_metadata,
    _finalize_pool_placement,
    _get_native_replicated_draft_pools,
    _get_shared_backing_groups,
)


class AscendKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Build Ascend cache layouts with vLLM's cross-worker planning flow.

    See resolve_cache_model_cls for the model grouping and placement contract.
    """

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheLayerConfig],
        *,
        resolve_dcp_interleave: bool = True,
    ) -> list[KVCacheGroup]:
        """Group layers, preferring the Ascend layout when one applies.

        Keep the native manager policy through grouping and PP projection.
        """
        shared_groups = _get_shared_backing_groups(vllm_config, kv_cache_spec)
        if shared_groups is not None:
            groups = shared_groups
        else:
            groups = self._get_native_groups(vllm_config, kv_cache_spec)
            speculative = getattr(vllm_config, "speculative_config", None)
            if speculative is not None and speculative.method == "dspark":
                groups = _annotate_dspark_groups(groups, kv_cache_spec)

        if resolve_dcp_interleave:
            adjust_dcp_kv_cache_interleave_size(vllm_config, groups)
        return groups

    def _get_native_groups(self, vllm_config, configs):
        if is_hisparse_enabled(vllm_config):
            layout = get_hisparse_layout(tuple(config.spec for config in configs.values()))
            hisparse_groups = layout.make_groups(vllm_config, configs, builder=self)
            return _apply_hisparse_ascendstore_admission(vllm_config, hisparse_groups)
        # Core dispatches SupportsKVCacheGrouping on the registered target model.
        return super().get_kv_cache_groups(vllm_config, configs)

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks) -> KVCacheConfig:
        host_pool_plan: AbstractContextManager[None] = nullcontext()
        hisparse_enabled = is_hisparse_enabled(vllm_config)
        model_cls = resolve_cache_model_cls(vllm_config)
        if hisparse_enabled:
            place = getattr(model_cls, "place_ascend_hisparse_cache", None)
            if place is not None:
                config = place(vllm_config, kv_cache_groups, num_blocks, super().get_kv_cache_config_from_groups)
                if config is not None:
                    # Model-owned HiSparse placement bypasses host pooling and layerwise reuse.
                    return _attach_transfer_and_speculation_metadata(vllm_config, config)
            from vllm_ascend.hisparse.host_pool import plan_shared_host_pool

            host_pool_plan = plan_shared_host_pool(vllm_config.kv_transfer_config)
        with host_pool_plan:
            if get_shared_backing_layers(kv_cache_groups):
                # Only materialize the target. The draft aliases its first BF16 descriptor.
                target, draft = kv_cache_groups
                config = super().get_kv_cache_config_from_groups(vllm_config, [target], num_blocks)
                config.kv_cache_groups = kv_cache_groups
                config.kv_cache_tensors.append(replace(config.kv_cache_tensors[0], layers=draft.layer_names))
                return _finalize_pool_placement(vllm_config, config)
            if hisparse_enabled:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
                return _finalize_pool_placement(vllm_config, config)
            # Re-evaluate the projected groups on every PP stage.
            place = getattr(model_cls, "get_ascend_kv_cache_config", None)
            config = place(vllm_config, kv_cache_groups, num_blocks) if place is not None else None
            if config is None and (pools := _get_native_replicated_draft_pools(kv_cache_groups)) is not None:
                config = self._place_native_replicated_draft_pools(vllm_config, kv_cache_groups, pools, num_blocks)
            if config is None:
                config = super().get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)
            return _finalize_pool_placement(vllm_config, config)

    def _place_native_replicated_draft_pools(self, vllm_config, groups, pools, num_blocks):
        build_pool = super().get_kv_cache_config_from_groups
        configs = [build_pool(vllm_config, pool, num_blocks) for pool in pools]
        assert all(config.num_blocks == num_blocks for config in configs)
        pool_sizes = [max(tensor.size for tensor in config.kv_cache_tensors) for config in configs]
        size = sum(pool_sizes)
        tensors: list[KVCacheTensor] = []
        offset = 0
        for config, pool_size in zip(configs, pool_sizes):
            tensors.extend(
                replace(tensor, size=size, offset=offset + tensor.offset) for tensor in config.kv_cache_tensors
            )
            offset += pool_size
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=groups,
            prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
        )

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
    ) -> int | None:
        """Return the device memory cost per global block ID."""
        extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
        if extra_config is not None and kv_cache_groups and get_cache_reuse_policy(vllm_config) is not None:
            probe = self.get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks=1)
            backing_bytes = get_layerwise_reuse_backing_bytes(probe)
            if backing_bytes is not None:
                return backing_bytes
        # The 310P runner allocates private buffers unless it can share uniform
        # Mamba slots. Standard MRv2 runners materialize Core's shared backing.
        if len(kv_cache_groups) > 1 and not get_current_hardware_profile().supports(
            HardwareCapability.STANDARD_WORKER_PATCHES
        ):
            from vllm_ascend._310p.kv_cache_sharing import get_310p_private_pool_bytes_per_block

            private_bytes = get_310p_private_pool_bytes_per_block(vllm_config, kv_cache_groups)
            if private_bytes is not None:
                return private_bytes
        # An adapter can account for allocations outside Core's shared pool.
        hooks = {
            hook
            for group in kv_cache_groups
            for spec in group.kv_cache_specs.values()
            if (hook := getattr(type(spec), "get_ascend_pool_bytes_per_block", None)) is not None
        }
        if len(hooks) > 1:
            raise ValueError("Conflicting KV cache pool accounting hooks.")
        if hooks:
            (account,) = hooks
            return account(vllm_config, kv_cache_groups)
        # Core probes one block for ordinary single-backing placements.
        return None
