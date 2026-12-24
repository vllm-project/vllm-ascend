# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import attn_utils as core_attn
from vllm.v1.worker.gpu import kv_connector
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp as _dispatch_cg_and_sync_dp

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.utils import pad_num_tokens
from vllm_ascend.worker.kv_cache_placement import prepare_kv_cache_placement
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace
from vllm_ascend.worker.v2 import kv_cache as cache_storage


# TODO: Remove once upstream GPUModelRunner dispatches sharded PCP decode with
# rank-local request counts.
def dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
    vllm_config = getattr(cudagraph_manager, "vllm_config", None)
    parallel_config = vllm_config.parallel_config if vllm_config is not None else None
    if uniform_token_count and parallel_config is not None and parallel_config.pcp_shard_decode_requests:
        # num_tokens is already the largest rank-local count, and each sharded
        # decode request stays whole on one rank.
        num_reqs = num_tokens // uniform_token_count
    if (
        vllm_config is not None
        and parallel_config.prefill_context_parallel_size == 1
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    ):
        num_tokens = pad_num_tokens(
            num_tokens,
            vllm_config,
            get_ascend_config().enable_shared_expert_dp,
        )
    return _dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)


def _init_kv_cache(self, allocation_context):
    """Use Core initialization whenever the planner describes a single backing."""
    context = self.compilation_config.static_forward_context
    config = self.kv_cache_config
    groups = [group for group_list in self.attn_groups for group in group_list]
    allocate = None
    if self.vllm_config.attention_config.hisparse_config is not None:
        # HiSparse prepares Indexer tuples itself. Only map the remaining tensor views.
        groups.extend(group for group_list in getattr(self.speculator, "attn_groups", []) for group in group_list)
        groups = [g for g in groups if not isinstance(g.kv_cache_spec, AscendSFAIndexerCacheSpec)]
    elif groups:
        # Core includes draft owners even when the speculator builds their metadata.
        layout = self.cache_config.get_resolved_kv_cache_layout()
        if not cache_storage._can_use_unified_kv_cache(self.vllm_config, config, layout, groups):
            allocation_scope = allocation_context if allocation_context is not None else nullcontext()
            with allocation_scope:
                caches = cache_storage.allocate_split_kv_cache(
                    config,
                    self.device,
                    self.kernel_block_sizes,
                    groups,
                    core_attn.get_shared_kv_cache_layers(self.vllm_config),
                )
            # Split views already use kernel blocks. Core resolves aliases and binds local layers.
            return core_attn.bind_kv_caches(caches, context, config, self.vllm_config)
        config = prepare_kv_cache_placement(config)

        if getattr(self.vllm_config, "kv_transfer_config", None) is not None:

            def allocate_buffer(size):
                return cache_storage._allocate_int8_cache_tensor(
                    size, cache_storage.KV_CACHE_BUFFER_ALIGNMENT, self.device
                )

            allocate = allocate_buffer

    return core_attn.init_kv_cache(
        context,
        config,
        self.device,
        self.kernel_block_sizes,
        self.vllm_config,
        kv_cache_allocation_context=allocation_context,
        block_tables=self.block_tables,
        attn_groups=groups,
        allocate=allocate,
    )


@dataclass
class _RunnerCache:
    """Core enumerates device tensors for block copy, connectors need original layer views."""

    by_layer: dict[str, Any]

    def values(self):
        for cache in self.by_layer.values():
            if isinstance(cache, (tuple, list)):
                yield from (tensor for tensor in cache if tensor is not None)
            elif cache is not None:
                yield cache


def _init_runner_cache(forward_context, kv_cache_config, *args, **kwargs):
    runner = cache_storage.INITIALIZING_RUNNER.get()
    if runner is None or kv_cache_config is not runner.kv_cache_config:
        return core_attn.init_kv_cache(forward_context, kv_cache_config, *args, **kwargs)
    caches = _init_kv_cache(runner, kwargs.get("kv_cache_allocation_context"))
    register = getattr(runner, "_register_sparse_kv_caches", None)
    if register is not None:
        register(caches)
    return _RunnerCache(caches)


def _get_kv_connector(*args, **kwargs):
    # Core saves the same object before registration. Preserve the layer mapping
    # and pool spans regardless of the connector signature in this vLLM version.
    runner = cache_storage.INITIALIZING_RUNNER.get()
    cache = getattr(runner, "kv_caches_by_layer", None)
    if isinstance(cache, _RunnerCache):
        runner.kv_caches_by_layer = cache.by_layer
        args = tuple(cache.by_layer if arg is cache else arg for arg in args)
        if kwargs.get("kv_caches_dict") is cache:
            kwargs["kv_caches_dict"] = cache.by_layer
    return kv_connector.get_kv_connector(*args, **kwargs)


upstream.init_kv_cache = _init_runner_cache
upstream.get_kv_connector = _get_kv_connector
upstream.copy_kv_cache_blocks_inplace = copy_kv_cache_blocks_inplace

upstream.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
