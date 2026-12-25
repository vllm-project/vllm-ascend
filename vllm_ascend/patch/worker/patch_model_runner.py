# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import attn_utils as core_attn
from vllm.v1.worker.gpu import kv_connector
from vllm.v1.worker.gpu import model_runner as upstream
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp as _dispatch_cg_and_sync_dp

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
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


def _init_kv_cache(self, kv_cache_allocation_context=None, *, block_tables=None, attn_groups=None, allocate=None):
    """Use Core allocation for colocated execution and preserve connector-specific storage."""
    context = self.compilation_config.static_forward_context
    config = self.kv_cache_config
    if attn_groups is None:
        draft = getattr(getattr(self, "speculator", None), "attn_groups", [])
        attn_groups = (g for group in self.attn_groups + draft for g in group)
    groups = list(attn_groups)
    hisparse = self.vllm_config.attention_config.hisparse_config is not None
    sizes = self.kernel_block_sizes
    transfer = getattr(self.vllm_config, "kv_transfer_config", None) is not None
    plan = None
    if hisparse:
        # HiSparse indexers already provide kernel views.
        groups = [g for g in groups if not isinstance(g.kv_cache_spec, AscendSFAIndexerCacheSpec)]
    elif groups:
        layout = self.cache_config.get_resolved_kv_cache_layout()
        if transfer and cache_storage.select_kv_cache_layout(self.vllm_config, config, layout, groups) is None:
            allocation_context = kv_cache_allocation_context or nullcontext()
            with allocation_context:
                caches = cache_storage.allocate_split_kv_cache(
                    config, self.device, sizes, groups, core_attn.get_shared_kv_cache_layers(self.vllm_config)
                )
            core_attn.bind_kv_caches(caches, {}, config, self.vllm_config)
            bind_kv_cache_to_layers({k: v for k, v in caches.items() if k in context}, context)
            return caches

        plan = getattr(config, "qsa_layout", None)
        config = (
            plan.core_config(config, {} if transfer else context, sizes, layout)
            if plan
            else prepare_kv_cache_placement(config)
        )
        if transfer and allocate is None:
            allocate = partial(
                cache_storage._allocate_int8_cache_tensor,
                alignment=cache_storage.KV_CACHE_BUFFER_ALIGNMENT,
                device=self.device,
            )

    external = bool(groups) and not hisparse and transfer
    caches = core_attn.init_kv_cache(
        {} if external else context,
        config,
        self.device,
        None if plan else sizes,
        self.vllm_config,
        kv_cache_allocation_context=kv_cache_allocation_context,
        block_tables=getattr(self, "block_tables", None) if block_tables is None else block_tables,
        attn_groups=() if plan else groups,
        allocate=allocate,
    )
    if not external:
        return caches

    # Aliases share the same Tensor object, even when different layers overlap storage.
    components = {}
    for group, size in cache_storage._runtime_cache_groups(groups, sizes):
        backend, spec = plan or group.backend, group.kv_cache_spec
        view = getattr(backend, "get_kv_cache_view", None)
        if view is None and not (
            isinstance(spec, cache_storage.MambaSpec) or cache_storage._uses_upstream_cache_view(backend, spec)
        ):
            raise NotImplementedError(f"{backend.__name__} does not implement get_kv_cache_view.")
        for name in group.layer_names:
            page = caches.get(name)
            if page is None or id(page) in components:
                continue
            if view is not None:
                components[id(page)] = view(
                    spec, page, layout=layout, config=config, size=size, transfer=transfer, name=name
                )
    bound = {name: components.get(id(page), page) for name, page in caches.items()}
    core_attn.bind_kv_cache_to_layers({n: v for n, v in bound.items() if n in context}, context)
    caches.update(bound)
    return caches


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


def _init_runner_cache(forward_context, kv_cache_config, device, kernel_block_sizes, vllm_config, *args, **kwargs):
    runner = cache_storage.INITIALIZING_RUNNER.get()
    if runner is None or kv_cache_config is not runner.kv_cache_config:
        return core_attn.init_kv_cache(
            forward_context, kv_cache_config, device, kernel_block_sizes, vllm_config, *args, **kwargs
        )
    caches = _init_kv_cache(runner, *args, **kwargs)
    register = getattr(runner, "_register_sparse_kv_caches", None)
    if register is not None:
        register(caches)
    if (
        vllm_config.attention_config.hisparse_config is None
        and getattr(vllm_config, "kv_transfer_config", None) is None
    ):
        return caches
    if all(isinstance(cache, torch.Tensor) for cache in caches.values()):
        return caches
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
