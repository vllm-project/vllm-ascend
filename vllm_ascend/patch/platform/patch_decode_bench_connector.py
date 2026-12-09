# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-scoped synthetic history for the spec-owned DecodeBench API.

Synthetic KV is a performance-testing facility, not model accuracy evidence
or a correctness check for real prefill/decode transfers.
"""

from functools import wraps

import torch
from vllm.distributed.kv_transfer.kv_connector.v1 import decode_bench_connector as upstream
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core.kv_cache_manager import KVCacheManager


def _uses_decode_bench_history(transfer) -> bool:
    if transfer is None:
        return False
    if transfer.kv_connector == "DecodeBenchConnector":
        return True
    return transfer.kv_connector == "MultiConnector" and any(
        child.get("kv_connector") == "DecodeBenchConnector"
        for child in transfer.kv_connector_extra_config.get("connectors", [])
    )


def _physical_rows(cache: torch.Tensor, logical_blocks: int, block_ids: list[int]):
    if logical_blocks <= 0 or cache.shape[0] % logical_blocks:
        raise ValueError("DecodeBench cache rows must be divisible by the logical block count")
    ratio = cache.shape[0] // logical_blocks
    return [
        (block_id * ratio, (block_id + 1) * ratio)
        for block_id in dict.fromkeys(block_ids)
        if 0 < block_id < logical_blocks
    ]


class AscendDecodeBenchConnectorWorker(upstream.DecodeBenchConnectorWorker):
    def __init__(self, vllm_config, kv_cache_config):
        super().__init__(vllm_config, kv_cache_config)
        self._logical_blocks_by_layer = {
            name: kv_cache_config.num_blocks_of(descriptor)
            for descriptor in kv_cache_config.kv_cache_tensors
            for name in descriptor.layers
        }

    def _fill_blocks(self, group_idx: int, block_ids: list[int], num_tokens: int):
        if not block_ids:
            return
        assert self.kv_caches is not None
        mean, std = (0.0, 0.0) if group_idx in self._zero_fill_group_ids else (self.fill_mean, self.fill_std)
        for name in self.group_to_layers.get(group_idx, []):
            cache = self.kv_caches.get(name)
            if isinstance(cache, torch.Tensor):
                logical = self._logical_blocks_by_layer.get(name, cache.shape[0])
                ids = [row for begin, end in _physical_rows(cache, logical, block_ids) for row in range(begin, end)]
                dtype = self._fp8_dtypes.get(name, cache.dtype)
                self._fill_block_tensor(cache, ids, mean, std, dtype)
            elif isinstance(cache, (list, tuple)) and all(isinstance(tensor, torch.Tensor) for tensor in cache):
                for tensor in cache:
                    if not tensor.numel():
                        continue
                    logical = self._logical_blocks_by_layer.get(name, tensor.shape[0])
                    # Host slices avoid staging an entire strided state pool.
                    for begin, end in _physical_rows(tensor, logical, block_ids):
                        self._fill_tensor(tensor[begin:end], mean, std, tensor.dtype)
            else:
                upstream.logger.warning_once("DecodeBench: skipping unsupported cache binding for layer %s", name)

    def _fill_block_tensor(self, kv_cache, block_ids, fill_mean, fill_std, fill_dtype):
        # Byte stores preserve FP8 encoding and avoid unsupported NPU IndexPut.
        if kv_cache.element_size() == 1 and kv_cache.dtype.is_floating_point:
            kv_cache = kv_cache.view(torch.uint8)
        return super()._fill_block_tensor(kv_cache, block_ids, fill_mean, fill_std, fill_dtype)


def _hybrid_connector_lookup(self, request, max_cache_hit_length=None):
    if not self.prefix_cache_lookup_enabled(request):
        return self.empty_kv_cache_blocks, 0, 0, False
    coordinator = self.coordinator
    limit = request.get_max_cache_hit_length(max_cache_hit_length)
    computed, hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, limit)
    local = limit
    restore_groups = {}
    window = 0
    for group_id, (group, hit) in enumerate(zip(self.kv_cache_config.kv_cache_groups, hits, strict=True)):
        if not group.kv_cache_spec.prefix_cacheable:
            continue
        specs = tuple(kvi.iter_layer_specs(group.kv_cache_spec))
        recurrent = any(isinstance(spec, kvi.MambaSpec) for spec in specs)
        sliding = all(isinstance(spec, kvi.SlidingWindowSpec) for spec in specs)
        if recurrent or sliding:
            restore_groups[group_id] = sliding
            if sliding:
                window = max(window, *(spec.sliding_window + spec.extra_retained_tokens for spec in specs))
        else:
            local = min(local, hit)
    # Leave the entire missing SWA window in the synthetic external suffix.
    local = min(local, max(0, limit - window))
    local -= local % coordinator.scheduler_block_size
    groups = list(computed)
    diverged = False
    for group_id, sliding in restore_groups.items():
        if hits[group_id] == local:
            continue
        groups[group_id] = []
        if sliding:
            manager = coordinator.single_type_managers[group_id]
            # Upstream truncation permits short lists only for Mamba. Retain
            # the skipped SWA prefix as null rows, without reusing stale pages.
            groups[group_id] = [manager.block_pool.null_block] * (local // manager.block_size)
        diverged = True
    blocks = self.truncate_computed_blocks(self.create_kv_cache_blocks(tuple(groups)), local)
    return blocks, local, 0, diverged


def _uses_spec_owned_cache_api() -> bool:
    return (
        hasattr(kvi.KVCacheConfig, "num_blocks_of")
        and hasattr(KVCacheManager, "get_computed_blocks_for_connector")
        and "kv_cache_spec" in getattr(getattr(kvi, "KVCacheGroupSpec", None), "__dataclass_fields__", {})
    )


def _install_connector_patch() -> None:
    # Native per-layer managers have different ownership and lifetime rules.
    if not _uses_spec_owned_cache_api():
        return
    if upstream.DecodeBenchConnectorWorker is AscendDecodeBenchConnectorWorker:
        return
    upstream.DecodeBenchConnectorWorker = AscendDecodeBenchConnectorWorker
    upstream.DecodeBenchConnector.supports_divergent_local_hybrid_hits = property(lambda self: True)
    original = KVCacheManager.get_computed_blocks_for_connector

    @wraps(original)
    def lookup(self, request, max_cache_hit_length=None):
        if (
            not _uses_decode_bench_history(getattr(self.kv_cache_config, "kv_transfer_config", None))
            or not self.kv_cache_config.has_mamba_layers
            or getattr(self.coordinator, "full_attention_group_id", None) is None
        ):
            return original(self, request, max_cache_hit_length)
        return _hybrid_connector_lookup(self, request, max_cache_hit_length)

    KVCacheManager.get_computed_blocks_for_connector = lookup


_install_connector_patch()
