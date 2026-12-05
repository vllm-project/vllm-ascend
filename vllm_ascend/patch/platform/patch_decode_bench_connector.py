# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend-only DecodeBench ownership and hybrid prefix recovery for vLLM 0.34.

Synthetic history is confined to allocated request pages. This bridge is
benchmark-only and does not establish model accuracy or real PD correctness.
"""

from __future__ import annotations

from functools import wraps

import torch
from vllm.distributed.kv_transfer.kv_connector.v1 import decode_bench_connector as upstream
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.kv_cache_interface import CircularBufferSpec, MambaSpec, SlidingWindowSpec, iter_layer_specs
from vllm.v1.request import Request

from vllm_ascend.core.hybrid_cache_recovery import resolve_hybrid_cache_prefix, uses_decode_bench_history
from vllm_ascend.core.independent_block_pools import IndependentKVCacheConfig


class AscendDecodeBenchConnectorScheduler(upstream.DecodeBenchConnectorScheduler):
    def __init__(self, vllm_config, kv_cache_config):
        super().__init__(vllm_config, kv_cache_config)
        self.kv_cache_groups = kv_cache_config.kv_cache_groups
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        self.group_block_sizes = tuple(
            group.kv_cache_spec.block_size * (dcp if group.kv_cache_spec.dcp_sharded else 1)
            for group in self.kv_cache_groups
        )

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int):
        """Called after blocks are allocated. Store the block IDs so we can
        fill them with dummy values.

        Supports both single- and multi-group KV cache configurations.
        """
        req_id = request.request_id

        if num_external_tokens == 0:
            return

        total_computed_tokens = request.num_tokens - 1
        num_local_computed_tokens = total_computed_tokens - num_external_tokens
        block_ids_per_group_list: list[list[int]] = []
        for group_idx, (
            group,
            group_blocks,
            group_block_size,
        ) in enumerate(
            zip(
                self.kv_cache_groups,
                blocks.blocks,
                self.group_block_sizes,
                strict=True,
            )
        ):
            if group_idx in self._startup_fill_group_ids or group_idx in self._non_transfer_group_ids:
                block_ids_per_group_list.append([])
                continue
            is_circular_buffer = all(
                isinstance(spec, CircularBufferSpec) for spec in iter_layer_specs(group.kv_cache_spec)
            )
            if not is_circular_buffer:
                num_computed_blocks = cdiv(total_computed_tokens, group_block_size)
                external_block_start = num_local_computed_tokens // group_block_size
                assert 0 <= external_block_start <= num_computed_blocks <= len(group_blocks), (
                    "DecodeBenchConnector block range exceeds allocated blocks: "
                    f"request={req_id}, group={group_idx}, "
                    f"range=[{external_block_start}, {num_computed_blocks}), "
                    f"allocated={len(group_blocks)}"
                )
                selected_blocks = group_blocks[external_block_start:num_computed_blocks]
            else:
                selected_blocks = group_blocks

            block_ids = [block.block_id for block in selected_blocks if not block.is_null]
            if not block_ids:
                logger.warning(
                    "DecodeBenchConnector: No blocks selected for KV cache group "
                    "%d with %d external tokens for request %s",
                    group_idx,
                    num_external_tokens,
                    req_id,
                )
            block_ids_per_group_list.append(block_ids)
        block_ids_per_group = tuple(block_ids_per_group_list)
        self._filled_requests.add(req_id)
        if self.startup_fill and not any(block_ids_per_group):
            return

        # Store the blocks to fill for all group. _pending_fills doesn't need cleanup
        # as it's cleared after build_connector_meta
        self._pending_fills[req_id] = (
            block_ids_per_group,
            num_external_tokens,
        )

        block_counts = tuple(len(group) for group in block_ids_per_group)
        logger.debug(
            "DecodeBenchConnector: Selected %d total blocks across %d KV cache "
            "groups for request %s (per-group counts: %s)",
            sum(block_counts),
            len(blocks.blocks),
            req_id,
            ", ".join(map(str, block_counts)),
        )


class AscendDecodeBenchConnectorWorker(upstream.DecodeBenchConnectorWorker):
    def __init__(self, vllm_config, kv_cache_config):
        super().__init__(vllm_config, kv_cache_config)
        self._logical_blocks_by_layer = {
            name: kv_cache_config.num_blocks_of(descriptor)
            for descriptor in kv_cache_config.kv_cache_tensors
            for name in descriptor.layers
        }

    def _fill_blocks(self, group_idx: int, block_ids: list[int], num_tokens: int):
        """Fill specified blocks with dummy values for a specific KV cache group.

        Args:
            group_idx: The KV cache group index to fill
            block_ids: List of block IDs to fill in this group
            num_tokens: Total number of tokens to fill across these blocks

        """
        if not block_ids:
            return

        assert self.kv_caches is not None

        # Circular buffers may pack non-floating metadata alongside their
        # floating-point state, so arbitrary fill values are not representation-safe.
        fill_mean, fill_std = (0.0, 0.0) if group_idx in self._zero_fill_group_ids else (self.fill_mean, self.fill_std)

        # Get the layers that belong to this group
        layer_names = self.group_to_layers.get(group_idx, [])

        # Fill only the layers in this group
        for layer_name in layer_names:
            if layer_name not in self.kv_caches:
                logger.warning("DecodeBenchConnector: Layer %s not found in KV caches", layer_name)
                continue

            kv_cache = self.kv_caches[layer_name]

            # Tensor and tuple/list bindings are all block-indexed. Filling a
            # whole state pool would overwrite concurrent requests and create
            # pool-sized temporaries for non-contiguous Ascend views.
            if isinstance(kv_cache, torch.Tensor):
                fill_dtype = self._fp8_dtypes.get(layer_name, kv_cache.dtype)
                logical_blocks = self._logical_blocks_by_layer.get(layer_name, kv_cache.shape[0])
                assert kv_cache.shape[0] % logical_blocks == 0
                ratio = kv_cache.shape[0] // logical_blocks
                physical_ids = [
                    physical_id
                    for block_id in block_ids
                    if 0 < block_id < logical_blocks
                    for physical_id in range(block_id * ratio, (block_id + 1) * ratio)
                ]
                self._fill_block_tensor(kv_cache, physical_ids, fill_mean, fill_std, fill_dtype)
            elif isinstance(kv_cache, (list, tuple)) and all(isinstance(t, torch.Tensor) for t in kv_cache):
                for state_tensor in kv_cache:
                    if not state_tensor.numel():
                        continue
                    logical_blocks = self._logical_blocks_by_layer.get(layer_name, state_tensor.shape[0])
                    assert state_tensor.shape[0] % logical_blocks == 0
                    ratio = state_tensor.shape[0] // logical_blocks
                    # Select on the host so a strided IndexPut need not stage
                    # a contiguous copy of the complete physical state pool.
                    for block_id in dict.fromkeys(block_ids):
                        if 0 < block_id < logical_blocks:
                            self._fill_tensor(
                                state_tensor[block_id * ratio : (block_id + 1) * ratio],
                                fill_mean,
                                fill_std,
                                state_tensor.dtype,
                            )
            else:
                logger.warning_once(
                    "DecodeBenchConnector: skipping fill for layer %s whose KV "
                    "cache is %s, not a tensor or a list/tuple of tensors.",
                    layer_name,
                    type(kv_cache).__name__,
                )
                continue

        logger.debug(
            "DecodeBenchConnector: Filled %d blocks in group %d with %s values (mean=%.3f, std=%.3f)",
            len(block_ids),
            group_idx,
            "random" if fill_std > 0 else "constant",
            fill_mean,
            fill_std,
        )

    def _fill_block_tensor(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int],
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ):
        """Fill the requested block rows of a block-indexed KV cache tensor.

        Args:
            kv_cache: A KV cache tensor whose first dim is num_blocks.
            block_ids: Block IDs to fill. IDs that are out of range for this
                tensor's first dim are ignored.
            fill_mean: Mean value for the fill.
            fill_std: Standard deviation for the fill.
            fill_dtype: Dtype the values are encoded as, e.g. the fp8 dtype
                of a uint8 fp8 cache.

        """
        # Convert block_ids to tensor on device
        block_ids_tensor = torch.tensor(block_ids, dtype=torch.long, device=kv_cache.device)

        # Filter invalid block IDs
        valid_mask = block_ids_tensor < kv_cache.shape[0]
        valid_block_ids = block_ids_tensor[valid_mask]

        if len(valid_block_ids) == 0:
            return

        fill_values = self._make_fill_values(
            (len(valid_block_ids),) + kv_cache.shape[1:],
            kv_cache.device,
            fill_dtype,
            fill_mean,
            fill_std,
        )

        # FP8 IndexPut is unavailable on NPU; byte views preserve the encoding.
        target = kv_cache
        values = fill_values.view(kv_cache.dtype)
        if target.device.type == "npu" and target.element_size() == 1 and target.dtype.is_floating_point:
            target = target.view(torch.uint8)
            values = values.view(torch.uint8)
        target[valid_block_ids] = values

    def _fill_tensor(
        self,
        kv_cache: torch.Tensor,
        fill_mean: float,
        fill_std: float,
        fill_dtype: torch.dtype,
    ):
        """Fill an entire tensor in place with dummy values.

        Used for startup fills, and for hybrid / linear-attention layers (e.g.
        Mamba, Kimi Delta Attention) whose per-layer state tensors are filled
        in their entirety with the same constant or random values used for
        block fills, rather than selected block rows.

        Args:
            kv_cache: A tensor to fill in its entirety.
            fill_mean: Mean value for the fill.
            fill_std: Standard deviation for the fill.
            fill_dtype: Dtype the values are encoded as, e.g. the fp8 dtype
                of a uint8 fp8 cache.

        """
        view = kv_cache.view(fill_dtype)
        if fill_std == 0 or not fill_dtype.is_floating_point:
            view.fill_(self._make_fill_values((), torch.device("cpu"), fill_dtype, fill_mean, fill_std))
            return
        # Sample in chunks to bound the temporary memory.
        rows = max(1, (1 << 24) // max(1, view[0].numel()))
        for chunk in view.split(rows):
            chunk.copy_(self._make_fill_values(chunk.shape, chunk.device, fill_dtype, fill_mean, fill_std))


def _hybrid_connector_lookup(self, request, max_cache_hit_length=None):
    coordinator = self.coordinator
    if not self.prefix_cache_lookup_enabled(request):
        return self.empty_kv_cache_blocks, 0, 0, False
    max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
    computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, max_cache_hit_length)
    transfer = getattr(self.kv_cache_config, "kv_transfer_config", None)
    synthetic_history = uses_decode_bench_history(transfer)
    required_hits = []
    restore_groups = {}
    max_window = 0
    for group_id, (group, hit) in enumerate(zip(self.kv_cache_config.kv_cache_groups, per_group_hits, strict=True)):
        spec = group.kv_cache_spec
        if not spec.prefix_cacheable:
            continue
        specs = tuple(iter_layer_specs(spec))
        recurrent = any(isinstance(layer, MambaSpec) for layer in specs)
        sliding = synthetic_history and all(isinstance(layer, SlidingWindowSpec) for layer in specs)
        if recurrent or sliding:
            restore_groups[group_id] = hit
            if sliding:
                max_window = max(
                    max_window,
                    *(layer.sliding_window + layer.extra_retained_tokens for layer in specs),
                )
        else:
            required_hits.append(hit)
    num_local, stale_groups = resolve_hybrid_cache_prefix(
        required_hits,
        restore_groups,
        alignment=coordinator.scheduler_block_size,
        max_cache_hit_length=max_cache_hit_length,
        external_window=max_window,
    )
    computed = list(computed)
    for group_id in stale_groups:
        computed[group_id] = []
    hit_diverged = bool(stale_groups)
    blocks = self.truncate_computed_blocks(self.create_kv_cache_blocks(tuple(computed)), num_local)
    return blocks, num_local, 0, hit_diverged


def _install_connector_patch() -> None:
    upstream.DecodeBenchConnectorScheduler = AscendDecodeBenchConnectorScheduler
    upstream.DecodeBenchConnectorWorker = AscendDecodeBenchConnectorWorker
    upstream.DecodeBenchConnector.supports_divergent_local_hybrid_hits = property(lambda self: True)
    original = KVCacheManager.get_computed_blocks_for_connector

    @wraps(original)
    def lookup(self, request, max_cache_hit_length=None):
        if (
            not isinstance(self.kv_cache_config, IndependentKVCacheConfig)
            or not self.kv_cache_config.has_mamba_layers
            or self.coordinator.full_attention_group_id is None
            or not uses_decode_bench_history(getattr(self.kv_cache_config, "kv_transfer_config", None))
        ):
            return original(self, request, max_cache_hit_length)
        return _hybrid_connector_lookup(self, request, max_cache_hit_length)

    KVCacheManager.get_computed_blocks_for_connector = lookup


_install_connector_patch()
