# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Flash pooled KPool and recurrent cache placement for Core HiSparse."""

from dataclasses import replace

import torch
from vllm.logger import logger
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheTensor,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_interface import is_pooled_hisparse_indexer
from vllm_ascend.models.glm5next.cache_config import _group_glm5_next_mamba_layer_names

_MAX_KDA_LAYERS_PER_GROUP = 6
_INDEXER_ADDRESS_LIMIT = 1 << 32


def group_pooled_hisparse(
    configs: dict[str, KVCacheLayerConfig], groups: list[KVCacheGroup], indexer_block_size: int
) -> list[KVCacheGroup]:
    """Keep native KPool pages and split KDA groups to bound the slab pitch."""
    (indexer,) = (group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER)
    indexer_layers = {
        name: replace(configs[name], spec=configs[name].spec.copy_with_new_block_size(indexer_block_size))
        for name in indexer.layer_names
    }
    if not all(is_pooled_hisparse_indexer(layer.spec) for layer in indexer_layers.values()):
        raise ValueError("Compact HiSparse KPool requires pooled indexer specs on every indexer layer.")
    pooled_indexer = KVCacheGroup.from_layers(
        indexer_layers, role=indexer.role, enable_kv_transfer=indexer.enable_kv_transfer
    )
    target_specs = {name: layer.spec for name, layer in configs.items() if not layer.is_draft}
    kda_specs = {name: spec for name, spec in target_specs.items() if isinstance(spec, MambaSpec)}
    groups = [pooled_indexer if group is indexer else group for group in groups]
    if not kda_specs:
        return groups

    kda_groups = []
    for run in _group_glm5_next_mamba_layer_names(target_specs, kda_specs):
        for start in range(0, len(run), _MAX_KDA_LAYERS_PER_GROUP):
            names = run[start : start + _MAX_KDA_LAYERS_PER_GROUP]
            kda_groups.append(KVCacheGroup.from_layers({name: configs[name] for name in names}))
    return [group for group in groups if not kda_specs.keys() & group.kv_cache_specs.keys()] + kda_groups


def compact_kpool_pages(groups: list[KVCacheGroup]) -> dict[str, int]:
    """Return packed FP8 K and FP32 scale bytes per layer and global block."""
    return {
        name: spec.real_page_size_bytes
        for group in groups
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
        for name, spec in group.kv_cache_specs.items()
        if is_pooled_hisparse_indexer(spec)
        and spec.dtype == torch.float8_e4m3fn
        and spec.scale_dim == 1
        and spec.scale_dtype == torch.float32
    }


def place_compact_kpool(config: KVCacheConfig, pages: dict[str, int]) -> None:
    """Place K and scales in block-outer bundles within 32-bit CANN offsets."""
    (slab_size,) = {tensor.size for tensor in config.kv_cache_tensors if not tensor.host_resident}
    num_blocks = config.num_blocks
    backing_size = slab_size + num_blocks * sum(pages.values())
    tensors = [
        tensor if tensor.host_resident else replace(tensor, size=backing_size)
        for tensor in config.kv_cache_tensors
        if tensor.host_resident or not pages.keys() & set(tensor.layers)
    ]
    (page_size,) = set(pages.values())
    layers_per_bundle = _INDEXER_ADDRESS_LIMIT // (max(1, num_blocks) * page_size)
    if not layers_per_bundle:
        raise ValueError("A HiSparse KPool layer exceeds the 4 GiB indexer address range.")
    offset = slab_size
    layers = list(pages)
    for start in range(0, len(layers), layers_per_bundle):
        bundle = layers[start : start + layers_per_bundle]
        block_stride = page_size * len(bundle)
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=bundle,
                layer_stride=page_size,
                block_stride=block_stride,
                offset=offset,
            )
        )
        offset += num_blocks * block_stride
    config.kv_cache_tensors = tensors
    logger.info_once(
        "HiSparse block-outer KPool: %d layers, %d blocks; shared %.2f GiB, KPool %.2f GiB",
        len(layers),
        num_blocks,
        slab_size / 2**30,
        (backing_size - slab_size) / 2**30,
        scope="process",
    )
