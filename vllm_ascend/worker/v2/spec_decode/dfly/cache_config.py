# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DFly mirror block cost, without a worker hook."""

import torch
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.models.hy_v4_flash.dfly_attention import ATTENTION_BATCH_CHUNK


def uses_c8_mirror(config):
    """Return whether this deployment can own a local packed C8 mirror."""
    speculative = config.speculative_config
    if (
        speculative is None
        or speculative.method != "dfly"
        or config.kv_transfer_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8"
        or not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    ):
        return False
    layout = config.cache_config.get_resolved_kv_cache_layout()
    return layout.is_layer_compact and layout.is_block_compact and KVPPConfig.from_vllm_config(config).size == 1


def mirror_specs(config, specs):
    """Select the packed target layers referenced by the draft."""
    speculative = config.speculative_config
    layers = set(speculative.draft_model_config.hf_text_config.target_kv_layers)
    return {
        name: spec
        for name, spec in specs.items()
        if getattr(spec, "cache_dtype_str", None) == "hy4_packed"
        and any(f".layers.{layer}." in f".{name}." for layer in layers)
    }


class DFlyKVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Keep Core's admission/override rules and declare extra device backings."""

    def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        if not uses_c8_mirror(vllm_config):
            return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        specs = {name: spec for group in kv_cache_groups for name, spec in get_group_layer_layouts(group).items()}
        mirrors = mirror_specs(vllm_config, specs)
        if not mirrors:
            return super()._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
        # Both supported vLLM lanes expose this helper. Import it directly;
        # an API regression must fail rather than silently disable direct reads.
        target_bytes = _pool_bytes_per_block_from_builder(AscendKVCacheConfigBuilder(), vllm_config, kv_cache_groups)
        return target_bytes + sum(spec.block_size * C8_ROW_BYTES for spec in mirrors.values())


def prepare_scratch_storage(config, sources, device):
    """Expose fixed scratch bytes to normal load/profile memory accounting.

    Core's builder models bytes_per_block * num_blocks, not a fixed intercept.
    Allocate only that fixed workspace while the draft loads. The native target
    allocator clears dfly_c8_cache before replacing it with its combined
    [target mirror | scratch] allocation, so these bytes are never double-owned.
    Per-block mirror bytes are accounted by DFlyKVCacheConfigBuilder instead.
    Explicit KV budgets retain Core semantics: fixed workspaces are model memory,
    while the KV budget covers target pages and their per-block mirrors.
    """
    if not uses_c8_mirror(config):
        return
    sources = {source.layer_name: source for source in sources}
    specs = {
        name: layer_config.spec
        for name, source in sources.items()
        if (layer_config := source.get_kv_cache_config(config)) is not None
    }
    mirrors = mirror_specs(config, specs)
    width = config.speculative_config.num_speculative_tokens + 1
    pages = min(
        ATTENTION_BATCH_CHUNK,
        config.scheduler_config.max_num_seqs,
        config.scheduler_config.max_num_batched_tokens // width,
    )
    for name, source in sources.items():
        if name not in mirrors:
            continue
        if not callable(getattr(source, "allocate_dfly_c8_cache", None)):
            raise ValueError("Packed C8 DFly requires a target mirror allocator")
        source.dfly_c8_scratch_pages = pages
        source.dfly_c8_cache = torch.empty(
            (pages * mirrors[name].block_size, C8_ROW_BYTES), dtype=torch.uint8, device=device
        )
