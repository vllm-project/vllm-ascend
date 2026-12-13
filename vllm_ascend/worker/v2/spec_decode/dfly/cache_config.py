# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DFly mirror block cost and fixed scratch storage, without a worker hook."""

import torch
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.draft_paged_c8_attention import ATTENTION_BATCH_CHUNK


def mirror_specs(config, specs):
    """Select local packed target layers using the upstream draft mapping."""
    speculative = config.speculative_config
    layout = config.cache_config.get_resolved_kv_cache_layout()
    if (
        speculative is None
        or speculative.method != "dfly"
        or config.kv_transfer_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8"
        or not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
        or not layout.is_layer_compact
        or not layout.is_block_compact
        or KVPPConfig.from_vllm_config(config).size != 1
        or not specs
    ):
        return {}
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
    sources = {source.layer_name: source for source in sources}
    specs = {name: source.get_kv_cache_spec(config) for name, source in sources.items()}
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
