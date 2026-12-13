# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Storage sharing rules used by both Core planning and V2 allocation."""

from collections.abc import Collection

import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, KVQuantMode, MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.utils import enable_sfa


def uses_hybrid_backing(specs: Collection[KVCacheSpec]) -> bool:
    return any(isinstance(s, MambaSpec) for s in specs) and any(isinstance(s, AttentionSpec) for s in specs)


def uses_step_backing(vllm_config: VllmConfig) -> bool:
    # Step overlays interleaved groups within each physical page-size pool.
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    return getattr(text_config, "model_type", None) in ("step3p5", "step3p7", "step5", "step5_vl", "step5_mtp")


def can_share_full_and_sliding_kv_cache(vllm_config: VllmConfig, specs: Collection[KVCacheSpec]) -> bool:
    """Check whether full and sliding attention can use one dense pool.

    Equal physical pages let full and sliding-window groups overlay the same
    pool even when their head dimensions and tokens per block differ. Keep
    specialized/quantized caches and distributed transfer on their existing
    allocation paths. Limit this regression fix to Gemma 4 so other models
    retain their existing allocation behavior.
    """
    if enable_sfa(vllm_config):
        return False
    model_config = getattr(vllm_config, "model_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) != "gemma4_text":
        return False
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16", "bfloat16"):
        return False
    if {type(spec) for spec in specs} != {FullAttentionSpec, SlidingWindowSpec}:
        return False
    if vllm_config.kv_transfer_config is not None:
        return False
    parallel_config = vllm_config.parallel_config
    if parallel_config.decode_context_parallel_size != 1 or parallel_config.prefill_context_parallel_size != 1:
        return False
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not (layout.is_layer_compact and layout.is_block_compact):
        return False
    return len({spec.page_size_bytes for spec in specs}) == 1 and all(
        spec.dtype in (torch.float16, torch.bfloat16)
        and spec.kv_quant_mode == KVQuantMode.NONE
        and spec.head_size == spec.head_size_v
        and spec.page_size_bytes == spec.real_page_size_bytes
        and spec.tokens_per_state == 1
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        for spec in specs
    )
