# SPDX-License-Identifier: Apache-2.0
"""Replay admission for the explicitly selected legacy CANN Store protocol."""

from typing import Any

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.swa_replay import has_swa_replay


def store_replay_enabled(vllm_config: Any, kv_cache_config: Any, *, use_layerwise: bool) -> bool:
    if not has_swa_replay(vllm_config, kv_cache_config):
        return False
    parallel = vllm_config.parallel_config
    if use_layerwise or parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError(
            "CANN Store SWA replay currently requires request-level transfer with PCP=1 and DCP=1; "
            "use native AscendStoreConnector without CANN range/workspace options for PCP replay"
        )
    if vllm_config.kv_transfer_config.kv_connector_extra_config.get("hybrid_cache_c128_chunk", False):
        raise ValueError("CANN Store SWA replay does not support hybrid_cache_c128_chunk")
    return True
