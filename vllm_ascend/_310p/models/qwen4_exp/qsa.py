# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch

from .native_decode_schedule import MAX_NATIVE_CONTEXT
from .qsa_sparse import eager_paged_qsa, graph_paged_qsa, supports_native_selection


def use_native_qsa(vllm_config):
    from vllm_ascend.ascend_config import get_ascend_config

    cfg = getattr(vllm_config.model_config, "hf_text_config", None)
    return (
        cfg is not None
        and get_ascend_config().enable_native_sparse_attention
        and vllm_config.model_config.dtype == torch.float16
        and vllm_config.speculative_config is None
        and getattr(cfg, "head_dim", 256) == 256
        and getattr(cfg, "indexer_head_dim", 128) == 128
        and getattr(cfg, "indexer_n_heads", 4) == 4
        and getattr(cfg, "indexer_kv_heads", 1) == 1
        and supports_native_selection(
            vllm_config.model_config.hf_text_config.indexer_budget,
            vllm_config.model_config.hf_text_config.indexer_compress_ratio,
        )
        and vllm_config.model_config.max_model_len <= MAX_NATIVE_CONTEXT
    )


def use_native_qsa_decode(vllm_config):
    from vllm.config.compilation import CUDAGraphMode

    return (
        use_native_qsa(vllm_config)
        and not vllm_config.model_config.enforce_eager
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )


def fp16_construction_config(config):
    """Pass upstream's BF16 construction check without mutating the runtime config."""
    from copy import copy

    result = copy(config)
    result.model_config = copy(config.model_config)
    result.model_config.dtype = torch.bfloat16
    return result


def restore_fp16_cache_dtypes(layer):
    layer.kv_cache_torch_dtype = torch.float16
    if layer._needs_indexer_cache:
        layer.indexer.indexer_dtype = torch.float16
        layer.indexer.raw_key_cache.dtype = torch.float16
        layer.indexer.compressed_key_cache.dtype = torch.float16


def configure_paged_qsa(self, vllm_config):
    self._indexer_budget = vllm_config.model_config.hf_text_config.indexer_budget
    speculative = vllm_config.speculative_config
    exceeds_budget = vllm_config.model_config.max_model_len > self._indexer_budget
    self._needs_indexer_cache = exceeds_budget or use_native_qsa(vllm_config)
    # The upstream projections validate TP, and vLLM sizes the KV cache
    # for the requested context. The Torch path uses the local head counts.
    parallel = vllm_config.parallel_config
    single_replica_and_stage = parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
    supported_spec = speculative is None or (speculative.method == "mtp" and speculative.num_speculative_tokens == 1)
    if exceeds_budget and (
        vllm_config.model_config.dtype != torch.float16 or speculative is not None or not single_replica_and_stage
    ):
        raise ValueError("310P long QSA requires FP16, DP1, PP1, and MTP disabled.")
    from vllm.config.compilation import CUDAGraphMode

    graph_decode = (
        vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY and single_replica_and_stage
    )
    if (
        vllm_config.cache_config.cache_dtype not in ("auto", "float16")
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not supported_spec
        or (not vllm_config.model_config.enforce_eager and not graph_decode)
        or vllm_config.cache_config.enable_prefix_caching
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(
            "310P Qwen4 requires local KV without prefix cache. Long QSA requires MTP disabled. "
            "Use FULL_DECODE_ONLY without MTP or with one MTP draft token."
        )


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    # The upstream constructor uses a BF16 configuration for its projection
    # checks. Verify the actual tensors before making any paged cache writes.
    if query.dtype == torch.float16 and any(t.dtype != query.dtype for t in (key, value, *self.kv_cache)):
        raise ValueError("310P FP16 QSA requires matching K/V projections and cache dtype")
    decode_inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if decode_inputs is not None:
        graph_paged_qsa(
            self.indexer,
            hidden_states,
            positions,
            query,
            key,
            value,
            self.kv_cache,
            output,
            decode_inputs,
            self.impl.scale,
            self._indexer_budget,
        )
        return
    compressed = metadata[self.indexer.compressed_key_cache.prefix] if self._needs_indexer_cache else None
    eager_paged_qsa(
        self.indexer,
        hidden_states,
        positions,
        query,
        key,
        value,
        self.kv_cache,
        output,
        main_metadata,
        side_metadata,
        compressed,
        self.impl.scale,
        self._indexer_budget,
    )
