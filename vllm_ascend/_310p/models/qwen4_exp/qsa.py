# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch

from . import qsa_native
from .native_decode_schedule import (
    INDEXER_HEAD_DIM,
    INDEXER_Q_HEADS,
    supports_native_heads,
)
from .qsa_cache import main_pages
from .qsa_sparse import prepared_paged_qsa, supports_native_selection, variable_paged_qsa


def use_native_qsa(vllm_config, layers=()):
    cfg = getattr(vllm_config.model_config, "hf_text_config", None)
    return (
        cfg is not None
        and vllm_config.model_config.dtype == torch.float16
        and getattr(cfg, "indexer_head_dim", INDEXER_HEAD_DIM) == INDEXER_HEAD_DIM
        and getattr(cfg, "indexer_n_heads", INDEXER_Q_HEADS) > 0
        and getattr(cfg, "indexer_kv_heads", 1) == 1
        and supports_native_selection(cfg.indexer_budget, cfg.indexer_compress_ratio)
        and all(
            layer._needs_indexer_cache
            and supports_native_heads(layer.num_heads, layer.num_kv_heads, layer.head_dim, layer.impl.scale)
            for layer in layers
        )
        and qsa_native.is_available()
    )


def configure_paged_qsa(self, vllm_config):
    from vllm.config.compilation import CUDAGraphMode

    model = vllm_config.model_config
    self._indexer_budget = model.hf_text_config.indexer_budget
    exceeds_budget = model.max_model_len > self._indexer_budget
    self._needs_indexer_cache = exceeds_budget or use_native_qsa(vllm_config)

    # The 310P runner validates parallelism, local KV and the speculative method.
    if exceeds_budget and model.dtype != torch.float16:
        raise ValueError("310P long QSA requires FP16.")
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16"):
        raise ValueError("310P QSA requires FP16 KV cache.")
    spec = vllm_config.speculative_config
    if spec is not None and not 1 <= spec.num_speculative_tokens <= 3:
        raise ValueError("310P Qwen4 supports one to three MTP drafts.")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("310P Qwen4 requires eager or FULL_DECODE_ONLY.")


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    # Validate both paths before updating the indexer or the main cache.
    if query.dtype == torch.float16 and any(t.dtype != query.dtype for t in (key, value, *self.kv_cache)):
        raise ValueError("310P FP16 QSA requires matching K/V projections and cache dtype")
    compact = None
    if self.is_mtp_qsa and supports_native_selection(self._indexer_budget, self.indexer.compress_ratio):
        from vllm_ascend.models.qwen4_exp.qsa import _compact_qsa_indices

        spec = self.vllm_config.speculative_config
        if spec is not None and getattr(spec.draft_model_config.hf_config, "index_share_for_mtp_iteration", False):
            compact = _compact_qsa_indices(self, query.shape[0])

    args = self.indexer, hidden_states, positions, query, key, value, main_pages(self.kv_cache), output
    inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if inputs is not None:
        saved = compact if self.is_mtp_qsa and self.indexer.skip_topk else None
        return prepared_paged_qsa(*args, inputs, self.impl.scale, self._indexer_budget, saved=saved)

    compressed = metadata[self.indexer.compressed_key_cache.prefix] if self._needs_indexer_cache else None
    variable_paged_qsa(
        *args,
        main_metadata,
        side_metadata,
        compressed,
        self.impl.scale,
        self._indexer_budget,
        compact=compact,
        draft=self.is_mtp_qsa,
        speculative=self.is_mtp_qsa or bool(self.vllm_config.num_speculative_tokens),
    )
