# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch

from . import qsa_native
from .native_decode_schedule import (
    GROUP_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_Q_HEADS,
    MAIN_HEAD_DIM,
)
from .qsa_cache import main_pages
from .qsa_sparse import prepared_paged_qsa, variable_paged_qsa


def configure_paged_qsa(self, vllm_config):
    from vllm.config.compilation import CUDAGraphMode

    model = vllm_config.model_config
    cfg = model.hf_text_config
    self._indexer_budget = cfg.indexer_budget
    if model.dtype != torch.float16:
        raise ValueError("310P QSA requires FP16.")
    if (
        cfg.indexer_compress_ratio != GROUP_SIZE
        or cfg.indexer_budget != 512 * GROUP_SIZE
        or getattr(cfg, "indexer_head_dim", INDEXER_HEAD_DIM) != INDEXER_HEAD_DIM
        or getattr(cfg, "indexer_n_heads", INDEXER_Q_HEADS) != INDEXER_Q_HEADS
        or getattr(cfg, "indexer_kv_heads", 1) != 1
        or getattr(cfg, "head_dim", MAIN_HEAD_DIM) != MAIN_HEAD_DIM
    ):
        raise ValueError("310P LightningIndexer requires 4Q/1K, D128, compression 4 and TopK 512. QSA requires D256.")
    if not qsa_native.is_available():
        raise RuntimeError("310P Qwen4 requires CANN LightningIndexerV2 and GBSA with metadata support.")
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16"):
        raise ValueError("310P QSA requires FP16 KV cache.")
    spec = vllm_config.speculative_config
    if spec is not None and not 1 <= spec.num_speculative_tokens <= 3:
        raise ValueError("310P Qwen4 supports one to three MTP drafts.")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("310P Qwen4 requires eager or FULL_DECODE_ONLY.")


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    # Reject incompatible projections before updating either cache.
    if any(t.dtype != torch.float16 for t in (query, key, value, *self.kv_cache)):
        raise ValueError("310P FP16 QSA requires matching K/V projections and cache dtype")
    compact = None
    if self.is_mtp_qsa:
        from vllm_ascend.models.qwen4_exp.qsa import _compact_qsa_indices

        spec = self.vllm_config.speculative_config
        if spec is not None and getattr(spec.draft_model_config.hf_config, "index_share_for_mtp_iteration", False):
            compact = _compact_qsa_indices(self, query.shape[0])

    args = self.indexer, hidden_states, positions, query, key, value, main_pages(self.kv_cache), output
    inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if inputs is not None:
        saved = compact if self.is_mtp_qsa and self.indexer.skip_topk else None
        return prepared_paged_qsa(*args, inputs, self.impl.scale, self._indexer_budget, saved=saved)

    compressed = metadata[self.indexer.compressed_key_cache.prefix]
    variable_paged_qsa(
        *args,
        main_metadata,
        side_metadata,
        compressed,
        self.impl.scale,
        self._indexer_budget,
        compact=compact,
        draft=self.is_mtp_qsa,
    )
