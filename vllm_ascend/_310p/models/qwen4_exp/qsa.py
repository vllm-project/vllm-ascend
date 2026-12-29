# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch
from vllm.config.compilation import CUDAGraphMode

from .native_decode_schedule import GROUP_SIZE, INDEXER_HEAD_DIM
from .qsa_cache import main_pages
from .qsa_sparse import prepared_paged_qsa, variable_paged_qsa


def validate_qsa_config(vllm_config):
    model = vllm_config.model_config
    cfg = model.hf_text_config
    if model.dtype != torch.float16:
        raise ValueError("310P QSA requires FP16.")
    # LI metadata and the rounded score weight share this dimension.
    if cfg.indexer_head_dim != INDEXER_HEAD_DIM:
        raise ValueError(f"310P QSA indexer requires head dimension {INDEXER_HEAD_DIM}.")
    if cfg.indexer_compress_ratio != GROUP_SIZE or cfg.indexer_budget <= 0 or cfg.indexer_budget % GROUP_SIZE:
        raise ValueError(f"310P QSA requires compression {GROUP_SIZE} and a positive budget of complete groups.")
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16"):
        raise ValueError("310P QSA requires FP16 KV cache.")
    spec = vllm_config.speculative_config
    if spec is not None and not 1 <= spec.num_speculative_tokens < GROUP_SIZE:
        raise ValueError("310P Qwen4 supports one to three MTP drafts.")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("310P Qwen4 requires eager or FULL_DECODE_ONLY.")


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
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
        return prepared_paged_qsa(*args, inputs, saved=saved)

    compressed = metadata[self.indexer.compressed_key_cache.prefix]
    variable_paged_qsa(
        *args,
        main_metadata,
        side_metadata,
        compressed,
        compact=compact,
        draft=self.is_mtp_qsa,
    )
