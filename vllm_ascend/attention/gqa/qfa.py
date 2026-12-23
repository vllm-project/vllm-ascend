# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Device length preparation and per-step tiling for paged quantized GQA."""

from typing import NamedTuple

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendMetadata
from vllm_ascend.attention.utils import sanitize_paged_query_and_kv_lengths

QFA_MASK_NO_MASK = 0
QFA_MASK_CAUSAL = 3


class QFAPlan(NamedTuple):
    metadata: torch.Tensor
    options: dict


class AscendQFAImpl(AscendAttentionBackendImpl):
    """Share device work within one metadata instance, including during graph capture."""

    @staticmethod
    def _qfa_step_cache(attn_metadata: AscendMetadata) -> dict:
        cache = getattr(attn_metadata, "qfa_metadata_cache", None)
        if cache is None:
            cache = {}
            attn_metadata.qfa_metadata_cache = cache
        return cache

    def _qfa_step_lengths(self, attn_metadata: AscendMetadata, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self._qfa_step_cache(attn_metadata)
        key = ("lengths", num_tokens)
        lengths = cache.get(key)
        if lengths is None:
            offsets = attn_metadata.query_start_loc_gpu
            lengths_kv = attn_metadata.seq_lens_gpu
            if offsets is None or lengths_kv is None:
                raise RuntimeError("QFA requires query_start_loc_gpu and seq_lens_gpu on AscendMetadata.")
            lengths = sanitize_paged_query_and_kv_lengths(offsets, lengths_kv, num_tokens)
            cache[key] = lengths
        return lengths

    def _qfa_inputs(self, attn_metadata: AscendMetadata, num_tokens: int):
        cu_q, used_kv = self._qfa_step_lengths(attn_metadata, num_tokens)
        max_q = attn_metadata.max_query_len or num_tokens
        # A single query sees all used KV. Multi-token verification stays causal.
        return cu_q, used_kv, max_q, QFA_MASK_NO_MASK if max_q == 1 else QFA_MASK_CAUSAL

    def _get_qfa_metadata(
        self,
        attn_metadata: AscendMetadata,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
        layout_q_descale: str,
        num_tokens: int,
    ) -> QFAPlan:
        # Plans are read-only and shared only by layers with the same ABI and geometry.
        # Length tensors are derived inside the graph and refreshed on replay.
        cache = self._qfa_step_cache(attn_metadata)
        key = (
            type(self),
            num_tokens,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            max_seqlen_q,
            mask_mode,
            layout_q_descale,
        )
        plan = cache.get(key)
        if plan is None:
            options = dict(
                cu_seqlens_q=cu_seqlens_q,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_seqlen_q,
                mask_mode=mask_mode,
                layout_q="TND",
                layout_q_descale=layout_q_descale,
                layout_kv="PA_NZ",
                layout_out="TND",
            )
            plan = self._build_qfa_plan(options)
            cache[key] = plan
        return plan

    def _build_qfa_plan(self, options: dict) -> QFAPlan:
        """Complete the operator-specific options shared by tiling and execution."""
        raise NotImplementedError
