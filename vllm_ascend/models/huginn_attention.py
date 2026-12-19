# SPDX-License-Identifier: Apache-2.0
"""Ascend attention specializations for Huginn."""

from dataclasses import replace

from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
)
from vllm_ascend.worker.v2.spec_decode.loopmax.config import use_batch_invariant_verification


class HuginnPagedAttentionImpl(AscendAttentionBackendImpl):
    def full_graph_fia(self, query, key, value, attn_metadata, output, layer=None):
        if (
            attn_metadata.attn_state == AscendAttentionState.DecodeOnly
            and self.attn_type == AttentionType.DECODER
            and self.sliding_window is None
            and query.shape == (1, 55, 96)
            and self.num_kv_heads == 55
            and not getattr(self, "enable_hamming_sparse", False)
            and not self.enable_c8_quant
        ):
            # The only query can see the entire prefix bounded by the exact KV length.
            attn_metadata = replace(attn_metadata, attn_mask=None, causal=False)
        return super().full_graph_fia(query, key, value, attn_metadata, output, layer=layer)


class HuginnPagedAttentionBackend(AscendAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return HuginnPagedAttentionImpl


class HuginnLoopMaxAttentionBuilder(AscendAttentionMetadataBuilder):
    # LoopMax can verify 32 query rows. The TND decode kernel supports at
    # most 16, so use the causal chunked prefill path for multi-row windows.
    speculative_rows_as_prefill = True

    def build_for_graph_capture(self, common_attn_metadata, attn_state=AscendAttentionState.DecodeOnly):
        if (common_attn_metadata.max_query_len or 1) > 1:
            attn_state = AscendAttentionState.ChunkedPrefill
        return super().build_for_graph_capture(common_attn_metadata, attn_state)


class HuginnLoopMaxAttentionBackend(AscendAttentionBackend):
    @staticmethod
    def prefers_contiguous_kv_cache() -> bool:
        # Batch-invariant FIA copies non-contiguous K and V before each call.
        return use_batch_invariant_verification()

    @staticmethod
    def get_builder_cls():
        return HuginnLoopMaxAttentionBuilder
