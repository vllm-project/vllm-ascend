# SPDX-License-Identifier: Apache-2.0
"""Mask-free attention only for single-token decode graphs with 128-token pages."""

from dataclasses import replace

from vllm.v1.attention.backend import AttentionType

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl, AscendAttentionState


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
