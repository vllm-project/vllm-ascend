# SPDX-License-Identifier: Apache-2.0
"""Fixed-width Qwen4 generic block sparse attention (GBSA)."""

import torch

from vllm_ascend.models.qwen4_exp import qsa
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention


def batch_invariant_gbsa(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Keep the GBSA query geometry fixed across prefill and small decode batches."""
    # Small decode batches can trigger a split reduction over KV. Use the same
    # 32-row launch for both phases without modifying opaque operator metadata.
    # Each query sees only its own sorted groups, position and current page map.
    width = 32

    def tile(rows: torch.Tensor) -> torch.Tensor:
        if rows.shape[0] == width:
            return rows
        # Duplicate a valid read-only row instead of inventing a page ID.
        return torch.cat((rows, rows[-1:].expand(width - rows.shape[0], *rows.shape[1:])))

    for start in range(0, query.shape[0], width):
        end = min(start + width, query.shape[0])
        size = end - start
        dest = output[start:end] if size == width else output.new_empty((width, *output.shape[1:]))
        qsa_gbsa_attention(
            tile(query[start:end]),
            key_cache,
            value_cache,
            tile(compact_indices[start:end]),
            block_table,
            tile(token_to_req[start:end]),
            tile(logical_positions[start:end]),
            seq_lens,
            dest,
        )
        if size != width:
            output[start:end].copy_(dest[:size])
    return output


class _MetadataBuilder(qsa.AscendQSAMetadataBuilder):
    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, for_capture=False, is_runtime_idle_dp=False
    ):
        # Use the standard page mapping but skip the request-wise Union plan.
        # Replayed decode tokens and prompt tokens both use one logical GBSA row.
        metadata = qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder.build(
            self, common_prefix_len, common_attn_metadata, fast_build
        )
        metadata.pcp_full_graph = False
        metadata.qsa_request_plan = None
        metadata.qsa_request_cu_q = None
        metadata.qsa_qli_decode = False
        return metadata


class BatchInvariantQSABackend(qsa.AscendQSABackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls():
        return _MetadataBuilder


def dispatch_qsa(
    impl,
    layer,
    query,
    kv_cache,
    attn_metadata,
    output,
    token_to_req,
    logical_positions,
    seq_lens,
    current_kv=None,
    dcp_topk=None,
):
    rows = attn_metadata.num_actual_tokens
    if output.shape[0] > rows:
        output[rows:].zero_()
    if not rows:
        return output
    return batch_invariant_gbsa(
        query[:rows],
        qsa.canonicalize_singleton_dim_strides(kv_cache[0]),
        qsa.canonicalize_singleton_dim_strides(kv_cache[1]),
        qsa._compact_qsa_indices(layer, rows),
        attn_metadata.block_table,
        token_to_req[:rows],
        logical_positions[:rows],
        seq_lens,
        output[:rows],
    )
