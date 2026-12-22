# SPDX-License-Identifier: Apache-2.0
"""Register the packed GBSA and request-local indexer as a single contract."""

from vllm_ascend.models.qwen4_exp import lightning_indexer
from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
from vllm_ascend.ops.batch_invariant.lightning_indexer import select_prefill


def register(use_batch_invariant_impl):
    use_batch_invariant_impl("gbsa")(batch_invariant_gbsa)

    @use_batch_invariant_impl("indexer")
    def select(
        query,
        compressed_key_cache,
        attn_metadata,
        token_topk,
        compress_ratio,
        out=None,
        *,
        indexer_format=None,
        hisparse_page_tables=None,
        read_block_table=None,
        out_prefilled=False,
        main_key=None,
        main_value=None,
        main_key_cache=None,
        main_value_cache=None,
        main_slot_mapping=None,
        main_source_row_map=None,
    ):
        if lightning_indexer._cache_quant_mode(compressed_key_cache) or getattr(indexer_format, "quant_mode", 0):
            raise ValueError("QSA batch invariance requires unquantized indexer keys")
        offsets = getattr(attn_metadata, "qsa_bi_prefill_offsets", None)
        kwargs = dict(
            indexer_format=indexer_format,
            hisparse_page_tables=hisparse_page_tables,
            read_block_table=read_block_table,
            out_prefilled=out_prefilled,
            main_key=main_key,
            main_value=main_value,
            main_key_cache=main_key_cache,
            main_value_cache=main_value_cache,
            main_slot_mapping=main_slot_mapping,
            main_source_row_map=main_source_row_map,
        )
        args = query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out
        if offsets is None:
            return lightning_indexer.qsa_select_paged_tokens_lightning_v2(*args, **kwargs)
        return select_prefill(offsets, lightning_indexer, *args, **kwargs)
