# SPDX-License-Identifier: Apache-2.0
"""Request-local LightningIndexer schedules for unquantized prefill."""

import torch

from vllm_ascend.batch_invariant import use_batch_invariant_impl


def index_prefill_requests(
    offsets: list[int], q_in, k_in, weights, block_topk, block_table, common, metadata_op, indexer_op
) -> torch.Tensor:
    """Share the paged key cache, isolating each request's selection and reduction order."""
    rows = q_in.shape[0]
    # A shared TND launch can change the BF16 selected set. Isolate the
    # CANN schedules, but pack and store main KV once in original row order.
    groups = torch.full((rows, 1, block_topk), -1, device=q_in.device, dtype=torch.int32)
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        end = min(rows, end)
        if end <= start:
            continue
        local = dict(common)
        local.update(
            cu_seqlens_q=common["cu_seqlens_q"][req : req + 2] - start,
            seqused_k=common["seqused_k"][req : req + 1],
            cmp_residual_k=common["cmp_residual_k"][req : req + 1],
        )
        schedule = metadata_op(q_in.shape[1], 1, q_in.shape[-1], block_topk, batch_size=1, **local)
        selected, _ = indexer_op(
            q_in[start:end],
            k_in,
            weights[start:end],
            block_topk,
            block_table=block_table[req : req + 1],
            metadata=schedule,
            return_value=0,
            **local,
        )
        groups[start:end].copy_(selected)
    return groups


def _index_causal_rows(query, keys, weights, topk, metadata, common, ops):
    """Run the decode selection schedule with one causal prefix per query."""
    rows = query.shape[0]
    groups = torch.empty((rows, 1, topk), dtype=torch.int32, device=query.device)
    ratio = common["cmp_ratio"]
    visible = metadata.logical_positions[:rows].to(torch.int32) + 1
    lengths = visible.floor_divide(ratio)
    residuals = visible.remainder(ratio)
    # Padding has position -1 and no owning request. Use a valid table with zero visible keys.
    requests = metadata.token_to_req[:rows].long().masked_fill(visible == 0, 0)
    # Bound the expanded page table and indexer workspace independently of prompt length.
    width = 64
    cu = torch.arange(width + 1, dtype=torch.int32, device=query.device)
    for start in range(0, rows, width):
        end = min(rows, start + width)
        span = slice(start, end)
        local = dict(
            common, cu_seqlens_q=cu[: end - start + 1], seqused_k=lengths[span], cmp_residual_k=residuals[span]
        )
        table = metadata.block_table.index_select(0, requests[span])
        schedule = ops.lightning_indexer_metadata(
            query.shape[1], 1, query.shape[-1], topk, batch_size=end - start, **local
        )
        selected, _ = ops.lightning_indexer(
            query[span], keys, weights[span], topk, block_table=table, metadata=schedule, return_value=0, **local
        )
        groups[span].copy_(selected)
    return groups


def select_prefill(
    offsets, native, query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out=None, **kwargs
):
    """Override multi-request BF16 selection while retaining the native packing ABI."""
    rows = query.shape[0]
    hotpath = native.use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
        kwargs["out_prefilled"] = False
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not hotpath and not kwargs.get("out_prefilled", False):
        out.fill_(-1)
    if not rows:
        return out

    import cann_ops_transformer  # noqa: F401

    lengths = attn_metadata.seq_lens
    q_in, k_in, weights, _, _, _, common, _ = native._prepare_request_batched_lightning_v2(
        query, compressed_key_cache, attn_metadata, lengths, compress_ratio, quant_mode=0, decode_width=0
    )
    ops = torch.ops.cann_ops_transformer
    # Once selection can discard keys, the final request length can change the
    # BF16 ordering of ties even for queries before the end of that request.
    if getattr(attn_metadata, "qsa_bi_prefill_max_len", 0) > token_topk:
        groups = _index_causal_rows(q_in, k_in, weights, token_topk // compress_ratio, attn_metadata, common, ops)
    else:
        groups = index_prefill_requests(
            offsets,
            q_in,
            k_in,
            weights,
            token_topk // compress_ratio,
            attn_metadata.block_table,
            common,
            ops.lightning_indexer_metadata,
            ops.lightning_indexer,
        )
    # Only the hot path can write main KV during group packing.
    store = {}
    if hotpath and kwargs.get("main_key") is not None:
        store = {key.removeprefix("main_"): value for key, value in kwargs.items() if key.startswith("main_")}
    native.pack_qsa_group_indices_npu(
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
        **store,
    )
    return out


@use_batch_invariant_impl(
    "vllm_ascend.models.qwen4_exp.qsa",
    "qsa_select_paged_tokens_lightning_v2",
    expected="vllm_ascend.models.qwen4_exp.lightning_indexer:qsa_select_paged_tokens_lightning_v2",
    factory=True,
)
def make_indexer(original):
    """Bind the native selector once and isolate requests only for marked prefill batches."""
    from vllm_ascend.models.qwen4_exp import lightning_indexer as native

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
        if native._cache_quant_mode(compressed_key_cache) or getattr(indexer_format, "quant_mode", 0):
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
        if offsets is None and getattr(attn_metadata, "qsa_bi_prefill_max_len", 0) <= token_topk:
            return original(*args, **kwargs)
        return select_prefill(offsets, native, *args, **kwargs)

    return select
