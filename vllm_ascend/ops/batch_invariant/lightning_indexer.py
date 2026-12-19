# SPDX-License-Identifier: Apache-2.0
"""Request-local LightningIndexer schedules for unquantized prefill."""

import torch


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


def select_prefill(
    offsets, native, query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out=None, **kwargs
):
    """Override multi-request BF16 selection while retaining the native packing ABI."""
    fmt = kwargs.get("indexer_format")
    if native._cache_quant_mode(compressed_key_cache) or getattr(fmt, "quant_mode", 0):
        return native.qsa_select_paged_tokens_lightning_v2(
            query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out, **kwargs
        )
    rows = query.shape[0]
    hotpath = native.use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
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
