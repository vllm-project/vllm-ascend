# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-quant cache and attention ABI selected by the A5 device adaptor."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops import packaged_attention as ops
from vllm_ascend.ops.triton.build_window_indices import (
    build_window_indices_triton,
)
from vllm_ascend.ops.triton.packed_cache_slot_mapping import build_packed_cache_slot_mapping
from vllm_ascend.ops.triton.prepare_indexer_indices import (
    prepare_indexer_indices,
)
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import (
    quantize_mxfp4_indexer,
    write_mxfp4_indexer_cache,
)
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, wait_for_device_metadata

_logger = logging.getLogger(__name__)
_audited = set()
_observed = set()


def _common(query, weights, source_cache, source_metadata, compress_ratio, quantized_query, query_scale):
    op_metadata = source_metadata.qli_metadata
    if op_metadata is None:
        raise RuntimeError("A5 QLI metadata was not built")
    wait_for_device_metadata(DeviceMetadataStage.INDEXER, id(op_metadata))
    if quantized_query is None:
        quantized_query, query_scale = quantize_mxfp4_indexer(query)
    query_start_loc = source_metadata.query_start_loc
    return (
        quantized_query,
        query_scale.view(query.shape[0], query.shape[1], 2, 2),
        weights.float().contiguous(),
        source_cache[0],
        source_cache[1].unflatten(-1, (2, 2)),
        dict(
            cu_seqlens_q=query_start_loc,
            seqused_k=source_metadata.cache_seq_lens,
            cmp_residual_k=(source_metadata.cmp_residual if compress_ratio != 1 else None),
            block_table=source_metadata.block_table,
            metadata=op_metadata,
            max_seqlen_q=-1,
            mask_mode=3,
            cmp_ratio=compress_ratio,
            layout_q="TND",
            return_value=False,
        ),
    )


def _qli(
    query,
    weights,
    positions,
    source_cache,
    source_metadata,
    *,
    topk,
    compress_ratio,
    is_candidate_source,
    candidate_topk_blocks,
    candidate_block_size,
    candidates,
    candidate_lengths,
    topk_lengths,
    indices_output,
    quantized_query,
    query_scale,
):
    q, qs, w, k, ks, common = _common(
        query,
        weights,
        source_cache,
        source_metadata,
        compress_ratio,
        quantized_query,
        query_scale,
    )
    common["layout_k"] = "PA_BBND"
    indices, _, candidate_out, candidate_length = ops.quant_lightning_indexer(
        q,
        k,
        w,
        qs,
        ks,
        topk,
        1,
        candidate_topk_blocks=(candidate_topk_blocks if is_candidate_source else -1),
        candidate_block_size=(candidate_block_size if is_candidate_source else -1),
        **common,
    )
    if is_candidate_source:
        candidate_lengths.copy_(candidate_length)
    selected = prepare_indexer_indices(
        indices.squeeze(1),
        positions,
        compress_ratio,
        lengths_output=topk_lengths,
        indices_output=indices_output,
    )
    return selected, candidate_out if is_candidate_source else candidates


def _qsli(
    query,
    weights,
    positions,
    source_cache,
    source_metadata,
    *,
    topk,
    compress_ratio,
    candidate_block_size,
    candidates,
    candidate_lengths,
    topk_lengths,
    indices_output,
    quantized_query,
    query_scale,
):
    if len(source_cache) != 3:
        raise RuntimeError("A5 QSLI requires its source's folded K/scale twin")
    q, qs, w, _, _, common = _common(
        query,
        weights,
        source_cache,
        source_metadata,
        compress_ratio,
        quantized_query,
        query_scale,
    )
    common.pop("metadata")
    metadata = ops.quant_sparse_lightning_indexer_metadata(
        candidate_lengths,
        cu_seqlens_q=common["cu_seqlens_q"],
        seqused_k=common["seqused_k"],
        cmp_residual_k=common["cmp_residual_k"],
        batch_size=source_metadata.num_reqs,
        max_seqlen_q=-1,
        max_seqlen_k=-1,
        num_heads_q=q.shape[1],
        num_heads_k=1,
        head_dim=q.shape[2] * 2,
        topk=topk,
        quant_mode=1,
        candidate_block_size=candidate_block_size,
        mask_mode=3,
        cmp_ratio=compress_ratio,
        layout_q="TND",
        layout_k="PA_BBND",
    )
    common["metadata"] = metadata
    common["layout_k"] = "PA_BBND"
    indices, _ = ops.quant_sparse_lightning_indexer(
        q,
        source_cache[2].squeeze(2),
        w,
        qs,
        candidates,
        candidate_lengths,
        topk,
        1,
        candidate_block_size,
        **common,
    )
    selected = prepare_indexer_indices(
        indices.squeeze(1),
        positions,
        compress_ratio,
        lengths_output=topk_lengths,
        indices_output=indices_output,
    )
    return selected, candidates


def run_a5_indexer(
    query,
    weights,
    positions,
    source_cache,
    source_metadata,
    *,
    topk,
    compress_ratio,
    is_candidate_source,
    uses_candidate_filter,
    candidate_topk_blocks,
    candidate_block_size,
    candidates,
    candidate_lengths,
    topk_lengths,
    indices_output,
    quantized_query=None,
    query_scale=None,
):
    if uses_candidate_filter:
        return _qsli(
            query,
            weights,
            positions,
            source_cache,
            source_metadata,
            topk=topk,
            compress_ratio=compress_ratio,
            candidate_block_size=candidate_block_size,
            candidates=candidates,
            candidate_lengths=candidate_lengths,
            topk_lengths=topk_lengths,
            indices_output=indices_output,
            quantized_query=quantized_query,
            query_scale=query_scale,
        )
    return _qli(
        query,
        weights,
        positions,
        source_cache,
        source_metadata,
        topk=topk,
        compress_ratio=compress_ratio,
        is_candidate_source=is_candidate_source,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        candidates=candidates,
        candidate_lengths=candidate_lengths,
        topk_lengths=topk_lengths,
        indices_output=indices_output,
        quantized_query=quantized_query,
        query_scale=query_scale,
    )


def page_view(cache, ratio=2):
    if not isinstance(cache, (tuple, list)) or len(cache) != 2:
        raise ValueError("expected a pair of index K and E8M0 views")
    key, scale = cache
    if key.dtype != torch.uint8 or scale.dtype != torch.uint8 or key.device != scale.device:
        raise ValueError("expected uint8 K and E8M0 on the same device")
    if key.ndim != 4:
        raise ValueError(f"unexpected index K shape {key.shape}")
    pages, rows, heads, width = key.shape
    if pages == 0 or rows != 128 // ratio or heads != 1 or width != 64:
        raise ValueError(f"unexpected C{ratio} K shape {key.shape}")
    if scale.shape == (pages, rows, 1, 2, 2):
        if scale.stride()[-2:] != (2, 1):
            raise ValueError("expected densely packed E8M0 pairs")
        scale = scale.view(pages, rows, 1, 4)
    if scale.shape != (pages, rows, 1, 4):
        raise ValueError(f"unexpected C{ratio} scale shape {scale.shape}")
    stride = key.stride(0)
    if (
        stride < rows * 68
        or stride % 4
        or key.stride()[1:] != (64, 64, 1)
        or scale.stride() != (stride, 4, 4, 1)
        or key.untyped_storage().data_ptr() != scale.untyped_storage().data_ptr()
        or scale.storage_offset() - key.storage_offset() != rows * 64
    ):
        raise ValueError(f"C{ratio} pages must contain dense K followed by dense E8M0 in the same storage")
    return key.as_strided((pages, rows, 1, 68), (stride, 68, 68, 1), key.storage_offset())


def audited_page_view(cache, source, ratio=2):
    try:
        view = page_view(cache, ratio)
    except ValueError as exc:
        marker = (source, False)
        if marker not in _audited:
            _audited.add(marker)
            _logger.warning("C%s index KV zero-copy rejected for %s: %s", ratio, source, exc)
        return None
    marker = (source, True)
    if marker not in _audited:
        _audited.add(marker)
        key, scales = cache
        _logger.info(
            "C%s index KV zero-copy for %s: view=%s stride=%s K/SF gap=%d bytes",
            ratio,
            source,
            tuple(view.shape),
            view.stride(),
            scales.data_ptr() - key.data_ptr(),
        )
    return view


@triton.jit
def _c2_mqa_rows(
    ends,
    positions,
    slots,
    used,
    request_pages,
    owners,
    visible,
    row_pages,
    lengths,
    Tokens: tl.constexpr,
    Requests: tl.constexpr,
    ReqBlock: tl.constexpr,
    Pages: tl.constexpr,
    PageBlock: tl.constexpr,
    PageStride: tl.constexpr,
    TopK: tl.constexpr,
    HasLengths: tl.constexpr,
    Ratio: tl.constexpr,
    PageRows: tl.constexpr,
):
    req = tl.arange(0, ReqBlock)
    limits = tl.load(ends + req, req < Requests, 0).to(tl.int32)
    last = tl.load(ends + Requests - 1).to(tl.int32)
    columns = tl.arange(0, PageBlock)
    for row in range(tl.program_id(0), Tokens, tl.num_programs(0)):
        owner = tl.minimum(tl.sum(((req < Requests) & (row >= limits)).to(tl.int32), 0), Requests - 1)
        pos = tl.load(positions + row).to(tl.int32)
        end = tl.load(used + owner).to(tl.int32)
        live = (row < last) & (tl.load(slots + row) >= 0)
        bound = tl.where(live, tl.maximum(0, tl.minimum((pos + 1) // Ratio, end)), 0)
        # DeepGEMM uses the first row's table and the last row's bound for each group.
        # Copy all pages of the request, and keep padding from shortening a live group.
        page_count = tl.where(bound > 0, tl.minimum(Pages, (end + PageRows - 1) // PageRows), 0)
        for tile in range((page_count + PageBlock - 1) // PageBlock):
            col = tile * PageBlock + columns
            page = tl.load(request_pages + owner * PageStride + col, col < page_count, 0)
            tl.store(row_pages + row * Pages + col, page, col < page_count)
        tl.store(owners + row, tl.where(bound > 0, owner, Requests + row))
        tl.store(visible + row, bound)
        if HasLengths:
            tl.store(lengths + row, tl.minimum(bound, TopK))


def supports_paged_inputs(query, scale, weights, positions, slots, metadata, *, dense=True):
    tokens, heads, width = query.shape
    return (
        width == 64
        and query.is_contiguous()
        and query.dtype in (torch.int8, torch.uint8)
        and tokens > 0
        and positions.numel() == tokens
        and slots.numel() >= tokens
        and (
            (
                scale.shape in ((tokens, heads, 4), (tokens, heads, 2, 2))
                and scale.is_contiguous()
                and scale.dtype == torch.uint8
            )
            or (
                dense
                and scale.shape == (tokens * heads, 2)
                and scale.stride() == (1, tokens * heads)
                and scale.dtype == torch.int16
            )
        )
        and 4 <= heads <= 64
        and not heads % 4
        and weights.shape == (tokens, heads)
        and metadata.block_table.dtype == torch.int32
        and metadata.block_table.stride(1) == 1
        and metadata.num_reqs > 0
        and all(
            t is not None and t.is_contiguous()
            for t in (positions, slots, metadata.query_start_loc, metadata.cache_seq_lens)
        )
    )


def build_mqa_rows(positions, slots, metadata, topk, lengths, ratio, page_rows):
    tokens = positions.numel()
    pages = metadata.block_table.shape[1]
    ends = metadata.query_start_loc[1 : metadata.num_reqs + 1]
    owners = ends.new_empty(tokens, dtype=torch.int32)
    visible = ends.new_empty(tokens, dtype=torch.int32)
    table = metadata.block_table.new_empty((tokens, pages))
    _c2_mqa_rows[(min(tokens, 32),)](
        ends,
        positions,
        slots,
        metadata.cache_seq_lens,
        metadata.block_table,
        owners,
        visible,
        table,
        visible if lengths is None else lengths,
        tokens,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        pages,
        min(1024, triton.next_power_of_2(pages)),
        metadata.block_table.stride(0),
        topk,
        lengths is not None,
        ratio,
        page_rows,
    )
    return visible, owners, table


@dataclass
class DenseMQAPlan:
    group_id: int
    inputs: tuple | None = None
    topk_lengths: torch.Tensor | None = None


def prepare_mqa_sources(attn_metadata, group_id, heads, topk):
    # Each capture gets its own holders. The captured producer refreshes the
    # actual values on every replay, even when all tensor addresses stay fixed.
    planes = {}
    for name, index in attn_metadata.items():
        if not name.endswith(".indexer.k_cache"):
            continue
        swa = attn_metadata.get(name.removesuffix(".indexer.k_cache") + ".swa_cache")
        if swa is None or swa.positions is None:
            continue
        if (
            index.global_metadata is not None
            or index.cache_seq_lens is None
            or not index.num_reqs
            or not index.num_input_tokens
        ):
            continue
        slots = swa.flat_slot_mapping
        positions = swa.positions[: index.num_input_tokens]
        if (
            positions.numel() != index.num_input_tokens
            or slots is None
            or slots.numel() < positions.numel()
            or not positions.is_contiguous()
            or not slots.is_contiguous()
        ):
            continue
        # The sign of the original SWA slot defines a live query. A real C2
        # query can have no compressed write slot on this token.
        row_key = (
            positions.data_ptr(),
            positions.numel(),
            slots.data_ptr(),
            index.query_start_loc.data_ptr(),
            index.num_reqs,
            index.cache_seq_lens.data_ptr(),
            index.compress_ratio,
        )
        table = index.block_table
        plane_key = row_key, table.data_ptr(), table.shape, table.stride(), index.storage_block_size
        if plane_key not in planes:
            planes[plane_key] = (DenseMQAPlan(group_id), positions, slots, index)
        if swa.flashmla_mqa_plans is None:
            swa.flashmla_mqa_plans = {}
        swa.flashmla_mqa_plans[name] = planes[plane_key][0]

    if not planes:
        return None

    def prepare():
        from vllm_ascend.third_party.deepgemm import load_deepgemm

        deep_gemm = load_deepgemm()
        schedules = {}
        for key, (plan, positions, slots, index) in planes.items():
            lengths = torch.empty_like(positions, dtype=torch.int32)
            visible, owners, pages = build_mqa_rows(
                positions, slots, index, topk, lengths, index.compress_ratio, index.storage_block_size
            )
            row_key = key[0]
            if row_key not in schedules:
                schedules[row_key] = deep_gemm.get_paged_mqa_logits_metadata(visible.unsqueeze(1), heads, owners)
            plan.inputs = visible, owners, pages, schedules[row_key]
            plan.topk_lengths = lengths

    return prepare


def paged_logits(
    views,
    query,
    scale,
    weights,
    positions,
    slots,
    metadata,
    max_context,
    topk,
    lengths,
    *,
    ratio=2,
    return_rows=False,
    plan=None,
):
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    deep_gemm = load_deepgemm()
    tokens, heads, _ = query.shape
    if (
        not supports_paged_inputs(query, scale, weights, positions, slots, metadata)
        or (lengths is not None and (not lengths.is_contiguous() or lengths.numel() != tokens))
        or max_context < topk
    ):
        return None
    if plan is None:
        visible, owners, table = build_mqa_rows(positions, slots, metadata, topk, lengths, ratio, views.shape[1])
        schedule = deep_gemm.get_paged_mqa_logits_metadata(visible.unsqueeze(1), heads, owners)
    else:
        visible, owners, table, schedule = plan.inputs
        if lengths is not None:
            lengths.copy_(plan.topk_lengths.view_as(lengths))
    bounds = visible.unsqueeze(1)
    packed_scale = (
        scale if scale.dtype == torch.int16 else scale.view(torch.int16).view(tokens * heads, 2).t().contiguous().t()
    )
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(
        (query.view(torch.int8).unsqueeze(1), packed_scale),
        views,
        weights.to(torch.bfloat16).contiguous(),
        bounds,
        table,
        schedule,
        max_context,
        owners,
        False,
    )
    return (scores, visible, owners, table) if return_rows else (scores, visible)


def select_c2_mqa(views, query, scale, weights, positions, slots, metadata, max_context, output, lengths, *, plan=None):
    from vllm_ascend.third_party import deep_select

    topk = output.shape[1]
    out_alignment = deep_select.get_stride_requirement()[1]
    if output.dtype != torch.int32 or output.stride(1) != 1 or output.stride(0) * output.element_size() % out_alignment:
        return None
    result = paged_logits(
        views, query, scale, weights, positions, slots, metadata, max_context, topk, lengths, plan=plan
    )
    if result is None:
        return None
    scores, visible = result
    deep_select.topk(
        scores,
        topk,
        end=visible,
        indices_type=torch.int32,
        idx_oob_fill_value=-1,
        return_value=False,
        output_idx=output,
    )
    return output


def _topk(scores, valid, output, *, sorted_index=False):
    from vllm_ascend.third_party import deep_select

    deep_select.topk(
        scores,
        output.shape[1],
        end=valid,
        sorted_index=sorted_index,
        indices_type=torch.int32,
        idx_oob_fill_value=-1,
        return_value=False,
        output_idx=output,
    )


def _make_candidates(scores, visible, candidates, block_size):
    from vllm_ascend.third_party import deepinfer_candidate_blocks as candidate_blocks

    rows, width = scores.shape
    blocks = (width + block_size - 1) // block_size
    alignment = 1024 // scores.element_size()
    stride = (blocks + alignment - 1) // alignment * alignment
    block_scores = scores.new_empty((rows, stride))
    block_counts = visible.new_empty(((rows + 3) // 4 * 4,))
    candidate_blocks.candidate_block_max_tl(width, block_size)(scores, visible, block_scores[:, :blocks], block_counts)
    _topk(block_scores, block_counts[:rows], candidates, sorted_index=True)
    compact = torch.empty_like(visible)
    candidate_blocks.get_candidate_compact_lens_tl(candidates.shape[1], block_size)(candidates, visible, compact)
    return compact


def _sparse_select(view, query, scale, weights, candidates, plan, block_size, output, lengths):
    from vllm_ascend.third_party import deepinfer_candidate_blocks as candidate_blocks
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    deep_gemm = load_deepgemm()

    visible, owners, pages, compact, schedule = plan
    packed_scale = scale.view(torch.int16).view(-1, 2)
    if schedule is None:
        schedule = deep_gemm.get_paged_sparse_mqa_logits_metadata(
            visible,
            pages,
            owners,
            view.shape[1],
            candidates,
            torch.int8,
            block_size,
        )
    logits = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (query.view(torch.int8).unsqueeze(1), packed_scale),
        view,
        weights.to(torch.bfloat16).contiguous(),
        schedule,
        candidates.shape[1],
        block_size,
    )
    _topk(logits, compact, output)
    candidate_blocks.restore_candidate_indices_inplace_tl(output.shape[1], candidates.shape[1], block_size, False)(
        output,
        candidates,
        compact,
    )
    if lengths is not None:
        torch.clamp(compact, max=output.shape[1], out=lengths.view_as(compact))
    return visible, owners, pages, compact, schedule


def select_c1_mqa(
    source_cache,
    source,
    layer,
    produce,
    block_size,
    query,
    scale,
    weights,
    positions,
    slots,
    metadata,
    max_context,
    shared,
    *,
    plan=None,
):
    from vllm_ascend.third_party import deep_select

    tokens = positions.numel()
    if produce:
        shared.flashmla_c1_plan = None
    if query is None or scale is None or slots is None:
        return None
    view = audited_page_view(source_cache[:2], source, ratio=1)
    if view is None or not supports_paged_inputs(query, scale, weights, positions, slots, metadata, dense=produce):
        return None
    candidates = shared.candidates[:tokens, 0, :]
    output = shared.topk_indices[:tokens]
    lengths = None if shared.topk_lengths is None else shared.topk_lengths[:tokens]
    alignment = deep_select.get_stride_requirement()[1]
    if (
        block_size not in (8, 16)
        or candidates.shape[1] % (view.shape[1] // block_size)
        or candidates.shape[1] * block_size > 32768
        or max_context < candidates.shape[1] * block_size
        or any(
            t.dtype != torch.int32 or not t.is_contiguous() or t.stride(0) * 4 % alignment for t in (candidates, output)
        )
    ):
        return None
    key = (view.data_ptr(), metadata.block_table.data_ptr(), metadata.cache_seq_lens.data_ptr(), tokens)
    if produce:
        scores, visible, owners, pages = paged_logits(
            view,
            query,
            scale,
            weights,
            positions,
            slots,
            metadata,
            max_context,
            output.shape[1],
            lengths,
            ratio=1,
            return_rows=True,
            plan=plan,
        )
        compact = _make_candidates(scores, visible, candidates, block_size)
        _topk(scores, visible, output)
        # Save the live table and the per-forward candidate order, then snapshot K on first use.
        shared.flashmla_c1_plan = key, (visible, owners, pages, compact, None), plan is not None
    else:
        state = shared.flashmla_c1_plan
        if state is None:
            return None
        if state[0] != key:
            raise RuntimeError("C1 candidate producer and consumers must share the same index K and page table")
        shared.flashmla_c1_plan = (
            key,
            _sparse_select(
                view,
                query,
                scale,
                weights,
                candidates,
                state[1],
                block_size,
                output,
                lengths,
            ),
            state[2],
        )
    if layer not in _observed:
        _observed.add(layer)
        _logger.info(
            "C1 %s MQA + DeepSelect selected for layer %s: %s page=%s candidates=%s",
            "dense producer" if produce else "sparse consumer",
            layer,
            tuple(query.shape),
            tuple(view.shape),
            tuple(candidates.shape),
        )
    return output


def _resolve_window_indices(q, metadata, window_size):
    indices = metadata.swa.ori_sparse_indices
    lengths = metadata.swa.ori_topk_length
    if indices is None or lengths is None:
        return build_window_indices_triton(
            metadata.positions[: q.shape[0]],
            window_size,
        )
    return indices[: q.shape[0]], lengths[: q.shape[0]]


def qsmla(
    q,
    ori_kv,
    cmp_kv,
    metadata,
    compressed_indices,
    *,
    window_size,
    sinks,
    softmax_scale,
    compressed_lengths=None,
):
    ori_indices, ori_lengths = _resolve_window_indices(q, metadata, window_size)
    has_cmp = cmp_kv is not None
    if has_cmp:
        cmp_indices = compressed_indices[:, None, :].to(torch.int32).contiguous()
        cmp_lengths = compressed_lengths
    else:
        cmp_indices = None
        cmp_lengths = None
    ratio = metadata.attention.compress_ratio if has_cmp else 0
    plans = metadata.swa.a5_smla_plans
    if plans is None or ratio not in plans:
        raise RuntimeError(f"A5 MLA plan c{ratio} was not prepared by the metadata builder")
    task_metadata = plans[ratio]
    wait_for_device_metadata(DeviceMetadataStage.ATTENTION, id(task_metadata))
    output, _ = ops.mixed_quant_sparse_flash_mla(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_indices,
        cmp_sparse_indices=cmp_indices,
        ori_block_table=metadata.swa.block_table,
        cmp_block_table=metadata.attention.block_table if has_cmp else None,
        cu_seqlens_q=metadata.swa.query_start_loc,
        seqused_ori_kv=metadata.swa.seq_lens,
        seqused_cmp_kv=metadata.attention.cache_seq_lens if has_cmp else None,
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths if has_cmp else None,
        sinks=sinks.detach().float().contiguous(),
        metadata=task_metadata,
        quant_mode=1,
        softmax_scale=softmax_scale,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
    )
    return output


def write_attention_cache(
    cache: torch.Tensor,
    flat_slots: torch.Tensor,
    values: torch.Tensor,
    *,
    kind: str,
) -> None:
    if kind == "cmp":
        cache_arg = cache
        group_size = 16
        quant_mode = "mxfp4_bf16"
    elif kind == "win":
        cache_arg = cache.view(torch.float8_e4m3fn)
        group_size = 32
        quant_mode = "mxfp8_bf16"
    else:
        raise ValueError(f"unsupported A5 cache kind: {kind}")
    torch.ops._C_ascend.kv_compress_epilog_v2(
        cache_arg,
        values.contiguous(),
        flat_slots.contiguous(),
        quant_group_size=group_size,
        quant_mode=quant_mode,
        round_scale=True,
        x_scale=1.0,
    )


def write_index_cache(
    cache: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
    coordinates: torch.Tensor,
    values: torch.Tensor,
    *,
    dense_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    folded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    return write_mxfp4_indexer_cache(values, coordinates, cache[0], cache[1], dense_query=dense_query, folded=folded)


class MixedQuantPackedCacheOps:
    """Packed mixed-quant cache ABI selected by the hardware adaptor."""

    build_packed_cache_slot_mapping = staticmethod(build_packed_cache_slot_mapping)
    build_window_indices = staticmethod(build_window_indices_triton)
    qsmla = staticmethod(qsmla)
    run_a5_indexer = staticmethod(run_a5_indexer)
    write_attention_cache = staticmethod(write_attention_cache)
    write_index_cache = staticmethod(write_index_cache)
    mixed_quant_sparse_flash_mla_metadata = staticmethod(ops.mixed_quant_sparse_flash_mla_metadata)
    quant_lightning_indexer_metadata = staticmethod(ops.quant_lightning_indexer_metadata)
