# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the existing V4.1 split MXFP4 index pages with the #35 paged MQA ABI."""

import logging
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_logger = logging.getLogger(__name__)
_audited = set()
_selected = set()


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


def audit_selection(source, selected, query, scale, weights):
    marker = (source, selected is not None)
    if marker in _selected:
        return
    _selected.add(marker)
    if selected is not None:
        _logger.info("C2 MQA + DeepSelect selected for %s: query=%s", source, tuple(query.shape))
    else:
        _logger.warning(
            "C2 MQA inputs use fallback for %s: query=%s/%s scale=%s/%s weights=%s/%s",
            source,
            tuple(query.shape),
            query.dtype,
            tuple(scale.shape),
            scale.dtype,
            tuple(weights.shape),
            weights.dtype,
        )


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


def select(views, query, scale, weights, positions, slots, metadata, max_context, output, lengths, *, plan=None):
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
