# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""D-side C1 indexer using the #35 and original DeepInfer operators."""

import logging

import torch

from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_c2_indexer import (
    audited_page_view,
    paged_logits,
    supports_paged_inputs,
)

_logger = logging.getLogger(__name__)
_observed = set()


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


def select_c1(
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
