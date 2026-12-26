"""Pool projected C2 pairs before updating the ring.

Tail writes and leading residual reads may access the same slot.
"""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS


@triton.jit
def _pooled_blocked(
    group_idx,
    start_pos,
    seg_row_base,
    cache_row,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_idx,
    offs_h,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
    KV_STRIDE: tl.constexpr = 0,
    SCORE_STRIDE: tl.constexpr = 0,
):
    """Pool a group in chunks using three passes: max, denominator and weighted sum.

    The group covers global tokens
    [group_idx*RATIO, (group_idx+1)*RATIO). For seg_off >= 0, read projection
    row seg_row_base+seg_off; negative offsets read leading residuals from
    cache[cache_row, token_pos % CACHE_SIZE]. PCP prefers the gathered
    predecessor row, falling back to the cache when its index is -1.
    """
    # Keep masked history lanes inside the projection allocation. Ascend may
    # form a DMA address for a masked lane before applying the load mask.
    # The original masks and ring selection still supply all history values.
    history_ptr = cache_ptr + cache_row * CACHE_SIZE * 2 * HEAD_DIM
    history_slot_stride = 2 * HEAD_DIM
    if HAS_PREV_ROWS:
        if prev_row_idx >= 0:
            # Only residual lanes read this row; broadcast the gathered predecessor.
            history_ptr = prev_rows_ptr + prev_row_idx * 2 * HEAD_DIM
            history_slot_stride = 0
    score_max = tl.full((HEAD_DIM,), -float("inf"), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * (SCORE_STRIDE or HEAD_DIM) + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        slot = token_pos % CACHE_SIZE
        score_cache = tl.load(
            history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
            mask=(row_valid & (seg_off < 0))[:, None],
            other=0.0,
        )
        score = tl.where(in_seg[:, None], score_seg, score_cache)
        score = tl.where(row_valid[:, None], score, -float("inf"))
        score_max = tl.maximum(score_max, tl.max(score, axis=0))
    exp_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * (SCORE_STRIDE or HEAD_DIM) + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        slot = token_pos % CACHE_SIZE
        score_cache = tl.load(
            history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
            mask=(row_valid & (seg_off < 0))[:, None],
            other=0.0,
        )
        score = tl.where(in_seg[:, None], score_seg, score_cache)
        score = tl.where(row_valid[:, None], score, -float("inf"))
        exp_sum += tl.sum(tl.exp(score - score_max[None, :]), axis=0)
    pooled = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for chunk0 in range(0, RATIO_PAD, CHUNK_ROWS):
        rows = chunk0 + tl.arange(0, CHUNK_ROWS)
        row_valid = rows < RATIO
        token_pos = group_idx * RATIO + rows
        seg_off = token_pos - start_pos
        in_seg = seg_off >= 0
        score_seg = tl.load(
            score_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * (SCORE_STRIDE or HEAD_DIM) + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        slot = token_pos % CACHE_SIZE
        score_cache = tl.load(
            history_ptr + slot[:, None] * history_slot_stride + HEAD_DIM + offs_h[None, :],
            mask=(row_valid & (seg_off < 0))[:, None],
            other=0.0,
        )
        score = tl.where(in_seg[:, None], score_seg, score_cache)
        score = tl.where(row_valid[:, None], score, -float("inf"))
        prob = tl.exp(score - score_max[None, :]) / exp_sum[None, :]
        kv_seg = tl.load(
            kv_ptr + (seg_row_base + tl.maximum(seg_off, 0))[:, None] * (KV_STRIDE or HEAD_DIM) + offs_h[None, :],
            mask=(row_valid & in_seg)[:, None],
            other=0.0,
        )
        slot = token_pos % CACHE_SIZE
        kv_cache = tl.load(
            history_ptr + slot[:, None] * history_slot_stride + offs_h[None, :],
            mask=(row_valid & (seg_off < 0))[:, None],
            other=0.0,
        )
        kv_vals = tl.where(in_seg[:, None], kv_seg, kv_cache)
        pooled += tl.sum(prob * kv_vals, axis=0)
    return pooled


@triton.jit(do_not_specialize=["total_group_slots", "group_slots_per_batch", "num_batch", "num_cache_blocks"])
def _pool_kernel(
    out_ptr,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_indices_ptr,
    meta_ptr,  # Packed [start_pos | used_len | out_row_offset | seg_row_base]
    block_table_ptr,
    total_group_slots,
    group_slots_per_batch,  # Group slots per batch: ceil(max_used_len / RATIO)
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    HAS_PREV_ROWS: tl.constexpr,
    KV_STRIDE: tl.constexpr = 0,
    SCORE_STRIDE: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    for task_id in range(pid, total_group_slots, tl.num_programs(0)):
        batch = task_id // group_slots_per_batch
        local_group = task_id - batch * group_slots_per_batch
        start_pos = tl.load(meta_ptr + batch)  # [0, num_batch)
        used_len = tl.load(meta_ptr + num_batch + batch)  # [num_batch, 2*num_batch)
        groups_in_batch = (start_pos + used_len) // RATIO - start_pos // RATIO
        # A ring page is 32 * 2 * HEAD_DIM FP32 elements. At page 65536 the
        # element offset exceeds INT32_MAX; widen before pointer arithmetic.
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
        valid = local_group < groups_in_batch
        valid = valid & (cache_row > 0) & (cache_row < num_cache_blocks)
        if valid:
            group_idx = start_pos // RATIO + local_group
            seg_row_base = tl.load(meta_ptr + 3 * num_batch + batch)  # [3*num_batch, 4*num_batch)
            rows = tl.arange(0, CHUNK_ROWS)
            token_pos = group_idx * RATIO + rows
            seg_off = token_pos - start_pos
            # Leading residual count; nonzero only when local_group == 0.
            residual = start_pos - group_idx * RATIO
            cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
            if residual > 0:
                prev_row_idx = -1
                if HAS_PREV_ROWS:
                    prev_row_idx = tl.load(prev_row_indices_ptr + batch).to(tl.int64)
                pooled = _pooled_blocked(
                    group_idx,
                    start_pos,
                    seg_row_base,
                    cache_row,
                    kv_ptr,
                    score_ptr,
                    cache_ptr,
                    prev_rows_ptr,
                    prev_row_idx,
                    offs_h,
                    CACHE_SIZE,
                    HEAD_DIM,
                    RATIO,
                    RATIO_PAD,
                    CHUNK_ROWS,
                    HAS_PREV_ROWS,
                    KV_STRIDE,
                    SCORE_STRIDE,
                )
            else:
                score = tl.load(
                    score_ptr + (seg_row_base + seg_off)[:, None] * (SCORE_STRIDE or HEAD_DIM) + offs_h[None, :]
                )
                score_max = tl.max(score, axis=0)
                e = tl.exp(score - score_max[None, :])
                exp_sum = tl.sum(e, axis=0)
                prob = e / exp_sum[None, :]
                kv_vals = tl.load(
                    kv_ptr + (seg_row_base + seg_off)[:, None] * (KV_STRIDE or HEAD_DIM) + offs_h[None, :]
                )
                pooled = tl.sum(prob * kv_vals, axis=0)
            # Keep Aurora's existing RMSNorm outside this kernel. Place
            # each completed pair at its original completion-token row.
            out_row = seg_row_base + (group_idx + 1) * RATIO - 1 - start_pos
            tl.store(out_ptr + out_row * HEAD_DIM + offs_h, pooled.to(tl.bfloat16))


@triton.jit(do_not_specialize=["total_write_slots", "write_slots_per_batch", "num_batch", "num_cache_blocks"])
def _cache_update_kernel(
    kv_ptr,
    score_ptr,
    cache_ptr,
    meta_ptr,
    block_table_ptr,
    total_write_slots,
    write_slots_per_batch,  # Write slots per batch: min(max_used_len, CACHE_SIZE)
    num_batch,
    num_cache_blocks,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_STRIDE: tl.constexpr = 0,
    SCORE_STRIDE: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    offs_h = tl.arange(0, HEAD_DIM)
    for task_id in range(pid, total_write_slots, tl.num_programs(0)):
        batch = task_id // write_slots_per_batch
        write_idx = task_id - batch * write_slots_per_batch
        used_len = tl.load(meta_ptr + num_batch + batch)
        tail_count = used_len if used_len < CACHE_SIZE else CACHE_SIZE
        # Keep the cache element offset 64-bit for high physical page IDs.
        cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
        valid = write_idx < tail_count
        valid = valid & (cache_row > 0) & (cache_row < num_cache_blocks)
        if valid:
            token_in_seg = used_len - tail_count + write_idx  # write_idx-th token in the segment tail
            proj_row = tl.load(meta_ptr + 3 * num_batch + batch) + token_in_seg
            token_pos = tl.load(meta_ptr + batch) + token_in_seg
            slot = token_pos % CACHE_SIZE
            cache_row = tl.load(block_table_ptr + batch).to(tl.int64)
            kv_vals = tl.load(kv_ptr + proj_row * (KV_STRIDE or HEAD_DIM) + offs_h)
            score_vals = tl.load(score_ptr + proj_row * (SCORE_STRIDE or HEAD_DIM) + offs_h)
            tl.store(cache_ptr + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM + offs_h, kv_vals)
            tl.store(cache_ptr + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM + HEAD_DIM + offs_h, score_vals)


_CUBE_CORE_NUM = None  # AI core count, cached after the first query


def _cube_core_num():
    """Return the device AI core count used for grid parallelism.

    multi_processor_count counts vector cores (twice num_aicore), so it
    cannot be used as the upper bound.
    """
    global _CUBE_CORE_NUM
    if _CUBE_CORE_NUM is None:
        driver = triton.runtime.driver

        _CUBE_CORE_NUM = driver.active.utils.get_device_properties(torch.npu.current_device())["num_aicore"]
    return _CUBE_CORE_NUM


@triton.jit(do_not_specialize=["num_writes", "num_requests"])
def _write_pcp_ring_rows_kernel(
    kv_score_rows_ptr,
    ring_state_ptr,
    ring_metadata_ptr,
    source_row_indices_ptr,
    request_indices_ptr,
    token_offsets_ptr,
    num_writes,
    num_requests,
    NUM_BLOCKS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    RING_ROWS: tl.constexpr,
):
    write_idx = tl.program_id(0)
    columns = tl.arange(0, ROW_WIDTH)
    request_idx = tl.load(request_indices_ptr + write_idx, mask=write_idx < num_writes, other=-1)
    if (write_idx < num_writes) & (request_idx >= 0) & (request_idx < num_requests):
        block_idx = tl.load(ring_metadata_ptr + 4 * num_requests + request_idx).to(tl.int64)
        num_tokens = tl.load(ring_metadata_ptr + num_requests + request_idx)
        if (block_idx > 0) & (block_idx < NUM_BLOCKS) & (num_tokens > 0):
            source_row_idx = tl.load(source_row_indices_ptr + write_idx).to(tl.int64)
            start_pos = tl.load(ring_metadata_ptr + request_idx)
            token_offset = tl.load(token_offsets_ptr + write_idx)
            ring_slot = (start_pos + token_offset) % RING_ROWS
            kv_score_row = tl.load(kv_score_rows_ptr + source_row_idx * ROW_WIDTH + columns)
            tl.store(ring_state_ptr + (block_idx * RING_ROWS + ring_slot) * ROW_WIDTH + columns, kv_score_row)


def write_pcp_ring_rows(
    gathered_kv_scores, ring_state, ring_metadata, source_row_indices, request_indices, token_offsets
):
    """Write request-relative rows using rejection-corrected device ring starts."""
    if source_row_indices.numel():
        _write_pcp_ring_rows_kernel[(source_row_indices.numel(),)](
            gathered_kv_scores,
            ring_state,
            ring_metadata,
            source_row_indices,
            request_indices,
            token_offsets,
            num_writes=source_row_indices.numel(),
            num_requests=ring_metadata.shape[1],
            NUM_BLOCKS=ring_state.shape[0],
            ROW_WIDTH=ring_state.shape[-1],
            RING_ROWS=STATE_RING_ROWS,
        )


def compressor_from_projected(
    kv, scores, state_cache, metadata, out, *, max_query_len, num_cores, prev_rows, prev_row_indices
):
    """Pool C2 into token-aligned BF16 rows; PCP updates the ring after gathering.

    metadata is contiguous device INT32 [5, requests]: start positions, used
    lengths, output bases (reserved), input bases, and actual global block IDs.
    Controls must be bounded by the input rows and request table; padded requests
    have used length and block ID zero. No tensor contents are read by the host.
    With prev_rows, chunk predecessors come from the gather or the old ring,
    and the caller writes the global request tails after all local reads.
    """
    if kv.dtype != torch.float32 or scores.dtype != torch.float32 or state_cache.dtype != torch.float32:
        raise ValueError("Aurora projections and ring state must be FP32")
    if kv.ndim != 2 or scores.shape != kv.shape:
        raise ValueError("Expected matching [tokens, width] projections")
    tokens, width = kv.shape
    if width < 1 or width & (width - 1):
        raise ValueError("Compressor width must be a positive power of two")
    if state_cache.ndim != 3 or state_cache.shape[1:] != (STATE_RING_ROWS, 2 * width):
        raise ValueError(f"Expected [blocks, {STATE_RING_ROWS}, 2*width] ring state")
    if out.dtype != torch.bfloat16 or out.shape != kv.shape:
        raise ValueError("Expected token-aligned BF16 pooled output")
    if metadata.dtype != torch.int32 or metadata.ndim != 2 or metadata.shape[0] != 5:
        raise ValueError("Expected INT32 [5, requests] device metadata")
    tensors = [kv, scores, state_cache, metadata, out]
    if (prev_rows is None) != (prev_row_indices is None):
        raise ValueError("Expected both gathered rows and predecessor indices, or neither")
    if prev_rows is not None:
        if prev_rows.dtype != torch.float32 or prev_rows.ndim != 2 or prev_rows.shape[1] != 2 * width:
            raise ValueError("Expected FP32 [gathered rows, 2*width] projections")
        if prev_row_indices.dtype != torch.int64 or prev_row_indices.shape != (metadata.shape[1],):
            raise ValueError("Expected one INT64 predecessor index per local chunk")
        tensors.extend((prev_rows, prev_row_indices))
    if not all(t.is_contiguous() for t in tensors[2:]) or any(
        t.stride(-1) != 1 or t.stride(0) < width for t in (kv, scores)
    ):
        raise ValueError("C2 projection rows must be dense and ring pages and controls must be contiguous")
    if not all(t.device == kv.device for t in tensors):
        raise ValueError("Compressor tensors must share one device")
    if num_cores <= 0 or not 0 <= max_query_len <= tokens:
        raise ValueError("Invalid compressor launch bounds")
    out.zero_()
    batches = metadata.shape[1]
    if tokens == 0 or batches == 0 or max_query_len == 0:
        return out
    if kv.device.type != "npu":
        raise ValueError("Projected Triton compressor requires an NPU")
    groups = (max_query_len + 1) // 2
    writes = min(max_query_len, STATE_RING_ROWS)
    # Same-stream launch order is required: residual reads precede ring writes.
    _pool_kernel[(min(num_cores, batches * groups),)](
        out,
        kv,
        scores,
        state_cache,
        prev_rows,
        prev_row_indices,
        metadata,
        metadata[4],
        batches * groups,
        groups,
        batches,
        num_cache_blocks=state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        KV_STRIDE=kv.stride(0),
        SCORE_STRIDE=scores.stride(0),
        RATIO=2,
        RATIO_PAD=2,
        CHUNK_ROWS=2,
        HAS_PREV_ROWS=prev_rows is not None,
    )
    if prev_rows is not None:
        return out
    _cache_update_kernel[(min(num_cores, batches * writes),)](
        kv,
        scores,
        state_cache,
        metadata,
        metadata[4],
        batches * writes,
        writes,
        batches,
        num_cache_blocks=state_cache.shape[0],
        CACHE_SIZE=STATE_RING_ROWS,
        HEAD_DIM=width,
        KV_STRIDE=kv.stride(0),
        SCORE_STRIDE=scores.stride(0),
    )
    return out
