# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch_npu
from torch.nn import functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

FP8 = torch.float8_e4m3fn

ATTENTION_BATCH_CHUNK = 8

RESIDUAL_BLOCK = 1024


@triton.jit
def _compact_c8_indices_kernel(
    selected,
    order,
    indices,
    lengths,
    active,
    queries: tl.constexpr,
    candidates: tl.constexpr,
    block: tl.constexpr,
    share_history: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < candidates
    selected_row = row * queries + queries - 1 if share_history else row
    valid = live & (tl.load(selected + selected_row * candidates + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # Select complete C8 rows from flattened [batch, candidates, row_bytes].
    base = (row if share_history else row // queries) * candidates
    tl.store(order + row * candidates + rank, base + col, valid)
    tl.store(order + row * candidates + col, base, live & (col >= count))
    # The final query contains the history followed by the entire causal block.
    # Earlier queries use shorter prefixes of that same packed row.
    first = row * queries if share_history else row
    num_queries: tl.constexpr = queries if share_history else 1
    history_count = tl.maximum(count - queries, 0) if share_history else count
    for query in tl.static_range(num_queries):
        query_count = tl.minimum(history_count + query + 1, count)
        output = first + query
        native_index = tl.where(col < tl.maximum(query_count, 1), col, -1)
        tl.store(indices + output * candidates + col, native_index, live)
        tl.store(lengths + output, tl.maximum(query_count, 1))
        tl.store(active + output, query_count > 0)


def compact_draft_c8_rows(rows, selected, *, share_history=False):
    """Pack valid candidate rows before calling the native sparse attention API."""
    batch, candidates, row_bytes = rows.shape
    queries = selected.shape[1] if selected.ndim == 3 else 1
    count = batch * queries
    packed_rows = batch if share_history else count
    order = torch.empty(packed_rows * candidates, device=rows.device, dtype=torch.int32)
    indices = torch.empty((count, candidates), device=rows.device, dtype=torch.int32)
    lengths = torch.empty(count, device=rows.device, dtype=torch.int32)
    active = torch.empty(count, device=rows.device, dtype=torch.bool)
    _compact_c8_indices_kernel[(packed_rows,)](
        selected.contiguous(),
        order,
        indices,
        lengths,
        active,
        queries,
        candidates,
        triton.next_power_of_2(candidates),
        share_history,
    )
    packed = rows.flatten(0, 1).index_select(0, order).view(packed_rows, candidates, row_bytes)
    return packed, indices[:, None, None, :], lengths, active


@triton.jit
def _dual_rms_concat_kernel(
    a,
    b,
    wa,
    wb,
    out,
    a_stride: tl.constexpr,
    b_stride: tl.constexpr,
    a_col: tl.constexpr,
    b_col: tl.constexpr,
    width: tl.constexpr,
    eps_a: tl.constexpr,
    eps_b: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, block)
    if side == 0:
        x = tl.load(a + row * a_stride + col * a_col, col < width, 0).to(tl.float32)
        weight = tl.load(wa + col, col < width, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / width + eps_a)
    else:
        x = tl.load(b + row * b_stride + col * b_col, col < width, 0).to(tl.float32)
        weight = tl.load(wb + col, col < width, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / width + eps_b)
    value = (x * inverse) * weight
    tl.store(out + row * (2 * width) + side * width + col, value, col < width)


@triton.jit
def _gated_residual_kernel(
    anchor,
    branch,
    gate,
    out,
    count: tl.constexpr,
    width: tl.constexpr,
    anchor_row: tl.constexpr,
    anchor_col: tl.constexpr,
    branch_row: tl.constexpr,
    branch_col: tl.constexpr,
    gate_stride: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    live = index < count
    row = index // width
    col = index % width
    x = tl.load(anchor + row * anchor_row + col * anchor_col, live, 0).to(tl.float32)
    y = tl.load(branch + row * branch_row + col * branch_col, live, 0).to(tl.float32)
    gain = tl.load(gate + col * gate_stride, live, 0).to(tl.float32)
    update = (gain * y).to(branch.dtype.element_ty).to(tl.float32)
    tl.store(out + index, x + update, live)


def dual_rms_concat(a, b, norm_a, norm_b):
    rows, width = a.shape
    output = torch.empty((rows, 2 * width), device=a.device, dtype=a.dtype)
    _dual_rms_concat_kernel[(rows, 2)](
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        output,
        a.stride(0),
        b.stride(0),
        a.stride(1),
        b.stride(1),
        width,
        norm_a.variance_epsilon,
        norm_b.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return output


def gated_residual(anchor, branch, gate):
    output = torch.empty(anchor.shape, device=anchor.device, dtype=anchor.dtype)
    _gated_residual_kernel[(triton.cdiv(anchor.numel(), RESIDUAL_BLOCK),)](
        anchor,
        branch,
        gate,
        output,
        anchor.numel(),
        anchor.shape[-1],
        anchor.stride(0),
        anchor.stride(1),
        branch.stride(0),
        branch.stride(1),
        gate.stride(0),
        RESIDUAL_BLOCK,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _rounded_add_rms_kernel(
    hidden,
    residual,
    gamma,
    normalized,
    updated,
    width: tl.constexpr,
    hs0: tl.constexpr,
    hs1: tl.constexpr,
    rs0: tl.constexpr,
    rs1: tl.constexpr,
    epsilon: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < width
    h = tl.load(hidden + row * hs0 + col * hs1, live, 0).to(tl.float32)
    r = tl.load(residual + row * rs0 + col * rs1, live, 0).to(tl.float32)
    value = (h + r).to(hidden.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / width + epsilon)
    weight = tl.load(gamma + col, live, 0).to(tl.float32)
    tl.store(updated + row * width + col, value, live)
    tl.store(normalized + row * width + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden, residual, norm):
    rows, width = hidden.shape
    normalized = torch.empty((rows, width), device=hidden.device, dtype=hidden.dtype)
    updated = torch.empty_like(normalized)
    _rounded_add_rms_kernel[(rows,)](
        hidden,
        residual,
        norm.weight,
        normalized,
        updated,
        width,
        hidden.stride(0),
        hidden.stride(1),
        residual.stride(0),
        residual.stride(1),
        norm.variance_epsilon,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return normalized, updated


def draft_swiglu_quant(gate_up, scale_alg):
    return torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scale_alg,
    )


def draft_c8_attention(query, rows, selected, sink, scale, *, block_size=None):
    """Fuse packed C8 dequantization and attention on gathered draft candidates."""
    rows, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=block_size is not None)
    batch, width = rows.shape[:2]
    if block_size is None:
        packed = rows.view(batch, width, 1, C8_ROW_BYTES)
        block_table = None
        layout_kv = "BSND"
    else:
        # The original KV pages include sidecars. Page the compacted staging
        # buffer so every query in the request reads the same physical rows.
        pages_per_req = triton.cdiv(width, block_size)
        rows = F.pad(rows, (0, 0, 0, pages_per_req * block_size - width))
        packed = rows.view(-1, block_size, 1, C8_ROW_BYTES)
        block_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=rows.device)
        block_table = block_table.view(batch, pages_per_req).repeat_interleave(selected.shape[1], dim=0)
        layout_kv = "PA_BSND"
    result = c8_sparse_attention(
        query[:, None].contiguous(),
        packed.view(FP8),
        indices,
        sink.contiguous(),
        scale,
        actual_seq_lengths_kv=lengths,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv=layout_kv,
        block_table=block_table,
    )
    return result[:, 0].masked_fill(~active[:, None, None], 0)


def draft_add_rms_norm(hidden, residual, norm):
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        not is_950()
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm)


# DFly-local readers keep this runtime independent of the target backend.
TRANSPOSE_BMM_MAX_TOKENS = 65536
_LATENT, _ROPE_BYTES, _SCALE_BYTES = 512, 128, 16


def c8_sparse_attention(query, kv, indices, sink, scale, **layout):
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
    from cann_ops_transformer import kv_quant_sparse_flash_attention

    context, _, _ = kv_quant_sparse_flash_attention(
        query,
        kv,
        kv,
        indices,
        scale,
        2,
        2,
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        sinks=sink,
        **layout,
    )
    return context


def _head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # [tokens, heads, in] x [heads, in, out] -> [tokens, heads, out].
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)


def mla_attention_probs(query, latent, candidates, sink, scale):
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs


def dequantize_c8_rows(packed: torch.Tensor) -> torch.Tensor:
    """Restore selected packed MLA rows to FP32 for eager attention."""
    nope, rope, scales = packed.split((_LATENT, _ROPE_BYTES, _SCALE_BYTES), dim=-1)
    scales = scales.view(torch.float32)
    nope = nope.view(torch.float8_e4m3fn).float().unflatten(-1, (scales.shape[-1], -1))
    latent = (nope * scales.unsqueeze(-1)).flatten(-2)
    return torch.cat((latent, rope.view(torch.bfloat16).float()), dim=-1)


def cache_slots(block_table, block_size, positions):
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


@triton.jit
def _gather_paged_field(
    cache,
    table,
    positions,
    out,
    count,
    per_batch,
    table_stride,
    page_size: tl.constexpr,
    row_words: tl.constexpr,
    first: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    i = tl.program_id(0) * rows + tl.arange(0, rows)
    j = tl.arange(0, cols)
    pos = tl.load(positions + i, mask=i < count, other=0)
    page = tl.load(table + (i // per_batch) * table_stride + pos // page_size, mask=i < count, other=0)
    slot = page.to(tl.int64) * page_size + pos % page_size
    mask = (i[:, None] < count) & (j[None, :] < width)
    values = tl.load(cache + slot[:, None] * row_words + first + j[None, :], mask=mask, other=0)
    tl.store(out + i[:, None] * width + j[None, :], values, mask=mask)


def gather_paged_field(cache, table, positions, page_size, start, end):
    width = (end - start) // 4
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    if positions.numel():
        _gather_paged_field[(triton.cdiv(positions.numel(), 16),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            page_size,
            cache.shape[-1] // 4,
            start // 4,
            width,
            16,
            triton.next_power_of_2(width),
        )
    return output.view(torch.uint8)
