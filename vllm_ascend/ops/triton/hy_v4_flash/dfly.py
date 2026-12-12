# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 draft operators with out-of-place outputs and read-only inputs."""

import torch
import torch_npu
from torch.nn import functional as F
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

FP8 = torch.float8_e4m3fn

ATTENTION_BATCH_CHUNK = 8

# Elementwise residual programs retain the established 1024-element tile.
RESIDUAL_BLOCK = 1024
# C8 field copies reinterpret bytes as aligned 32-bit words, 16 rows per program.
_WORD_BYTES = torch.int32.itemsize
_GATHER_BLOCK_ROWS = 16
# Native QSFA ABI: per-tile quantization, index-only sparsity and absorbed MLA.
_QUANT_PER_TILE = 2
_SPARSE_INDICES_ONLY = 0
_MLA_ABSORB = 2
_COMBINED_SCALE = 1


@triton.jit
def _compact_c8_indices_kernel(
    selected_ptr,
    order_ptr,
    indices_ptr,
    lengths_ptr,
    active_ptr,
    QUERIES_PER_REQUEST: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SHARE_HISTORY: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    live = col < NUM_CANDIDATES
    selected_row = row * QUERIES_PER_REQUEST + QUERIES_PER_REQUEST - 1 if SHARE_HISTORY else row
    valid = live & (tl.load(selected_ptr + selected_row * NUM_CANDIDATES + col, live, -1) >= 0)
    rank = tl.cumsum(valid.to(tl.int32), 0) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    # Select complete C8 rows from flattened [batch, candidates, row_bytes].
    base = (row if SHARE_HISTORY else row // QUERIES_PER_REQUEST) * NUM_CANDIDATES
    tl.store(order_ptr + row * NUM_CANDIDATES + rank, base + col, valid)
    tl.store(order_ptr + row * NUM_CANDIDATES + col, base, live & (col >= count))
    # The final query contains the history followed by the entire causal block.
    # Earlier queries use shorter prefixes of that same packed row.
    first = row * QUERIES_PER_REQUEST if SHARE_HISTORY else row
    QUERIES_TO_WRITE: tl.constexpr = QUERIES_PER_REQUEST if SHARE_HISTORY else 1
    history_count = tl.maximum(count - QUERIES_PER_REQUEST, 0) if SHARE_HISTORY else count
    for query in tl.static_range(QUERIES_TO_WRITE):
        query_count = tl.minimum(history_count + query + 1, count)
        output = first + query
        native_index = tl.where(col < tl.maximum(query_count, 1), col, -1)
        tl.store(indices_ptr + output * NUM_CANDIDATES + col, native_index, live)
        tl.store(lengths_ptr + output, tl.maximum(query_count, 1))
        tl.store(active_ptr + output, query_count > 0)


def compact_draft_c8_rows(
    rows: torch.Tensor, selected: torch.Tensor, *, share_history: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return packed C8 rows, int32 indices/lengths and a live-query mask.

    Byte rows are [B, K, 656]; integer selections are [B, K] or [B, Q, K].
    Shared history uses the final query's union of causal candidates. Inputs
    are read-only, and every returned tensor has its own output storage.
    """
    if (
        rows.ndim != 3
        or rows.shape[-1] != C8_ROW_BYTES
        or rows.dtype not in (torch.uint8, torch.int8, FP8)
        or selected.ndim not in (2, 3)
        or selected.dtype not in (torch.int32, torch.int64)
        or rows.device != selected.device
        or selected.shape[0] != rows.shape[0]
        or selected.shape[-1] != rows.shape[1]
        or not rows.shape[0]
        or not rows.shape[1]
    ):
        raise ValueError("DFly compaction requires matching byte C8 rows and integer candidate selections")
    batch, candidates, row_bytes = rows.shape
    queries = selected.shape[1] if selected.ndim == 3 else 1
    if not 0 < queries <= candidates:
        raise ValueError("DFly compaction requires a nonempty query block that fits within the candidates")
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
    a_ptr,
    b_ptr,
    a_weight_ptr,
    b_weight_ptr,
    output_ptr,
    A_ROW_STRIDE: tl.constexpr,
    B_ROW_STRIDE: tl.constexpr,
    A_COL_STRIDE: tl.constexpr,
    B_COL_STRIDE: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    side = tl.program_id(1)
    col = tl.arange(0, BLOCK_SIZE)
    if side == 0:
        x = tl.load(a_ptr + row * A_ROW_STRIDE + col * A_COL_STRIDE, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(a_weight_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + EPS_A)
    else:
        x = tl.load(b_ptr + row * B_ROW_STRIDE + col * B_COL_STRIDE, col < HIDDEN_SIZE, 0).to(tl.float32)
        weight = tl.load(b_weight_ptr + col, col < HIDDEN_SIZE, 0).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(x * x, 0) / HIDDEN_SIZE + EPS_B)
    value = (x * inverse) * weight
    tl.store(output_ptr + row * (2 * HIDDEN_SIZE) + side * HIDDEN_SIZE + col, value, col < HIDDEN_SIZE)


@triton.jit
def _gated_residual_kernel(
    anchor_ptr,
    branch_ptr,
    gate_ptr,
    output_ptr,
    NUM_ELEMENTS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    ANCHOR_ROW_STRIDE: tl.constexpr,
    ANCHOR_COL_STRIDE: tl.constexpr,
    BRANCH_ROW_STRIDE: tl.constexpr,
    BRANCH_COL_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    live = index < NUM_ELEMENTS
    row = index // HIDDEN_SIZE
    col = index % HIDDEN_SIZE
    x = tl.load(anchor_ptr + row * ANCHOR_ROW_STRIDE + col * ANCHOR_COL_STRIDE, live, 0).to(tl.float32)
    y = tl.load(branch_ptr + row * BRANCH_ROW_STRIDE + col * BRANCH_COL_STRIDE, live, 0).to(tl.float32)
    gain = tl.load(gate_ptr + col * GATE_STRIDE, live, 0).to(tl.float32)
    update = (gain * y).to(branch_ptr.dtype.element_ty).to(tl.float32)
    tl.store(output_ptr + index, x + update, live)


def _validate_norm_inputs(hidden: torch.Tensor, residual: torch.Tensor, *norms) -> None:
    if (
        hidden.ndim != 2
        or hidden.shape != residual.shape
        or hidden.device != residual.device
        or not hidden.is_floating_point()
        or not residual.is_floating_point()
        or not hidden.shape[1]
    ):
        raise ValueError("DFly normalization requires floating-point matrices with matching shapes and devices")
    for norm in norms:
        weight = norm.weight
        if (
            weight.shape != (hidden.shape[1],)
            or weight.device != hidden.device
            or not weight.is_floating_point()
            or not weight.is_contiguous()
        ):
            raise ValueError("DFly normalization requires contiguous norm weights matching the hidden width and device")


def dual_rms_concat(a: torch.Tensor, b: torch.Tensor, norm_a, norm_b) -> torch.Tensor:
    """Normalize strided [T, H] inputs and return a fresh [T, 2H] tensor.

    Each norm supplies a contiguous weight [H] and variance_epsilon. Both
    halves are stored in a.dtype, without mutating inputs or norm weights.
    """
    _validate_norm_inputs(a, b, norm_a, norm_b)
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


def gated_residual(anchor: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Return anchor + gate * branch for strided [T, H] and gate [H].

    Round the product to branch.dtype before adding it to anchor. The result
    uses anchor.dtype and fresh storage; all three inputs remain read-only.
    """
    if (
        anchor.ndim != 2
        or anchor.shape != branch.shape
        or not anchor.shape[1]
        or gate.shape != (anchor.shape[1],)
        or any(t.device != anchor.device or not t.is_floating_point() for t in (anchor, branch, gate))
    ):
        raise ValueError("DFly gated residual requires matching floating-point matrices and a per-column gate")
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
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    normalized_ptr,
    updated_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_ROW_STRIDE: tl.constexpr,
    HIDDEN_COL_STRIDE: tl.constexpr,
    RESIDUAL_ROW_STRIDE: tl.constexpr,
    RESIDUAL_COL_STRIDE: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    live = col < HIDDEN_SIZE
    h = tl.load(hidden_ptr + row * HIDDEN_ROW_STRIDE + col * HIDDEN_COL_STRIDE, live, 0).to(tl.float32)
    r = tl.load(residual_ptr + row * RESIDUAL_ROW_STRIDE + col * RESIDUAL_COL_STRIDE, live, 0).to(tl.float32)
    value = (h + r).to(hidden_ptr.dtype.element_ty).to(tl.float32)
    value = tl.where(live, value, 0.0)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN_SIZE + EPSILON)
    weight = tl.load(weight_ptr + col, live, 0).to(tl.float32)
    tl.store(updated_ptr + row * HIDDEN_SIZE + col, value, live)
    tl.store(normalized_ptr + row * HIDDEN_SIZE + col, value * inverse * weight, live)


def rounded_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized and updated residual [T, H] without modifying inputs.

    The sum is rounded to hidden.dtype before the FP32 RMS reduction. This
    preserves the separate addition/norm's rounding and residual ownership.
    """
    _validate_norm_inputs(hidden, residual, norm)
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


def draft_swiglu_quant(gate_up: torch.Tensor, scale_alg: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CANN SwiGLU MXFP8 payload/scales without overwriting gate_up."""
    return torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scale_alg,
    )


def draft_c8_attention(
    query: torch.Tensor,
    rows: torch.Tensor,
    selected: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    block_size: int | None = None,
) -> torch.Tensor:
    """Attend to gathered byte C8 rows, retaining causal draft selections.

    Query is [B*Q, H, 576] and selections are [B, Q, K] (or Q=1 [B, K]).
    Without block_size, rows are per-query [B*Q, K, 656]; otherwise they hold
    one shared history per request [B, K, 656]. Return [B*Q, H, 512], keeping
    empty queries zero. Inputs remain read-only, including packed target KV.
    """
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


def draft_add_rms_norm(hidden: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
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


def c8_sparse_attention(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, **layout
) -> torch.Tensor:
    """Run CANN sparse MLA with one packed C8 tensor as both key and value."""
    from cann_ops_transformer import kv_quant_sparse_flash_attention

    context, _, _ = kv_quant_sparse_flash_attention(
        query,
        kv,
        kv,
        indices,
        scale,
        _QUANT_PER_TILE,
        _QUANT_PER_TILE,
        sparse_mode=_SPARSE_INDICES_ONLY,
        attention_mode=_MLA_ABSORB,
        quant_scale_repo_mode=_COMBINED_SCALE,
        tile_size=128,
        rope_head_dim=64,
        sinks=sink,
        **layout,
    )
    return context


def head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply [T, H, I] by [H, I, O], preserving the existing NPU dispatch."""
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)


def mla_attention_probs(
    query: torch.Tensor, latent: torch.Tensor, candidates: torch.Tensor, sink: torch.Tensor, scale: float
) -> torch.Tensor:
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


def cache_slots(block_table: torch.Tensor, block_size: int, positions: torch.Tensor) -> torch.Tensor:
    """Translate logical positions using one shared table or one table per request."""
    pages = positions // block_size
    if block_table.ndim == 1:
        blocks = block_table.index_select(0, pages.flatten()).view_as(positions)
    else:
        blocks = block_table.gather(1, pages)
    return blocks.long() * block_size + positions % block_size


@triton.jit
def _gather_paged_field_kernel(
    cache_ptr,
    table_ptr,
    positions_ptr,
    output_ptr,
    num_elements,
    positions_per_request,
    table_row_stride,
    PAGE_SIZE: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    FIRST_WORD: tl.constexpr,
    FIELD_WORDS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    j = tl.arange(0, BLOCK_COLS)
    pos = tl.load(positions_ptr + i, mask=i < num_elements, other=0)
    page = tl.load(
        table_ptr + (i // positions_per_request) * table_row_stride + pos // PAGE_SIZE, mask=i < num_elements, other=0
    )
    slot = page.to(tl.int64) * PAGE_SIZE + pos % PAGE_SIZE
    mask = (i[:, None] < num_elements) & (j[None, :] < FIELD_WORDS)
    values = tl.load(cache_ptr + slot[:, None] * ROW_WORDS + FIRST_WORD + j[None, :], mask=mask, other=0)
    tl.store(output_ptr + i[:, None] * FIELD_WORDS + j[None, :], values, mask=mask)


def gather_paged_field(
    cache: torch.Tensor, table: torch.Tensor, positions: torch.Tensor, page_size: int, start: int, end: int
) -> torch.Tensor:
    """Copy aligned byte fields from paged rows into new uint8 output storage.

    Cache is a dense byte matrix; table is [pages] or [B, pages] with dense
    columns. Positions are contiguous logical row IDs, valid for that table.
    Invalid IDs must be masked by the caller before this read-only operation.
    """
    if (
        cache.ndim != 2
        or cache.dtype not in (torch.uint8, torch.int8, FP8)
        or not cache.is_contiguous()
        or cache.shape[1] % _WORD_BYTES
        or cache.storage_offset() % _WORD_BYTES
        or not 0 <= start < end <= cache.shape[1]
        or start % _WORD_BYTES
        or end % _WORD_BYTES
        or page_size <= 0
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or table.dtype not in (torch.int32, torch.int64)
        or table.ndim not in (1, 2)
        or table.stride(-1) != 1
        or any(t.device != cache.device for t in (table, positions))
        or (positions.numel() and not table.shape[-1])
        or (table.ndim == 2 and (positions.ndim != 2 or positions.shape[0] > table.shape[0]))
    ):
        raise ValueError("DFly paged reads require aligned byte fields, integer IDs and a compatible page table")
    width = (end - start) // _WORD_BYTES
    output = torch.empty((*positions.shape, width), dtype=torch.int32, device=cache.device)
    if positions.numel():
        _gather_paged_field_kernel[(triton.cdiv(positions.numel(), _GATHER_BLOCK_ROWS),)](
            cache.view(torch.int32),
            table,
            positions,
            output,
            positions.numel(),
            positions.numel() if table.ndim == 1 else positions.shape[1],
            0 if table.ndim == 1 else table.stride(0),
            page_size,
            cache.shape[-1] // _WORD_BYTES,
            start // _WORD_BYTES,
            width,
            _GATHER_BLOCK_ROWS,
            triton.next_power_of_2(width),
        )
    return output.view(torch.uint8)
