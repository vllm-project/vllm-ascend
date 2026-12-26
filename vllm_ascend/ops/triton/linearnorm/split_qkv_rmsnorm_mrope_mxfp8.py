# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 packed prefill on Ascend 950. One launch on each side of QFA."""

from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice

# Use the existing split path for small prefill batches and decode.
MIN_PREFILL_TOKENS = 1024

# PA_NZ payloads use 32-channel fragments. A K-scale tile holds 16 rows of
# adjacent scale pairs, one scale per fragment. All packet elements are bytes.
_HEAD_DIM = 256
_ROTARY_DIM = 64
_PAGE_ROWS = 512
_MX_GROUP = 32
_SCALE_ROWS = 16
_GROUPS = _HEAD_DIM // _MX_GROUP
_SCALE_PAIRS = _GROUPS // 2
_INT32_LIMIT = 1 << 31

# Local (Q, KV) head counts with verified tiling. This is independent of PP size.
_HEAD_LAYOUTS = frozenset({(4, 1), (8, 1), (8, 2), (16, 1)})


@triton.jit
def _rotary_rows(
    positions,
    table,
    rows,
    n,
    stride,
    limit,
    ROWS: tl.constexpr,
    R: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # A zero axis stride maps all three axes to the same text position.
    col = tl.arange(0, R)
    lane = col % (R // 2)
    use_height = ((lane % 3) == 1) & (lane < 3 * HEIGHT)
    use_width = ((lane % 3) == 2) & (lane < 3 * WIDTH)
    axis = tl.where(use_height, 1, tl.where(use_width, 2, 0))
    valid = rows[:, None] < n
    pos = tl.load(positions + rows[:, None] + axis[None, :] * stride, valid, other=0)
    index = tl.minimum(tl.maximum(pos, 0), limit - 1).to(tl.int32) * R + col[None, :]
    values = tl.load(table + index, valid, other=0).to(tl.float32)
    cos = extract_slice(values, offsets=(0, 0), sizes=(ROWS, R // 2), strides=(1, 1))
    sin = extract_slice(values, offsets=(0, R // 2), sizes=(ROWS, R // 2), strides=(1, 1))
    return cos, sin


@triton.jit
def _rmsnorm_mrope(x, weight, cos, sin, EPS: tl.constexpr, M: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    values = x.to(tl.float32)
    inv = 1 / tl.sqrt(tl.sum(values * values, axis=1) / D + EPS)
    y = (values * inv[:, None]) * weight[None, :]
    a = extract_slice(y, offsets=(0, 0), sizes=(M, R // 2), strides=(1, 1))
    b = extract_slice(y, offsets=(0, R // 2), sizes=(M, R // 2), strides=(1, 1))
    left = (-b) * sin + a * cos
    right = a * sin + b * cos
    y = insert_slice(y, left, offsets=(0, 0), sizes=(M, R // 2), strides=(1, 1))
    return insert_slice(y, right, offsets=(0, R // 2), sizes=(M, R // 2), strides=(1, 1))


@triton.jit
def _mx_groups(x):
    # Default DynamicMxQuant scale_alg=0. Extract floor(log2(amax))
    # directly from FP32, then subtract E4M3's maximum exponent.
    peak = tl.max(tl.abs(x), axis=1)
    exponent = tl.maximum((peak.to(tl.int32, bitcast=True) >> 23) - 8, 1)
    inverse_scale = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    normalized = x * inverse_scale[:, None]
    data = tl.minimum(tl.maximum(normalized, -448.0), 448.0).to(tl.float8e4nv)
    return data.to(tl.uint8, bitcast=True), tl.where(peak == 0, 0, exponent).to(tl.uint8)


@triton.jit
def _store_kv_tile(
    k_cache,
    v_cache,
    k_scale_cache,
    slots,
    k8,
    v8,
    scales,
    head,
    start,
    n,
    pages,
    pitch,
    D: tl.constexpr,
    TILE: tl.constexpr,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
):
    # PA_NZ payload [head, group, row, channel] and K scale
    # [head, row tile, group pair, row within tile, pair lane].
    GROUPS: tl.constexpr = D // GROUP
    HEAD_BYTES: tl.constexpr = PAGE * D
    SCALE_HEAD_BYTES: tl.constexpr = PAGE * GROUPS
    SCALE_TILE_BYTES: tl.constexpr = TILE * GROUPS
    rows = start + tl.arange(0, TILE)
    slot = tl.load(slots + rows, mask=rows < n, other=-1)
    first = tl.load(slots + start)
    contiguous = tl.sum((slot == first + tl.arange(0, TILE)).to(tl.int32), 0) == TILE
    # TILE divides PAGE. An aligned complete tile fits in one physical page.
    if first >= 0 and first < pages * PAGE and first % TILE == 0 and contiguous:
        page_base = (first // PAGE).to(tl.int64) * pitch
        first_row = first % PAGE
        offsets = tl.arange(0, GROUPS)[:, None] * (PAGE * GROUP) + tl.arange(0, TILE * GROUP)[None, :]
        tile_offsets = page_base + head * HEAD_BYTES + first_row * GROUP + offsets
        kt = tl.permute(k8.reshape(TILE, GROUPS, GROUP), (1, 0, 2)).reshape(GROUPS, TILE * GROUP)
        vt = tl.permute(v8.reshape(TILE, GROUPS, GROUP), (1, 0, 2)).reshape(GROUPS, TILE * GROUP)
        tl.store(k_cache + tile_offsets, kt)
        tl.store(v_cache + tile_offsets, vt)
        packed = tl.permute(scales.reshape(TILE, GROUPS // 2, 2), (1, 0, 2))
        scale_tile_base = page_base + head * SCALE_HEAD_BYTES + (first_row // TILE) * SCALE_TILE_BYTES
        tl.store(k_scale_cache + scale_tile_base + tl.arange(0, SCALE_TILE_BYTES), packed.reshape(SCALE_TILE_BYTES))
    else:
        page = tl.maximum(slot, 0) // PAGE
        page_rows = tl.maximum(slot, 0) % PAGE
        valid = (slot >= 0) & (page < pages)
        page_bases = page.to(tl.int64) * pitch
        channels = tl.arange(0, D)
        column = (channels // GROUP) * (PAGE * GROUP) + channels % GROUP
        scatter_offsets = (page_bases + head * HEAD_BYTES + page_rows * GROUP)[:, None] + column[None, :]
        tl.store(k_cache + scatter_offsets, k8.reshape(TILE, D), valid[:, None])
        tl.store(v_cache + scatter_offsets, v8, valid[:, None])
        group = tl.arange(0, GROUPS)
        scale_row_bases = (
            page_bases + head * SCALE_HEAD_BYTES + (page_rows // TILE) * SCALE_TILE_BYTES + (page_rows % TILE) * 2
        )
        scale_column = (group // 2) * (TILE * 2) + group % 2
        tl.store(
            k_scale_cache + scale_row_bases[:, None] + scale_column[None, :],
            scales.reshape(TILE, GROUPS),
            valid[:, None],
        )


@triton.jit(do_not_specialize=["n", "pages", "stride", "limit", "pitch"])
def _split_qkv_rmsnorm_mrope_mxfp8_kernel(
    projection,
    q_weight,
    k_weight,
    rotary_table,
    v_reciprocal,
    slots,
    positions,
    stride,
    limit,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    q_out,
    scale_out,
    gate_out,
    k_cache,
    v_cache,
    k_scale_cache,
    n,
    pages,
    pitch,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
):
    GROUPS: tl.constexpr = D // GROUP
    PROJECTION_WIDTH: tl.constexpr = (HQ + HK) * 2 * D
    qw = tl.load(q_weight + tl.arange(0, D))
    kw = tl.load(k_weight + tl.arange(0, D))
    qw = (qw.to(tl.float32) + 1.0).to(qw.dtype)
    kw = (kw.to(tl.float32) + 1.0).to(kw.dtype)
    # Each Q tile covers 32 heads across all rows.
    for i in range(tl.program_id(0), tl.cdiv(n, Q_TILE), tl.num_programs(0)):
        q_rows = i * Q_TILE + tl.arange(0, Q_TILE)
        c, s = _rotary_rows(positions, rotary_table, q_rows, n, stride, limit, Q_TILE, R, HEIGHT, WIDTH)
        qg = tl.load(
            projection + q_rows[:, None] * PROJECTION_WIDTH + tl.arange(0, HQ * 2 * D)[None, :],
            q_rows[:, None] < n,
            other=0,
        ).reshape(Q_TILE * HQ, 2 * D)
        q = extract_slice(qg, offsets=(0, 0), sizes=(Q_TILE * HQ, D), strides=(1, 1))
        gate = extract_slice(qg, offsets=(0, D), sizes=(Q_TILE * HQ, D), strides=(1, 1))
        tl.store(
            gate_out + q_rows[:, None] * (HQ * D) + tl.arange(0, HQ * D)[None, :],
            gate.reshape(Q_TILE, HQ * D),
            q_rows[:, None] < n,
        )
        cq = tl.broadcast_to(c[:, None, :], (Q_TILE, HQ, R // 2)).reshape(Q_TILE * HQ, R // 2)
        sq = tl.broadcast_to(s[:, None, :], (Q_TILE, HQ, R // 2)).reshape(Q_TILE * HQ, R // 2)
        y = _rmsnorm_mrope(q, qw, cq, sq, EPS, Q_TILE * HQ, D, R)
        q8, qs = _mx_groups(y.to(tl.bfloat16).to(tl.float32).reshape(Q_TILE * HQ * GROUPS, GROUP))
        tl.store(
            q_out + q_rows[:, None] * (HQ * D) + tl.arange(0, HQ * D)[None, :],
            q8.reshape(Q_TILE, HQ * D),
            q_rows[:, None] < n,
        )
        tl.store(
            scale_out + q_rows[:, None] * (HQ * GROUPS) + tl.arange(0, HQ * GROUPS)[None, :],
            qs.reshape(Q_TILE, HQ * GROUPS),
            q_rows[:, None] < n,
        )

    # Each iteration handles one KV head and one scale tile, masking the tail.
    for j in range(tl.program_id(0), tl.cdiv(n, KV_TILE) * HK, tl.num_programs(0)):
        head = j % HK
        start = (j // HK) * KV_TILE
        kv_rows = start + tl.arange(0, KV_TILE)
        d = tl.arange(0, D)
        ck, sk = _rotary_rows(positions, rotary_table, kv_rows, n, stride, limit, KV_TILE, R, HEIGHT, WIDTH)
        k = tl.load(
            projection + kv_rows[:, None] * PROJECTION_WIDTH + (2 * HQ + head) * D + d[None, :],
            kv_rows[:, None] < n,
            other=0,
        )
        v = tl.load(
            projection + kv_rows[:, None] * PROJECTION_WIDTH + (2 * HQ + HK + head) * D + d[None, :],
            kv_rows[:, None] < n,
            other=0,
        )
        v_scale = tl.load(v_reciprocal + head * D + d).to(tl.float32)
        z = _rmsnorm_mrope(k, kw, ck, sk, EPS, KV_TILE, D, R)
        k8, ks = _mx_groups(z.to(tl.bfloat16).to(tl.float32).reshape(KV_TILE * GROUPS, GROUP))
        val = v.to(tl.float32) * v_scale[None, :]
        v8 = tl.minimum(tl.maximum(val, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        _store_kv_tile(
            k_cache,
            v_cache,
            k_scale_cache,
            slots,
            k8,
            v8,
            ks,
            head,
            start,
            n,
            pages,
            pitch,
            D,
            KV_TILE,
            GROUP,
            PAGE,
        )


@triton.jit(do_not_specialize=["size"])
def _qfa_sigmoid_mul_kernel(x, gate, out, size, BLOCK: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(size, BLOCK), tl.num_programs(0)):
        index = i * BLOCK + tl.arange(0, BLOCK)
        valid = index < size
        values = tl.load(x + index, mask=valid, other=0.0)
        logits = tl.load(gate + index, mask=valid, other=0.0)
        # Match the original BF16 sigmoid boundary before multiplying.
        weight = tl.sigmoid(logits.to(tl.float32)).to(logits.dtype)
        tl.store(out + index, values * weight, mask=valid)


def _valid_packet(cache, hk, device):
    if not isinstance(cache, (tuple, list)) or len(cache) != 4:
        return False
    if not all(isinstance(t, torch.Tensor) and t.device == device for t in cache):
        return False
    kc, ks, vc, vs = cache
    pages = kc.shape[0] if kc.ndim else 0
    payload_bytes = _PAGE_ROWS * _HEAD_DIM
    scale_bytes = _PAGE_ROWS * _GROUPS
    v_scale_shape = (pages, hk, _HEAD_DIM // _SCALE_ROWS, _PAGE_ROWS // (2 * _MX_GROUP), _SCALE_ROWS, 2)
    return (
        0 < pages * _PAGE_ROWS < _INT32_LIMIT
        and kc.shape == vc.shape == (pages, hk, _GROUPS, _PAGE_ROWS, _MX_GROUP)
        and ks.shape == (pages, hk, _PAGE_ROWS // _SCALE_ROWS, _SCALE_PAIRS, _SCALE_ROWS, 2)
        and vs.shape == v_scale_shape
        and vs.dtype == torch.uint8
        and vs.stride(0) == kc.stride(0)
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and ks.dtype == torch.uint8
        and kc.stride() == vc.stride()
        and kc.stride(0) == ks.stride(0) >= hk * payload_bytes
        and kc.stride()[1:] == (payload_bytes, _PAGE_ROWS * _MX_GROUP, _MX_GROUP, 1)
        and ks.stride()[1:] == (scale_bytes, _SCALE_ROWS * _GROUPS, _SCALE_ROWS * 2, 2, 1)
    )


def _prepare_outputs(out, n, hq, device, inputs):
    """Allocate or validate the same three layouts before any cache write."""
    specs = (
        ((hq, _HEAD_DIM), torch.float8_e4m3fn),
        ((hq, _SCALE_PAIRS, 2), torch.uint8),
        ((hq * _HEAD_DIM,), torch.bfloat16),
    )
    if out is None:
        return tuple(torch.empty((n, *tail), device=device, dtype=dtype) for tail, dtype in specs)
    if not isinstance(out, tuple) or len(out) != len(specs):
        return None

    # Shared storage could race the reads or stores of another vector core.
    storage = {t.untyped_storage().data_ptr() for t in inputs}
    for buf, (tail, dtype) in zip(out, specs, strict=True):
        if (
            not isinstance(buf, torch.Tensor)
            or buf.device != device
            or buf.dtype != dtype
            or buf.shape[1:] != tail
            or buf.shape[0] < n
            or not buf.is_contiguous()
        ):
            return None
        ptr = buf.untyped_storage().data_ptr()
        if ptr in storage:
            return None
        storage.add(ptr)
    return tuple(buf if buf.shape[0] == n else buf[:n] for buf in out)


def triton_split_qkv_rmsnorm_mrope_mxfp8(
    x,
    qw,
    kw,
    positions,
    table,
    inv,
    slots,
    cache,
    *,
    hq,
    hk,
    eps,
    sections,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare TND Q, scale bytes and gate and write owned KV slots.

    Optional caller-owned buffers may have extra rows. Only the live prefix is
    returned and written. Unsupported layouts decline before any mutation.
    """
    launch = plan_mxfp8_prefill(
        x, qw, kw, positions, table, inv, slots, cache, hq=hq, hk=hk, eps=eps, sections=sections, out=out
    )
    return None if launch is None else launch()


def plan_mxfp8_prefill(
    x, qw, kw, positions, table, inv, slots, cache, *, hq, hk, eps, sections, out=None
) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    """Validate before entering a KV transfer boundary. Only the returned call writes cache."""
    if x.ndim != 2 or (hq, hk) not in _HEAD_LAYOUTS:
        return None
    if not _valid_packet(cache, hk, x.device):
        return None
    n = x.shape[0]
    if not (
        n >= MIN_PREFILL_TOKENS
        and x.numel() < _INT32_LIMIT
        and x.shape[1] == (hq + hk) * 2 * _HEAD_DIM
        and qw.shape == kw.shape == (_HEAD_DIM,)
        and table.ndim == 2
        and table.shape[1] == _ROTARY_DIM
        and 0 < table.numel() < _INT32_LIMIT
        and len(sections) == 3
        and min(sections) >= 0
        and sum(sections) == _ROTARY_DIM // 2
        and x.dtype == qw.dtype == kw.dtype == table.dtype == torch.bfloat16
        and positions.shape in ((n,), (3, n))
        and positions.stride(-1) == 1
        and positions.dtype in (torch.int32, torch.int64)
        and slots.shape == (n,)
        and slots.dtype in (torch.int32, torch.int64)
        and inv.shape == (hk * _HEAD_DIM,)
        and inv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and all(t.is_contiguous() for t in (x, qw, kw, table, inv, slots))
        and all(t.device == x.device for t in (qw, kw, positions, table, inv, slots))
    ):
        return None
    outputs = _prepare_outputs(out, n, hq, x.device, (x, qw, kw, positions, table, inv, slots, *cache))
    if outputs is None:
        return None

    def launch():
        q, qs, gate = outputs
        kc, ks, vc, _ = cache
        _split_qkv_rmsnorm_mrope_mxfp8_kernel[(get_vectorcore_num(),)](
            projection=x,
            q_weight=qw,
            k_weight=kw,
            rotary_table=table,
            v_reciprocal=inv,
            slots=slots,
            positions=positions,
            stride=positions.stride(0) if positions.ndim == 2 else 0,
            limit=table.shape[0],
            HEIGHT=sections[1],
            WIDTH=sections[2],
            q_out=q.view(torch.uint8),
            scale_out=qs,
            gate_out=gate,
            k_cache=kc.view(torch.uint8),
            v_cache=vc.view(torch.uint8),
            k_scale_cache=ks,
            n=n,
            pages=kc.shape[0],
            pitch=kc.stride(0),
            EPS=eps,
            HQ=hq,
            HK=hk,
            D=_HEAD_DIM,
            R=_ROTARY_DIM,
            # Keep the Q tile at 32 heads in total to bound local scratch space.
            Q_TILE=32 // hq,
            KV_TILE=_SCALE_ROWS,
            GROUP=_MX_GROUP,
            PAGE=_PAGE_ROWS,
        )
        return outputs

    return launch


def triton_qfa_sigmoid_mul(x, gate, out):
    """Fuse BF16 sigmoid and multiply directly into the live output rows."""
    if not (
        x.ndim == 3
        and x.shape[2] == _HEAD_DIM
        and gate.shape == (x.shape[0], x.shape[1] * _HEAD_DIM)
        and out.ndim == 3
        and out.shape[1:] == x.shape[1:]
        and out.shape[0] >= x.shape[0]
        and x.device == gate.device == out.device
        and x.dtype == gate.dtype == out.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.is_contiguous()
        and out.is_contiguous()
        and 0 < x.numel() < _INT32_LIMIT
    ):
        raise ValueError("Expected contiguous BF16 TND output and matching flattened gate")
    block = 8192
    _qfa_sigmoid_mul_kernel[(get_vectorcore_num(),)](x, gate, out, x.numel(), block)
    return out


def apply_qfa_output_gate(attention: torch.Tensor, gate: torch.Tensor, *, padded_tokens: int) -> torch.Tensor:
    """Gate the native TND view into a flat projection input with zeroed padding."""
    out = attention.new_empty((padded_tokens, *attention.shape[1:]))
    # The gate only writes live rows, but projection consumes the padded batch.
    if padded_tokens > attention.shape[0]:
        out[attention.shape[0] :].zero_()
    return triton_qfa_sigmoid_mul(attention, gate, out).flatten(1)
