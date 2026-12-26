# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunked verification for GLM KDA RecoverSSM."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

CHUNKED_VERIFY_MIN_WINDOW = 3
CHUNKED_VERIFY_MAX_WINDOW = 6
CHUNKED_VERIFY_HEAD_DIM = 128
CHUNKED_VERIFY_HEAD_COUNTS = (8, 16, 32, 64)
CHUNKED_VERIFY_MIN_REQUEST_HEADS = 128
_TOKEN_TILE = 8
_PROBE_WIDTH = 4 * _TOKEN_TILE


def _supports_request_grid(batch: int, heads: int, window: int) -> bool:
    return (
        CHUNKED_VERIFY_MIN_WINDOW <= window <= CHUNKED_VERIFY_MAX_WINDOW
        and heads in CHUNKED_VERIFY_HEAD_COUNTS
        and batch * heads >= CHUNKED_VERIFY_MIN_REQUEST_HEADS
    )


@triton.jit
def _prepare_chunked_verify(
    query_ptr,
    key_ptr,
    gate_ptr,
    beta_ptr,
    a_log,
    bias,
    offsets,
    pages,
    decay_cache,
    normalized_key_cache,
    probes,
    coefficients,
    rates_ptr,
    stride_q: tl.constexpr,
    stride_k: tl.constexpr,
    stride_gate: tl.constexpr,
    stride_beta: tl.constexpr,
    stride_offsets: tl.constexpr,
    stride_pages: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    LOWER: tl.constexpr,
    NULL_PAGE: tl.constexpr,
):
    item = tl.program_id(0)
    batch = item // H
    head = item % H
    t = tl.arange(0, T)
    d = tl.arange(0, D)
    start = tl.load(offsets + batch * stride_offsets).to(tl.int32)
    end = tl.load(offsets + (batch + 1) * stride_offsets).to(tl.int32)
    tokens = start + t
    valid = (tokens < end) & (t < WINDOW)
    feature = head * D + d[None, :]
    query = tl.load(query_ptr + tokens[:, None] * stride_q + feature, valid[:, None], 0).to(tl.float32)
    key = tl.load(key_ptr + tokens[:, None] * stride_k + feature, valid[:, None], 0).to(tl.float32)
    gate = tl.load(gate_ptr + tokens[:, None] * stride_gate + feature, valid[:, None], 0).to(tl.float32)
    beta = tl.load(beta_ptr + tokens * stride_beta + head, valid, 0).to(tl.float32)
    rates = tl.sigmoid(beta)
    tl.store(rates_ptr + item * T + t, rates)

    q_sq = tl.sum(query * query, axis=1)
    k_sq = tl.sum(key * key, axis=1)
    query *= tl.rsqrt(tl.where(q_sq > 0.0, q_sq, 1.0))[:, None] * (D**-0.5)
    key *= tl.rsqrt(tl.where(k_sq > 0.0, k_sq, 1.0))[:, None]
    a = tl.exp(tl.load(a_log + head))
    bias_row = tl.load(bias + head * D + d)
    log_decay = LOWER * tl.sigmoid((gate + bias_row[None, :]) * a)
    live = tl.load(pages + batch * stride_pages) > NULL_PAGE
    record_mask = valid[:, None] & live
    cache_offset = (item * WINDOW + t[:, None]) * D + d[None, :]
    tl.store(decay_cache + cache_offset, tl.exp(log_decay), record_mask)
    tl.store(normalized_key_cache + cache_offset, key, record_mask)
    log_prefix = tl.cumsum(tl.where(valid[:, None], log_decay, 0.0), axis=0)
    prefix = tl.exp(log_prefix)
    weighted_key = key * prefix
    weighted_query = query * prefix

    packed = probes + item * P * D + t[:, None] * D + d[None, :]
    high_key = weighted_key.to(tl.bfloat16)
    high_query = weighted_query.to(tl.bfloat16)
    tl.store(packed, high_key)
    tl.store(packed + T * D, high_query)
    tl.store(packed + 2 * T * D, (weighted_key - high_key.to(tl.float32)).to(tl.bfloat16))
    tl.store(packed + 3 * T * D, (weighted_query - high_query.to(tl.float32)).to(tl.bfloat16))

    # Store [source, target], so the elimination step loads a contiguous column.
    # Multiply the key coefficient by the target's beta once per request/head.
    source = key * tl.exp(-log_prefix)
    key_pair = tl.sum(source[:, None, :] * weighted_key[None, :, :], axis=2)
    query_pair = tl.sum(source[:, None, :] * weighted_query[None, :, :], axis=2)
    address = coefficients + item * (2 * T * T) + t[:, None] * T + t[None, :]
    target_live = valid[None, :]
    tl.store(address, tl.where((t[:, None] < t[None, :]) & target_live, key_pair * rates[None, :], 0.0))
    tl.store(address + T * T, tl.where((t[:, None] <= t[None, :]) & target_live, query_pair, 0.0))


@triton.jit
def _project_chunked_verify(
    state,
    page_ids,
    probes,
    result,
    stride_state_page,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_pages,
    H: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    NULL_PAGE: tl.constexpr,
):
    item = tl.program_id(0)
    page_id = tl.load(page_ids + item // H * stride_pages).to(tl.int64)
    # Use page zero for the load. The solve masks invalid rows using the original ID.
    page = tl.where(page_id > NULL_PAGE, page_id, 0)
    head = item % H
    value = tl.arange(0, D)
    key = tl.arange(0, D)
    probe = tl.arange(0, P)
    # Load contiguous (P, D) probes and contiguous [V, K] state, then dot(left, state.T).
    left = tl.load(probes + item * P * D + probe[:, None] * D + key[None, :])
    state_base = state + page * stride_state_page + head * stride_state_head
    s_vk = tl.load(state_base + value[:, None] * stride_state_v + key[None, :] * stride_state_k)
    result_tile = tl.dot(left, tl.trans(s_vk), out_dtype=tl.float32)
    tl.store(result + (item * P + probe[:, None]) * D + value[None, :], result_tile)


@triton.jit
def _solve_chunked_verify(
    key,
    value,
    rates_ptr,
    offsets,
    pages,
    coeffs,
    projected,
    output,
    correction,
    records,
    stride_k: tl.constexpr,
    stride_v: tl.constexpr,
    stride_out: tl.constexpr,
    stride_offsets: tl.constexpr,
    stride_pages: tl.constexpr,
    stride_cb,
    stride_ch,
    stride_ct,
    stride_cv,
    stride_rb,
    stride_rh,
    stride_rt,
    stride_rk,
    H: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    NULL_PAGE: tl.constexpr,
    WRITE_KG: tl.constexpr = True,
):
    item = tl.program_id(0)
    batch = item // H
    head = item % H
    live = tl.load(pages + batch * stride_pages) > NULL_PAGE
    d = tl.arange(0, D)
    step = tl.arange(0, T)
    start = tl.load(offsets + batch * stride_offsets).to(tl.int32)
    end = tl.load(offsets + (batch + 1) * stride_offsets).to(tl.int32)
    tokens = start + step
    feature = head * D + d[None, :]
    locations = tokens[:, None] * stride_out + feature
    valid = ((tokens < end) & (step < WINDOW))[:, None]
    history = coeffs + item * 2 * T * T
    probe = projected + (item * P + step[:, None]) * D + d[None, :]
    key_base = tl.load(probe) + tl.load(probe + 2 * T * D)
    query_base = tl.load(probe + T * D) + tl.load(probe + 3 * T * D)
    rates = tl.load(rates_ptr + item * T + step)
    residual = (tl.load(value + tokens[:, None] * stride_v + feature, valid, 0).to(tl.float32) - key_base) * rates[
        :, None
    ]
    result = query_base
    saved = tl.full((T, D), 0.0, tl.float32)
    for s in tl.static_range(0, WINDOW):
        update = tl.sum(tl.where(step[:, None] == s, residual, 0.0), axis=0)
        saved = tl.where(step[:, None] == s, update[None, :], saved)
        a = tl.load(history + s * T + step)
        b = tl.load(history + T * T + s * T + step)
        residual -= a[:, None] * update[None, :]
        result += b[:, None] * update[None, :]
    tl.store(output + locations, tl.where(live, result, 0.0), valid)
    valid = valid & live
    corr = correction + batch * stride_cb + head * stride_ch + step[:, None] * stride_ct
    tl.store(corr + d[None, :] * stride_cv, saved, valid)
    if WRITE_KG:
        key_rows = tl.load(key + tokens[:, None] * stride_k + feature, valid, 0)
        record = records + batch * stride_rb + head * stride_rh + step[:, None] * stride_rt
        tl.store(record + d[None, :] * stride_rk, key_rows, valid)


@dataclass(frozen=True)
class KDAChunkedVerifyWorkspace:
    max_requests: int
    heads: int
    probes: torch.Tensor
    projections: torch.Tensor
    coefficients: torch.Tensor
    rates: torch.Tensor

    @classmethod
    def allocate(cls, max_requests: int, heads: int, device: torch.device) -> "KDAChunkedVerifyWorkspace":
        items = max_requests * heads
        return cls(
            max_requests,
            heads,
            torch.empty((items, _PROBE_WIDTH, CHUNKED_VERIFY_HEAD_DIM), dtype=torch.bfloat16, device=device),
            torch.empty((items, _PROBE_WIDTH, CHUNKED_VERIFY_HEAD_DIM), dtype=torch.float32, device=device),
            torch.empty((items, 2, _TOKEN_TILE, _TOKEN_TILE), dtype=torch.float32, device=device),
            torch.empty((items, _TOKEN_TILE), dtype=torch.float32, device=device),
        )

    @classmethod
    def for_worker(
        cls, max_requests: int, heads: int, device: torch.device, *, window: int
    ) -> "KDAChunkedVerifyWorkspace | None":
        if not _supports_request_grid(max_requests, heads, window):
            return None
        # Keep graph-visible addresses stable and share one allocation across KDA layers.
        return current_workspace_manager().get_persistent_resource(
            (cls, max_requests, heads),
            lambda: cls.allocate(max_requests, heads, device),
        )

    def supports(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        checkpoint: torch.Tensor,
        batch: int,
        window: int,
        lower_bound: float | None,
    ) -> bool:
        return (
            _supports_request_grid(batch, self.heads, window)
            and q.shape[2:] == (self.heads, CHUNKED_VERIFY_HEAD_DIM)
            and v.shape[-1] == CHUNKED_VERIFY_HEAD_DIM
            and q.dtype == k.dtype == v.dtype == checkpoint.dtype == torch.bfloat16
            and checkpoint.shape[0] > 0
            and self.probes.device == q.device
            and batch <= self.max_requests
            and lower_bound is not None
            and -5.0 <= lower_bound < 0.0
        )


def launch_kda_chunked_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    bias: torch.Tensor,
    lower_bound: float,
    checkpoint: torch.Tensor,
    correction: torch.Tensor,
    records: torch.Tensor,
    offsets: torch.Tensor,
    pages: torch.Tensor,
    out: torch.Tensor,
    workspace: KDAChunkedVerifyWorkspace,
    *,
    batch: int,
    window: int,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    write_key_gate: bool = True,
) -> None:
    grid = (batch * workspace.heads,)
    heads = workspace.heads
    dim = CHUNKED_VERIFY_HEAD_DIM
    _prepare_chunked_verify[grid](
        q,
        k,
        gate,
        beta,
        a_log,
        bias,
        offsets,
        pages,
        decay_cache,
        normalized_key_cache,
        workspace.probes,
        workspace.coefficients,
        workspace.rates,
        q.stride(1),
        k.stride(1),
        gate.stride(1),
        beta.stride(1),
        offsets.stride(0),
        pages.stride(0),
        heads,
        dim,
        window,
        _TOKEN_TILE,
        _PROBE_WIDTH,
        lower_bound,
        NULL_BLOCK_ID,
    )
    _project_chunked_verify[grid](
        checkpoint,
        pages,
        workspace.probes,
        workspace.projections,
        *checkpoint.stride(),
        pages.stride(0),
        heads,
        dim,
        _PROBE_WIDTH,
        NULL_BLOCK_ID,
    )
    _solve_chunked_verify[grid](
        k,
        v,
        workspace.rates,
        offsets,
        pages,
        workspace.coefficients,
        workspace.projections,
        out,
        correction,
        records,
        k.stride(1),
        v.stride(1),
        out.stride(1),
        offsets.stride(0),
        pages.stride(0),
        *correction.stride(),
        *records.stride(),
        heads,
        dim,
        window,
        _TOKEN_TILE,
        _PROBE_WIDTH,
        NULL_BLOCK_ID,
        WRITE_KG=write_key_gate,
    )
