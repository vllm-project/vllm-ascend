# SPDX-License-Identifier: Apache-2.0
"""Opt-in A3 key 33 for C8 split-page prefill. No stream or host synchronization."""

from dataclasses import dataclass

import torch

N, B, W, END = 16384, 128, 1040, 1024
WORKSPACE = 64 * 1024**2


@dataclass
class Plan:
    pages: tuple[torch.Tensor, ...]
    table: torch.Tensor | None = None
    capacity: int = 0


def plan(pages, query_cpu, lengths_cpu, tokens):
    # Called only on the result of _c8_score_pages for these exact CPU lengths.
    if tokens != N or pages is None or pages[0].shape != (N // B, W):
        return None
    if query_cpu.device.type != "cpu" or lengths_cpu.device.type != "cpu":
        return None
    if query_cpu.shape != lengths_cpu.shape or query_cpu.ndim != 1:
        return None
    # vLLM sorts owners by scheduled query length. Only their individual
    # causal bounds matter. Never change the order of _c8_score_pages.
    consumed = 0
    for q, end in zip(query_cpu.tolist(), lengths_cpu.tolist(), strict=True):
        if q <= 0 or q % B or end % B or end - q < 16 * B or end > END * B:
            return None
        consumed += q
    return Plan(pages) if consumed == N else None


def _valid(t, dev, dtype, shape, fmt):
    return (
        t.device == dev
        and t.dtype == dtype
        and t.shape == shape
        and t.is_contiguous()
        and t.data_ptr() % 32 == 0
        and fmt(t) in (0, 2)
    )


def _table(p, capacity):
    if p.table is None:
        table, _, _, first = p.pages
        # Live pages are owned by the same vLLM cache pool as in standard. Never expose
        # stale future slots, even if their unused physical IDs contain padding.
        columns = torch.arange(W, dtype=torch.int32, device=table.device)
        p.table = table.masked_fill(columns[None, :] > first[:, None], 0)
        p.capacity = capacity
    return p.table if p.capacity == capacity else None


def try_score(p, iq, kv, mask):
    dev = iq.device
    if dev.type != "npu" or dev.index != torch.npu.current_device():
        return None
    try:
        import torch_npu

        from vllm_ascend.models.minimax_m3.ops.a3_prefill.queue import msa
    except ImportError:
        return None
    from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _quantize_index_int8

    return _run(p, iq, kv, mask, _quantize_index_int8, msa, torch_npu.get_npu_format)


def _run(p, iq, kv, mask, quantize, enqueue, fmt):
    dev = iq.device
    if iq.dtype != torch.bfloat16 or iq.shape != (N, 1, B):
        return None
    if mask is None or mask.device != dev or mask.dtype != torch.int8 or mask.shape != (2048, 2048):
        return None
    if not isinstance(kv, (tuple, list)) or len(kv) != 2 or kv[0].ndim != 3 or kv[1].ndim != 3:
        return None
    # Same views as _as_ascendc_index_kv_cache and _index_key_scale.
    k, ks = kv[0].unsqueeze(2), kv[1].transpose(1, 2)
    capacity = k.shape[0]
    if not END <= capacity < (2**31 // (B * B)):
        return None
    table, cu, lengths, first = p.pages
    specs = (
        (k, torch.int8, (capacity, B, 1, B)),
        (ks, torch.float32, (capacity, 1, B)),
        (table, torch.int32, (B, W)),
        (cu, torch.int32, (B + 1,)),
        (lengths, torch.int32, (B,)),
        (first, torch.int32, (B,)),
    )
    if not all(_valid(t, dev, dtype, shape, fmt) for t, dtype, shape in specs):
        return None
    table = _table(p, capacity)
    if table is None or not _valid(table, dev, torch.int32, (B, W), fmt):
        return None
    q, qs = quantize(iq)
    if not _valid(q, dev, torch.int8, (N, 1, B), fmt) or not _valid(qs, dev, torch.float32, (N, 1), fmt):
        return None
    scores = torch.empty((N, W), dtype=torch.float32, device=dev)
    ids = torch.empty((1, N, 16), dtype=torch.int32, device=dev)
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev)
    if any(t.data_ptr() % 32 or fmt(t) not in (0, 2) for t in (scores, ids, scratch)):
        return None
    counts = scratch[-4 * N :].view(torch.int32).view(1, N)
    # The queue must copy the addresses and enqueue phase 0 on the current torch
    # stream before returning. Never retry after a possibly partial submission.
    inputs = (q, k, qs, ks, table, cu, lengths, first, scores, ids, scratch)
    enqueue([int(t.data_ptr()) for t in inputs], 2)
    return ids, counts
