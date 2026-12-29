# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token mapping and variable-length request planning for 310P QSA."""

from dataclasses import replace
from itertools import groupby
from typing import NamedTuple

import torch
from vllm.models.qwen4_exp.common import qsa_indexer

from vllm_ascend.models.qwen4_exp.attention_dispatch import QSARequest


def build_qsa_metadata(common_attn_metadata, token_to_req_buffer, *args, **kwargs):
    """Populate only this QSA batch's mapping before the upstream Torch builder."""
    common = common_attn_metadata
    if common._token_to_req_indices_cache is None:
        # Adaptive verification can change individual boundaries on device.
        mapped = int(common.query_start_loc_cpu[-1])
        total = max(mapped, common.num_actual_tokens)
        if total > token_to_req_buffer.shape[0]:
            raise ValueError("QSA token mapping exceeds buffer capacity")
        ends = common.query_start_loc[1:].cpu()
        tokens = torch.arange(mapped, dtype=ends.dtype)
        out = token_to_req_buffer[:total]
        out[:mapped].copy_(torch.searchsorted(ends, tokens, right=True))
        out[mapped:].zero_()
        common._token_to_req_indices_cache = out
    return qsa_indexer._build_qsa_metadata_torch(common, token_to_req_buffer, *args, **kwargs)


# Split packed calls at request boundaries and cap the total number of queries.
LI_MAX_TOKENS = 4096
LI_MAX_REQUESTS = 256
LI_MAX_CONTEXT = 131088


def validate_context_length(length):
    if length > LI_MAX_CONTEXT:
        raise ValueError(f"310P LightningIndexer supports at most {LI_MAX_CONTEXT} tokens per request")


def validate_index_pages(width, table_width):
    if width not in (96, 128, 160) or not 1 <= table_width <= 512:
        raise ValueError("310P LightningIndexer requires 96/128/160 groups per page and 1-512 logical pages")


def _bounded_batches(requests):
    batch = []
    for request in requests:
        if len(batch) == LI_MAX_REQUESTS or (batch and request.query_end - batch[0].query_start > LI_MAX_TOKENS):
            yield batch
            batch = []
        while request.query_end - request.query_start > LI_MAX_TOKENS:
            end = request.query_start + LI_MAX_TOKENS
            yield [replace(request, query_end=end)]
            request = replace(request, query_start=end)
        batch.append(request)
    if batch:
        yield batch


class NativeBatch(NamedTuple):
    prefill: bool
    span: slice
    reqs: slice | list[int]
    cu_q: torch.Tensor
    seq_kv: torch.Tensor
    cu_q_cpu: torch.Tensor
    seq_kv_cpu: torch.Tensor
    lengths: tuple[int, int | None, int | None]


def native_batches(plan, device):
    """Pack adjacent Prefill or Decode requests, preserving sparse page-table row IDs."""
    bases, requests = plan
    for prefill, requests_in_phase in groupby(requests, key=lambda r: r.is_prefill):
        for batch in _bounded_batches(requests_in_phase):
            start = batch[0].query_start
            span = slice(start, batch[-1].query_end)
            lengths = [bases[r.request_index] + r.query_end for r in batch]
            offsets = [0] + [r.query_end - start for r in batch]
            cu_cpu = torch.tensor(offsets, dtype=torch.int64, device="cpu")
            kv_cpu = torch.tensor(lengths, dtype=torch.int32, device="cpu")
            widths = [r.query_end - r.query_start for r in batch]
            fixed_q = widths[0] if prefill and len(set(widths)) == 1 else None
            fixed_kv = lengths[0] if prefill and len(set(lengths)) == 1 else None
            ids = [r.request_index for r in batch]
            reqs = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
            info = max(widths), fixed_q, fixed_kv
            yield NativeBatch(prefill, span, reqs, cu_cpu.to(device), kv_cpu.to(device), cu_cpu, kv_cpu, info)


def _device_rows(raw, phases):
    """Read actual request boundaries once, retaining the original page-table row IDs."""
    tokens = raw.num_actual_tokens
    positions = raw.logical_positions[:tokens]
    offsets = raw.query_start_loc
    if positions.device.type == "npu" and positions.device == offsets.device:
        packed = torch.cat((positions, offsets)).cpu()
        positions, offsets = packed[:tokens], packed[tokens:]
    logical = positions.cpu().tolist()
    starts = [min(offset, tokens) for offset in offsets.cpu().tolist()]
    # Draft inputs can be rewritten after scheduling. Keep the A3 request
    # representation but read live boundaries and default to standard GBSA.
    requests = tuple(
        QSARequest(i, start, end, bool(phases[i]) if phases is not None and i < len(phases) else False)
        for i, (start, end) in enumerate(zip(starts, starts[1:]))
        if start < end
    )
    return logical, requests


def build_request_plan(raw, phases=None, *, request_plan=None, computed=None):
    """Reuse scheduler requests when stable. Speculative callers omit request_plan."""
    scheduled = (
        request_plan is not None
        and request_plan.covered_rows == raw.num_actual_tokens
        and computed is not None
        and (not request_plan.requests or request_plan.requests[-1].request_index < len(computed))
    )
    if scheduled:
        requests = request_plan.requests
    else:
        logical, requests = _device_rows(raw, phases)

    # Each request has a constant logical-to-packed offset, even after LI splits it.
    bases = {}
    for request in requests:
        req, first, stop = request.request_index, request.query_start, request.query_end
        start = int(computed[req]) if scheduled else logical[first]
        if start < 0 or (not scheduled and logical[first:stop] != list(range(start, start + stop - first))):
            raise ValueError(f"310P QSA requires contiguous logical positions for request {req}")
        bases[req] = start - first
        validate_context_length(start + stop - first)
    return bases, requests
