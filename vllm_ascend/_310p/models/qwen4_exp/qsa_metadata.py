# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token mapping and variable-length request planning for 310P QSA."""

from dataclasses import replace
from itertools import groupby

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


# 310P LightningIndexerV2Metadata limits T across the entire packed batch.
LI_MAX_TOKENS = 4096
LI_MAX_REQUESTS = 256
LI_MAX_CONTEXT = 131088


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


def native_batches(plan, device):
    """Pack adjacent Prefill or Decode requests, preserving sparse page-table row IDs."""
    logical, requests = plan
    for prefill, requests_in_phase in groupby(requests, key=lambda r: r.is_prefill):
        for batch in _bounded_batches(requests_in_phase):
            start = batch[0].query_start
            span = slice(start, batch[-1].query_end)
            lengths = [logical[r.query_end - 1] + 1 for r in batch]
            offsets = [0] + [r.query_end - start for r in batch]
            cu_q = torch.tensor(offsets, dtype=torch.int64, device=device)
            seq_kv = torch.tensor(lengths, dtype=torch.int32, device=device)
            ids = [r.request_index for r in batch]
            reqs = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
            yield prefill, span, reqs, cu_q, seq_kv, offsets, lengths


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
        logical = []
        requests = request_plan.requests
    else:
        logical, requests = _device_rows(raw, phases)

    for request in requests:
        req, first, stop = request.request_index, request.query_start, request.query_end
        if scheduled:
            start = int(computed[req])
            logical.extend(range(start, start + stop - first))
        # LI derives each start from the final KV length. Reject invalid rows
        # before writing the ring instead of silently dropping a request.
        if logical[first] < 0 or (
            not scheduled and logical[first:stop] != list(range(logical[first], logical[first] + stop - first))
        ):
            raise ValueError(f"310P QSA requires contiguous logical positions for request {req}")
        if logical[stop - 1] >= LI_MAX_CONTEXT:
            raise ValueError(f"310P LightningIndexer supports at most {LI_MAX_CONTEXT} tokens per request")
    return logical, requests
