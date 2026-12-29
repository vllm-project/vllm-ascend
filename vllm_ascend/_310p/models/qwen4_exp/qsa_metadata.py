# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token mapping and variable-length request planning for 310P QSA."""

from itertools import groupby
from typing import NamedTuple

import torch
from vllm.models.qwen4_exp.common import qsa_indexer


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


class QSARequest(NamedTuple):
    index: int
    first: int
    stop: int
    native_phase: str | None


def native_batches(plan, device):
    """Pack adjacent Prefill or Decode requests, preserving sparse page-table row IDs."""
    logical, requests = plan
    for phase, batch in groupby(requests, key=lambda r: r.native_phase):
        if phase is None:
            continue
        batch = list(batch)
        start = batch[0].first
        span = slice(start, batch[-1].stop)
        lengths = [logical[r.stop - 1] + 1 for r in batch]
        offsets = [0] + [r.stop - start for r in batch]
        cu_q = torch.tensor(offsets, dtype=torch.int64, device=device)
        seq_kv = torch.tensor(lengths, dtype=torch.int32, device=device)
        ids = [r.index for r in batch]
        reqs = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
        yield phase, span, reqs, cu_q, seq_kv, offsets, lengths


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
    rows = (
        (i, start, end, phases[i] if phases is not None and i < len(phases) else None)
        for i, (start, end) in enumerate(zip(starts, starts[1:]))
        if start < end
    )
    return logical, rows


def build_request_plan(raw, phases=None, *, request_plan=None, computed=None, speculative=False):
    """Use device boundaries for speculative rows and the shared plan for stable batches."""
    scheduled = (
        not speculative
        and request_plan is not None
        and request_plan.covered_rows == raw.num_actual_tokens
        and computed is not None
        and (not request_plan.requests or request_plan.requests[-1].request_index < len(computed))
    )
    if scheduled:
        logical = []
        rows = ((r.request_index, r.query_start, r.query_end, r.is_prefill) for r in request_plan.requests)
    else:
        logical, rows = _device_rows(raw, phases)

    requests = []
    for req, first, stop, prefill in rows:
        if scheduled:
            start = int(computed[req])
            logical.extend(range(start, start + stop - first))
        phase = None
        # LI derives the start from the final KV length. Never combine disjoint positions.
        if logical[first] >= 0 and (
            scheduled or logical[first:stop] == list(range(logical[first], logical[first] + stop - first))
        ):
            # Like A3, only scheduler-marked Prefill spans use Union.
            if prefill is not None or speculative:
                phase = "prefill" if prefill else "decode"
        requests.append(QSARequest(req, first, stop, phase))
    return logical, requests
