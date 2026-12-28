# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token mapping and variable-length request planning for 310P QSA."""

from typing import NamedTuple

import torch
from vllm.models.qwen4_exp.common import qsa_indexer

from .native_decode_schedule import GROUP_SIZE, MAX_NATIVE_CONTEXT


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


def build_request_plan(raw, phases=None, native_decode=False, *, request_plan=None, computed=None):
    """Reuse the scheduler plan only for complete, non-speculative batches."""
    scheduled = (
        request_plan is not None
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
        # LI requires at least one complete group. It infers earlier rows from the final length.
        phase = None
        if prefill is not None and GROUP_SIZE <= logical[stop - 1] + 1 <= MAX_NATIVE_CONTEXT:
            if prefill:
                if scheduled or logical[first:stop] == list(range(logical[first], logical[first] + stop - first)):
                    phase = "prefill"
            elif native_decode and stop == first + 1 and req < getattr(raw, "num_decodes", 0):
                phase = "decode"
        requests.append(QSARequest(req, first, stop, phase))
    return logical, requests
