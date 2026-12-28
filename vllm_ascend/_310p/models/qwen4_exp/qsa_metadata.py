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
    dense_stop: int
    native_phase: str | None


def build_request_plan(raw, budget, phases=None, native_decode=False):
    """Read actual request boundaries once, retaining the original page-table row IDs."""
    tokens = raw.num_actual_tokens
    positions = raw.logical_positions[:tokens]
    offsets = raw.query_start_loc
    if positions.device.type == "npu" and positions.device == offsets.device:
        packed = torch.cat((positions, offsets)).cpu()
        positions, offsets = packed[:tokens], packed[tokens:]
    logical = positions.cpu().tolist()
    starts = [min(offset, tokens) for offset in offsets.cpu().tolist()]
    requests = []
    for req, (first, stop) in enumerate(zip(starts, starts[1:])):
        if first >= stop:
            continue
        dense_stop = min(stop, first + max(0, budget - logical[first]))
        # A one-token prefill can be counted as a decode by the indexer.
        phase = None
        if phases is not None and req < len(phases) and logical[stop - 1] < MAX_NATIVE_CONTEXT:
            if phases[req]:
                suffix = logical[dense_stop:stop]
                if suffix and suffix == list(range(suffix[0], suffix[0] + len(suffix))):
                    phase = "prefill"
            elif (
                native_decode
                and stop == first + 1
                and req < getattr(raw, "num_decodes", 0)
                and logical[first] >= GROUP_SIZE - 1
            ):
                phase = "decode"
        requests.append(QSARequest(req, first, stop, dense_stop, phase))
    return logical, requests
