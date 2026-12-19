# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token-to-request mapping on 310P, where Triton is unavailable."""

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
