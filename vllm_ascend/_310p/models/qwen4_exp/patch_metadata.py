# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Token-to-request mapping on 310P, where Triton is unavailable."""

from contextvars import ContextVar
from functools import cache, wraps

import torch
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.v1.attention.ops import metadata

_building_qsa = ContextVar("qwen4_310p_building_qsa_metadata", default=False)
_original_mapping = metadata.compute_token_to_req_indices
_original_build = qsa_indexer._build_qsa_metadata_torch


def _compute_token_to_req_indices(query_start_loc, out, num_mapped_tokens, num_tokens):
    if not _building_qsa.get():
        return _original_mapping(query_start_loc, out, num_mapped_tokens, num_tokens)
    ends = query_start_loc[1:].cpu()
    tokens = torch.arange(num_mapped_tokens, dtype=ends.dtype)
    out[:num_mapped_tokens].copy_(torch.searchsorted(ends, tokens, right=True))
    out[num_mapped_tokens:num_tokens].zero_()
    return out[:num_tokens]


@wraps(_original_build)
def _build_qsa_metadata(*args, **kwargs):
    token = _building_qsa.set(True)
    try:
        return _original_build(*args, **kwargs)
    finally:
        _building_qsa.reset(token)


@cache
def install_qsa_metadata_patch() -> None:
    metadata.compute_token_to_req_indices = _compute_token_to_req_indices
    _build_qsa_metadata._qwen4_310p = True
    qsa_indexer.build_qsa_metadata = _build_qsa_metadata
