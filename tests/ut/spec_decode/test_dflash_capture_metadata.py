# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend, _request_counts
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.worker.v2.spec_decode.dflash import aclgraph


def group(backend, *layers):
    return SimpleNamespace(backend=backend, layer_names=layers)


def test_v41_draft_capture_counts(monkeypatch):
    monkeypatch.setattr(aclgraph, "build_attn_metadata", SimpleNamespace)
    groups = [[], [group(DeepseekV41CacheBackend, "draft.swa")], [group(AscendFlashAttentionBackend)]]
    offsets = torch.arange(33, dtype=torch.int32) * 3
    args = dict(attn_groups=groups, num_reqs=32, query_start_loc_cpu=offsets, for_cudagraph_capture=True)

    metadata = aclgraph.build_dflash_capture_metadata(**args)
    assert metadata.is_prefilling.device.type == "cpu"
    assert metadata.is_prefilling.dtype == torch.bool
    assert _request_counts(metadata, 32) == (32, 96, 0, 0)

    flags = torch.arange(32) == 31
    metadata = aclgraph.build_dflash_capture_metadata(**args, is_prefilling=flags)
    assert metadata.is_prefilling is flags
    assert _request_counts(metadata, 32) == (31, 93, 1, 3)


@pytest.mark.parametrize(
    ("backends", "capture"),
    [
        ([], True),
        ([AscendFlashAttentionBackend], True),
        ([DeepseekV41CacheBackend, AscendFlashAttentionBackend], True),
        ([DeepseekV41CacheBackend], False),
    ],
)
def test_unknown_draft_phase_is_preserved(monkeypatch, backends, capture):
    monkeypatch.setattr(aclgraph, "build_attn_metadata", SimpleNamespace)
    groups = [[group(backend, "layer")] for backend in backends]
    metadata = aclgraph.build_dflash_capture_metadata(attn_groups=groups, num_reqs=4, for_cudagraph_capture=capture)
    assert metadata.is_prefilling is None
