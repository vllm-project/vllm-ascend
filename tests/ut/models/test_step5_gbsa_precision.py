# SPDX-License-Identifier: Apache-2.0
"""Check the Step5 GBSA call contract without executing CANN operators."""

import importlib
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.mark.parametrize("device_type,precision", [(AscendDeviceType.A3, 0), (AscendDeviceType.A5, 1)])
def test_metadata_and_attention_use_matching_precision(monkeypatch, device_type, precision):
    gbsa = importlib.import_module("vllm_ascend.models.step5.ops.generic_block_sparse_attention")
    monkeypatch.setattr(gbsa, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    counts = torch.ones((1, 2), dtype=torch.int32)
    indices = torch.zeros((1, 2, 2), dtype=torch.int32)
    schedule = torch.tensor([137], dtype=torch.int32)
    query = torch.zeros((2, 4, 192), dtype=torch.bfloat16)
    expected_output = torch.full_like(query, 0.5)
    metadata_call = Mock(return_value=schedule)
    attention_call = Mock(return_value=(expected_output, None))
    cann_module = ModuleType("cann_ops_transformer.ops.attention.generic_block_sparse_attention")
    cann_module.__dict__.update(
        generic_block_sparse_attention_metadata=metadata_call,
        generic_block_sparse_attention=attention_call,
    )
    monkeypatch.setitem(sys.modules, cann_module.__name__, cann_module)
    monkeypatch.setattr(gbsa, "append_current_region", lambda *args, **kwargs: (indices, counts))

    cumulative_lengths = torch.tensor([0, 2], dtype=torch.int32)
    kv_lengths = torch.tensor([16], dtype=torch.int64)
    metadata = gbsa.gbsa_sparse_attention_metadata(
        counts,
        num_heads=4,
        num_kv_groups=1,
        head_dim=192,
        region_size=8,
        topk=1,
        cu_seqlens_q=cumulative_lengths,
        seqused_kv=kv_lengths,
        max_query_len=2,
        max_pages=1,
        page_size=128,
    )
    cache = torch.zeros((1, 128, 1, 192), dtype=query.dtype)
    result = gbsa.gbsa_sparse_attention(
        query,
        cache,
        cache,
        indices.reshape(2, 2),
        torch.tensor([14, 15]),
        torch.zeros((1, 1), dtype=torch.int32),
        cumulative_lengths,
        kv_lengths,
        metadata,
        num_kv_groups=1,
        region_size=8,
        softmax_scale=192**-0.5,
    )

    assert result is expected_output
    assert attention_call.call_args.kwargs["metadata"] is schedule
    for call in (metadata_call, attention_call):
        kwargs = call.call_args.kwargs
        assert kwargs["softmax_precision"] == precision
        assert kwargs["layout_q"] == "TND"
        assert kwargs["layout_kv"] == "PA_BBND"
        assert kwargs["cu_seqlens_q"].dtype == torch.int64
        assert kwargs["seqused_kv"].dtype == torch.int32
