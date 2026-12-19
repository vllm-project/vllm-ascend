# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the INT8 history bound from metadata construction to the Indexer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.step5 import sparse_attention as dsa


def _bound(values, num_decodes=1):
    metadata = SimpleNamespace(seq_lens_cpu_upper_bound=values, max_seq_len=8193)
    return dsa._eager_decode_region_bound(metadata, num_decodes, 8)


def test_ignores_padding_and_prefill_rows():
    assert _bound(torch.tensor([4097, 4105, 1048576]), 2) == 513


def test_region_edges_and_empty():
    for length, expected in [(0, 0), (1, 0), (8, 0), (9, 1), (4096, 511), (4097, 512), (4105, 513)]:
        assert _bound(torch.tensor([length])) == expected
    assert _bound(torch.empty(0), 0) == 0


def test_host_fallback_never_reads_device():
    # A meta tensor has no data, so attempting to read it would raise.
    for values in (None, torch.tensor([7]), torch.empty(2, device="meta")):
        assert _bound(values, 2) == 1024


def test_async_upper_bound_preserves_all_causal_candidates():
    for actual in (1, 8, 9, 4096, 4104, 4105, 8192, 65536):
        for lag in (0, 1, 4):
            width = _bound(torch.tensor([actual + lag]))
            # The last query sees the most history, including in MTP verify.
            assert width >= (actual - 1) // 8


@pytest.mark.parametrize("query_len", [1, 3], ids=["decode", "verify"])
@pytest.mark.parametrize(
    "device, enforce_eager, mode, mixed, seq_len, expected",
    [
        (AscendDeviceType.A3, True, CUDAGraphMode.NONE, False, 4097, 512),
        (AscendDeviceType.A3, False, CUDAGraphMode.NONE, False, 8, 0),
        (AscendDeviceType.A3, False, CUDAGraphMode.FULL_DECODE_ONLY, True, 4097, 512),
        (AscendDeviceType.A3, False, CUDAGraphMode.FULL_DECODE_ONLY, False, 4097, 19600),
        (AscendDeviceType.A3, False, CUDAGraphMode.FULL_AND_PIECEWISE, True, 4097, 19600),
        (AscendDeviceType.A5, True, CUDAGraphMode.NONE, False, 4097, 19600),
        (AscendDeviceType.A5, False, CUDAGraphMode.FULL_DECODE_ONLY, True, 4097, 19600),
    ],
)
def test_indexer_receives_decode_bound(monkeypatch, query_len, device, enforce_eager, mode, mixed, seq_len, expected):
    impl = dsa.AscendStep5DSAImpl(
        num_heads=4,
        num_kv_heads=1,
        head_size=192,
        scale=192**-0.5,
        topk_regions=512,
        region_size=8,
        proxy_dim=256,
        max_num_seqs=2,
        max_model_len=156800,
        block_size=128,
        num_speculative_tokens=query_len - 1,
    )
    layer = SimpleNamespace(impl=impl, layer_name="dsa")
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(num_speculative_tokens=query_len - 1, max_num_new_slots_for_drafting=0),
        compilation_config=SimpleNamespace(
            static_forward_context={"dsa": layer}, cudagraph_mode=mode, cudagraph_capture_sizes=[1, 3, 9, 11]
        ),
    )
    monkeypatch.setattr(dsa, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(dsa, "gbsa_prefill_metadata", Mock())
    monkeypatch.setattr(dsa, "gbsa_sparse_attention_metadata", Mock(return_value=torch.ones(1)))
    builder = dsa.AscendStep5DSAMetadataBuilder(SimpleNamespace(block_size=128), ["dsa"], config, torch.device("cpu"))
    # The longer prefill must not inflate the decode bound, even at a capture size.
    starts = torch.tensor([0, query_len, query_len + 8] if mixed else [0, query_len], dtype=torch.int32)
    lengths = torch.tensor([seq_len, 65536] if mixed else [seq_len], dtype=torch.int32)
    tokens = int(starts[-1])
    common = CommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        seq_lens_cpu_upper_bound=lengths,
        num_reqs=len(lengths),
        num_actual_tokens=tokens,
        max_query_len=8 if mixed else query_len,
        max_seq_len=int(lengths.max()),
        block_table_tensor=torch.zeros(len(lengths), 1, dtype=torch.int32),
        slot_mapping=torch.arange(tokens),
    )
    if mode == CUDAGraphMode.FULL_DECODE_ONLY and not mixed:
        md = builder.build_for_cudagraph_capture(common)
    else:
        md = builder.build(0, common)

    impl.summary_layer_name = "summary"
    dtype = torch.int8 if device == AscendDeviceType.A3 else torch.uint8
    impl.summary_cache = SimpleNamespace(mean=torch.zeros(1, 16, 256, dtype=dtype))
    summary = dsa.AscendStep5SparseSummaryMetadata(common.slot_mapping, common.block_table_tensor)
    context = SimpleNamespace(attn_metadata={"dsa": md, "summary": summary})
    monkeypatch.setattr(dsa, "get_forward_context", lambda: context)
    monkeypatch.setattr(impl, "_update_summary_state", Mock())
    indexer = Mock()
    monkeypatch.setattr(dsa, "indexer_score_topk", indexer)
    monkeypatch.setattr(dsa, "gbsa_sparse_attention", lambda query, *args, **kwargs: query)
    monkeypatch.setattr(dsa, "gbsa_prefill_attention", lambda query, *args, **kwargs: query)
    rows = torch.zeros(tokens, 1)
    impl.forward(layer, rows, torch.empty(2), rows, rows, rows, rows, rows.clone(), torch.arange(tokens))

    assert indexer.call_args_list[0].kwargs["max_region_len"] == expected
    assert [call.kwargs.get("is_prefill", False) for call in indexer.call_args_list] == (
        [False, True] if mixed else [False]
    )
