# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.c2_batch_lengths import try_build_c2_batch_lengths


def _reference(source, capacity, live):
    seq = source.cpu()[:capacity].clone()
    seq[live:] = 0
    return seq, torch.div(seq, 2, rounding_mode="floor"), torch.remainder(seq, 2)


@pytest.mark.parametrize(("capacity", "live"), [(1, 1), (8, 0), (32, 32), (127, 93), (512, 383), (1024, 1024)])
def test_c2_batch_lengths(capacity, live):
    if not get_current_hardware_profile().supports(HardwareCapability.DSV41_C2_BATCH_LENGTHS):
        pytest.skip("Native C2 batch-length fusion is enabled on Atlas A2")
    source = torch.arange(capacity + 4, dtype=torch.int32, device="npu") * 179 - 3
    outputs = tuple(torch.full((capacity,), -99, dtype=torch.int32, device="npu") for _ in range(3))
    assert try_build_c2_batch_lengths(source, *outputs, live)
    for actual, expected in zip(outputs, _reference(source, capacity, live)):
        assert torch.equal(actual.cpu(), expected)


def test_decline_leaves_outputs_unchanged():
    source = torch.arange(8, dtype=torch.int32)
    outputs = tuple(torch.full((8,), -99, dtype=torch.int32) for _ in range(3))
    assert not try_build_c2_batch_lengths(source, *outputs, 8)
    source_npu = source.to("npu")
    outputs_npu = tuple(output.to("npu") for output in outputs)
    assert not try_build_c2_batch_lengths(source_npu[::2], *outputs_npu, 4)
    assert not try_build_c2_batch_lengths(source_npu, *outputs_npu, 9)
    assert not try_build_c2_batch_lengths(source_npu.to(torch.int64), *outputs_npu, 8)
    assert not try_build_c2_batch_lengths(source_npu[:0], *(output[:0] for output in outputs_npu), 0)
    for output in (*outputs, *outputs_npu):
        assert torch.equal(output.cpu(), torch.full((8,), -99, dtype=torch.int32))


def test_c2_batch_lengths_graph_refresh():
    if not get_current_hardware_profile().supports(HardwareCapability.DSV41_C2_BATCH_LENGTHS):
        pytest.skip("Native C2 batch-length fusion is enabled on Atlas A2")
    capacity, live = 128, 97
    source = torch.arange(capacity, dtype=torch.int32, device="npu")
    outputs = tuple(torch.empty_like(source) for _ in range(3))
    assert try_build_c2_batch_lengths(source, *outputs, live)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        assert try_build_c2_batch_lengths(source, *outputs, live)
    for shift in (3, 15):
        source.add_(shift)
        graph.replay()
        torch.npu.synchronize()
        for actual, expected in zip(outputs, _reference(source, capacity, live)):
            assert torch.equal(actual.cpu(), expected)


def test_batch_owner_publishes_c2_lengths_for_other_cache_groups():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, DecodeReplayPrefixViews

    if not get_current_hardware_profile().supports(HardwareCapability.DSV41_C2_BATCH_LENGTHS):
        pytest.skip("Native C2 batch-length fusion is enabled on Atlas A2")
    capacity, live = 8, 5
    owner = AscendDSAV41MetadataBuilder.__new__(AscendDSAV41MetadataBuilder)
    owner._seq_lens = torch.empty(capacity, dtype=torch.int32, device="npu")
    owner._cache_seq_lens = torch.empty_like(owner._seq_lens)
    owner._cmp_residual = torch.empty_like(owner._seq_lens)
    owner._batch_seq_len_replay_views = DecodeReplayPrefixViews()
    owner._compressed_len_replay_views = DecodeReplayPrefixViews()
    consumer = AscendDSAV41MetadataBuilder.__new__(AscendDSAV41MetadataBuilder)
    source = torch.arange(capacity, dtype=torch.int32, device="npu") * 3
    common = SimpleNamespace(
        seq_lens=source,
        max_seq_len=128,
        positions=None,
        query_start_loc=torch.arange(capacity + 1, dtype=torch.int32, device="npu"),
    )
    for _ in range(2):
        shared = {"prepare_c2_lengths": True}
        owner.common_v41_batch_metadata = consumer.common_v41_batch_metadata = shared
        batch = owner._build_batch_metadata(common, capacity, live, capacity)
        req = SimpleNamespace(
            cache_kind="index_k", compress_ratio=2, seq_lens=batch["seq_lens"], num_reqs=capacity, max_cache_seq_len=128
        )
        consumer._prepare_cache_lengths(common, req)
        lengths, residual = shared["lengths:c2"]
        assert req.cache_seq_lens is lengths
        assert req.cmp_residual is residual
        assert req.max_cache_seq_len == 64
        for actual, expected in zip((req.seq_lens, lengths, residual), _reference(source, capacity, live)):
            assert torch.equal(actual.cpu(), expected)
        source.add_(1)
