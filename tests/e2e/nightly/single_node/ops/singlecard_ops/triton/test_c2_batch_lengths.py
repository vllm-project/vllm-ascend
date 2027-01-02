# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any, cast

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


@pytest.mark.parametrize("source_dtype", [torch.int32, torch.int64])
def test_worker_dispatches_or_falls_back_for_shared_c2_lengths(monkeypatch, source_dtype):
    import numpy as np
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.attention import dsa_v41
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder, DecodeReplayPrefixViews
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
    from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

    if not get_current_hardware_profile().supports(HardwareCapability.DSV41_C2_BATCH_LENGTHS):
        pytest.skip("Native C2 batch-length fusion is enabled on Atlas A2")
    capacity, live = 8, 5
    builders = []
    groups = []
    for index, ratio in enumerate((1, 2)):
        builder = AscendDSAV41MetadataBuilder.__new__(AscendDSAV41MetadataBuilder)
        builder._seq_lens = torch.empty(capacity, dtype=torch.int32, device="npu")
        builder._cache_seq_lens = torch.empty_like(builder._seq_lens)
        builder._cmp_residual = torch.empty_like(builder._seq_lens)
        builder._batch_seq_len_replay_views = DecodeReplayPrefixViews()
        builder._compressed_len_replay_views = DecodeReplayPrefixViews()
        builder._uses_a5_packed_cache = False
        builder._cache_kind = "swa" if ratio == 1 else "index_k"
        spec = AscendMLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="deepseek_v4",
            tokens_per_state=ratio,
        )
        builder.kv_cache_spec = spec
        builders.append(builder)
        groups.append(
            AttentionGroup(
                backend=cast(Any, None),
                layer_names=[f"layer.{index}"],
                kv_cache_spec=spec,
                kv_cache_group_id=index,
                metadata_builders=[builder],
            )
        )

    # Keep the real worker and builder dispatch while omitting unrelated slot and RoPE setup.
    def build_lengths(builder, common, num_actual_reqs, **kwargs):
        batch = builder.common_v41_batch_metadata["batch"]
        req = SimpleNamespace(
            cache_kind=builder._cache_kind,
            compress_ratio=2 if builder._cache_kind == "index_k" else 1,
            seq_lens=batch["seq_lens"],
            num_reqs=common.num_reqs,
            max_cache_seq_len=batch["max_cache_seq_len"],
        )
        builder._prepare_cache_lengths(common, req, **kwargs)
        return req

    monkeypatch.setattr(AscendDSAV41MetadataBuilder, "build_req_metadata", build_lengths)
    calls = []
    original = dsa_v41.try_build_c2_batch_lengths

    def record_dispatch(*args):
        dispatched = original(*args)
        calls.append(dispatched)
        return dispatched

    monkeypatch.setattr(dsa_v41, "try_build_c2_batch_lengths", record_dispatch)
    source = torch.arange(capacity, dtype=source_dtype, device="npu") * 3
    query_start = torch.arange(capacity + 1, dtype=torch.int32, device="npu")
    config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_specs={}) for _ in groups], global_kv_cache_groups=None
    )
    for _ in range(2):
        metadata = build_attn_metadata(
            attn_groups=[[group] for group in groups],
            num_reqs=capacity,
            num_actual_reqs=live,
            num_tokens=capacity,
            query_start_loc_gpu=query_start,
            query_start_loc_cpu=query_start.cpu(),
            max_query_len=1,
            seq_lens=source,
            max_seq_len=128,
            block_tables=[torch.zeros((capacity, 1), dtype=torch.int32, device="npu")] * 2,
            slot_mappings=[torch.zeros(capacity, dtype=torch.int64, device="npu")] * 2,
            kv_cache_config=cast(Any, config),
            seq_lens_np=np.full(capacity, 128, dtype=np.int32),
        )
        owner, consumer = builders
        shared = owner.common_v41_batch_metadata
        assert shared is consumer.common_v41_batch_metadata
        req = metadata["layer.1"]
        lengths, residual = shared["lengths:c2"]
        assert req.cache_seq_lens is lengths and req.cmp_residual is residual
        assert req.max_cache_seq_len == 64
        assert calls[-1] is (source_dtype == torch.int32)
        for actual, expected in zip((req.seq_lens, lengths, residual), _reference(source, capacity, live)):
            assert torch.equal(actual.cpu(), expected)
        source.add_(1)
    assert len(calls) == 2
