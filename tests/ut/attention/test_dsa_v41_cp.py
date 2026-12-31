# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 CP contracts between the runner, cache metadata and attention.

Metadata tests use real builders for all four cache planes. Forward tests
exercise the inherited orchestration with CPU projections and cache writes;
only distributed communication and device operators are replaced. Graph
tests check persistent addresses and state controls, not NPU graph replay.
"""

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import fields, replace
from datetime import timedelta
from itertools import permutations
from threading import local
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import vllm.distributed as vllm_distributed
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_cp, dsa_v41_cp
from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAPCPImpl
from vllm_ascend.attention.dsa_v41_flashmla_metadata import (
    FlashMLADraftBackend,
    FlashMLADraftMetadataBuilder,
    FlashMLALongBackend,
    FlashMLAPCPLongMetadataBuilder,
    FlashMLAPCPSWAMetadataBuilder,
    FlashMLASWABackend,
    FlashMLASWAMetadataBuilder,
)
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    apply_prefill_as_decode_mask,
    iter_pcp_segment_ranges,
)
from vllm_ascend.core.kv_cache_dtype_handlers import INT8_SWA_BF16
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer
from vllm_ascend.ops import rope_dsv4
from vllm_ascend.ops.cv_linear import CVLinearWrapper
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod
from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig
from vllm_ascend.worker.device_metadata import DeviceMetadataExecutor
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext, AscendPCPManager


@pytest.mark.parametrize("actual,padded", [(4, 4), (3, 4), (0, 4), (0, 0)])
@pytest.mark.parametrize("strided", [False, True])
def test_cache_row_gather_keeps_padding_and_restore_order(monkeypatch, actual, padded, strided):
    rows = torch.arange(actual * 6, dtype=torch.float32).reshape(actual, 6)
    if strided:
        rows = rows[:, ::2]
    restore = torch.arange(padded * 2 - 1, -1, -1)
    metadata = SimpleNamespace(local_num_tokens_after_padding=padded, hidden_restore_idx=restore)
    inputs = []

    def gather(value, dim):
        assert dim == 0 and value.is_contiguous()
        inputs.append(value)
        return torch.cat((value, value + 10))

    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    result = dsa_v41_cp.AscendDSAV41PCPImpl._gather_cache_rows(rows, metadata)
    reference = rows.new_zeros((padded, rows.shape[1]))
    reference[:actual].copy_(rows)
    expected = torch.cat((reference, reference + 10)).index_select(0, restore)
    assert torch.equal(result, expected)
    if actual == padded and rows.is_contiguous() and actual:
        assert inputs[0].data_ptr() == rows.data_ptr()


@pytest.mark.parametrize("pcp", [False, True])
def test_backend_selection_follows_current_target_or_draft_config(monkeypatch, pcp):
    from vllm.compilation.backends import set_model_tag

    config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=8 if pcp else 1))
    monkeypatch.setattr("vllm_ascend.attention.utils.get_current_vllm_config", lambda: config)
    expected = (
        (dsa_v41_cp.AscendDSAV41PCPMetadataBuilder, dsa_v41_cp.AscendDSAV41PCPImpl)
        if pcp
        else (dsa_v41.AscendDSAV41MetadataBuilder, dsa_v41.AscendDSAV41Impl)
    )
    assert dsa_v41_cp.get_v41_cp_classes() == expected
    assert dsa_v41.DeepseekV41CacheBackend.get_builder_cls() is expected[0]
    assert dsa_v41.DeepseekV41CacheBackend.supports_pcp()
    draft_group = FlashMLAPCPSWAMetadataBuilder if pcp else FlashMLADraftMetadataBuilder
    assert FlashMLADraftBackend.get_builder_cls() is draft_group
    with set_model_tag("dspark_head"):
        assert FlashMLADraftBackend.get_builder_cls() is FlashMLADraftMetadataBuilder
        assert dsa_v41_cp.get_v41_cp_classes() == (dsa_v41.AscendDSAV41MetadataBuilder, dsa_v41.AscendDSAV41Impl)
    assert dsa_v41_cp.get_v41_cp_classes() == expected


LAYER = "model.layers.0.attn"
PREFIXES = {
    "swa": "model.layers.0.swa_cache",
    "long_kv": "model.layers.0.long_kv_cache",
    "index_k": "model.layers.0.indexer.k_cache",
    "compressor_state": "model.layers.0.compressor.state_cache",
}


def test_pcp_segment_ranges_match_across_layouts():
    starts = np.array([0, 8, 20])
    relative = [(0, 2, 3), (1, 1, 2), (1, 9, 3)]
    expected = [(0, 2, 0, 3), (1, 9, 3, 2), (1, 17, 5, 3)]
    absolute = [
        SimpleNamespace(
            global_batch_req_idx=req,
            global_batch_slice=slice(start, start + length),
            rank_local_batch_slice=slice(local, local + length),
            num_tokens=length,
        )
        for req, start, local, length in expected
    ]
    assert list(iter_pcp_segment_ranges(relative, starts)) == expected
    assert list(iter_pcp_segment_ranges(absolute, starts)) == expected
    assert list(iter_pcp_segment_ranges([], starts)) == []


def _rank_segments(batch, world, *, decode_sharded=False, dcp=1):
    if batch.is_dummy:
        return None
    manager = AscendPCPManager(world, 0, torch.device("cpu"), shard_decode_requests=decode_sharded, dcp_world_size=dcp)
    prefilling = apply_prefill_as_decode_mask(batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None))
    segments, counts = manager._build_batch_layout(
        batch.num_scheduled_tokens, batch.num_computed_tokens_np, prefilling, batch.query_start_loc_np
    )
    assert manager._segments_by_rank is segments
    assert [
        sum(length for _, _, _, length in iter_pcp_segment_ranges(rank, batch.query_start_loc_np)) for rank in segments
    ] == counts
    return segments


def _c2_metadata(batch, rank_segments, rank):
    return dsa_v41_cp.build_v41_pcp_c2_metadata(
        batch,
        len(rank_segments),
        rank,
        torch.device("cpu"),
        rank_segments=rank_segments,
        min_send_rows=0,
        num_local_reqs=len(rank_segments[rank]),
        num_ring_rows=0,
        buffers=None,
        buffer_capacity=0,
    )


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize(
    "lengths,positions,drop_tail",
    [
        ([1, 2, 3, 33, 67], [0, 1, 5, 30, 63], 0),
        ([1, 2, 3, 33, 67], [0, 1, 5, 30, 63], 29),
        ([1], [0], 0),
    ],
    ids=["multiple-requests", "truncated-tail", "empty-peers"],
)
def test_local_compressor_boundaries_preserve_request_tails_and_predecessors(world, lengths, positions, drop_tail):
    """Exchange only owned rows, keep request isolation, and cover empty local chunks."""
    lengths = np.asarray(lengths, dtype=np.int32)
    starts = np.concatenate(([0], lengths.cumsum())).astype(np.int32)
    positions = np.asarray(positions, dtype=np.int32)
    actual_tokens = int(starts[-1]) - drop_tail
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=len(lengths),
        num_tokens=actual_tokens,
        num_scheduled_tokens=lengths,
        query_start_loc_np=starts,
        num_computed_tokens_np=positions,
        is_prefilling_np=np.ones(len(lengths), dtype=np.bool_),
    )
    rank_segments = _rank_segments(batch, world)
    optimistic_batch = SimpleNamespace(**(vars(batch) | {"num_computed_tokens_np": positions + 1}))
    rank_c2_metadata, rank_rows, gathered = [], [], []
    for rank in range(world):
        rows: list[int] = []
        segment_starts: list[tuple[int, int]] = []
        for req, length in enumerate(lengths):
            chunk = (int(length) + 2 * world - 1) // (2 * world)
            for part in (rank, 2 * world - 1 - rank):
                offset = part * chunk
                if offset < length:
                    segment_starts.append((req, int(starts[req]) + offset))
                    rows.extend(range(int(starts[req]) + offset, int(starts[req]) + min(offset + chunk, length)))
        c2_metadata = _c2_metadata(batch, rank_segments, rank)
        optimistic = _c2_metadata(optimistic_batch, rank_segments, rank)
        for field in fields(c2_metadata):
            torch.testing.assert_close(getattr(c2_metadata, field.name), getattr(optimistic, field.name))
        send_rows = torch.full_like(c2_metadata.send_token_indices, -1)
        if rows:
            send_rows[c2_metadata.send_valid_mask] = torch.tensor(rows)[
                c2_metadata.send_token_indices[c2_metadata.send_valid_mask]
            ]
        assert c2_metadata.prev_token_row_indices.numel() == len(segment_starts)
        if not rows:
            assert not c2_metadata.send_valid_mask.any()
        rank_c2_metadata.append(c2_metadata)
        rank_rows.append(segment_starts)
        gathered.append(send_rows)
    assert len({metadata.send_token_indices.numel() for metadata in rank_c2_metadata}) == 1
    assert rank_c2_metadata[0].send_token_indices.numel() >= 1
    gathered = torch.cat(gathered)
    ends = np.minimum(starts[1:], actual_tokens)
    used = np.maximum(ends - starts[:-1], 0)
    expected_tail = [row for req, end in enumerate(ends) for row in range(max(starts[req], end - 32), end)]
    for c2_metadata, segments in zip(rank_c2_metadata, rank_rows):
        assert gathered[c2_metadata.ring_source_row_indices].tolist() == expected_tail
        expected_requests = [req for req, length in enumerate(used) for _ in range(min(int(length), 32))]
        assert c2_metadata.ring_request_indices.tolist() == expected_requests
        expected_offsets = [row - int(starts[req]) for row, req in zip(expected_tail, expected_requests)]
        assert c2_metadata.ring_token_offsets.tolist() == expected_offsets
        keys = list(zip(c2_metadata.ring_request_indices.tolist(), c2_metadata.ring_token_offsets.tolist()))
        assert len(keys) == len(set(keys))
        for index, (req, row) in enumerate(segments):
            predecessor = int(c2_metadata.prev_token_row_indices[index])
            if starts[req] < row < actual_tokens:
                assert int(gathered[predecessor]) == row - 1
            else:
                assert predecessor == -1


@pytest.mark.parametrize("world", [2, 4, 8])
def test_c2_graph_buffers_cover_max_batch_and_clear_dummy_rows(world):
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=64,
        num_tokens=4096,
        num_scheduled_tokens=np.full(64, 64),
        num_computed_tokens_np=np.zeros(64),
        is_prefilling_np=np.ones(64, dtype=bool),
        query_start_loc_np=np.arange(65) * 64,
    )
    segments = _rank_segments(batch, world)
    buffers: dict[str, torch.Tensor] = {}

    def build(capacity):
        return dsa_v41_cp.build_v41_pcp_c2_metadata(
            batch,
            world,
            world - 1,
            torch.device("cpu"),
            rank_segments=segments,
            min_send_rows=4096 // world,
            num_local_reqs=128,
            num_ring_rows=4096,
            buffers=buffers,
            buffer_capacity=capacity,
        )

    with pytest.raises(ValueError, match="buffer capacity"):
        build(4095)
    plan = build(4096)
    assert plan.prev_token_row_indices.shape == (128,)
    assert plan.send_token_indices.shape == (4096 // world,)
    assert plan.send_valid_mask.sum() == 64 * (1 + 32 // world)
    assert plan.ring_request_indices[:2048].tolist() == np.repeat(np.arange(64), 32).tolist()
    assert plan.ring_token_offsets[:2048].tolist() == list(range(32, 64)) * 64
    assert (plan.ring_request_indices[2048:] == -1).all()
    batch.is_dummy = True
    dummy = build(4096)
    for field in fields(plan):
        assert getattr(plan, field.name).data_ptr() == getattr(dummy, field.name).data_ptr()
    assert not dummy.send_valid_mask.any()
    assert (dummy.ring_request_indices == -1).all()
    assert (dummy.prev_token_row_indices == -1).all()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PCP cache exchange requires Gloo")
@pytest.mark.parametrize("world", [2, 3, 4, 8])
def test_native_pcp_gloo_cache_exchange(monkeypatch, world):
    """Use upstream partitions and real rank-major collectives with CPU reference projections."""
    # One Gloo participant per thread avoids loading vLLM in eight worker processes.
    store = dist.HashStore()
    current = local()
    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: current.group)

    def write_ring(rows, ring, start, sources, requests, offsets):
        assert (requests == 0).all()
        ring[0, (start + offsets) % STATE_RING_ROWS] = rows[sources]

    monkeypatch.setattr("vllm_ascend.ops.triton.compressor.compressor_triton.write_pcp_ring_rows", write_ring)

    def worker(rank):
        group = dist.ProcessGroupGloo(store, rank, world, timedelta(seconds=30))

        def gather(rows, dim):
            peers = [torch.empty_like(rows) for _ in range(world)]
            group.allgather([peers], [rows]).wait()
            return torch.cat(peers, dim=dim)

        current.group = SimpleNamespace(all_gather=gather)
        manager = AscendPCPManager(world, rank, torch.device("cpu"))
        impl = object.__new__(AscendDSAV41FlashMLAPCPImpl)
        ring = torch.full((1, STATE_RING_ROWS, 1, 2), -1.0)

        def pool(kv, scores, state, *, prev_rows, prev_row_indices):
            assert torch.equal(scores, -kv)
            pooled = torch.zeros_like(kv)
            for (_, _, first, seg_len), prev in zip(state.segment_ranges, prev_row_indices.tolist()):
                for i in range(first, first + seg_len):
                    pos = int(kv[i, 0])
                    if pos % 2:
                        if i > first:
                            before = kv[i - 1, 0]
                        elif prev >= 0:
                            before = prev_rows[prev, 0]
                        else:
                            before = ring[0, (pos - 1) % STATE_RING_ROWS, 0, 0]
                        pooled[i] = (kv[i] + before) / 2
            return pooled.bfloat16()

        def packed_projection(hidden):
            assert hidden.dtype == torch.bfloat16 and hidden.shape[0] > 0
            return hidden.float(), -hidden.float()

        compressor = SimpleNamespace(
            width=1,
            c2_projection_weight=object(),
            state_cache=SimpleNamespace(kv_cache=ring),
            project_c2=packed_projection,
            wkv=lambda h: h,
            wgate=torch.neg,
            pool_projected=pool,
        )
        attn = SimpleNamespace(compressor=compressor)
        start = 0
        # One live rank, one row per chunk, then odd chunks that wrap
        # the previous ring before the first odd token has consumed it.
        for length in (1, 2 * world, 2 * world * 9, 1):
            offsets = np.array([0, length])
            segments, counts = manager._build_batch_layout(
                np.array([length]), np.array([start]), np.array([True]), offsets
            )
            batch = SimpleNamespace(is_dummy=False, num_reqs=1, num_tokens=length, query_start_loc_np=offsets)
            swa = SimpleNamespace(
                c2_metadata=_c2_metadata(batch, segments, rank),
                local_num_tokens_after_padding=max(counts),
                hidden_restore_idx=manager._hidden_restore_idx,
            )
            segment_ranges = list(iter_pcp_segment_ranges(segments[rank], offsets))
            state = SimpleNamespace(c2_metadata_group_id=None, c2_ring_metadata=start, segment_ranges=segment_ranges)
            meta = SimpleNamespace(swa=swa, compressor=SimpleNamespace(state=state))
            positions = torch.arange(start, start + length, dtype=torch.float32)
            ids = [
                i for _, global_start, _, seg_len in segment_ranges for i in range(global_start, global_start + seg_len)
            ]
            # A loaded BF16 projection must still use the FP32 fallback
            # when the supplied activations are not BF16.
            hidden = positions[ids, None]
            if length <= 2 * world:
                hidden = hidden.bfloat16()
            restored = impl._gather_cache_rows(hidden, swa)
            torch.testing.assert_close(restored[:, 0], positions.to(hidden.dtype))
            pooled = impl._compress_local_c2(attn, hidden, meta, meta)
            actual = impl._gather_cache_rows(pooled, swa)
            expected = torch.where(positions % 2 == 1, positions - 0.5, 0.0)
            torch.testing.assert_close(actual[:, 0], expected.bfloat16(), rtol=0, atol=0)
            start += length
            tail = torch.arange(max(0, start - STATE_RING_ROWS), start)
            torch.testing.assert_close(ring[0, tail % STATE_RING_ROWS, 0, 0], tail.float())

    with ThreadPoolExecutor(max_workers=world) as pool:
        list(pool.map(worker, range(world)))


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize(
    "segments",
    [
        [[(0, 2)], [(2, 4), (4, 6)]],
        [[(0, 3)], [(3, 6), (6, 9)]],
    ],
)
def test_c2_indices_follow_runtime_tail_ownership(dcp, segments):
    length = max(end for rank in segments for _, end in rank)
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        num_tokens=length,
        num_computed_tokens_np=np.array([0]),
        num_scheduled_tokens=np.array([length]),
        query_start_loc_np=np.array([0, length]),
        is_prefilling_np=np.array([True]),
    )
    rank_segments = _rank_segments(batch, 2, decode_sharded=True, dcp=dcp)
    metadata, sent = [], []
    for rank, chunks in enumerate(segments):
        rows = torch.tensor([row for start, end in chunks for row in range(start, end)], dtype=torch.long)
        plan = _c2_metadata(batch, rank_segments, rank)
        payload = torch.full_like(plan.send_token_indices, -1)
        payload[plan.send_valid_mask] = rows[plan.send_token_indices[plan.send_valid_mask]]
        sent.append(payload)
        metadata.append(plan)

    gathered = torch.cat(sent)
    for plan, chunks in zip(metadata, segments):
        assert gathered[plan.ring_source_row_indices].tolist() == list(range(length))
        predecessors = [int(gathered[i]) if i >= 0 else -1 for i in plan.prev_token_row_indices]
        assert predecessors == [start - 1 for start, _ in chunks]


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("query_len", [1, 4])
def test_c2_metadata_uses_cached_short_prefill_decode_ownership(world, query_len):
    """Gather cached prompt tails from their decode owner, including draft tokens."""
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=2,
        num_tokens=1 + query_len,
        num_computed_tokens_np=np.array([4, 127]),
        num_scheduled_tokens=np.array([1, query_len], dtype=np.int32),
        query_start_loc_np=np.array([0, 1, 1 + query_len], dtype=np.int32),
        is_prefilling_np=np.array([False, True]),
        prefill_runs_as_decode_np=np.array([False, True]),
    )
    # Decode requests are owned round-robin. Each rank's local rows start at zero.
    rank_segments = _rank_segments(batch, world, decode_sharded=True)
    rank_rows = [[0], list(range(1, batch.num_tokens))] + [[] for _ in range(world - 2)]
    rank_metadata, gathered_rows = [], []
    for rank, rows in enumerate(rank_rows):
        metadata = _c2_metadata(batch, rank_segments, rank)
        assert int(metadata.send_valid_mask.sum()) == len(rows)
        assert metadata.prev_token_row_indices.tolist() == ([-1] if rows else [])
        sent_rows = torch.full_like(metadata.send_token_indices, -1)
        if rows:
            sent_rows[metadata.send_valid_mask] = torch.tensor(rows)[
                metadata.send_token_indices[metadata.send_valid_mask]
            ]
        rank_metadata.append(metadata)
        gathered_rows.append(sent_rows)

    gathered = torch.cat(gathered_rows)
    for metadata in rank_metadata:
        assert gathered[metadata.ring_source_row_indices].tolist() == list(range(batch.num_tokens))
        assert metadata.ring_request_indices.tolist() == [0] + [1] * query_len
        assert metadata.ring_token_offsets.tolist() == [0] + list(range(query_len))
    np.testing.assert_array_equal(batch.is_prefilling_np, [False, True])


@pytest.mark.parametrize("relative", [False, True])
def test_c2_metadata_reuses_load_balanced_segments(relative):
    """C2 must follow decode owners [0, 1, 1] instead of round-robin [0, 1, 0]."""
    batch = SimpleNamespace(is_dummy=False, num_reqs=3, num_tokens=3, query_start_loc_np=np.arange(4))
    segments: list[list[Any]]
    if relative:
        segments = [[(0, 0, 1)], [(1, 0, 1), (2, 0, 1)]]
    else:
        segments = [
            [
                SimpleNamespace(
                    global_batch_req_idx=0,
                    global_batch_slice=slice(0, 1),
                    rank_local_batch_slice=slice(0, 1),
                    num_tokens=1,
                )
            ],
            [
                SimpleNamespace(
                    global_batch_req_idx=1,
                    global_batch_slice=slice(1, 2),
                    rank_local_batch_slice=slice(0, 1),
                    num_tokens=1,
                ),
                SimpleNamespace(
                    global_batch_req_idx=2,
                    global_batch_slice=slice(2, 3),
                    rank_local_batch_slice=slice(1, 2),
                    num_tokens=1,
                ),
            ],
        ]
    plans = [_c2_metadata(batch, segments, rank) for rank in range(2)]
    assert [int(plan.send_valid_mask.sum()) for plan in plans] == [1, 2]
    sent_rows = []
    for plan, rows in zip(plans, ([0], [1, 2])):
        payload = torch.full_like(plan.send_token_indices, -1)
        payload[plan.send_valid_mask] = torch.tensor(rows)[plan.send_token_indices[plan.send_valid_mask]]
        sent_rows.append(payload)
    gathered = torch.cat(sent_rows)
    for plan in plans:
        assert gathered[plan.ring_source_row_indices].tolist() == [0, 1, 2]
        assert plan.ring_request_indices.tolist() == [0, 1, 2]
    assert plans[0].prev_token_row_indices.tolist() == [-1]
    assert plans[1].prev_token_row_indices.tolist() == [-1, -1]


# Scheduler token IDs owned by each rank, in DualChunkSwap order. Repeated
# decode rows are added separately; the oracle does not call PCP helpers.
PREFILL_ROWS = {
    2: [[0, 1, 6, 7, 8, 9, 14, 15], [2, 3, 4, 5, 10, 11, 12, 13]],
    4: [[0, 7, 8, 15], [1, 6, 9, 14], [2, 5, 10, 13], [3, 4, 11, 12]],
    8: [[r, 15 - r, 16 + r, 31 - r] for r in range(8)],
}


def _linear(inputs, outputs):
    layer = torch.nn.Linear(inputs, outputs, bias=False)
    layer.quant_method = AscendUnquantizedLinearMethod()
    with torch.no_grad():
        layer.weight.copy_(torch.eye(outputs, inputs))
    return layer


def _projector(
    monkeypatch,
    world,
    rank,
    events,
    *,
    sharding,
    decode_sharded=False,
    full_a=None,
    full_b=None,
    speculative_tokens=0,
    compilation_config=None,
):
    """Real PCP projection and weight switching; only device/collective boundaries are replaced."""
    if compilation_config is None:
        compilation_config = SimpleNamespace(max_cudagraph_capture_size=8, cudagraph_capture_sizes=None)
    projector = dsa_cp.AscendDSAPCPImpl.__new__(dsa_cp.AscendDSAPCPImpl)
    width = 4 // world
    full_a = torch.eye(width).repeat(world, 1, 1) if full_a is None else full_a
    full_b = torch.eye(4) if full_b is None else full_b
    full_projection = full_b @ torch.block_diag(*full_a).T
    projector.wo_a = torch.nn.Module()
    projector.wo_a.weight = torch.nn.Parameter(full_a[rank : rank + 1].clone() if sharding else full_a.clone())
    projector.wo_a.input_size = projector.wo_a.input_size_per_partition = width
    projector.wo_a.output_size = 4
    projector.wo_a.output_size_per_partition = width
    projector.wo_a.quant_method = AscendUnquantizedLinearMethod()
    projector.wo_b = _linear(width if sharding else 4, 4)
    with torch.no_grad():
        projector.wo_b.weight.copy_(full_b[:, rank * width : (rank + 1) * width] if sharding else full_b)
    projector.wo_b.input_size = 4
    projector.wo_b.input_size_per_partition = width
    projector.wo_b.output_size = projector.wo_b.output_size_per_partition = 4
    projector.wo_b.reduce_results = True
    projector.wo_b.skip_bias_add = False
    projector.n_local_groups = world
    projector.n_local_heads = world
    projector.head_dim = width
    projector.support_fp8_attention = False
    projector.enable_pcp_o_proj_weight_sharding = sharding
    projector.wo_a_pcp_weight_method = projector.wo_a.quant_method
    projector.wo_b_pcp_weight_method = projector.wo_b.quant_method
    group = SimpleNamespace(world_size=world, rank_in_group=rank, device_group=object())
    projector.vllm_config = SimpleNamespace(
        num_speculative_tokens=speculative_tokens,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        compilation_config=compilation_config,
        model_config=SimpleNamespace(dtype=torch.float32),
    )
    projector._parallel_o_proj = ParallelOProjection(
        world * width,
        projector.wo_b,
        config=WeightSwitchConfig.from_group(group),
        tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
        pool={},
        pool_key="dsa_pcp_o_proj",
        project_full=dsa_cp.dsa_v1.AscendDSAImpl._forward_o_proj.__get__(projector),
        decode_sharded=decode_sharded,
        input_layer=projector.wo_a,
        input_projection=projector._wo_a_bmm,
        num_input_groups=world,
    )
    projector._parallel_o_proj.enabled = sharding
    monkeypatch.setattr(dsa_cp.AscendDSAPCPImpl, "o_proj_full_pools", {})

    def matmul(value, weight, **kwargs):
        events.append("project")
        return torch.bmm(value.transpose(0, 1), weight).transpose(0, 1)

    def gather_weight(value, group, *, output, async_op):
        events.append("weights")
        assert async_op
        expected = full_a if value.ndim == 3 else full_b.T
        output.copy_(expected)
        return output, SimpleNamespace(wait=lambda: events.append("weight_wait"))

    def reduce(value):
        events.append("reduce")
        inputs = torch.cat(projector.peer_inputs) if decode_sharded else projector.reference_input
        expected = torch.nn.functional.linear(
            inputs[:, rank * width : (rank + 1) * width], full_projection[:, rank * width : (rank + 1) * width]
        )
        torch.testing.assert_close(value, expected)
        return torch.nn.functional.linear(inputs, full_projection)

    def exchange(destination, source, *, group):
        events.append("exchange")
        assert group is projector._parallel_o_proj.config.group.device_group
        assert source.data_ptr() == projector._parallel_o_proj.all_gather_input.data_ptr()
        assert destination.data_ptr() == projector._parallel_o_proj.all_gather_output.data_ptr()
        peers = projector.peer_inputs
        torch.testing.assert_close(source, peers[rank])
        destination.copy_(torch.cat(peers))

    def scatter(destination, source, *, group):
        events.append("scatter")
        assert group is projector._parallel_o_proj.config.group.device_group
        assert source.data_ptr() == projector._parallel_o_proj.reduce_scatter_input.data_ptr()
        assert destination.data_ptr() == projector._parallel_o_proj.reduce_scatter_output.data_ptr()
        destination.copy_(reduce(source).chunk(world)[rank])

    group.all_reduce = reduce

    monkeypatch.setattr(dsa_cp.dsa_v1.torch_npu, "npu_transpose_batchmatmul", matmul, raising=False)
    # Match the runtime import even when another UT replaces sys.modules.
    monkeypatch.setattr(importlib.import_module("vllm_ascend.distributed.utils"), "all_gather_async", gather_weight)
    monkeypatch.setattr(dsa_cp, "get_pcp_group", lambda: group)
    monkeypatch.setattr(dsa_cp, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", exchange)
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", scatter)
    monkeypatch.setattr(dsa_cp.dsa_v1, "oproj_tp_enable", lambda: False)
    monkeypatch.setattr(torch.ops.vllm, "unquantized_gemm", torch.nn.functional.linear, raising=False)
    if sharding and decode_sharded:
        projector._parallel_o_proj._prepare_exchange_buffers(projector.vllm_config)
    return projector


def _query_indexer(select):
    # Keep the real prepared-query/quantization orchestration; emulate kernels.
    return SimpleNamespace(
        fused_prologue_qw=None,
        project_query=lambda qr: qr.clone(),
        project_weights=lambda hidden: hidden.clone(),
        apply_query_rope=lambda *args: None,
        quantize_query=lambda query: (query.clone(), torch.ones(query.shape[0])),
        select_projected=select,
    )


@pytest.fixture
def builders(monkeypatch):
    """Allocate real CPU builders with visible RoPE values and small caches."""
    full_cos = torch.arange(128, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 1, 1, 2).contiguous()
    full_sin = -full_cos
    rope_state = rope_dsv4.RopeGlobalState()
    rope_state.full_rope_cache["cp-test"] = (full_cos, full_sin)
    rope_state.registry_summary["cp-test"] = {"default"}
    rope_state.layer_info[LAYER] = ("cp-test", ["default"])
    monkeypatch.setattr(rope_dsv4, "_ROPE_STATE", rope_state)
    for module in (dsa_v41, dsa_v41_cp):
        monkeypatch.setattr(module, "get_full_cos_and_sin_dsa_for_layer", lambda name: (full_cos, full_sin))

    def make(world=2, rank=0, *, max_seqs=2, graph_sizes=(12, 24), dcp=1, decode_sharded=False, role="kv_producer"):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                prefill_context_parallel_size=world,
                decode_context_parallel_size=dcp,
                pcp_shard_decode_requests=decode_sharded,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, max_num_batched_tokens=64),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "MooncakeConnectorV2", "kv_role": role},
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": role,
                            "kv_connector_extra_config": {"use_layerwise": True},
                        },
                    ],
                },
            )
            if role
            else None,
            speculative_config=None if decode_sharded else SimpleNamespace(num_speculative_tokens=5),
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=graph_sizes,
                cudagraph_mode=CUDAGraphMode.NONE if decode_sharded else CUDAGraphMode.FULL_DECODE_ONLY,
                static_forward_context={},
            ),
            cache_config=SimpleNamespace(block_size=8, cache_dtype="auto"),
            model_config=SimpleNamespace(
                architecture="DeepseekV41ForCausalLM",
                hf_text_config=SimpleNamespace(
                    sliding_window=4,
                    num_attention_heads=2,
                    head_dim=2,
                    qk_rope_head_dim=2,
                    index_topk=3,
                ),
            ),
        )
        common = dict(block_size=8, num_kv_heads=1, head_size=2, dtype=torch.float32)
        layer_configs = {
            "swa": SlidingWindowManager.layer_config(AscendMLAAttentionSpec(**common), sliding_window=4),
            "long_kv": FullAttentionManager.layer_config(AscendMLAAttentionSpec(**common, tokens_per_state=2)),
            "index_k": FullAttentionManager.layer_config(
                AscendMLAAttentionSpec(**common, tokens_per_state=2, scale_dim=1)
            ),
            "compressor_state": CircularBufferManager.layer_config(
                AttentionSpec(**common, head_size_v=0, tokens_per_state=2)
            ),
        }
        for kind, layer_config in layer_configs.items():
            dsa_v41.DeepseekV41CacheLayer(config, PREFIXES[kind], layer_config, dsa_v41.DeepseekV41CacheBackend)
        monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(world_size=world, rank_in_group=rank))
        monkeypatch.setattr(dsa_cp, "get_tp_group", lambda: SimpleNamespace(world_size=world, rank_in_group=rank))
        builder_class = dsa_v41_cp.AscendDSAV41PCPMetadataBuilder
        result = {
            kind: builder_class(layer_config.spec, [PREFIXES[kind]], config, torch.device("cpu"))
            for kind, layer_config in layer_configs.items()
        }
        for builder in result.values():
            builder.prepare_source_rope()
        return result

    def make_specialized(*args, specialized=False, ratio=2, **kwargs):
        result = make(*args, **kwargs)
        if not specialized and ratio == 2:
            return result
        role_classes: dict[str, type[dsa_v41_cp.AscendDSAV41PCPMetadataBuilder]] = {
            "swa": dsa_v41_cp.AscendDSAV41PCPSWAMetadataBuilder,
            "long_kv": dsa_v41_cp.AscendDSAV41PCPAttentionMetadataBuilder,
            "index_k": dsa_v41_cp.AscendDSAV41PCPIndexerMetadataBuilder,
            "compressor_state": dsa_v41_cp.AscendDSAV41PCPStateMetadataBuilder,
        }
        for kind, builder in result.items():
            spec = builder.kv_cache_spec
            if kind in {"long_kv", "index_k"}:
                spec = replace(spec, tokens_per_state=ratio)
            builder_cls = role_classes[kind] if specialized else type(builder)
            result[kind] = builder_cls(spec, builder.layer_names, builder.vllm_config, torch.device("cpu"))
            result[kind].prepare_source_rope()
        if specialized:
            dsa_v41_cp.AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers(result.values())
        return result

    return make_specialized


def _batch(world, rank, scenario, *, decode_sharded=False):
    """The runner's local view and independent canonical global context."""
    if scenario == "prefill":
        rows = PREFILL_ROWS[world]
        length = sum(map(len, rows)) // 2
        lengths, computed, flags = [length, length], [4, 8], [True, True]
        local_lengths = [length // (2 * world)] * 4
    elif scenario == "mixed":
        decode_length = 1 if decode_sharded else 6
        length = sum(map(len, PREFILL_ROWS[world])) // 2
        rows = [
            (list(range(length, length + decode_length)) if not decode_sharded or peer == 0 else [])
            + row[: len(row) // 2]
            for peer, row in enumerate(PREFILL_ROWS[world])
        ]
        lengths, computed, flags = [length, decode_length], [4, 8], [True, False]
        local_lengths = ([decode_length] if not decode_sharded or rank == 0 else []) + [length // (2 * world)] * 2
    elif scenario == "empty":
        rows = [[0]] + [[] for _ in range(world - 1)]
        lengths, computed, flags = [1], [3], [True]
        local_lengths = [1, 0] if rank == 0 else [0, 0]
    else:
        assert scenario in {"decode", "dummy"}
        if decode_sharded:
            # One request leaves nonowner ranks empty; two change decode ownership.
            lengths = [1] if scenario == "dummy" else [1, 1]
            computed, flags = [7, 8][: len(lengths)], [False] * len(lengths)
            rows = [[req for req in range(len(lengths)) if req % world == peer] for peer in range(world)]
            local_lengths = [1] * len(rows[rank]) or [0]
        else:
            rows = [list(range(6)) for _ in range(world)]
            lengths, computed, flags = [6], [8], [False]
            local_lengths = [6, 0, 0, 0]

    graph = scenario in {"decode", "dummy"} and not decode_sharded
    positions = torch.cat([torch.arange(start, start + length) for start, length in zip(computed, lengths)])
    num_tokens = len(positions)
    num_reqs = len(lengths)
    global_reqs = 4 if graph else num_reqs
    global_padded = 24 if graph else num_tokens + 2
    local_padded = 24 if graph else max(map(len, rows)) + 2
    offsets = np.array([0, *np.cumsum(lengths), *([num_tokens] * (global_reqs - num_reqs))], dtype=np.int32)
    seq_lens = torch.tensor(
        [start + length for start, length in zip(computed, lengths)] + [0] * (global_reqs - num_reqs), dtype=torch.int32
    )
    padded_positions = torch.cat([positions, torch.zeros(global_padded - num_tokens, dtype=torch.int64)])
    if scenario == "dummy":
        tables = torch.zeros((global_reqs, 2), dtype=torch.int32)
    else:
        tables = torch.tensor([[2 + 2 * req, 3 + 2 * req] for req in range(global_reqs)], dtype=torch.int32)
    slots = torch.cat(
        [
            16 * (req + 1) + torch.arange(start, start + length)
            for req, (start, length) in enumerate(zip(computed, lengths))
        ]
    )
    global_slots = torch.cat([slots, torch.full((global_padded - num_tokens,), -1)])
    global_batch = SimpleNamespace(
        num_tokens=num_tokens,
        num_tokens_after_padding=global_padded,
        num_reqs=num_reqs,
        num_reqs_after_padding=global_reqs,
        query_start_loc=torch.from_numpy(offsets.copy()),
        query_start_loc_np=offsets.copy(),
        seq_lens=seq_lens,
        seq_lens_np=seq_lens.numpy().copy(),
        seq_lens_cpu_upper_bound=seq_lens + 1000,
        num_computed_tokens_np=np.array(computed, dtype=np.int32),
        num_scheduled_tokens=np.array(lengths, dtype=np.int32),
        is_prefilling_np=np.array(flags),
        positions=padded_positions,
        dcp_local_seq_lens=None,
        attn_state=scenario,
        is_dummy=scenario == "dummy",
    )
    # First occurrence selects a single copy of replicated decode tokens.
    gathered_rows = torch.full((world, local_padded), -1, dtype=torch.int64)
    for peer, ids in enumerate(rows):
        gathered_rows[peer, : len(ids)] = torch.tensor(ids, dtype=torch.int64)
    restore = torch.tensor(
        [int((gathered_rows.flatten() == token).nonzero()[0]) for token in range(num_tokens)], dtype=torch.int64
    )
    restore = torch.cat([restore, torch.full((global_padded - num_tokens,), -99)])
    gathered_slots = torch.full_like(gathered_rows, -1)
    for peer, ids in enumerate(rows):
        gathered_slots[peer, : len(ids)] = slots[ids]
    context = AscendPCPAttentionContext(
        global_batch=global_batch,
        segments_by_rank=_rank_segments(global_batch, world, decode_sharded=decode_sharded),
        global_block_tables=(tables, tables if scenario == "dummy" else tables + 16),
        global_slot_mappings=torch.stack([global_slots, torch.where(global_slots >= 0, global_slots + 128, -1)]),
        hidden_restore_idx=restore,
    )
    local_ids = rows[rank]
    local_positions = torch.cat([positions[local_ids], torch.zeros(local_padded - len(local_ids), dtype=torch.int64)])
    local_offsets = torch.tensor([0, *np.cumsum(local_lengths)], dtype=torch.int32)
    local_seqs = torch.tensor(
        [
            int(local_positions[end - 1]) + 1 if end > start else 0
            for start, end in zip(local_offsets[:-1], local_offsets[1:])
        ],
        dtype=torch.int32,
    )
    local_tables = tables.repeat_interleave(2, dim=0)[: len(local_lengths)]
    if scenario in {"decode", "dummy"}:
        local_flags = [False] * len(local_lengths)
        if decode_sharded:
            local_tables = tables[local_ids] if local_ids else torch.zeros_like(tables[:1])
    elif scenario == "mixed":
        local_flags = ([False] if len(local_lengths) == 3 else []) + [True, True]
        local_tables = tables[([1] if len(local_lengths) == 3 else []) + [0, 0]]
    else:
        local_flags = [True] * len(local_lengths)
    local = AscendCommonAttentionMetadata(
        query_start_loc=local_offsets,
        query_start_loc_cpu=local_offsets.clone(),
        seq_lens=local_seqs,
        seq_lens_cpu=local_seqs.clone(),
        seq_lens_cpu_upper_bound=local_seqs + 1000,
        num_reqs=len(local_lengths),
        num_actual_tokens=len(local_ids),
        num_input_tokens=local_padded,
        max_query_len=max(local_lengths),
        max_seq_len=int(seq_lens.max()),
        block_table_tensor=local_tables,
        slot_mapping=gathered_slots.flatten().clone(),
        positions=local_positions,
        is_prefilling=torch.tensor(local_flags),
        attn_state=scenario,
        pcp_context=context,
        pcp_cache_group_idx=0,
    )
    return SimpleNamespace(
        local=local,
        context=context,
        rows=rows,
        positions=positions,
        slots=slots,
        local_ids=local_ids,
        graph=graph,
        lengths=lengths,
        computed=computed,
    )


def _build_planes(builders, batch):
    # Like the runner: batch metadata spans cache groups, physical mappings do
    # not. Global and local namespaces must stay separate within both scopes.
    shared_batch: dict[str, Any] = {}
    result: dict[str, Any] = {}
    for kind, builder in builders.items():
        group = int(kind in {"long_kv", "index_k"})
        slots = batch.local.slot_mapping.clone()
        if group:
            slots = torch.where(slots >= 0, slots + 128, -1)
        result[PREFIXES[kind]] = builder.build(
            0,
            batch.local.replace(slot_mapping=slots, pcp_context=batch.context, pcp_cache_group_idx=group),
            num_actual_reqs=1 if batch.graph else batch.local.num_reqs,
            full_graph_mode=batch.graph,
            common_v41_metadata={},
            common_v41_batch_metadata=shared_batch,
        )
    # The target adapter must ignore independent draft cache metadata.
    result["draft.attn"] = object()
    return result


def test_native_pcp_rejects_mismatched_group_before_cache_exchange(builders, monkeypatch):
    old = builders(world=4, role=None)["swa"]
    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=0))
    with pytest.raises(ValueError, match="world_size=8.*configured PCP size 4"):
        FlashMLAPCPSWAMetadataBuilder(old.kv_cache_spec, old.layer_names, old.vllm_config, torch.device("cpu"))


@pytest.mark.parametrize("world", [2, 4, 8])
def test_native_draft_cache_in_target_warmup_accepts_both_segments(builders, monkeypatch, world):
    # The target builds metadata for all cache groups before DSpark runs.
    # A full prefill batch of 64 requests has 128 rank-local segments.
    old = builders(world, max_seqs=64, graph_sizes=(), role=None)["swa"]
    config = old.vllm_config
    config.scheduler_config.max_num_batched_tokens = 4096
    config.attention_config = SimpleNamespace(backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41)
    monkeypatch.setattr("vllm_ascend.attention.utils.get_current_vllm_config", lambda: config)
    builder = FlashMLADraftBackend.get_builder_cls()(old.kv_cache_spec, old.layer_names, config, torch.device("cpu"))
    chunk = 64 // (2 * world)
    common = SimpleNamespace(
        seq_lens=torch.tensor([chunk, 64] * 64, dtype=torch.int32),
        query_start_loc=torch.arange(129, dtype=torch.int32) * chunk,
        positions=None,
    )
    result = builder._build_batch_metadata(common, 128, 128, 4096 // world)
    torch.testing.assert_close(result["seq_lens"], common.seq_lens)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("scenario", ["empty", "prefill", "mixed", "decode"])
def test_native_pcp_updates_global_swa_even_without_local_queries(builders, monkeypatch, world, scenario):
    planes = builders(world, rank=world - 1, role=None, specialized=True)
    config = planes["swa"].vllm_config
    config.attention_config = SimpleNamespace(backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41)
    config.parallel_config.pcp_shard_decode_requests = True
    monkeypatch.setattr("vllm_ascend.attention.utils.get_current_vllm_config", lambda: config)
    for kind, backend, expected in (
        ("swa", FlashMLASWABackend, FlashMLAPCPSWAMetadataBuilder),
        ("long_kv", FlashMLALongBackend, FlashMLAPCPLongMetadataBuilder),
    ):
        cls = backend.get_builder_cls()
        assert cls is expected
        old = planes[kind]
        planes[kind] = cls(old.kv_cache_spec, old.layer_names, config, torch.device("cpu"))
        planes[kind].prepare_source_rope()
    batch = _batch(world, world - 1, scenario)
    metadata = _build_planes(planes, batch)
    swa = metadata[PREFIXES["swa"]]
    if scenario == "decode":
        assert swa.global_metadata is None
        torch.testing.assert_close(swa.flat_slot_mapping[:6], batch.slots)
        return

    assert swa.global_metadata is not None
    assert swa.num_actual_tokens == len(batch.local_ids)
    assert metadata[PREFIXES["long_kv"]].global_metadata.num_actual_tokens == len(batch.positions)
    # Label each projected row by its scheduler index, including replicated decode rows.
    peers = torch.full((world - 1, swa.local_num_tokens_after_padding, 1), -1.0)
    for peer, ids in zip(peers, batch.rows[:-1]):
        peer[: len(ids), 0] = torch.tensor(ids, dtype=torch.float32)
    group = SimpleNamespace(all_gather=lambda rows, dim: torch.cat([peers.flatten(0, 1), rows], dim=dim))
    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: group)
    writes = []
    # CPU CI has no FlashMLA wheel. Stub the lazy import before it loads the device kernels.
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.deepseek_v41.flashmla_kv.cache",
        SimpleNamespace(write=lambda cache, slots, rows: writes.append((slots, rows))),
    )
    attn = SimpleNamespace(dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=object())))
    rows = torch.tensor(batch.local_ids, dtype=torch.float32).view(-1, 1)
    AscendDSAV41FlashMLAPCPImpl._write_swa_cache(attn, swa, rows)
    [(slots, restored)] = writes
    torch.testing.assert_close(slots, batch.slots)
    torch.testing.assert_close(restored[:, 0], torch.arange(len(batch.positions), dtype=torch.float32))


@pytest.mark.parametrize("decode", [False, True])
def test_native_pcp_peer_without_prefill_still_publishes_all_cache_planes(monkeypatch, decode):
    # Rank 0 contributes the only prefill row. Rank 1 is empty or has
    # just the replicated decode. Its local slot is masked in both cases.
    impl = object.__new__(AscendDSAV41FlashMLAPCPImpl)
    impl.multistream_dsv4_dsa_overlap = False
    swa = object.__new__(dsa_v41_cp.AscendDSAV41PCPMetadata)
    swa.num_actual_tokens = swa.num_decodes = swa.num_actual_reqs = swa.num_reqs = int(decode)
    swa.num_prefills = 0
    swa.local_num_tokens_after_padding = 2
    swa.hidden_restore_idx = torch.arange(1 + int(decode))
    swa.global_metadata = SimpleNamespace(flat_slot_mapping=torch.tensor([17, 22])[: 1 + int(decode)])
    swa.c2_metadata = SimpleNamespace(
        send_token_indices=torch.tensor([0, 0]),
        send_valid_mask=torch.tensor([decode, False]),
        prev_token_row_indices=torch.tensor([-1]),
        ring_source_row_indices=swa.hidden_restore_idx,
        ring_request_indices=swa.hidden_restore_idx,
        ring_token_offsets=torch.zeros_like(swa.hidden_restore_idx),
    )
    old_ring = torch.full((2, 32, 1, 4), 3.0)
    state = SimpleNamespace(c2_metadata_group_id=None, c2_ring_metadata=object())
    local = SimpleNamespace(swa=swa, compressor=SimpleNamespace(state=state), rope=lambda *_: (None, None))
    full = SimpleNamespace(
        swa=swa.global_metadata, compressor=SimpleNamespace(state=state), rope=lambda *_: (None, None)
    )
    full.swa.num_input_tokens = 1 + int(decode)
    state.c2_source_cos = state.c2_source_sin = torch.ones(2, 2)
    events: list[object] = []
    peer = torch.tensor([[4.0, 4.0], [7.0, 7.0]])
    hidden = peer[1:] if decode else peer[:0]

    def gather(rows, dim):
        events.append(("gather", tuple(rows.shape)))
        if rows.shape[1] == 4:
            assert not torch.count_nonzero(rows[int(decode) :])
            return torch.cat((torch.cat((peer, -peer), dim=1), rows))
        return torch.cat((peer, rows))

    def pool(kv, scores, metadata, *, prev_rows, prev_row_indices):
        events.append("pool")
        assert prev_row_indices.tolist() == [-1]
        assert old_ring[0, 0, 0, 0] == 3
        torch.testing.assert_close(scores, -kv)
        return kv

    def ring_write(rows, ring, *args):
        events.append("ring")
        torch.testing.assert_close(rows[0], torch.tensor([4.0, 4.0, -4.0, -4.0]))
        ring.zero_()

    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    monkeypatch.setattr("vllm_ascend.ops.triton.compressor.compressor_triton.write_pcp_ring_rows", ring_write)
    attn = SimpleNamespace(
        packed_qkv_weight=object(),
        rotary_emb=SimpleNamespace(layername=LAYER),
        head_dim=2,
        wq_a=torch.nn.Identity(),
        q_norm=torch.nn.Identity(),
        wq_b=torch.nn.Identity(),
    )
    impl._project_kv = lambda attn, h, *_: h.float()
    impl._prepare_indexer_inputs = lambda *_: None
    impl._quantize_indexer_query = lambda *_: None
    monkeypatch.setattr(
        "vllm_ascend.attention.dsa_v41_flashmla.AscendDSAV41FlashMLAImpl._write_swa_cache",
        staticmethod(
            lambda attn, meta, rows: events.append(("swa", meta.flat_slot_mapping.tolist(), rows[:, 0].tolist()))
        ),
    )
    impl._write_flashmla_compressed_caches = lambda attn, rows, *_: events.append(("long", rows[:, 0].tolist()))
    for ratio in (1, 2):
        events.clear()
        impl.role = SimpleNamespace(is_kv_source=True, is_index_source=False, compress_ratio=ratio)
        attn.compressor = (
            torch.nn.Identity()
            if ratio == 1
            else SimpleNamespace(
                width=2,
                c2_projection_weight=object(),
                project_c2=lambda x: (x.float(), -x.float()),
                pool_projected=pool,
                state_cache=SimpleNamespace(kv_cache=old_ring),
            )
        )
        q, _ = impl._preprocess(attn, hidden.bfloat16(), local, full)
        assert (q is not None) == decode
        expected = [4.0, 7.0] if decode else [4.0]
        order: list[object] = [("gather", (2, 2)), ("swa", [17, 22] if decode else [17], expected)]
        if ratio == 2:
            order.extend([("gather", (2, 4)), *(["pool"] if decode else []), "ring"])
        assert events == [*order, ("gather", (2, 2)), ("long", expected)]


class TestPCPMetadata:
    @pytest.mark.parametrize(
        "world,tp,rank,scenario,sharded",
        [
            (4, 2, 3, "prefill", False),
            (4, 2, 1, "mixed", True),
            (4, 2, 3, "decode", False),
            (8, 1, 7, "prefill", False),
            (8, 2, 5, "prefill", True),
            (8, 1, 7, "decode", False),
            (8, 2, 7, "decode", False),
            (8, 2, 1, "decode", True),
            (8, 1, 7, "empty", True),
            (8, 2, 0, "dummy", True),
            (8, 2, 7, "dummy", True),
        ],
    )
    @pytest.mark.parametrize("int8_long_kv", [False, True])
    def test_pcp_batch_swa_slots(self, builders, monkeypatch, world, tp, rank, scenario, sharded, int8_long_kv):
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

        role = None if int8_long_kv else "kv_producer"
        template = builders(world, rank, decode_sharded=sharded, specialized=True, role=role)["swa"]
        config = template.vllm_config
        config.cache_config.cache_dtype = INT8_SWA_BF16 if int8_long_kv else "auto"
        config.parallel_config.tensor_parallel_size = tp
        spec = template.kv_cache_spec
        swa_lc = SlidingWindowManager.layer_config(spec, sliding_window=4)
        # The long-KV group and one or two ring groups precede the SWA groups.
        first_swa, group_width = (3, 2) if int8_long_kv else (2, 4)
        groups: list[list[SimpleNamespace]] = [[] for _ in range(first_swa + 40 // group_width)]
        owners = []
        for gid in range(first_swa, len(groups)):
            start = (gid - first_swa) * group_width
            names = [f"model.layers.{layer}.swa_cache" for layer in range(start, start + group_width)]
            dsa_v41.DeepseekV41CacheLayer(config, names[0], swa_lc, dsa_v41.DeepseekV41SWABackend)
            builder = type(template)(spec, names, config, torch.device("cpu"))
            builder.prepare_source_rope()
            owners.append(builder)
            groups[gid].append(
                SimpleNamespace(
                    layer_names=names,
                    kernel_block_size=None,
                    metadata_builders=[builder],
                    get_metadata_builder=lambda _, b=builder: b,
                    _with_kernel_block_table=lambda common: common,
                    build_metadata=builder.build,
                )
            )
        type(template).prepare_shared_buffers(owners)
        cfg = KVCacheConfig(
            num_blocks=1024,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup.from_layers(
                    {name: swa_lc for name in (group[0].layer_names if group else [f"group.{gid}"])}
                )
                for gid, group in enumerate(groups)
            ],
        )
        batch_slots = Mock(wraps=owners[0]._batch_swa_slots)
        global_batch_slots = Mock(wraps=owners[0]._global_builder._batch_swa_slots)
        monkeypatch.setattr(owners[0], "_batch_swa_slots", batch_slots)
        monkeypatch.setattr(owners[0]._global_builder, "_batch_swa_slots", global_batch_slots)

        def run(case, shift, capture=False):
            batch = _batch(world, rank, case, decode_sharded=sharded)
            local, context = batch.local, batch.context
            partitioned = case not in {"decode", "dummy"} or sharded

            def expand(row):
                offsets = torch.arange(len(groups))[:, None] * 128 + shift
                # Reproduce the runner's strided [:, :padded_tokens] input.
                return torch.nn.functional.pad(torch.where(row >= 0, row + offsets, -1), (0, 7))[:, :-7]

            gathered = expand(local.slot_mapping)
            if sharded and case in {"decode", "dummy"}:
                batch.graph = True
            if not partitioned:
                # Nonzero ranks do not own any gathered writes in replicated decode.
                gathered.view(len(groups), world, -1)[:, rank].fill_(-1)
            global_slots = expand(context.global_slot_mappings[0])
            expected = global_slots.clone()
            if case == "dummy":
                expected.fill_(-1)
            context = replace(
                context,
                global_slot_mappings=global_slots,
                global_block_tables=(context.global_block_tables[0],) * len(groups),
            )
            batch_slots.reset_mock()
            global_batch_slots.reset_mock()
            result = build_attn_metadata(
                attn_groups=groups,
                num_reqs=local.num_reqs,
                num_actual_reqs=1 if batch.graph else local.num_reqs,
                num_tokens=local.num_input_tokens,
                num_actual_tokens=local.num_actual_tokens,
                query_start_loc_gpu=local.query_start_loc,
                query_start_loc_cpu=local.query_start_loc_cpu,
                max_query_len=local.max_query_len,
                seq_lens=local.seq_lens,
                seq_lens_np=local.seq_lens.numpy(),
                max_seq_len=local.max_seq_len,
                positions=local.positions,
                is_prefilling=local.is_prefilling,
                block_tables=[local.block_table_tensor] * len(groups),
                slot_mappings=gathered,
                kv_cache_config=cfg,
                pcp_context=context,
                full_graph_mode=batch.graph,
                for_cudagraph_capture=capture,
            )
            assert global_batch_slots.call_count == int(int8_long_kv and partitioned)
            assert batch_slots.call_count == int(int8_long_kv and not partitioned)
            addresses = []
            for gid in range(first_swa, len(groups)):
                query = result[groups[gid][0].layer_names[0]]
                write = query.global_metadata if partitioned else query
                flat = expected[gid]
                coords = torch.stack((flat // 8, flat % 8), dim=-1).int()
                coords[flat < 0] = -1
                torch.testing.assert_close(write.flat_slot_mapping, flat)
                torch.testing.assert_close(write.slot_mapping, coords)
                addresses.append((write.slot_mapping.data_ptr(), write.flat_slot_mapping.data_ptr()))
                if partitioned:
                    assert torch.all(query.slot_mapping == -1)
            assert len(set(addresses)) == len(owners)
            return addresses

        if scenario == "decode" and not sharded:
            pointers = run("dummy", 0, capture=True)
            assert run("decode", 3) == pointers
            assert run("dummy", 5) == pointers
            assert run("decode", 9) == pointers
        else:
            assert run(scenario, 0) == run(scenario, 9)

    def test_real_batch_requires_partition_segments(self, builders):
        owners = builders(2, 1, specialized=True, decode_sharded=True)
        batch = _batch(2, 1, "decode", decode_sharded=True)
        batch.context = replace(batch.context, segments_by_rank=None)
        with pytest.raises(ValueError, match="Missing PCP segments"):
            _build_planes(owners, batch)

    def test_compact_replay_skips_c2_metadata(self, builders):
        batch = _batch(2, 0, "prefill")
        common = batch.local.replace(pcp_context=replace(batch.context, segments_by_rank=None))
        swa = builders(specialized=True)["swa"]
        metadata = swa.build(0, common, build_compressor_metadata=False)
        assert metadata.c2_metadata is None
        assert metadata.global_metadata.num_actual_tokens == len(batch.positions)

    @pytest.mark.parametrize("rank", [0, 1])
    def test_sharded_decode_graph_reuses_c2_buffers_and_masks_padding(self, builders, rank):
        owners = builders(2, rank, specialized=True, decode_sharded=True)
        addresses = None
        for scenario in ("decode", "dummy", "decode"):
            batch = _batch(2, rank, scenario, decode_sharded=True)
            batch.graph = True
            metadata = _build_planes(owners, batch)
            c2_metadata = metadata[PREFIXES["swa"]].c2_metadata
            current = tuple(getattr(c2_metadata, name).data_ptr() for name in c2_metadata.__dataclass_fields__)
            if addresses is None:
                addresses = current
            assert current == addresses
            assert c2_metadata.send_token_indices.numel() == batch.local.num_input_tokens
            assert c2_metadata.ring_request_indices.numel() == batch.context.global_batch.num_tokens_after_padding
            if scenario == "dummy":
                assert torch.all(c2_metadata.prev_token_row_indices == -1)
            live = 0 if scenario == "dummy" else len(batch.positions)
            assert torch.all(c2_metadata.ring_request_indices[live:] == -1)
            assert c2_metadata.send_valid_mask.sum() == int(scenario != "dummy")
            assert c2_metadata.ring_request_indices[:live].tolist() == list(range(live))

    @pytest.mark.parametrize("graph_width", [1, 8])
    @pytest.mark.parametrize("packed_cache", [False, True])
    def test_empty_rank_disables_captured_query_tasks(self, builders, graph_width, packed_cache):
        owners = builders(world=4, rank=3, decode_sharded=True)
        _build_planes(owners, _batch(4, 3, "prefill", decode_sharded=True))
        for builder in (owners["swa"], owners["compressor_state"]):
            if packed_cache:
                builder._a5_smla_metadata = torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
            captured = [builder._smla_metadata, builder._qli_metadata, builder._c2_ring_metadata]
            if packed_cache:
                captured.append(builder._a5_smla_metadata)
            for buffer in captured:
                buffer.fill_(1)
            addresses = [buffer.data_ptr() for buffer in captured]
            global_buffers = [builder._global_builder._seq_lens, builder._global_builder._c2_ring_metadata]
            for buffer in global_buffers:
                buffer.fill_(7)
            batch = _batch(4, 3, "decode", decode_sharded=True)
            common = batch.local.replace(
                num_reqs=graph_width,
                num_input_tokens=graph_width,
                query_start_loc=torch.arange(graph_width + 1, dtype=torch.int32),
            )

            result = builder._build_empty_local_metadata(common)

            assert result.num_actual_tokens == 0
            assert result.num_input_tokens == graph_width
            assert torch.count_nonzero(result.seq_lens) == 0
            assert torch.all(result.slot_mapping == -1)
            assert [buffer.data_ptr() for buffer in captured] == addresses
            assert all(torch.count_nonzero(buffer) == 0 for buffer in captured)
            assert all(torch.all(buffer == 7) for buffer in global_buffers)

    @pytest.mark.parametrize(
        "world,rank,scenario,decode_sharded",
        [
            (2, 0, "prefill", False),
            (2, 1, "prefill", False),
            (4, 3, "prefill", False),
            (2, 1, "mixed", False),
            (4, 0, "mixed", False),
            (2, 0, "decode", False),
            (4, 3, "dummy", False),
            (4, 0, "empty", False),
            (4, 3, "empty", False),
            (2, 0, "decode", True),
            (2, 1, "decode", True),
            (2, 0, "dummy", True),
            (4, 3, "dummy", True),
            (4, 1, "mixed", True),
        ],
    )
    @pytest.mark.parametrize("specialized", [False, True])
    def test_local_queries_and_global_cache_planes(self, builders, world, rank, scenario, decode_sharded, specialized):
        batch = _batch(world, rank, scenario, decode_sharded=decode_sharded)
        owners = builders(world, rank, specialized=specialized, decode_sharded=decode_sharded)
        assert all(builder._is_decode_sharded == decode_sharded for builder in owners.values())
        metadata = _build_planes(owners, batch)
        for kind, prefix in PREFIXES.items():
            local = metadata[prefix]
            needs_global_metadata = scenario not in {"decode", "dummy"} or decode_sharded
            global_meta = local.global_metadata if needs_global_metadata else local
            assert isinstance(local, dsa_v41_cp.AscendDSAV41PCPMetadata) == needs_global_metadata
            if not needs_global_metadata:
                assert local.global_metadata is None
            assert local.num_actual_tokens == len(batch.local_ids)
            if needs_global_metadata:
                assert local.local_num_tokens_after_padding == batch.local.num_input_tokens
            assert global_meta.num_actual_tokens == len(batch.positions)
            assert global_meta.num_actual_reqs == len(batch.lengths)
            torch.testing.assert_close(local.positions[: len(batch.local_ids)], batch.positions[batch.local_ids])
            torch.testing.assert_close(global_meta.positions[: len(batch.positions)], batch.positions)
            if needs_global_metadata:
                assert torch.all(local.hidden_restore_idx[len(batch.positions) :] == 0)
            if batch.graph:
                expected_offsets = torch.arange(0, 25, 6, dtype=torch.int32)
                torch.testing.assert_close(local.query_start_loc, expected_offsets)
                torch.testing.assert_close(global_meta.query_start_loc, expected_offsets)
                assert torch.count_nonzero(local.seq_lens[1:]) == 0
                assert torch.count_nonzero(global_meta.seq_lens[1:]) == 0
            if kind == "compressor_state":
                if needs_global_metadata:
                    assert local.c2_metadata is metadata[PREFIXES["swa"]].c2_metadata
                    assert (local.c2_ring_metadata is not None) == bool(batch.local_ids)
                    if batch.local_ids:
                        used_local = batch.local.query_start_loc.diff()
                        if scenario == "dummy":
                            used_local = torch.zeros_like(used_local)
                        torch.testing.assert_close(local.c2_ring_metadata[1], used_local)
                        expected_complete = batch.positions[batch.local_ids].remainder(2) == 1
                        if scenario == "dummy":
                            expected_complete.zero_()
                        torch.testing.assert_close(local.c2_complete_mask[: len(batch.local_ids)], expected_complete)
                used = torch.zeros_like(global_meta.c2_ring_metadata[1])
                if scenario != "dummy":
                    used[: len(batch.lengths)] = torch.tensor(batch.lengths, dtype=used.dtype)
                torch.testing.assert_close(global_meta.c2_ring_metadata[1], used)
                complete = torch.zeros_like(global_meta.c2_complete_mask)
                if scenario != "dummy":
                    complete[: len(batch.positions)] = batch.positions.remainder(2) == 1
                torch.testing.assert_close(global_meta.c2_complete_mask, complete)
                assert torch.all(global_meta.slot_mapping == -1)
                continue
            expected = batch.slots + (128 if kind in {"long_kv", "index_k"} else 0)
            if kind in {"long_kv", "index_k"}:
                expected = torch.tensor([slot // 2 if int(slot) % 2 else -1 for slot in expected])
            if scenario == "dummy":
                expected.fill_(-1)
            block_size = 4 if kind in {"long_kv", "index_k"} else 8
            assert global_meta.storage_block_size == local.storage_block_size == block_size
            expected_slots = torch.stack((expected // block_size, expected % block_size), dim=1)
            expected_slots[expected < 0] = -1
            torch.testing.assert_close(global_meta.slot_mapping[: len(expected)], expected_slots.to(torch.int32))
            assert torch.all(global_meta.slot_mapping[len(expected) :] == -1)
            if specialized and needs_global_metadata:
                assert torch.all(local.slot_mapping == -1)
            else:
                torch.testing.assert_close(
                    local.slot_mapping[: len(batch.local_ids)], expected_slots[batch.local_ids].to(torch.int32)
                )
            assert torch.all(local.slot_mapping[len(batch.local_ids) :] == -1)
            if kind == "swa" and batch.local_ids and needs_global_metadata:
                assert local.cos[LAYER].data_ptr() != global_meta.cos[LAYER].data_ptr()
                torch.testing.assert_close(
                    local.cos[LAYER][: len(batch.local_ids), 0, 0, 0], batch.positions[batch.local_ids].float()
                )
                torch.testing.assert_close(
                    global_meta.cos[LAYER][: len(batch.positions), 0, 0, 0], batch.positions.float()
                )

    @pytest.mark.parametrize("max_seqs,graph_sizes", [(2, (12, 24)), (16, ())])
    def test_capacity_and_buffer_lifetime_across_batches(self, builders, monkeypatch, max_seqs, graph_sizes):
        group = builders(max_seqs=max_seqs, graph_sizes=graph_sizes)
        global_builds = []
        for builder in group.values():
            assert builder._seq_lens.numel() >= max(2 * max_seqs, max(graph_sizes, default=0)) + 1
            assert builder._global_builder._seq_lens.numel() >= max(max_seqs, max(graph_sizes, default=0)) + 1
            build = Mock(wraps=builder._global_builder.build)
            monkeypatch.setattr(builder._global_builder, "build", build)
            global_builds.append(build)

        def addresses():
            buffers: list[int] = []
            for builder in group.values():
                for owner in (builder, builder._global_builder):
                    buffers.extend(
                        getattr(owner, name).data_ptr()
                        for name in (
                            "_seq_lens",
                            "_c2_ring_metadata",
                            "_c2_complete_mask",
                            "_c2_source_positions",
                            "_slot_mapping_2d",
                            "_flat_slot_mapping",
                        )
                    )
                buffers.append(builder._hidden_restore_idx_buffer.data_ptr())
                for rope in builder._pcp_rope_buffers.values():
                    buffers.extend(t.data_ptr() for t in rope)
            return tuple(buffers)

        initial = addresses()
        for scenario in ("prefill", "decode", "dummy", "empty", "mixed", "decode", "prefill"):
            previous_calls = [build.call_count for build in global_builds]
            if scenario in {"decode", "dummy"}:
                for builder in group.values():
                    builder._global_builder._device_metadata_tasks = (object(),)
            batch = _batch(2, 1, scenario)
            metadata = _build_planes(group, batch)
            swa = metadata[PREFIXES["swa"]]
            assert addresses() == initial
            if scenario in {"decode", "dummy"}:
                assert [build.call_count for build in global_builds] == previous_calls
                assert all(not builder.take_device_metadata_tasks() for builder in group.values())
            if isinstance(swa, dsa_v41_cp.AscendDSAV41PCPMetadata):
                assert torch.all(swa.hidden_restore_idx[len(batch.positions) :] == 0)
            if scenario != "empty":
                local_rope = swa.cos[LAYER].clone()
                group["swa"]._build_pcp_rope_views(batch.local, global_cache=True)
                torch.testing.assert_close(swa.cos[LAYER], local_rope)

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("stage", list(dsa_v41.DeviceMetadataStage))
    def test_metadata_tasks_cover_both_owners_and_are_drained_once(self, builders, asynchronous, stage):
        builder = builders()["swa"]
        if asynchronous:
            builder.enable_device_metadata()
        calls = []
        for name, owner in (("global", builder._global_builder), ("local", builder)):
            assert owner._device_metadata_enabled == asynchronous
            shared: dict[str, Any] = {}
            buffer = torch.zeros(1)
            run = lambda name=name: calls.append(name)
            assert owner._publish_task(shared, "task", buffer, stage, run) is buffer
            assert owner._publish_task(shared, "task", torch.ones(1), stage, run) is buffer
        tasks = builder.take_device_metadata_tasks()
        assert len(tasks) == (2 if asynchronous else 0)
        assert calls == ([] if asynchronous else ["global", "local"])
        for task in tasks:
            assert task.stage == stage
            task.run()
        assert calls == ["global", "local"]
        assert builder.take_device_metadata_tasks() == ()

    @pytest.mark.parametrize("rank", [0, 1])
    def test_a5_attention_metadata_has_one_local_owner_across_capture_and_prefill(self, builders, rank):
        owners = builders(rank=rank)
        swa_builder = owners["swa"]
        calls = []
        for owner in (swa_builder, swa_builder._global_builder):
            owner._uses_a5_packed_cache = True
            owner._a5_smla_metadata = torch.zeros(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
            owner._a5_smla_length_rows = torch.empty(64, 1, dtype=torch.int32)

            def metadata(*args, **kwargs):
                calls.append(kwargs["cu_seqlens_q"].clone())
                return torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)

            owner._device_backend = SimpleNamespace(mixed_quant_sparse_flash_mla_metadata=metadata)
        address = swa_builder._a5_smla_metadata.data_ptr()
        for scenario in ("prefill", "dummy", "decode", "mixed", "empty", "prefill"):
            batch = _batch(2, rank, scenario)
            with swa_builder.defer_device_metadata(in_graph=batch.graph):
                result = _build_planes(owners, batch)[PREFIXES["swa"]]
            tasks = swa_builder.take_device_metadata_tasks()
            assert not swa_builder._global_builder.take_device_metadata_tasks()
            assert len(tasks) == int(bool(batch.local_ids))
            for task in tasks:
                assert task.stage == dsa_v41.DeviceMetadataStage.ATTENTION
                assert task.group_id == id(swa_builder._a5_smla_metadata)
                task.run()
                torch.testing.assert_close(calls[-1], result.query_start_loc)
            assert swa_builder._a5_smla_metadata.data_ptr() == address
            assert torch.count_nonzero(swa_builder._global_builder._a5_smla_metadata) == 0

    @pytest.mark.parametrize("rank", [0, 1])
    @pytest.mark.parametrize("dcp", [2, 4])
    def test_dcp_gathers_global_pages_for_local_fragments(self, builders, rank, dcp, monkeypatch):
        build_layout = Mock(wraps=dsa_v41_cp.DCPReadLayout.build)
        monkeypatch.setattr(dsa_v41_cp.DCPReadLayout, "build", build_layout)
        owners = builders(rank=rank, dcp=dcp)
        batch = _batch(2, rank, "prefill")
        rows = (0, 0, 1, 1)
        batch.context = replace(batch.context, local_to_global_req_indices=rows)
        planes = _build_planes(owners, batch)
        sharded = [plane for plane in planes.values() if getattr(plane, "dcp_read_layout", None) is not None]
        assert sharded
        assert build_layout.call_count == len(sharded)
        for plane, call in zip(sharded, build_layout.call_args_list):
            # C2 compresses cache lengths, but DCP stripes the original sequence.
            _, lengths, max_length, block_size, world_size = call.args
            torch.testing.assert_close(lengths, plane.global_metadata.seq_lens)
            assert max_length == int(lengths.max())
            assert block_size == plane.logical_block_size
            assert world_size == dcp
            layout = plane.dcp_read_layout
            global_layout = plane.global_metadata.dcp_read_layout
            assert layout.local_page_ids is global_layout.local_page_ids
            torch.testing.assert_close(layout.block_table, global_layout.block_table[list(rows)])

    @pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both"])
    def test_replicated_pcp_keeps_ordinary_metadata(self, builders, role):
        for builder in builders(dcp=1, role=role).values():
            assert builder.dcp_size == 1

    def test_dcp_without_pcp_keeps_ordinary_read_metadata(self, builders):
        common = _batch(2, 0, "decode").local
        common = common.replace(slot_mapping=common.slot_mapping[: common.num_input_tokens])
        for owner in builders(world=1, max_seqs=common.num_reqs).values():
            config = owner.vllm_config
            config.parallel_config.decode_context_parallel_size = 2
            builder = dsa_v41.AscendDSAV41MetadataBuilder(
                owner.kv_cache_spec, owner.layer_names, config, torch.device("cpu")
            )
            builder.prepare_source_rope()
            metadata = builder.build(0, common)
            assert metadata.dcp_read_layout is None

    def test_builds_ordinary_metadata_without_pcp_context(self, builders):
        # A replicated draft decode builds through PCP builders without a
        # PCP context and must get the ordinary, PCP=1-shaped metadata.
        common = _batch(2, 0, "decode").local
        # Replicated drafts keep rank-local slots, unlike target PCP batches.
        common = common.replace(
            slot_mapping=common.slot_mapping[: common.num_input_tokens], pcp_context=None, pcp_cache_group_idx=None
        )
        for builder in builders().values():
            metadata = builder.build(0, common)
            assert not isinstance(metadata, dsa_v41_cp.AscendDSAV41PCPMetadata)


@pytest.fixture
def runtime(builders, monkeypatch):
    def make(*, sharding=True, overlap=True, rank=1, decode_sharded=False):
        events: list[str] = []
        owners = builders(2, rank, decode_sharded=decode_sharded)
        projector = _projector(monkeypatch, 2, rank, events, sharding=sharding, decode_sharded=decode_sharded)
        attn = SimpleNamespace(
            v41_layer_name=LAYER,
            rotary_emb=SimpleNamespace(layername=LAYER),
            n_heads=2,
            n_local_heads=2,
            head_dim=2,
            nope_head_dim=0,
            attn_sink=None,
            softmax_scale=1.0,
            wq_a=_linear(4, 4),
            wq_b=_linear(4, 4),
            wkv=_linear(4, 2),
            q_norm=torch.nn.Identity(),
            kv_norm=torch.nn.Identity(),
            dsa_attn=SimpleNamespace(
                swa_cache_layer=SimpleNamespace(kv_cache=torch.zeros(256, 2)),
                dsa_attn=SimpleNamespace(impl=projector),
            ),
        )
        projector.cv_wq_a, projector.cv_wq_b, projector.cv_wkv = map(CVLinearWrapper, (attn.wq_a, attn.wq_b, attn.wkv))
        monkeypatch.setattr(dsa_v41, "get_ascend_config", lambda: SimpleNamespace(multistream_dsv4_dsa_overlap=overlap))
        monkeypatch.setattr(dsa_v41, "oproj_tp_enable", lambda: False)
        impl = dsa_v41_cp.AscendDSAV41PCPImpl(
            "model.layers.0",
            SimpleNamespace(is_kv_source=False, is_index_source=False, has_long_context=False, compress_ratio=0),
            None,
            None,
            None,
        )
        context = SimpleNamespace(attn_metadata=None)
        for module in (dsa_v41, dsa_v41_cp):
            monkeypatch.setattr(module, "get_forward_context", lambda: context)

        def scatter(cache, slots, values):
            events.append("cache")
            valid = slots[:, 0] >= 0
            indices = slots[valid, 0].long() * 8 + slots[valid, 1]
            cache[indices] = values[valid]

        def attention(q, **kwargs):
            events.append("attention")
            return q.clone(), None

        monkeypatch.setattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", scatter, raising=False)
        monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla", attention, raising=False)
        monkeypatch.setattr(
            torch.ops._C_ascend, "inplace_partial_rotary_mul", lambda *args, **kwargs: None, raising=False
        )

        def run(scenario):
            batch = _batch(2, rank, scenario, decode_sharded=decode_sharded)
            metadata = _build_planes(owners, batch)
            context.attn_metadata = metadata
            canonical = torch.arange(len(batch.positions) * 4, dtype=torch.float32).view(-1, 4) + 1
            peers = []
            for ids in batch.rows:
                peer = torch.full((batch.local.num_input_tokens, 4), 9999.0)
                peer[: len(ids)] = canonical[ids]
                peers.append(peer)

            def gather(value, dim):
                events.append("cache_gather")
                if value.shape[-1] == attn.head_dim:
                    return torch.cat([peer[:, : attn.head_dim] for peer in peers], dim=dim).to(value.dtype)
                # Each request fits in the ring, so C2 sends every owned row.
                rank_send_rows = []
                for peer, ids in zip(peers, batch.rows):
                    send_rows = torch.zeros_like(value)
                    send_rows[: len(ids)] = peer[: len(ids), : attn.head_dim].repeat(1, 2)
                    rank_send_rows.append(send_rows)
                return torch.cat(rank_send_rows, dim=dim)

            monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
            monkeypatch.setattr(
                dsa_v41_cp,
                "all_gather_async",
                lambda value, group: (group.all_gather(value, dim=0), None),
            )
            monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
            projector.reference_input = torch.zeros_like(peers[rank])
            projector.reference_input[: len(batch.local_ids)] = canonical[batch.local_ids]
            projector.peer_inputs = [peer.masked_fill((peer == 9999.0), 0) for peer in peers]
            cache = attn.dsa_attn.swa_cache_layer.kv_cache
            expected_cache = cache.clone()
            if scenario != "dummy":
                expected_cache[batch.slots] = canonical[:, :2]
            output = torch.full_like(peers[rank], -777)
            assert impl.forward(attn, None, peers[rank], output) is output
            torch.testing.assert_close(output, projector.reference_input)
            torch.testing.assert_close(cache, expected_cache)
            return batch, metadata

        return SimpleNamespace(impl=impl, attn=attn, projector=projector, context=context, events=events, run=run)

    return make


class TestPCPBatchLifecycle:
    @pytest.mark.parametrize("wrapped", [False, True])
    @pytest.mark.parametrize(
        "q_scheme,kv_scheme,quantizations",
        [
            (AscendW8A8DynamicLinearMethod, AscendW8A8DynamicLinearMethod, 1),
            (AscendW8A8DynamicLinearMethod, AscendW4A8DynamicLinearMethod, 2),
            (AscendW4A8DynamicLinearMethod, AscendW8A8DynamicLinearMethod, 2),
            (AscendW4A8DynamicLinearMethod, AscendW4A8DynamicLinearMethod, 2),
        ],
    )
    def test_qkv_quantization_respects_wrapped_schemes(
        self, runtime, monkeypatch, wrapped, q_scheme, kv_scheme, quantizations
    ):
        state = runtime(overlap=True)
        for layer, scheme_cls in ((state.attn.wq_a, q_scheme), (state.attn.wkv, kv_scheme)):
            # Bypass checkpoint setup; execute the real scheme and adapter apply paths.
            scheme = scheme_cls.__new__(scheme_cls)
            layer.quant_method = AscendLinearMethod(scheme) if wrapped else scheme
            layer.weight_scale = torch.ones(layer.out_features)
            layer.scale_bias = torch.zeros(layer.out_features)
        state.projector.cv_wq_a = CVLinearWrapper(state.attn.wq_a)
        state.projector.cv_wkv = CVLinearWrapper(state.attn.wkv)
        inputs = []

        def dynamic_quant(value, **kwargs):
            assert value.dtype == torch.float32, "Quantization must consume the original floating-point input"
            inputs.append(value.clone())
            # The fixture uses small integral values, so a unit scale is exact.
            return value.to(torch.int8), torch.ones(value.shape[0])

        def quant_matmul(value, weight, scale, *, pertoken_scale, output_dtype, **kwargs):
            assert value.dtype == torch.int8
            assert pertoken_scale is not None
            return torch.nn.functional.linear(value.float() * pertoken_scale[:, None], weight).to(output_dtype)

        def grouped_matmul(*, x, weight, per_token_scale, output_dtype, **kwargs):
            assert output_dtype == torch.float32
            return [quant_matmul(x[0], weight[0], None, pertoken_scale=per_token_scale[0], output_dtype=output_dtype)]

        monkeypatch.setattr("torch_npu.npu_dynamic_quant", dynamic_quant, raising=False)
        monkeypatch.setattr("torch_npu.npu_quant_matmul", quant_matmul, raising=False)
        monkeypatch.setattr("torch_npu.npu_grouped_matmul", grouped_matmul, raising=False)
        batch, _ = state.run("prefill")
        assert len(inputs) == quantizations
        for value in inputs:
            torch.testing.assert_close(value, state.projector.reference_input[: len(batch.local_ids)])

    @pytest.mark.parametrize("ratio", [1, 2])
    @pytest.mark.parametrize("full_graph", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    def test_compressed_cache_rope_follows_restored_rows(self, monkeypatch, ratio, full_graph, native):
        cos = torch.arange(16).reshape(4, 1, 1, 4).float()
        sin = -cos
        local_swa = dsa_v41_cp.AscendDSAV41PCPMetadata.__new__(dsa_v41_cp.AscendDSAV41PCPMetadata)
        local_swa.local_num_tokens_after_padding = 2
        local_swa.hidden_restore_idx = torch.tensor([0, 2, 3, 0] if full_graph else [0, 2, 3])
        local_metadata = SimpleNamespace(swa=local_swa)
        cache = SimpleNamespace(slot_mapping=torch.tensor([[1, 0], [1, 1], [1, 2], [-1, -1]]))
        global_metadata = SimpleNamespace(
            swa=SimpleNamespace(num_actual_tokens=3, num_input_tokens=4),
            rope=lambda name, count: (cos[:count], sin[:count]),
            compressor=SimpleNamespace(cache=cache, state=SimpleNamespace(c2_source_cos=cos, c2_source_sin=sin)),
            indexer=SimpleNamespace(cache=cache),
        )
        num_rows = local_swa.hidden_restore_idx.numel()
        hidden_states = torch.arange(8).reshape(1, 8).float()
        gathered = torch.arange(32).reshape(4, 8).float()
        group = SimpleNamespace(all_gather=Mock(return_value=gathered))
        monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: group)
        seen = []

        def check_rope(value, actual_cos, actual_sin):
            seen.append(value.shape[0])
            assert value.shape[0] == actual_cos.shape[0] == actual_sin.shape[0] == num_rows
            torch.testing.assert_close(actual_cos, cos[:num_rows])
            torch.testing.assert_close(actual_sin, sin[:num_rows])

        attn = SimpleNamespace(
            compressor=torch.nn.Identity(),
            rotary_emb=SimpleNamespace(layername=LAYER),
            indexer=SimpleNamespace(update_keys=lambda value, slots, cos, sin: check_rope(value, cos, sin)),
            long_kv_cache=SimpleNamespace(
                kv_cache=torch.empty(1, 4, 1, 8, dtype=torch.bfloat16), spec=SimpleNamespace(cache_dtype_str=None)
            ),
            head_dim=8,
        )
        monkeypatch.setattr(dsa_v41.AscendDSAV41Impl, "_apply_rotary", lambda attn, *args: check_rope(*args))
        monkeypatch.setattr(dsa_v41, "scatter_cache_sk", lambda *args: None)
        cls = AscendDSAV41FlashMLAPCPImpl if native else dsa_v41_cp.AscendDSAV41PCPImpl
        impl = cls.__new__(cls)
        stored = []
        if native:
            impl._store_long_kv = lambda attn, cache, rows: stored.append(rows.clone())
        impl.role = SimpleNamespace(compress_ratio=ratio)
        impl._quantize_indexer_query = lambda *args: None
        impl._compress_local_c2 = lambda *args: hidden_states
        impl._compress_and_write_caches(attn, hidden_states, None, None, local_metadata, global_metadata)
        assert seen == [num_rows, num_rows]
        if native:
            torch.testing.assert_close(stored[0], gathered[local_swa.hidden_restore_idx])

    @pytest.mark.parametrize("sharding,overlap", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("decode_sharded", [False, True])
    def test_profile_prefill_decode_and_verification_share_one_weight_lifecycle(
        self, runtime, sharding, overlap, decode_sharded
    ):
        state = runtime(sharding=sharding, overlap=overlap, decode_sharded=decode_sharded)
        profile_output = torch.empty(4, 4)
        state.projector.reference_input = torch.zeros_like(profile_output)
        state.projector.peer_inputs = list(state.projector.reference_input.chunk(2))
        state.impl.forward(state.attn, None, torch.zeros_like(profile_output), profile_output)
        assert torch.count_nonzero(profile_output) == 0
        assert state.events == (["project", "reduce"] if sharding else [])
        switches = state.projector._parallel_o_proj._weight_switch_states or ()
        addresses = [
            (layer.weight.data_ptr(), part.gather_output.data_ptr())
            for layer, _, weight in switches
            for part in weight.gather_parts.values()
        ]
        for scenario in ("prefill", "decode", "dummy", "mixed", "decode", "empty", "prefill"):
            state.events.clear()
            batch, _ = state.run(scenario)
            needs_global_metadata = scenario not in {"decode", "dummy"} or decode_sharded
            assert state.events.count("cache_gather") == int(needs_global_metadata)
            has_prefill = scenario not in {"decode", "dummy"}
            exchanges = sharding and decode_sharded and not has_prefill
            assert state.events.count("weights") == 2 * int(sharding and has_prefill)
            assert state.events.count("reduce") == int(sharding and not has_prefill)
            assert state.events.count("exchange") == state.events.count("scatter") == int(exchanges)
            assert state.events.count("cache") == 1
            if sharding and has_prefill:
                assert state.events.index("cache_gather") < state.events.index("cache") < state.events.index("weights")
                if batch.local_ids:
                    assert state.events.index("weights") < state.events.index("attention")
            if exchanges:
                assert state.events.index("cache") < state.events.index("exchange") < state.events.index("scatter")
            assert addresses == [
                (layer.weight.data_ptr(), part.gather_output.data_ptr())
                for layer, _, weight in switches
                for part in weight.gather_parts.values()
            ]
            assert all(not weight.handles for _, _, weight in switches)

    @pytest.mark.parametrize(
        "stage", ["query", "attention", "weight_gather", "weight_wait", "weight_switch", "projection"]
    )
    def test_failed_prefill_drains_both_weight_gathers_and_restores_decode(self, runtime, monkeypatch, stage):
        state = runtime()
        projector = state.projector
        with projector._parallel_o_proj.batch(needs_global_metadata=False, has_prefill=False):
            switches = projector._parallel_o_proj._weight_switch_states
        assert switches is not None and len(switches) == 2
        addresses = [layer.weight.data_ptr() for layer, _, _ in switches]

        def fail(*args, **kwargs):
            raise RuntimeError("injected failure")

        with monkeypatch.context() as failure:
            if stage == "query":
                original_gemm = torch.ops.vllm.unquantized_gemm

                def gemm(value, weight, bias=None):
                    if weight.data_ptr() == state.attn.wq_a.weight.data_ptr():
                        fail()
                    return original_gemm(value, weight, bias)

                failure.setattr(torch.ops.vllm, "unquantized_gemm", gemm)
            elif stage == "attention":
                failure.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla", fail)
            elif stage == "projection":
                failure.setattr(dsa_cp.dsa_v1.torch_npu, "npu_transpose_batchmatmul", fail)
            elif stage == "weight_gather":
                failure.setattr(switches[1][1], "all_gather_weight", fail)
            elif stage == "weight_wait":
                original = switches[0][1].wait_weight_all_gather

                def wait(weight):
                    original(weight)
                    fail()

                failure.setattr(switches[0][1], "wait_weight_all_gather", wait)
            else:
                original = switches[0][1].switch_weight

                def switch(layer, weight, *, use_full_weight):
                    original(layer, weight, use_full_weight=use_full_weight)
                    if use_full_weight:
                        fail()

                failure.setattr(switches[0][1], "switch_weight", switch)
            with pytest.raises(RuntimeError, match="injected failure"):
                state.run("prefill")
        assert all(not weight.handles for _, _, weight in switches)
        assert [layer.weight.data_ptr() for layer, _, _ in switches] == addresses
        state.run("decode")
        state.run("prefill")

    @pytest.mark.parametrize("overlap", [False, True])
    @pytest.mark.parametrize("packed", [False, True])
    def test_c2_source_updates_ring_index_and_long_kv_once_per_batch(self, runtime, monkeypatch, overlap, packed):
        state = runtime(overlap=overlap)
        impl, attn = state.impl, state.attn
        impl.role = SimpleNamespace(is_kv_source=True, has_long_context=True, is_index_source=False, compress_ratio=2)
        impl.long_kv_source_prefix = PREFIXES["long_kv"]
        impl.index_k_source_prefix = PREFIXES["index_k"]
        impl.compressor_state_prefix = PREFIXES["compressor_state"]
        impl.topology = SimpleNamespace(index_topk=3)
        attn.shared_state = SimpleNamespace(topk_indices=torch.zeros(64, 3, dtype=torch.int32), topk_lengths=None)
        attn.long_kv_cache = SimpleNamespace(kv_cache=torch.zeros(256, 2), spec=SimpleNamespace(cache_dtype_str=None))
        k_cache, scale_cache = torch.zeros(256, 2), torch.zeros(256, 1)
        indexer = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
        torch.nn.Module.__init__(indexer)
        indexer.owns_k, indexer.width, indexer.rope_width = True, 2, 2
        indexer.packed_cache_ops = None
        indexer.wk, indexer.k_norm = _linear(2, 2).to(torch.bfloat16), torch.nn.Identity()
        indexer.k_cache = SimpleNamespace(kv_cache=(k_cache, scale_cache))
        attn.indexer = indexer
        compressor = DeepseekV41Compressor.__new__(DeepseekV41Compressor)
        torch.nn.Module.__init__(compressor)
        compressor.width = 2
        compressor.wkv, compressor.wgate, compressor.norm = _linear(4, 2), _linear(4, 2), torch.nn.Identity()
        monkeypatch.setattr(
            compressor, "state_cache", SimpleNamespace(kv_cache=torch.zeros(256, 32, 1, 4)), raising=False
        )
        compressor._ring_pooled, compressor._ring_num_cores = torch.empty(64, 2, dtype=torch.bfloat16), 1
        attn.compressor = compressor
        state.context.no_compile_layers = {PREFIXES["long_kv"]: attn.long_kv_cache}
        ring_steps, stores = [], []

        def pool(kv, scores, cache, metadata, output, **kwargs):
            ring_steps.append(int(metadata[1].sum()))
            output.copy_(kv)
            return output

        def write_ring_rows(
            gathered_kv_scores, ring_state, ring_metadata, source_row_indices, request_indices, token_offsets
        ):
            for source_row_idx, req_idx, offset in zip(
                source_row_indices.tolist(), request_indices.tolist(), token_offsets.tolist()
            ):
                if req_idx >= 0 and ring_metadata[1, req_idx] > 0:
                    ring_slot = (ring_metadata[0, req_idx] + offset) % STATE_RING_ROWS
                    ring_state[ring_metadata[4, req_idx], ring_slot].copy_(gathered_kv_scores[source_row_idx])

        def scatter(cache, slots, values):
            block_size = 8 if cache.data_ptr() == attn.dsa_attn.swa_cache_layer.kv_cache.data_ptr() else 4
            if block_size == 8:
                state.events.append("write_swa")
            valid = slots[:, 0] >= 0
            stores.append(int(valid.sum()))
            indices = slots[valid, 0].long() * block_size + slots[valid, 1]
            cache[indices] = values[valid].to(cache.dtype)

        if packed:

            class PackedBackend:
                @staticmethod
                def write_attention_cache(cache, slots, values, *, kind):
                    block_size = 8 if kind == "win" else 4
                    coordinates = torch.stack((slots // block_size, slots % block_size), dim=-1).int()
                    coordinates[slots < 0] = -1
                    scatter(cache, coordinates, values)

                @staticmethod
                def write_index_cache(cache, slots, values):
                    scatter(cache[0], slots, values)
                    scatter(cache[1], slots, torch.ones(values.shape[0], 1))

                @staticmethod
                def qsmla(q, *args, **kwargs):
                    return q.clone()

            attn.packed_cache_ops = indexer.packed_cache_ops = PackedBackend()
            indexer.k_cache_folded = None
            attn.window_size = 4

        monkeypatch.setattr("vllm_ascend.ops.triton.compressor.compressor_triton.compressor_from_projected", pool)
        monkeypatch.setattr("vllm_ascend.ops.triton.compressor.compressor_triton.write_pcp_ring_rows", write_ring_rows)
        monkeypatch.setattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", scatter)
        monkeypatch.setattr(
            dsa_cp.dsa_v1.torch_npu,
            "npu_dynamic_quant",
            lambda x, **kwargs: (x, torch.ones(x.shape[0])),
            raising=False,
        )
        for scenario in ("prefill", "decode", "dummy", "mixed", "empty", "decode"):
            stores.clear()
            ring_steps.clear()
            state.events.clear()
            batch, metadata = state.run(scenario)
            expected_live = 0 if scenario == "dummy" else len(batch.positions)
            expected_completed = 0 if scenario == "dummy" else int((batch.positions % 2 == 1).sum())
            local = metadata[PREFIXES["swa"]]
            expected_local = (
                len(batch.local_ids) if isinstance(local, dsa_v41_cp.AscendDSAV41PCPMetadata) else expected_live
            )
            assert ring_steps == ([expected_local] if batch.local_ids else [])
            assert stores == [expected_live, expected_completed, expected_completed, expected_completed]
            if scenario == "prefill" and overlap and not packed:
                gather_positions = [i for i, event in enumerate(state.events) if event == "cache_gather"]
                assert len(gather_positions) == 3
                assert gather_positions[0] < state.events.index("write_swa") < gather_positions[1]
            assert compressor._ring_pooled.shape == (64, 2)


class TestPCPProjectionPartition:
    @pytest.mark.parametrize("tp_size,pcp_size", [(1, 2), (2, 2), (2, 4)])
    @pytest.mark.parametrize("quantized", [False, True])
    def test_checkpoint_shards_and_quantization_tensors_keep_the_forward_tp_group(
        self, monkeypatch, tp_size, pcp_size, quantized
    ):
        tp_rank, pcp_rank = tp_size - 1, pcp_size - 1
        group = SimpleNamespace(world_size=pcp_size, rank_in_group=pcp_rank)
        tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)
        monkeypatch.setattr(dsa_cp, "get_pcp_group", lambda: group)
        monkeypatch.setattr(dsa_cp, "get_tp_group", lambda: tp_group)
        monkeypatch.setattr(vllm_distributed, "get_pcp_group", lambda: group)
        monkeypatch.setattr(vllm_distributed, "get_tp_group", lambda: tp_group)
        impl = dsa_cp.AscendDSAPCPImpl.__new__(dsa_cp.AscendDSAPCPImpl)
        impl.n_local_groups = pcp_size
        impl.wo_a, impl.wo_b = torch.nn.Module(), torch.nn.Module()
        total = tp_size * pcp_size * 2
        checkpoints = []
        for name, layer, axis in (("wo_a", impl.wo_a, 0), ("wo_b", impl.wo_b, 1)):
            layer.tp_size, layer.tp_rank, layer.tp_group = tp_size, tp_rank, tp_group
            layer.input_size = total if axis == 1 else 4
            layer.input_size_per_partition = layer.input_size // (tp_size if axis == 1 else 1)
            layer.output_size = total if axis == 0 else 4
            layer.output_size_per_partition = layer.output_size // (tp_size if axis == 0 else 1)
            layer.output_partition_sizes = [layer.output_size_per_partition]
            layer.n_local_groups = pcp_size
            layer.quant_method = AscendW8A8DynamicLinearMethod() if quantized else AscendUnquantizedLinearMethod()
            full = (
                torch.arange(total * 4, dtype=torch.float32).reshape(total, 4)
                if axis == 0
                else torch.arange(total * 4, dtype=torch.float32).reshape(4, total)
            )
            shape = list(full.shape)
            shape[axis] //= tp_size
            parameter = torch.nn.Parameter(torch.empty(shape), requires_grad=False)
            setattr(parameter, "output_dim" if axis == 0 else "input_dim", axis)
            parameter.weight_loader = lambda parameter, value: parameter.data.copy_(value)
            layer.register_parameter("weight", parameter)
            checkpoints.append((layer, parameter, full, axis))
            if quantized and axis == 0:
                for attr in ("weight_scale", "weight_offset"):
                    full = torch.arange(total, dtype=torch.float32)
                    parameter = torch.nn.Parameter(torch.empty(total // tp_size), requires_grad=False)
                    parameter.output_dim = 0
                    parameter.weight_loader = lambda parameter, value: parameter.data.copy_(value)
                    layer.register_parameter(attr, parameter)
                    checkpoints.append((layer, parameter, full, 0))
        impl._parallel_o_proj = ParallelOProjection(
            pcp_size * 4,
            impl.wo_b,
            config=WeightSwitchConfig.from_group(group),
            tp_group=tp_group,
            pool={},
            pool_key="dsa_pcp_o_proj",
            project_full=dsa_cp.dsa_v1.AscendDSAImpl._forward_o_proj.__get__(impl),
            decode_sharded=False,
            input_layer=impl.wo_a,
            input_projection=impl._wo_a_bmm,
            num_input_groups=pcp_size,
        )
        impl._parallel_o_proj.prepare_weight_load(SimpleNamespace())
        composed_rank = tp_rank * pcp_size + pcp_rank
        for layer, parameter, full, axis in checkpoints:
            parameter.weight_loader(parameter, full)
            expected = full.narrow(axis, composed_rank * 2, 2)
            torch.testing.assert_close(parameter, expected)
            assert layer.tp_size == tp_size and layer.tp_rank == tp_rank
            assert layer.tp_group is tp_group
        assert impl.n_local_groups == pcp_size
        assert impl.wo_a.n_local_groups == 1
        assert impl._parallel_o_proj.config.group is group
        impl.wo_a.quant_method.supports_weight_switch = False
        with pytest.raises(RuntimeError, match="weight-switch capable"):
            impl._parallel_o_proj._resolve_o_proj_weight_switch_method(impl.wo_a)

    @pytest.mark.parametrize("world,rank", [(2, 0), (2, 1), (4, 3)])
    @pytest.mark.parametrize("decode_sharded", [False, True])
    @pytest.mark.parametrize("speculative_tokens", [0, 3])
    @pytest.mark.parametrize(
        "max_capture_size,capture_sizes,graph_capacity", [(8, None, 8), (None, [1, 20, 4], 20), (None, [], 0)]
    )
    def test_decode_projection_matches_dense_reference(
        self,
        monkeypatch,
        world,
        rank,
        decode_sharded,
        speculative_tokens,
        max_capture_size,
        capture_sizes,
        graph_capacity,
    ):
        # Only device kernels and collectives are replaced. The oracle combines
        # all O groups into one dense matrix, independently of PCP packing.
        width = 4 // world
        full_a = torch.arange(world * width * width, dtype=torch.float32).view(world, width, width) / 10 + 1
        full_b = torch.arange(16, dtype=torch.float32).view(4, 4) / 10
        dense_weight = full_b @ torch.block_diag(*full_a).T
        events: list[str] = []
        projector = _projector(
            monkeypatch,
            world,
            rank,
            events,
            sharding=True,
            decode_sharded=decode_sharded,
            full_a=full_a,
            full_b=full_b,
            speculative_tokens=speculative_tokens,
            compilation_config=SimpleNamespace(
                max_cudagraph_capture_size=max_capture_size, cudagraph_capture_sizes=capture_sizes
            ),
        )
        buffers = {name: value for name, value in vars(projector).items() if name.endswith("_buf")}
        addresses = {name: value.data_ptr() for name, value in buffers.items()}
        capacity = max(4 * (1 + speculative_tokens), graph_capacity)
        for rows in dict.fromkeys((capacity, 1, 1 + speculative_tokens, 2)):
            events.clear()
            inputs = torch.arange(rows * 4, dtype=torch.float32).view(rows, 4) + 1
            peers = [inputs + i * 100 for i in range(world)] if decode_sharded else [inputs] * world
            if decode_sharded:
                # One actual request leaves all other owners empty; larger
                # buckets retain padding in the final owner.
                if rows == 1:
                    for peer in peers[1:]:
                        peer.zero_()
                else:
                    peers[-1][-1].zero_()
            projector.peer_inputs = peers
            projector.reference_input = peers[rank]
            expected = torch.nn.functional.linear(peers[rank], dense_weight)
            output = torch.full_like(expected, -777)
            with projector._parallel_o_proj.batch(needs_global_metadata=decode_sharded, has_prefill=False):
                assert projector._forward_o_proj(peers[rank].view(rows, world, width), output) is output
            torch.testing.assert_close(output, expected)
            assert events.count("exchange") == events.count("scatter") == int(decode_sharded)
            assert events.count("reduce") == 1
            assert "weights" not in events
            assert addresses == {name: getattr(projector, name).data_ptr() for name in buffers}
            for name, value in buffers.items():
                expected_rows = world * capacity if name.endswith(("ag_out_buf", "rs_in_buf")) else capacity
                assert value.shape[0] == expected_rows

    def test_prefill_projection_preserves_distinct_rank_token_values(self, monkeypatch):
        outputs = []
        for rank, values in enumerate(([1.0, 2.0, 0.0, 0.0], [10.0, 20.0, 0.0, 0.0])):
            events: list[str] = []
            projector = _projector(monkeypatch, 2, rank, events, sharding=True, full_b=torch.ones(4, 4))
            # The old replicated-decode path sums contributions from different tokens.
            monkeypatch.setattr(
                dsa_cp,
                "get_pcp_group",
                lambda rank=rank: SimpleNamespace(
                    world_size=2, rank_in_group=rank, all_reduce=lambda value: torch.full_like(value, 21.0)
                ),
            )
            attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)))
            hidden = torch.tensor([values])
            output = torch.empty_like(hidden)
            impl = dsa_v41_cp.AscendDSAV41PCPImpl.__new__(dsa_v41_cp.AscendDSAV41PCPImpl)
            with projector._parallel_o_proj.batch(needs_global_metadata=True, has_prefill=True):
                if projector._parallel_o_proj.uses_full_weight:
                    projector._parallel_o_proj.all_gather_weights()
                impl._project_output(attn, hidden.view(1, 2, 2), hidden, projected=output)
            outputs.append(output[0, 0].item())
        assert outputs == [3.0, 30.0]

    def test_fp8_projection_switches_packed_scale_and_weight_together(self, monkeypatch):
        events: list[str] = []
        projector = _projector(monkeypatch, 2, 0, events, sharding=True)
        projector.support_fp8_attention = True
        method = AscendW8A8MXFP8DSDynamicLinearMethod.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
        projector.wo_a.quant_method = projector.wo_a_pcp_weight_method = method
        projector.wo_a.weight_scale = torch.nn.Parameter(torch.ones(1, 2, 1, 2, dtype=torch.uint8), requires_grad=False)
        projector.reference_input = torch.tensor([[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 30.0, 40.0]])
        full_weight = torch.eye(2).repeat(2, 1, 1)
        full_scale = torch.cat((projector.wo_a.weight_scale, projector.wo_a.weight_scale + 1))
        expected_parts = {}
        with projector._parallel_o_proj.batch(needs_global_metadata=False, has_prefill=False):
            switches = projector._parallel_o_proj._weight_switch_states or ()
            for layer, _, weight in switches:
                for name, part in weight.gather_parts.items():
                    full = (
                        full_weight
                        if layer is projector.wo_a and name == "weight"
                        else full_scale
                        if name == "weight_scale"
                        else torch.eye(4).T
                    )
                    expected_parts[part.gather_output.data_ptr()] = full

        def gather(value, group, *, output, async_op):
            output.copy_(expected_parts[output.data_ptr()])
            return output, SimpleNamespace(wait=lambda: None)

        monkeypatch.setattr(importlib.import_module("vllm_ascend.distributed.utils"), "all_gather_async", gather)
        monkeypatch.setattr(
            dsa_cp.dsa_v1.torch_npu,
            "npu_dynamic_mx_quant",
            lambda value, **kwargs: (value, torch.ones(value.shape[:-1], dtype=torch.uint8)),
            raising=False,
        )
        monkeypatch.setattr(
            dsa_cp.dsa_v1.torch_npu,
            "npu_transpose_quant_batchmatmul",
            lambda value, weight, **kwargs: torch.bmm(value.transpose(0, 1), weight).transpose(0, 1),
            raising=False,
        )
        addresses = [getattr(layer, name).data_ptr() for layer, _, weight in switches for name in weight.gather_parts]
        for has_prefill in (True, False, True):
            with projector._parallel_o_proj.batch(needs_global_metadata=has_prefill, has_prefill=has_prefill):
                if projector._parallel_o_proj.uses_full_weight:
                    projector._parallel_o_proj.all_gather_weights()
                output = torch.empty_like(projector.reference_input)
                projector._forward_o_proj(projector.reference_input.view(2, 2, 2), output)
                torch.testing.assert_close(output, projector.reference_input)
            assert addresses == [
                getattr(layer, name).data_ptr() for layer, _, weight in switches for name in weight.gather_parts
            ]
            assert all(not weight.handles for _, _, weight in switches)


class TestSparseLayerReuse:
    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("index_role", ["reuse", "index_source", "candidate_source", "filtered_source"])
    def test_source_and_consumer_keep_local_topk_and_candidates_across_batches(
        self, runtime, monkeypatch, packed, index_role
    ):
        state = runtime()
        impl, attn = state.impl, state.attn
        role = SimpleNamespace(
            is_kv_source=False,
            has_long_context=True,
            is_index_source=index_role != "reuse",
            is_candidate_source=index_role == "candidate_source",
            uses_candidate_filter=index_role == "filtered_source",
            compress_ratio=2,
        )
        impl.role = role
        impl.topology = SimpleNamespace(candidate_topk_blocks=2, candidate_block_size=8, index_topk=3)
        impl.long_kv_source_prefix, impl.index_k_source_prefix = PREFIXES["long_kv"], PREFIXES["index_k"]
        topk = torch.arange(64 * 3, dtype=torch.int32).view(64, 3)
        candidates = torch.full((64, 1, 2), 7, dtype=torch.int32)
        attn.shared_state = SimpleNamespace(
            topk_indices=topk, candidates=candidates, candidate_lengths=None, topk_lengths=None
        )
        addresses = (topk.data_ptr(), candidates.data_ptr())
        index_cache, folded_cache, long_cache = (object(), object()), object(), torch.zeros(256, 2)
        state.context.no_compile_layers = {
            PREFIXES["index_k"]: SimpleNamespace(kv_cache=index_cache),
            PREFIXES["index_k"] + "_folded": SimpleNamespace(kv_cache=folded_cache),
            PREFIXES["long_kv"]: SimpleNamespace(kv_cache=long_cache, spec=SimpleNamespace(cache_dtype_str=None)),
        }

        def select(query, values, positions, source_cache, cache_metadata, **kwargs):
            state.events.append("select")
            metadata = impl._get_layer_metadata(state.context.attn_metadata)
            count = metadata.swa.num_actual_tokens
            expected = state.projector.reference_input[:count]
            torch.testing.assert_close(query, expected)
            torch.testing.assert_close(values, expected)
            torch.testing.assert_close(positions, metadata.positions[:count])
            assert cache_metadata is state.context.attn_metadata[PREFIXES["index_k"]]
            assert source_cache == (
                (*index_cache, folded_cache) if packed and role.uses_candidate_filter else index_cache
            )
            assert kwargs["is_candidate_source"] == role.is_candidate_source
            assert kwargs["uses_candidate_filter"] == role.uses_candidate_filter
            assert kwargs["indices_output"].data_ptr() == topk.data_ptr()
            torch.testing.assert_close(kwargs["candidates"], before_candidates[:count])
            selected = kwargs["indices_output"].fill_(11)
            selected_candidates = (
                torch.full_like(kwargs["candidates"], 23) if role.is_candidate_source else kwargs["candidates"]
            )
            return selected, selected_candidates

        def attention(query, indices):
            state.events.append("attention")
            torch.testing.assert_close(indices, topk[: query.shape[0]])
            assert state.events.count("cache") >= 1
            return query.clone()

        class PackedBackend:
            @staticmethod
            def write_attention_cache(cache, slots, values, *, kind):
                assert kind == "win"
                valid = slots >= 0
                state.events.append("cache")
                cache[slots[valid]] = values[valid]

            @staticmethod
            def qsmla(query, swa_cache, cmp_cache, metadata, indices, **kwargs):
                assert swa_cache is attn.dsa_attn.swa_cache_layer.kv_cache
                assert cmp_cache is long_cache
                return attention(query, indices)

        backend = PackedBackend() if packed else None
        attn.indexer = _query_indexer(select)
        attn.indexer.packed_cache_ops = attn.packed_cache_ops = backend
        attn.uses_a5_packed_cache, attn.window_size = packed, 4
        monkeypatch.setattr(
            torch.ops._C_ascend,
            "npu_sparse_flash_mla",
            lambda query, **kwargs: (attention(query, kwargs["cmp_sparse_indices"].squeeze(1)[:, :3]), None),
        )
        for scenario in ("prefill", "decode", "dummy", "mixed", "empty", "prefill"):
            state.events.clear()
            before_topk, before_candidates = topk.clone(), candidates.clone()
            batch, _ = state.run(scenario)
            count = len(batch.local_ids)
            if role.is_index_source:
                before_topk[:count] = 11
            if role.is_candidate_source:
                before_candidates[:count] = 23
            torch.testing.assert_close(topk, before_topk)
            torch.testing.assert_close(candidates, before_candidates)
            assert state.events.count("select") == int(role.is_index_source and count > 0)
            # The next layer consumes the same stable local buffers, with no Indexer work.
            impl.role = SimpleNamespace(**(vars(role) | {"is_index_source": False, "is_kv_source": False}))
            state.events.clear()
            state.run(scenario)
            assert "select" not in state.events
            assert state.events.count("cache") == 1
            torch.testing.assert_close(topk, before_topk)
            torch.testing.assert_close(candidates, before_candidates)
            assert addresses == (topk.data_ptr(), candidates.data_ptr())
            impl.role = role


class TestProjectionLayout:
    @pytest.mark.parametrize("live,padded", [(4, 4), (3, 8), (0, 8)])
    def test_base_projection_preserves_local_output_buffer(self, live, padded):
        values = torch.arange(live * 4, dtype=torch.float32).view(live, 2, 2) + 1
        output = torch.full((padded, 4), -777.0)
        attn = SimpleNamespace(
            dsa_attn=SimpleNamespace(
                dsa_attn=SimpleNamespace(
                    impl=SimpleNamespace(_forward_o_proj=lambda value, out: out.copy_(value.flatten(1)))
                )
            )
        )
        impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
        assert impl._project_output(attn, values, torch.empty(padded, 4), projected=output) is output
        expected = torch.zeros_like(output)
        expected[:live] = values.flatten(1)
        torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("order", list(permutations((0, 2, 1))))
@pytest.mark.parametrize("use_executor", [False, True])
def test_a5_async_plans_use_real_lengths_and_first_consumption_order(builders, monkeypatch, rank, order, use_executor):
    stream = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.npu, "Stream", lambda: stream)
    monkeypatch.setattr(torch.npu, "Event", lambda: SimpleNamespace(record=lambda stream: None))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    executor = DeviceMetadataExecutor(capture_producers=True)
    owners = builders(rank=rank)
    builder = owners["swa"]
    builder.vllm_config.model_config.hf_text_config.compress_ratios = [0, 0, 2, 2, 1, 1]
    builder._uses_a5_packed_cache = True
    builder._global_builder._uses_a5_packed_cache = True
    builder._a5_smla_metadata = torch.empty(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
    builder._a5_smla_length_rows = torch.empty(64, 1, dtype=torch.int32)
    calls = []

    def plan(ori, cmp, **kwargs):
        calls.append((ori.clone(), cmp.clone(), kwargs))
        return torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)

    builder._device_backend = SimpleNamespace(mixed_quant_sparse_flash_mla_metadata=plan)
    minimum = torch.minimum
    visibility_calls: list[None] = []

    def track_visibility(*args, **kwargs):
        visibility_calls.append(None)
        return minimum(*args, **kwargs)

    monkeypatch.setattr(torch, "minimum", track_visibility)
    addresses = None
    for scenario in ["prefill", "decode", "mixed", "prefill"]:
        batch = _batch(2, rank, scenario)
        with builder.defer_device_metadata(in_graph=batch.graph):
            result = _build_planes(owners, batch)[PREFIXES["swa"]]
        tasks = builder.take_device_metadata_tasks()
        assert len(tasks) == 3
        assert list(result.a5_smla_plans) == [0, 2, 1]
        by_ratio = dict(zip((0, 2, 1), tasks))
        executor._attention_order = {by_ratio[ratio].group_id: index for index, ratio in enumerate(order)}
        before = len(calls)
        # Run the same deferred tasks again after the request lengths change.
        for _ in range(2):
            start = len(calls)
            visibility_before = len(visibility_calls)
            if use_executor:
                executor.submit(tasks)
                executor.release()
            else:
                for ratio in order:
                    by_ratio[ratio].run()
            assert len(visibility_calls) - visibility_before == (1 if use_executor else 2)
            for ratio, (ori, cmp, kw) in zip(order, calls[start:]):
                task = by_ratio[ratio]
                assert task.group_id == id(result.a5_smla_plans[ratio])
                rows = ori.shape[0]
                torch.testing.assert_close(ori[:, 0], (result.positions[:rows] + 1).clamp(0, 4).int())
                expected = torch.zeros(rows, dtype=torch.int32)
                if ratio:
                    for req in range(result.num_reqs):
                        lo, hi = result.query_start_loc[req : req + 2].tolist()
                        for row in range(lo, min(hi, rows)):
                            visible = max(0, min(int(result.positions[row]) + 1, int(result.seq_lens[req])))
                            expected[row] = min(3, visible // ratio)
                torch.testing.assert_close(cmp[:, 0], expected.int())
                assert kw["has_cmp_kv"] == bool(ratio)
            result.seq_lens.zero_()
        assert len(calls) == before + 6
        current = [result.a5_smla_plans[r].data_ptr() for r in [0, 2, 1]]
        if addresses is not None:
            assert current == addresses
        addresses = current


@pytest.mark.parametrize("draft", [False, True])
def test_flashmla_decode_preserves_rows_without_smla_plans(builders, monkeypatch, draft):
    fixture = builders(max_seqs=4)["swa"]
    config = fixture.vllm_config
    config.attention_config = SimpleNamespace(backend=AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41)
    config.model_config.hf_text_config.compress_ratios = [0, 2, 1]
    cls = FlashMLADraftMetadataBuilder if draft else FlashMLASWAMetadataBuilder
    builder = cls(fixture.kv_cache_spec, fixture.layer_names, config, torch.device("cpu"))
    builder._uses_a5_packed_cache = True
    builder._a5_smla_metadata = torch.empty(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
    builder._a5_smla_length_rows = torch.empty(64, 1, dtype=torch.int32)
    build_rows = Mock()
    monkeypatch.setattr(builder, "_build_flashmla_decode_rows", build_rows)
    monkeypatch.setattr(
        dsa_v41,
        "build_dspark_swa_indices",
        lambda *args, **kwargs: (
            torch.zeros((args[6], 1, 4), dtype=torch.int32),
            torch.full((args[6], 1), 4, dtype=torch.int32),
        ),
    )

    common = _batch(2, 0, "decode").local.replace(causal=not draft, pcp_context=None)
    with builder.defer_device_metadata(in_graph=True):
        result = builder.build(0, common, full_graph_mode=True)
    assert result.a5_smla_plans is None
    assert result.smla_metadata is None
    assert not builder.take_device_metadata_tasks()
    assert result.flat_slot_mapping is not None
    build_rows.assert_called_once()
    assert build_rows.call_args.args == (result,)
    assert build_rows.call_args.kwargs["full_graph"] is True


@pytest.mark.parametrize("in_graph", [False, True])
def test_a5_noncausal_draft_plan_keeps_actual_window_lengths(builders, monkeypatch, in_graph):
    builder = builders()["swa"]
    builder._uses_a5_packed_cache = True
    builder._a5_smla_metadata = torch.empty(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
    builder._a5_smla_length_rows = torch.empty(64, 1, dtype=torch.int32)
    builder.vllm_config.model_config.hf_text_config.compress_ratios = [0, 0, 2, 1]
    calls = []

    def make_indices(*args, **kwargs):
        n = args[6]
        return torch.zeros((n, 1, 8), dtype=torch.int32), torch.full((n, 1), 6, dtype=torch.int32)

    monkeypatch.setattr(dsa_v41, "build_dspark_swa_indices", make_indices)

    def plan(ori, cmp, **kwargs):
        calls.append((ori.clone(), cmp.clone(), kwargs))
        return torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)

    builder._device_backend = SimpleNamespace(mixed_quant_sparse_flash_mla_metadata=plan)
    common = _batch(2, 0, "decode").local.replace(causal=False, pcp_context=None)
    with dsa_v41.AscendDSAV41MetadataBuilder.defer_device_metadata(builder, in_graph=in_graph):
        result = dsa_v41.AscendDSAV41MetadataBuilder.build(builder, 0, common)
    tasks = builder.take_device_metadata_tasks()
    assert len(tasks) == 1 and list(result.a5_smla_plans) == [0]
    assert not calls
    tasks[0].run()
    ori, cmp, kw = calls[0]
    assert ori.shape[0] == (common.num_input_tokens if in_graph else common.num_actual_tokens)
    assert torch.all(ori[: common.num_actual_tokens] == 6)
    assert torch.count_nonzero(ori[common.num_actual_tokens :]) == 0
    assert torch.count_nonzero(cmp) == 0
    assert not kw["has_cmp_kv"]


@pytest.mark.parametrize(
    "ratios,candidate_blocks,candidate_width,error",
    [([0, 3], 0, 0, "ratios"), ([0, 2, 1], 1, 2, "coverage")],
)
def test_a5_async_plans_reject_unsupported_visibility_contract(
    builders, ratios, candidate_blocks, candidate_width, error
):
    builder = builders()["swa"]
    builder._uses_a5_packed_cache = True
    builder._a5_smla_metadata = torch.empty(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
    builder._a5_smla_length_rows = torch.empty(64, 1, dtype=torch.int32)
    text = builder.vllm_config.model_config.hf_text_config
    text.compress_ratios = ratios
    text.candidate_topk_blocks = candidate_blocks
    text.candidate_block_size = candidate_width
    builder._device_backend = Mock()
    common = _batch(2, 0, "decode").local.replace(pcp_context=None)
    with pytest.raises(ValueError, match=error):
        dsa_v41.AscendDSAV41MetadataBuilder.build(builder, 0, common)
    builder._device_backend.mixed_quant_sparse_flash_mla_metadata.assert_not_called()
