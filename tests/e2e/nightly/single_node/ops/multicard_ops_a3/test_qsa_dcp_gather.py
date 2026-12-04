# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --nproc-per-node=2 -m pytest --noconftest."""

import os
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.models.qwen4_exp import qsa, qsa_dcp

pytestmark = pytest.mark.skipif(os.environ.get("WORLD_SIZE") != "2", reason="requires a two-rank HCCL group")


@pytest.fixture(scope="module")
def rank():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    group = SimpleNamespace(device_group=dist.group.WORLD, world_size=2)
    try:
        with (
            patch.object(qsa_dcp, "get_dcp_group", return_value=group),
            patch.object(qsa_dcp, "current_workspace_manager", return_value=WorkspaceManager(torch.device("npu"))),
        ):
            yield dist.get_rank()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("query_len", [1, 8])
@torch.inference_mode()
def test_qsa_gather_matches_unsharded_operators(rank, query_len):
    length, page, interleave, ratio = 2179, 128, 128, 4
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=interleave),
        model_config=SimpleNamespace(max_model_len=length),
    )
    lengths = torch.tensor([length], dtype=torch.int32)
    offsets = torch.tensor([0, query_len], dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=None,
        num_reqs=1,
        num_actual_tokens=query_len,
        seq_lens_cpu_upper_bound=lengths,
        query_start_loc_cpu=offsets,
        query_start_loc=offsets.npu(),
    )
    side = SimpleNamespace(
        num_actual_tokens=query_len,
        seq_lens=lengths.npu(),
        query_start_loc=common.query_start_loc,
        logical_positions=torch.arange(length - query_len, length, device="npu"),
        token_to_req=torch.zeros(query_len, dtype=torch.int32, device="npu"),
    )
    generator = torch.Generator().manual_seed(1204)

    def random_tensor(shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).npu()

    def make_cache(compression, components, width):
        states = length // compression
        pos = torch.arange(states, device="npu")
        owns = pos * compression // interleave % 2 == rank
        local = (pos * compression // (2 * interleave) * interleave + pos * compression % interleave) // compression
        pages = (states + page - 1) // page
        dense = [random_tensor((pages, page, 1, width)) for _ in range(components)]
        sharded = [torch.zeros_like(cache) for cache in dense]
        for cache, shard in zip(dense, sharded, strict=True):
            shard.flatten(0, 1)[local[owns]] = cache.flatten(0, 1)[pos[owns]]
        table = torch.arange(pages, dtype=torch.int32, device="npu").view(1, -1)
        return table, dense, sharded

    indexer = SimpleNamespace(token_topk=2048, compress_ratio=ratio, output_width=2051, skip_topk=False)
    side.block_table, (global_keys,), (keys,) = make_cache(ratio, 1, 128)
    split = copy(side)
    common.block_table_tensor = side.block_table
    split.qsa_dcp_batches = qsa_dcp.qsa_gather_batches(common, config, split, page, ratio)
    query = random_tensor((query_len, 16, 128))
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=global_keys)
    expected = qsa.AscendQSAIndexer._select(indexer, query, side, None)
    indexer.compressed_key_cache.kv_cache = keys
    actual = qsa.AscendQSAIndexer._select(indexer, query, split, None)
    torch.testing.assert_close(actual, expected)

    # Use the complete write batch, including a compression group and rank boundary.
    pos = torch.arange(length, device="npu")
    slots = torch.where(pos // interleave % 2 == rank, pos, -1)
    actual_slots = get_compressed_slot_mapping(
        length,
        slots,
        torch.tensor([0, length], device="npu", dtype=torch.int32),
        side.seq_lens,
        side.block_table,
        page,
        ratio,
        dcp_world_size=2,
        cp_interleave=interleave,
    )
    local = (pos // (2 * interleave) * interleave + pos % interleave) // ratio
    torch.testing.assert_close(actual_slots, torch.where((slots >= 0) & ((pos + 1) % ratio == 0), local, -1))

    table, dense, sharded = make_cache(1, 2, 256)
    main = SimpleNamespace(
        block_table=table,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        qsa_request_cu_q=common.query_start_loc.long(),
    )
    layer = SimpleNamespace(topk_indices_buffer=actual, indexer=indexer)
    query = random_tensor((query_len, 12, 256))
    args = (side.token_to_req, side.logical_positions, side.seq_lens)
    dispatch = qsa.AscendQSAImpl._dispatch_qsa
    expected = dispatch(None, layer, query, dense, main, torch.empty_like(query), *args)
    common.block_table_tensor = table
    main.qsa_dcp_batches = qsa_dcp.qsa_gather_batches(common, config, main, page)
    actual = dispatch(None, layer, query, sharded, main, torch.empty_like(query), *args)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
