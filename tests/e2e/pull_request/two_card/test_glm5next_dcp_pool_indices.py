# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_dcp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.utils.network_utils import get_open_port

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFADCPMetadata, DCPContext
from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk
from vllm_ascend.attention.sfa_v1 import SMLA_DEFAULT_SINK_VALUE, SMLA_METADATA_SIZE, sparse_mla
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.glm5_next_cann_keypool import pack_keypool_indices


@torch.inference_mode()
def _assert_packed_pool_indices(group, _config, device):
    # Three consecutive MTP queries of one request straddle a pool boundary.
    positions = torch.tensor([18, 19, 20], device=device)
    metadata = SimpleNamespace(positions=positions, cum_query_lens=torch.tensor([3], device=device))
    topk, pool_size = 2048, 4
    pool_topk = topk // pool_size
    ids = torch.full((3, 1, pool_topk), -1, dtype=torch.int32, device=device)
    ids[:, :, 0] = 1
    # With interleave=1, local ID 1 maps to global pool 2 or 3.
    scores = torch.full_like(ids, group.rank_in_group + 1, dtype=torch.float32)
    merged = distributed_topk(ids, scores, group, pool_topk, interleave=1).squeeze(1)
    packed = pack_keypool_indices(merged, metadata, topk, pool_size, pooled_indices=True)

    expected_pools = torch.full((3, pool_topk), -1, dtype=torch.int32)
    expected_pools[:, :2] = torch.tensor([3, 2])
    torch.testing.assert_close(merged.cpu(), expected_pools)
    expected = torch.full((3, 1, topk + pool_size - 1), -1, dtype=torch.int32)
    expected[:, 0, :8] = torch.tensor([12, 13, 14, 15, 8, 9, 10, 11])
    expected[0, 0, 16:19] = torch.tensor([16, 17, 18])
    # Position 19 completes its pool. Position 20 starts a new tail.
    expected[2, 0, 20] = 20
    torch.testing.assert_close(packed.cpu(), expected)


@torch.inference_mode()
def _assert_bf16_nope_attention(group, config, device):
    rank = group.rank_in_group
    num_tokens, num_heads, head_dim, block_size = 2, 64, 512, 128
    local_heads = num_heads // group.world_size
    config.parallel_config.cp_kv_cache_interleave_size = block_size
    rng = torch.Generator().manual_seed(17)
    queries = torch.randn((num_tokens, num_heads, head_dim), generator=rng) * 0.2
    queries = queries[:, rank * local_heads : (rank + 1) * local_heads].to(device=device, dtype=torch.bfloat16)
    cache = torch.randn((3, block_size, 1, head_dim), generator=rng) * 0.2
    # Give each page a different signal so reading another rank's page matters.
    cache += torch.tensor([1.0, 0.5, -0.75]).view(3, 1, 1, 1)
    cache = cache.to(device=device, dtype=torch.bfloat16)

    # The first request has keys only on rank 0. The second has keys on both ranks.
    topk = 2048 + 4 - 1  # GLM KPool selections plus the incomplete pool tail.
    indices = torch.full((num_tokens, 1, topk), -1, dtype=torch.int32, device=device)
    indices[0, 0, :3] = torch.tensor([0, 3, 6], dtype=torch.int32, device=device)
    indices[1, 0, :4] = torch.tensor([0, 2, block_size + 1, block_size + 5], dtype=torch.int32, device=device)
    slot_mapping = torch.tensor([7, 2 * block_size + 7], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    seq_lens = [8, block_size + 8]
    local_seq_lens = [8, block_size] if rank == 0 else [0, 8]
    metadata = AscendSFADCPMetadata(
        num_actual_tokens=num_tokens,
        slot_mapping=slot_mapping,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        cum_query_lens=query_start_loc[1:],
        block_table=torch.tensor([[0, 0], [1, 2]], dtype=torch.int32, device=device),
        sin=None,
        cos=None,
        attn_state=AscendAttentionState.DecodeOnly,
        block_size=block_size,
        query_start_loc=query_start_loc,
        max_query_len=1,
        max_seq_len=max(seq_lens),
        smla_metadata=torch.empty(SMLA_METADATA_SIZE, dtype=torch.int32, device=device),
        smla_topk_length=torch.empty((num_tokens, 1), dtype=torch.int32, device=device),
        smla_valid_mask=torch.ones((num_tokens, 1), dtype=torch.bool, device=device),
        smla_sinks=torch.full((local_heads,), SMLA_DEFAULT_SINK_VALUE, dtype=torch.float32, device=device),
    )
    scale = head_dim**-0.5
    expected = sparse_mla(queries, cache, indices, metadata, scale).cpu()
    # The keyless shard contributes half the sink mass. Require a nonzero
    # reference signal so dropping that mass cannot pass as an all-zero match.
    assert expected[0].float().abs().mean().item() > 0.2

    local_cache = cache[:2] if rank == 0 else torch.stack((torch.zeros_like(cache[0]), cache[2]))
    local_slots = [7, -1] if rank == 0 else [-1, block_size + 7]
    dcp_metadata = replace(
        metadata,
        dcp_context=DCPContext(
            slot_mapping=torch.tensor(local_slots, dtype=torch.int32, device=device),
            block_table=torch.tensor([[0], [1]], dtype=torch.int32, device=device),
            seq_lens=torch.tensor(local_seq_lens, dtype=torch.int32, device=device),
            smla_sinks=torch.full(
                (num_heads,), SMLA_DEFAULT_SINK_VALUE - math.log(group.world_size), dtype=torch.float32, device=device
            ),
        ),
    )
    # Exercise the production attention method without loading model weights.
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.qk_rope_head_dim = 0
    impl.scale = scale
    impl.vllm_config = config
    impl.dcp_group = group
    impl.dcp_size = group.world_size
    impl.dcp_rank = rank
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl._local_topk = False
    impl._dcp_index_topk = topk
    actual = impl._execute_sparse_flash_attention_process(
        queries, None, (local_cache,), indices, dcp_metadata, metadata.cum_query_lens, metadata.seq_lens
    )

    expected_local_topk = torch.tensor([[3 if rank == 0 else 0], [2]], dtype=torch.int32)
    torch.testing.assert_close(dcp_metadata.smla_topk_length.cpu(), expected_local_topk)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)


def _check_dcp(rank, port, check):
    torch.npu.set_device(rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(2, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(
                tensor_model_parallel_size=2, decode_context_model_parallel_size=2, backend="hccl"
            )
            check(get_dcp_group(), config, "npu")
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_merged_dcp_pool_ids_expand_to_tokens_and_per_query_tails():
    _run_two_card_check(_assert_packed_pool_indices)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="requires Ascend A5 BF16 SparseFlashMla")
def test_bf16_nope_dcp_attention_matches_dcp1_with_empty_shard(monkeypatch):
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
    _run_two_card_check(_assert_bf16_nope_attention)


def _run_two_card_check(check):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    mp.spawn(_check_dcp, args=(get_open_port(), check), nprocs=2)
