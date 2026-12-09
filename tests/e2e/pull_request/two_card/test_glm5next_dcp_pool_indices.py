# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk
from vllm_ascend.ops.triton.glm5_next_cann_keypool import pack_keypool_indices


@torch.inference_mode()
def _assert_packed_pool_indices(group, device):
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


def _check_pool_indices(rank, port):
    torch.npu.set_device(rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(2, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(
                tensor_model_parallel_size=2, decode_context_model_parallel_size=2, backend="hccl"
            )
            _assert_packed_pool_indices(get_dcp_group(), "npu")
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_merged_dcp_pool_ids_expand_to_tokens_and_per_query_tails():
    if torch.npu.device_count() < 2:
        pytest.skip("requires two NPU devices")
    mp.spawn(_check_pool_indices, args=(get_open_port(),), nprocs=2)
