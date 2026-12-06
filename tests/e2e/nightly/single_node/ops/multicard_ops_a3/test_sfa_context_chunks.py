# SPDX-License-Identifier: Apache-2.0
"""Bounded SFA history numerical gate; launch with torchrun and pytest --noconftest."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.multicard_ops_a3 import cp_test_utils  # noqa: E402
from tests.e2e.nightly.single_node.ops.multicard_ops_a3.cp_test_utils import (  # noqa: E402
    WORLD,
    _force_chunk_budget,
    paged_cache,
)

distributed = cp_test_utils.distributed
groups = cp_test_utils.groups

pytestmark = pytest.mark.skipif(WORLD not in (2, 4, 8), reason="requires torchrun with 2, 4 or 8 NPUs")


@torch.inference_mode()
@pytest.mark.parametrize("empty_rank", [False, True])
@pytest.mark.parametrize("num_requests", [1, 3])
def test_chunked_sfa_matches_full_history(groups, monkeypatch, empty_rank, num_requests):
    from vllm_ascend.attention.context_parallel.kv_chunk_utils import DCPKVPlan
    from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFADCPMetadata, DCPContext
    from vllm_ascend.attention.context_parallel.sfa_dcp_utils import build_sfa_dcp_compact_kv_metadata
    from vllm_ascend.device.device_op import DeviceOperator

    _force_chunk_budget(monkeypatch, 2 << 20)
    tp, pcp = groups
    world, rank = pcp.world_size, pcp.rank_in_group
    torch.manual_seed(127 + tp.rank_in_group)
    length, rows, heads, width, rope = 4099, 16, 16, 512, 64
    if empty_rank and rank == 0:
        rows = 0
    full_k = torch.randn(length, 1, width, device="npu", dtype=torch.bfloat16)
    full_pe = torch.randn(length, 1, rope, device="npu", dtype=torch.bfloat16)
    cache, table = paged_cache(full_k, world, rank, 128)
    pe_cache, _ = paged_cache(full_pe, world, rank, 128)
    table = table.expand(num_requests, -1).contiguous()
    query_start_loc = [i * rows for i in range(num_requests + 1)]
    rows *= num_requests
    query = torch.randn(rows, heads, width, device="npu", dtype=torch.bfloat16)
    query_rope = torch.randn(rows, heads, rope, device="npu", dtype=torch.bfloat16)
    selected = torch.arange(2048, dtype=torch.int32, device="npu").view(1, 1, -1).expand(rows, 1, -1).contiguous()
    # Empty later chunks exercise the neutral output/LSE path.
    lengths = torch.full((num_requests,), length, dtype=torch.int32, device="npu")
    cu_query = torch.tensor(query_start_loc[1:], dtype=torch.int32, device="npu")
    order = torch.arange(world, device="npu")
    allocated = torch.full((num_requests,), table.shape[1], device="npu")
    ids, gathered_table = build_sfa_dcp_compact_kv_metadata(
        table,
        torch.arange(table.shape[1] * world, device="npu"),
        order,
        128,
        128,
        global_dcp_block_table=table,
        global_dcp_num_blocks=allocated,
    )
    context = DCPContext(
        torch.empty(0, device="npu"),
        table,
        lengths,
        kv_gather_block_ids=ids,
        kv_gather_block_table=gathered_table,
        kv_chunk_plan=DCPKVPlan(
            table,
            [length] * num_requests,
            list(range(num_requests)),
            lengths,
            world,
            128,
            128,
            order,
            allocated,
            query_start_loc,
        ),
    )
    metadata = AscendSFADCPMetadata(
        rows,
        torch.empty(0, device="npu"),
        lengths,
        lengths.cpu(),
        cu_query,
        table,
        None,
        None,
        num_prefills=num_requests,
        block_size=128,
        dcp_context=context,
    )
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.dcp_group, impl.dcp_size = pcp, world
    impl.qk_rope_head_dim, impl.kv_lora_rank = rope, width
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.scale = (width + rope) ** -0.5
    impl._record_dcp_kv_gather_context((cache, pe_cache), metadata)
    assert context.kv_chunks is not None
    # Stand in for the indexer's collective between the first KV gather and
    # attention; empty receivers must not drain later chunks ahead of it.
    pcp.all_gather(torch.ones(1, device="npu"), dim=0)
    if rows == 0:
        impl._on_attention_skipped((cache, pe_cache), metadata)
        return
    actual = impl._execute_sparse_flash_attention_process(
        query,
        query_rope,
        (cache, pe_cache),
        selected,
        metadata,
        cu_query,
        lengths,
    )
    dense, dense_table = paged_cache(full_k, 1, 0, 128)
    dense_pe, _ = paged_cache(full_pe, 1, 0, 128)
    expected = DeviceOperator.execute_sparse_flash_attention_process(
        impl,
        query,
        query_rope,
        (dense, dense_pe),
        selected,
        metadata,
        cu_query,
        lengths,
        block_table=dense_table.expand(num_requests, -1).contiguous(),
    )
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
