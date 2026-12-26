# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ascend correctness coverage for fused copy SFA with dynamic TND."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder  # noqa: E402
from vllm_ascend.attention.sfa_kv_offload import (  # noqa: E402
    AscendSFAKVOffloadImpl,
    AscendSFAKVOffloadMetadataBuilder,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.copy_sfa_topk_slots import (  # noqa: E402
    CopySfaRequestStates,
    prepare_copy_sfa_dummy_slots,
)
from vllm_ascend.utils import enable_custom_op  # noqa: E402

enable_custom_op()


BLOCK_SIZE = 128
TOPK = 2048
CKV_DIM = 512
KPE_DIM = 64
MISS_CAPACITY = 32768
BLOCK = 128
STRIDE_BLOCKS = TOPK // BLOCK + 2


def prefix_sum(values: list[int]) -> list[int]:
    total = 0
    result: list[int] = []
    for value in values:
        total += value
        result.append(total)
    return result


def logical_rows(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    request: int,
    logical_slots: torch.Tensor,
) -> torch.Tensor:
    physical_blocks = block_table[request, logical_slots // BLOCK_SIZE].to(torch.int64)
    offsets = logical_slots % BLOCK_SIZE
    return cache[physical_blocks, offsets]


class TestFusedScatterCopySparseFlashAttentionDynamicTnd(unittest.TestCase):
    def run_case(
        self,
        query_counts: list[int],
        heads: int,
        *,
        first_fill: bool = False,
        cache_budgets: list[int] | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        torch.manual_seed(20260901 + heads + sum(query_counts))
        device = torch.device("npu:0")
        batch_size = len(query_counts)
        total_query_tokens = sum(query_counts)
        if cache_budgets is None:
            cache_budgets = [TOPK] * batch_size
        if len(cache_budgets) != batch_size:
            raise ValueError("cache budgets must match batch size")
        if any(budget < TOPK or budget % BLOCK_SIZE for budget in cache_budgets):
            raise ValueError("cache budgets must be block aligned and >= TopK")
        tail_tokens = 2
        max_logical_tokens = max(budget + tail_tokens + count for budget, count in zip(cache_budgets, query_counts))
        blocks_per_request = math.ceil(max_logical_tokens / BLOCK_SIZE)

        hbm_block_table_cpu = torch.arange(batch_size * blocks_per_request, dtype=torch.int32).view(
            batch_size, blocks_per_request
        )
        hbm_blocks = batch_size * blocks_per_request
        initial_hbm_kpe_cpu = torch.randn(hbm_blocks, BLOCK_SIZE, KPE_DIM, dtype=dtype)
        initial_hbm_ckv_cpu = torch.randn(hbm_blocks, BLOCK_SIZE, CKV_DIM, dtype=dtype)
        expected_hbm_kpe_cpu = initial_hbm_kpe_cpu.clone()
        expected_hbm_ckv_cpu = initial_hbm_ckv_cpu.clone()
        query_cpu = torch.randn(total_query_tokens, heads, CKV_DIM, dtype=dtype)
        query_rope_cpu = torch.randn(total_query_tokens, heads, KPE_DIM, dtype=dtype)

        sparse_slots_cpu = (
            torch.arange(TOPK, dtype=torch.int32).view(1, 1, TOPK).expand(total_query_tokens, 1, TOPK).contiguous()
        )
        topk_src_ids_cpu = torch.full_like(sparse_slots_cpu, -777) if first_fill else sparse_slots_cpu.clone()
        topk_miss_counts_cpu = torch.full((total_query_tokens,), TOPK if first_fill else 0, dtype=torch.int32)
        actual_q_cpu = torch.tensor(prefix_sum(query_counts), dtype=torch.int32)
        # The last route sees this full length; earlier routes hide their
        # request-local future speculative rows.
        actual_kv_cpu = torch.tensor(
            [budget + tail_tokens + count for budget, count in zip(cache_budgets, query_counts)],
            dtype=torch.int32,
        )
        cache_tokens_cpu = torch.tensor(cache_budgets, dtype=torch.int32)

        miss_src_ids_cpu = torch.full((batch_size, MISS_CAPACITY), -1, dtype=torch.int32)
        miss_dst_slots_cpu = torch.full_like(miss_src_ids_cpu, -1)
        miss_counts_cpu = torch.zeros(batch_size, dtype=torch.int32)
        dram_blocks_per_request = math.ceil(max(cache_budgets) / BLOCK_SIZE) if first_fill else 1
        dram_block_table_cpu = torch.arange(batch_size * dram_blocks_per_request, dtype=torch.int32).view(
            batch_size, dram_blocks_per_request
        )
        dram_blocks = batch_size * dram_blocks_per_request
        dram_kpe_cpu = torch.randn(dram_blocks, BLOCK_SIZE, KPE_DIM, dtype=dtype)
        dram_ckv_cpu = torch.randn(dram_blocks, BLOCK_SIZE, CKV_DIM, dtype=dtype)
        if first_fill:
            first_fill_budget = cache_budgets[0]
            miss_src_ids_cpu[0, :first_fill_budget] = torch.arange(first_fill_budget, dtype=torch.int32)
            miss_dst_slots_cpu[0, :first_fill_budget] = torch.arange(first_fill_budget, dtype=torch.int32)
            miss_counts_cpu[0] = first_fill_budget
            logical_slots = torch.arange(first_fill_budget, dtype=torch.int64)
            source_blocks = dram_block_table_cpu[0, logical_slots // BLOCK_SIZE].to(torch.int64)
            source_offsets = logical_slots % BLOCK_SIZE
            destination_blocks = hbm_block_table_cpu[0, logical_slots // BLOCK_SIZE].to(torch.int64)
            destination_offsets = logical_slots % BLOCK_SIZE
            expected_hbm_kpe_cpu[destination_blocks, destination_offsets] = dram_kpe_cpu[source_blocks, source_offsets]
            expected_hbm_ckv_cpu[destination_blocks, destination_offsets] = dram_ckv_cpu[source_blocks, source_offsets]

        scale = 1.0 / math.sqrt(CKV_DIM + KPE_DIM)
        expected_rows: list[torch.Tensor] = []
        global_row = 0
        for request, query_count in enumerate(query_counts):
            cache_tokens = cache_budgets[request]
            for route in range(query_count):
                visible_kv = int(actual_kv_cpu[request]) - (query_count - 1 - route)
                logical_slots = torch.cat(
                    (
                        torch.arange(TOPK, dtype=torch.int64),
                        torch.arange(cache_tokens, visible_kv, dtype=torch.int64),
                    )
                )
                selected_ckv = logical_rows(
                    expected_hbm_ckv_cpu,
                    hbm_block_table_cpu,
                    request,
                    logical_slots,
                ).float()
                selected_kpe = logical_rows(
                    expected_hbm_kpe_cpu,
                    hbm_block_table_cpu,
                    request,
                    logical_slots,
                ).float()
                scores = (
                    query_cpu[global_row].float() @ selected_ckv.T + query_rope_cpu[global_row].float() @ selected_kpe.T
                ) * scale
                expected_rows.append(torch.softmax(scores, dim=-1) @ selected_ckv)
                global_row += 1
        expected = torch.stack(expected_rows)

        def to_npu(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device)

        query = to_npu(query_cpu)
        query_rope = to_npu(query_rope_cpu)
        hbm_kpe = to_npu(initial_hbm_kpe_cpu).view(hbm_blocks, BLOCK_SIZE, 1, KPE_DIM)
        hbm_ckv = to_npu(initial_hbm_ckv_cpu).view(hbm_blocks, BLOCK_SIZE, 1, CKV_DIM)
        actual_q = to_npu(actual_q_cpu)
        actual_kv = to_npu(actual_kv_cpu)
        cache_tokens_tensor = to_npu(cache_tokens_cpu)
        sparse_slots = to_npu(sparse_slots_cpu)
        topk_src_ids = to_npu(topk_src_ids_cpu)
        topk_miss_counts = to_npu(topk_miss_counts_cpu)
        miss_src_ids = to_npu(miss_src_ids_cpu)
        miss_dst_slots = to_npu(miss_dst_slots_cpu)
        miss_counts = to_npu(miss_counts_cpu)
        hbm_block_table = to_npu(hbm_block_table_cpu)
        dram_block_table = to_npu(dram_block_table_cpu)
        dram_kpe = to_npu(dram_kpe_cpu)
        dram_ckv = to_npu(dram_ckv_cpu)
        output = torch.empty_like(query)
        torch.ops._C_ascend.npu_fused_scatter_copy_sparse_flash_attention.default(
            query_rope,
            query,
            actual_q,
            actual_kv,
            cache_tokens_tensor,
            sparse_slots,
            topk_src_ids,
            topk_miss_counts,
            miss_src_ids,
            miss_dst_slots,
            miss_counts,
            hbm_block_table,
            dram_block_table,
            hbm_kpe,
            hbm_ckv,
            dram_kpe,
            dram_ckv,
            scale,
            output,
        )
        torch.npu.synchronize()

        actual = output.cpu().float()
        max_abs = float((actual - expected).abs().max())
        self.assertLess(
            max_abs,
            0.08,
            msg=(f"dynamic TND mismatch: query_counts={query_counts}, heads={heads}, max_abs={max_abs}"),
        )
        torch.testing.assert_close(
            hbm_kpe.cpu().view_as(expected_hbm_kpe_cpu),
            expected_hbm_kpe_cpu,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            hbm_ckv.cpu().view_as(expected_hbm_ckv_cpu),
            expected_hbm_ckv_cpu,
            rtol=0,
            atol=0,
        )

        graph_hbm_kpe = to_npu(initial_hbm_kpe_cpu).view(hbm_blocks, BLOCK_SIZE, 1, KPE_DIM)
        graph_hbm_ckv = to_npu(initial_hbm_ckv_cpu).view(hbm_blocks, BLOCK_SIZE, 1, CKV_DIM)
        graph_topk_src_ids = topk_src_ids.clone()
        graph_topk_miss_counts = topk_miss_counts.clone()
        graph_miss_counts = miss_counts.clone()
        if first_fill:
            # Capture the steady branch, then switch the same graph buffers to
            # first-fill before replay. This proves routing is device-data
            # driven rather than frozen by host-side graph capture.
            graph_topk_src_ids.copy_(sparse_slots)
            graph_topk_miss_counts.zero_()
            graph_miss_counts.zero_()
        graph_output = torch.empty_like(query)
        graph = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        with torch.npu.graph(graph, pool=pool):
            torch.ops._C_ascend.npu_fused_scatter_copy_sparse_flash_attention.default(
                query_rope,
                query,
                actual_q,
                actual_kv,
                cache_tokens_tensor,
                sparse_slots,
                graph_topk_src_ids,
                graph_topk_miss_counts,
                miss_src_ids,
                miss_dst_slots,
                graph_miss_counts,
                hbm_block_table,
                dram_block_table,
                graph_hbm_kpe,
                graph_hbm_ckv,
                dram_kpe,
                dram_ckv,
                scale,
                graph_output,
            )
        torch.npu.synchronize()
        if first_fill:
            graph_hbm_kpe.copy_(to_npu(initial_hbm_kpe_cpu).view_as(graph_hbm_kpe))
            graph_hbm_ckv.copy_(to_npu(initial_hbm_ckv_cpu).view_as(graph_hbm_ckv))
            graph_topk_src_ids.copy_(topk_src_ids)
            graph_topk_miss_counts.copy_(topk_miss_counts)
            graph_miss_counts.copy_(miss_counts)
            torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        graph_actual = graph_output.cpu().float()
        graph_max_abs = float((graph_actual - expected).abs().max())
        self.assertLess(
            graph_max_abs,
            0.08,
            msg=(f"dynamic TND graph mismatch: query_counts={query_counts}, heads={heads}, max_abs={graph_max_abs}"),
        )
        torch.testing.assert_close(graph_output, output, rtol=0, atol=0)
        torch.testing.assert_close(
            graph_hbm_kpe.cpu().view_as(expected_hbm_kpe_cpu),
            expected_hbm_kpe_cpu,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            graph_hbm_ckv.cpu().view_as(expected_hbm_ckv_cpu),
            expected_hbm_ckv_cpu,
            rtol=0,
            atol=0,
        )

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The local fused scatter/copy kernel is configured for Ascend A2/A3",
    )
    def test_heterogeneous_mtp2_mtp3_mtp8_mtp15_n8(self) -> None:
        self.run_case(
            [3, 4, 9, 16],
            heads=8,
            cache_budgets=[2048, 2176, 2304, 2432],
        )

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The local fused scatter/copy kernel is configured for Ascend A2/A3",
    )
    def test_n128(self) -> None:
        self.run_case([1], heads=128)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The local fused scatter/copy kernel is configured for Ascend A2/A3",
    )
    def test_fp16(self) -> None:
        self.run_case([1], heads=8, dtype=torch.float16)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The local fused scatter/copy kernel is configured for Ascend A2/A3",
    )
    def test_intermediate_supported_head_counts(self) -> None:
        for heads in (16, 32, 64):
            with self.subTest(heads=heads):
                self.run_case([1], heads=heads)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The local fused scatter/copy kernel is configured for Ascend A2/A3",
    )
    def test_heterogeneous_first_fill_graph(self) -> None:
        self.run_case(
            [3, 4, 9],
            heads=8,
            first_fill=True,
            cache_budgets=[2048, 2176, 2304],
        )


def make_impl():
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    device = "npu:0"
    impl.lim_topk_src = torch.empty((8, 1, TOPK), dtype=torch.int32, device=device)
    impl.lim_topk_dst = torch.empty_like(impl.lim_topk_src)
    impl.lim_topk_misses = torch.full((8,), TOPK, dtype=torch.int32, device=device)
    impl.lim_miss_src = torch.zeros((4, 32768), dtype=torch.int32, device=device)
    impl.lim_miss_dst = torch.zeros_like(impl.lim_miss_src)
    impl.lim_misses = torch.full((4,), TOPK, dtype=torch.int32, device=device)
    impl.copy_sfa_reuse_logical_lens = torch.full((4,), TOPK, dtype=torch.int32, device=device)
    impl.copy_sfa_reuse_logical_lens[1] = 0
    impl.copy_sfa_reuse_cache_tokens = torch.full((4,), TOPK, dtype=torch.int32, device=device)
    impl.lim_reuse_topk_misses = torch.zeros(8, dtype=torch.int32, device=device)
    impl.lim_reuse_misses = torch.zeros(4, dtype=torch.int32, device=device)
    impl.lim_reuse_request_count = 2
    impl.lim_indexer_owner = impl
    impl.skip_topk = True
    impl.has_indexer = True
    impl.kv_lora_rank = 512
    impl.qk_rope_head_dim = 64
    impl.scale = 1 / math.sqrt(576)
    return impl


def metadata():
    device = "npu:0"
    pools = torch.tensor([1, 5], dtype=torch.int32, device=device)
    return SimpleNamespace(
        num_decode_tokens=2,
        copy_sfa_pool_entries=pools,
        copy_sfa_query_ends=torch.tensor([1, 2], dtype=torch.int32, device=device),
        copy_sfa_hbm_block_table=pools[:, None] * STRIDE_BLOCKS
        + torch.arange(STRIDE_BLOCKS, dtype=torch.int32, device=device)[None],
        copy_sfa_source_block_table=torch.arange(256, dtype=torch.int32, device=device).reshape(2, 128),
    )


def seed_step0_rows(impl):
    rows = torch.arange(8, dtype=torch.int32, device="npu:0")[:, None, None]
    sources = torch.arange(TOPK, dtype=torch.int32, device="npu:0")[None, None]
    impl.lim_topk_src.copy_(sources + rows * TOPK)
    impl.lim_topk_dst.copy_(sources.expand(8, -1, -1))
    impl.lim_topk_dst[6].fill_(-1)


def test_compaction_preserves_complete_step0_lim_rows():
    impl = make_impl()
    seed_step0_rows(impl)
    source_before = impl.lim_topk_src.clone()
    destination_before = impl.lim_topk_dst.clone()
    indices = torch.tensor([1, 6], dtype=torch.int32, device="npu:0")

    impl.compact_lim_topk_metadata(indices)

    torch.testing.assert_close(impl.lim_topk_src[:2], source_before[indices])
    torch.testing.assert_close(impl.lim_topk_dst[:2], destination_before[indices])
    assert impl.lim_reuse_topk_misses.count_nonzero().item() == 0
    assert impl.lim_reuse_misses.count_nonzero().item() == 0


def test_compaction_ignores_graph_padding_rows():
    impl = make_impl()
    seed_step0_rows(impl)
    source_before = impl.lim_topk_src.clone()
    destination_before = impl.lim_topk_dst.clone()
    padded_indices = torch.zeros(2048, dtype=torch.int32, device="npu:0")
    padded_indices[:2] = torch.tensor([1, 6], dtype=torch.int32, device="npu:0")

    impl.compact_lim_topk_metadata(padded_indices)

    torch.testing.assert_close(impl.lim_topk_src[:2], source_before[padded_indices[:2]])
    torch.testing.assert_close(impl.lim_topk_dst[:2], destination_before[padded_indices[:2]])


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Copy-SFA native kernels are supported only on Ascend A2/A3",
)
def test_later_draft_reuses_compacted_selection_without_copy(graph):
    enable_custom_op()
    torch.manual_seed(37)
    impl, md = make_impl(), metadata()
    seed_step0_rows(impl)
    impl.lim_topk_src[1].copy_(torch.arange(TOPK, dtype=torch.int32, device="npu:0").view(1, -1))
    impl.compact_lim_topk_metadata(torch.tensor([1, 6], dtype=torch.int32, device="npu:0"))

    hbm_k = torch.full((8 * STRIDE_BLOCKS, BLOCK, 1, 512), 7.0, dtype=torch.bfloat16, device="npu:0")
    hbm_r = torch.full((8 * STRIDE_BLOCKS, BLOCK, 1, 64), 9.0, dtype=torch.bfloat16, device="npu:0")
    selected_k = torch.randn((TOPK, 512), dtype=torch.bfloat16, device="npu:0")
    selected_r = torch.randn((TOPK, 64), dtype=torch.bfloat16, device="npu:0")
    hbm_k[STRIDE_BLOCKS : STRIDE_BLOCKS + TOPK // BLOCK].reshape(-1, 512).copy_(selected_k)
    hbm_r[STRIDE_BLOCKS : STRIDE_BLOCKS + TOPK // BLOCK].reshape(-1, 64).copy_(selected_r)

    # Poison the source cache and ordinary miss counts. Direct reuse must read
    # the populated step-0 HBM selection and the persistent zero-count buffers.
    source_k = torch.zeros((256, BLOCK, 512), dtype=torch.bfloat16, device="npu:0")
    source_r = torch.zeros((256, BLOCK, 64), dtype=torch.bfloat16, device="npu:0")
    manager = SimpleNamespace(
        topk_buffers_k=[hbm_k],
        topk_buffers_v=[hbm_r],
        k_caches_cpu=[source_k],
        v_caches_cpu=[source_r],
        _get_offload_layer_id=lambda _: 0,
    )
    query = torch.randn((2, 16, 512), dtype=torch.bfloat16, device="npu:0")
    rope = torch.randn((2, 16, 64), dtype=torch.bfloat16, device="npu:0")
    scores = (query[0].float() @ selected_k.float().T + rope[0].float() @ selected_r.float().T) * impl.scale
    expected = torch.softmax(scores, dim=-1) @ selected_k.float()

    def forward():
        return impl._copy_sfa_attention(query, rope, impl.lim_topk_src, md, manager, "mtp.attn")

    if graph:
        for _ in range(3):
            forward()
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            out = forward()
        captured.replay()
    else:
        out = forward()
    torch.npu.synchronize()

    torch.testing.assert_close(out[0].float(), expected, rtol=0.03, atol=0.08)
    assert out[1].count_nonzero().item() == 0
    assert impl.lim_reuse_topk_misses.count_nonzero().item() == 0
    assert impl.lim_reuse_misses.count_nonzero().item() == 0
    assert source_k.count_nonzero().item() == 0
    assert source_r.count_nonzero().item() == 0


@pytest.mark.parametrize("query_count", [1, 4])
@pytest.mark.parametrize("first_fill", [False, True])
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Copy-SFA native kernels are supported only on Ascend A2/A3",
)
def test_copy_sfa_graph_zero_lengths_follow_replay_and_preserve_inactive_cache(query_count, first_fill):
    """Exercise native output zeroing with MTP3 widths and both copy paths."""
    enable_custom_op()
    device = "npu:0"
    impl, md = make_impl(), metadata()
    impl.skip_topk = False
    md.num_decode_tokens = 2 * query_count
    md.copy_sfa_query_ends.copy_(torch.tensor([query_count, 2 * query_count], dtype=torch.int32, device=device))
    md.copy_sfa_logical_lens = torch.zeros(2, dtype=torch.int32, device=device)
    md.copy_sfa_cache_tokens = torch.full((2,), TOPK, dtype=torch.int32, device=device)
    impl.lim_topk_src.copy_(torch.arange(TOPK, dtype=torch.int32, device=device).view(1, 1, -1))
    impl.lim_topk_dst.copy_(impl.lim_topk_src)
    impl.lim_topk_misses.zero_()
    impl.lim_misses.zero_()
    impl.lim_miss_src[:, :TOPK].copy_(impl.lim_topk_src[0])
    impl.lim_miss_dst[:, :TOPK].copy_(impl.lim_topk_dst[0])

    hbm_k = torch.full((8 * STRIDE_BLOCKS, BLOCK, 1, 512), 7.0, dtype=torch.bfloat16, device=device)
    hbm_r = torch.full((8 * STRIDE_BLOCKS, BLOCK, 1, 64), 9.0, dtype=torch.bfloat16, device=device)
    source_k = torch.full((256, BLOCK, 512), 11.0, dtype=torch.bfloat16, device=device)
    source_r = torch.full((256, BLOCK, 64), 13.0, dtype=torch.bfloat16, device=device)
    manager = SimpleNamespace(
        topk_buffers_k=[hbm_k],
        topk_buffers_v=[hbm_r],
        k_caches_cpu=[source_k],
        v_caches_cpu=[source_r],
        _get_offload_layer_id=lambda _: 0,
    )
    # Zero queries make the active reference simply the mean of visible KV.
    query = torch.zeros((2 * query_count, 16, 512), dtype=torch.bfloat16, device=device)
    rope = torch.zeros((2 * query_count, 16, 64), dtype=torch.bfloat16, device=device)

    def forward():
        return impl._copy_sfa_attention(query, rope, impl.lim_topk_src, md, manager, "target.attn")

    # Capture all rows inactive, then change only device input contents.
    for _ in range(3):
        assert forward().count_nonzero().item() == 0
    captured = torch.npu.NPUGraph()
    with torch.npu.graph(captured):
        out = forward()
    for active_row in (0, 1, None):
        hbm_k.fill_(7)
        hbm_r.fill_(9)
        md.copy_sfa_logical_lens.zero_()
        impl.lim_misses.zero_()
        if active_row is not None:
            md.copy_sfa_logical_lens[active_row] = TOPK + query_count - 1
            if first_fill:
                impl.lim_misses[active_row] = TOPK
        eager = forward()
        captured.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out, eager)
        for row in range(2):
            actual = out[row * query_count : (row + 1) * query_count]
            if row != active_row:
                assert actual.count_nonzero().item() == 0
                pool = (1, 5)[row]
                assert torch.all(hbm_k[pool * STRIDE_BLOCKS : (pool + 1) * STRIDE_BLOCKS] == 7).item()
                assert torch.all(hbm_r[pool * STRIDE_BLOCKS : (pool + 1) * STRIDE_BLOCKS] == 9).item()
            else:
                values = [((11 if first_fill else 7) * TOPK + 7 * q) / (TOPK + q) for q in range(query_count)]
                expected = torch.tensor(values, dtype=torch.float32, device=device)[:, None, None].expand_as(actual)
                torch.testing.assert_close(actual.float(), expected, rtol=0.01, atol=0.08)
        assert torch.all(source_k == 11).item()
        assert torch.all(source_r == 13).item()


# Metadata and input-contract regressions shared by CopySFA and LIM.
MODULE = "vllm_ascend.attention.sfa_kv_offload"


def make_builder(num_mtp_layers=1):
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.use_fused_copy_sfa = True
    builder.decode_threshold = 4
    builder.is_pd_decode_consumer = True
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(num_nextn_predict_layers=num_mtp_layers, index_share_for_mtp_iteration=True)
            ),
        ),
        model_config=SimpleNamespace(
            max_model_len=16384, hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
        ),
    )
    with patch(
        MODULE + ".get_ascend_config",
        return_value=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(topk_buffer_size=8192)),
    ):
        builder._init_copy_sfa_metadata_buffers(config, torch.device("npu"))
    return builder


def common(ends, lengths, pools=(1, 0), active=(True, True)):
    count = len(lengths)
    return SimpleNamespace(
        query_start_loc=torch.tensor([0, *ends], dtype=torch.int32, device="npu"),
        query_start_loc_cpu=torch.tensor([0, *ends], dtype=torch.int32),
        # Deliberately stale mirrors must never affect fused_copy_sfa geometry.
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device="npu"),
        seq_lens_cpu=torch.full((count,), 777777, dtype=torch.int32),
        _seq_lens_cpu=torch.full((count,), 777777, dtype=torch.int32),
        copy_sfa_draft_index=None,
        # Most geometry tests exercise the optional restore descriptors too.
        copy_sfa_restore_tails=True,
        req_topk_buffer_slots=torch.tensor(pools, dtype=torch.int32),
        req_topk_buffer_active=torch.tensor(active, dtype=torch.bool),
        # Runner-owned stable prefixes: full blocks whose D2H has completed.
        # The fixture derives them from computed tokens (seq_len minus the
        # request's query width) rounded down to complete 128-token blocks, so
        # the prefix never runs ahead of computed history. Callers that change
        # seq_lens in place must refresh this tensor too.
        req_topk_buffer_stable_prefixes=torch.tensor(
            [
                max(length - end + prev_end, 0) // 128 * 128
                for length, end, prev_end in zip(lengths, ends, (0, *ends[:-1]))
            ],
            dtype=torch.int32,
            device="npu",
        ),
        block_table_tensor=torch.arange(count * 128, dtype=torch.int32, device="npu").reshape(count, 128),
        slot_mapping=torch.arange(16, dtype=torch.int64, device="npu") + 128,
        req_ids_tensor=None,
        token_to_req=None,
        offload_dummy=False,
        max_query_len=4,
        num_reqs=count,
        num_input_tokens=ends[-1],
    )


def populate(builder, cm, draft_index=None, *, reuse_topk=False):
    cm.copy_sfa_draft_index = draft_index
    builder.lim_reuse_topk = reuse_topk
    metadata = SimpleNamespace(slot_mapping=cm.slot_mapping[: cm.num_input_tokens])
    with patch(MODULE + ".split_decodes_and_prefills", return_value=(cm.num_reqs, 0, cm.num_input_tokens, 0)):
        if draft_index in (None, 0):
            # The proposer uses ordinary build() for draft step 0 too.
            with patch(MODULE + ".AscendSFAMetadataBuilder.build", return_value=metadata):
                metadata = builder.build(0, cm)
        else:
            with patch(MODULE + ".AscendSFAMetadataBuilder.build_for_drafting", return_value=metadata):
                metadata = builder.build_for_drafting(cm, draft_index=draft_index)
    return metadata


def test_prefill_batches_carry_pool_slots():
    builder = make_builder()
    # Prefill batch (num_prefills > 0): fused_copy_sfa_enabled is False, but the row
    # slots must still ride on the metadata for the exec_kv prefill-end D2D.
    cm = common([4], [10371])
    metadata = SimpleNamespace()
    with patch(MODULE + ".split_decodes_and_prefills", return_value=(0, cm.num_reqs, cm.num_input_tokens, 0)):
        builder._populate_offload_metadata(metadata, cm)
    assert metadata.fused_copy_sfa_enabled is False
    assert metadata.copy_sfa_prefill_pool_slots.cpu().tolist() == [1]

    # Decode batch: the per-step tail restore is always skipped now (initial
    # KV arrives via the PD D2D or the colocate prefill-end D2D).
    colocate_builder = make_builder()
    colocate_builder.is_pd_decode_consumer = False
    metadata = populate(colocate_builder, common([4], [10371]))
    assert metadata.fused_copy_sfa_enabled is True
    assert metadata.copy_sfa_prefill_pool_slots.cpu().tolist() == [1]


def test_device_lengths_tail_geometry_and_rejection():
    builder = make_builder()
    cm = common([4, 5], [10371, 8321])
    metadata = populate(builder, cm)
    # Query ends are cumulative ([4, 5] means widths [4, 1]), so computed
    # tokens are [10367, 8320]. Prefixes are the runner's stable prefixes:
    # computed tokens rounded down to complete 128-token blocks.
    assert metadata.copy_sfa_prefix_lens.cpu().tolist() == [10240, 8320]
    assert metadata.copy_sfa_cache_tokens.cpu().tolist() == [8192, 8192]
    assert metadata.copy_sfa_logical_lens.cpu().tolist() == [8323, 8193]
    # Current query KV is scattered locally: descriptors still describe prior KV
    # so prefix rollback can eager-restore. PD decode skips the graph H2D.
    assert metadata.copy_sfa_tail_lengths.cpu().tolist() == [[127, 0], [0, 0]]
    assert metadata.copy_sfa_copy_count.item() == 8
    assert metadata.copy_sfa_copy_lengths.cpu().tolist() == [127 * 1024, 0, 0, 0, 127 * 128, 0, 0, 0]
    assert metadata.copy_sfa_tail_src.cpu().tolist() == [[10240, 10368], [24704, 24832]]
    assert metadata.copy_sfa_hbm_block_table[:, 64:66].cpu().tolist() == [[130, 131], [65, 64]]
    stride = 8192 + 256
    assert metadata.copy_sfa_device_slots.cpu().tolist() == [
        stride + 8192 + pos % 256 for pos in range(10367, 10371)
    ] + [8192 + 8320 % 256]
    address = metadata.copy_sfa_prefix_lens.data_ptr()
    cm.seq_lens.copy_(torch.tensor([10243, 8321], dtype=torch.int32, device="npu"))
    cm.req_topk_buffer_stable_prefixes.copy_(torch.tensor([10112, 8320], dtype=torch.int32, device="npu"))
    revised = populate(builder, cm)
    assert revised.copy_sfa_prefix_lens.data_ptr() == address
    assert revised.copy_sfa_prefix_lens.cpu().tolist() == [10112, 8320]


def test_slot_invalidation_compaction_and_prefix_rollback_reset():
    builder = make_builder()
    cm = common([4, 8], [10371, 8324])
    metadata = populate(builder, cm)
    assert metadata.lim_request_state.cpu().tolist() == [-2, -2]
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-1, -1]
    # Swap batch order, keeping request-owned pool together.
    cm = common([4, 8], [8324, 10371], pools=(0, 1), active=(True, True))
    metadata = populate(builder, cm)
    assert metadata.lim_request_state.cpu().tolist() == [-1, -1]
    # Slot invalidation and rollback independently force cold fill.
    builder.lim_last_cache[:, [0]] = -1
    cm.seq_lens[1] = 10243
    cm.req_topk_buffer_stable_prefixes[1] = 10112
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-2, -2]


def test_slot_reassignment_invalidates_all_banks_without_resetting_other_slots():
    builder = make_builder(num_mtp_layers=2)
    cm = common([4, 8], [10371, 10371])
    for step in (None, 0, 1):
        assert populate(builder, cm, draft_index=step, reuse_topk=False).lim_request_state.cpu().tolist() == [-2, -2]
        assert populate(builder, cm, draft_index=step, reuse_topk=False).lim_request_state.cpu().tolist() == [-1, -1]
    builder.lim_last_cache[:, [1]] = -1
    # Equal geometry cannot make a recycled owner a hit. Building target
    # metadata must not consume the invalidation of either draft bank.
    for step in (None, 0, 1):
        assert populate(builder, cm, draft_index=step, reuse_topk=False).lim_request_state.cpu().tolist() == [-2, -1]
        assert populate(builder, cm, draft_index=step, reuse_topk=False).lim_request_state.cpu().tolist() == [-1, -1]


def test_prepare_resets_target_and_draft_histories():
    states = CopySfaRequestStates()
    cm = common([4], [10371], pools=(0,), active=(True,))
    target, draft = make_builder(), make_builder()

    def prepare():
        states.prepare(
            req_ids=["request"],
            live_req_ids=["request"],
            slots=cm.req_topk_buffer_slots.numpy(),
            active=cm.req_topk_buffer_active.numpy(),
            prebound_slots={},
            computed_tokens=None,
            padded_reqs=1,
            block_size=128,
            hot_tokens=8192,
            dummy=False,
            lim_cache_histories=(target.lim_last_cache, draft.lim_last_cache),
        )

    # Initial assignment and reassignment both force cold metadata.
    prepare()
    for builder, step in ((target, None), (draft, 0)):
        assert populate(builder, cm, draft_index=step).lim_request_state.cpu().tolist() == [-2]
        assert populate(builder, cm, draft_index=step).lim_request_state.cpu().tolist() == [-1]
    states.remove_request("request")
    prepare()
    for builder, step in ((target, None), (draft, 0)):
        assert populate(builder, cm, draft_index=step).lim_request_state.cpu().tolist() == [-2]


def test_builder_histories_are_independent():
    target_builder = make_builder()
    draft_builder = make_builder()
    cm = common([4], [10371], pools=(1,), active=(True,))
    first = populate(target_builder, cm)
    draft = populate(draft_builder, cm, draft_index=0)
    assert first.lim_request_state.cpu().tolist() == [-2]
    assert draft.lim_request_state.cpu().tolist() == [-2]
    with patch(MODULE + ".split_decodes_and_prefills", return_value=(0, 1, 0, 4)):
        target_builder._populate_offload_metadata(SimpleNamespace(), common([4], [10371]))
    assert populate(target_builder, cm).lim_request_state.cpu().tolist() == [-2]
    assert populate(draft_builder, cm, draft_index=0).lim_request_state.cpu().tolist() == [-1]


def test_target_and_draft_history_are_separate_and_reuse_does_not_advance_it():
    builder = make_builder()
    target = populate(builder, common([4], [10371], pools=(1,), active=(True,)))
    draft = populate(builder, common([4], [10371], pools=(1,), active=(True,)), draft_index=0)
    assert target.lim_request_state.cpu().tolist() == [-2]
    assert draft.lim_request_state.cpu().tolist() == [-2]
    assert target.lim_request_state.data_ptr() != draft.lim_request_state.data_ptr()
    # Later Q1 steps cross a block boundary, but skip LIM entirely.
    populate(builder, common([1], [10380], pools=(1,), active=(True,)), draft_index=1, reuse_topk=True)
    populate(builder, common([1], [10381], pools=(1,), active=(True,)), draft_index=2, reuse_topk=True)
    assert builder.lim_last_prefix[1, 1].item() == 10240
    assert draft.lim_request_state.cpu().tolist() == [-2]
    next_draft = populate(builder, common([4], [10371], pools=(1,), active=(True,)), draft_index=0)
    assert next_draft.lim_request_state.cpu().tolist() == [-1]


def test_fallback_resets_only_the_affected_model_history():
    builder = make_builder()
    cm = common([4], [10371], pools=(1,), active=(True,))
    populate(builder, cm)
    populate(builder, cm, draft_index=0)
    cm.copy_sfa_draft_index = None
    with patch(MODULE + ".split_decodes_and_prefills", return_value=(0, 1, 0, 4)):
        builder._populate_offload_metadata(SimpleNamespace(), cm)
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-2]
    assert populate(builder, cm, draft_index=0).lim_request_state.cpu().tolist() == [-1]


def test_physical_mtp_layers_have_independent_history():
    builder = make_builder(num_mtp_layers=2)
    for step, expected in ((0, -2), (1, -2), (2, -1)):
        cm = common([1], [10371], pools=(1,), active=(True,))
        md = populate(builder, cm, draft_index=step, reuse_topk=False)
        assert md.lim_request_state.cpu().tolist() == [expected]


@pytest.mark.parametrize("draft_index", [None, 0, 1, 2], ids=["target", "draft0", "draft1", "draft2"])
def test_lim_consumes_shared_state_without_modifying_it(draft_index):
    builder = make_builder()
    cm = common([4, 8, 12], [10371, 500, 0], pools=(1, 0, 0), active=(True, True, False))
    populate(builder, cm, draft_index=draft_index)
    metadata = populate(builder, cm, draft_index=draft_index)
    assert metadata.lim_request_state.cpu().tolist() == [-1, -3, -3]
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl._copy_sfa_metadata = metadata
    impl.lim_slot_map = torch.empty((8, 16384), dtype=torch.int32, device="npu")
    for name, shape in (
        ("lim_topk_src", (12, 1, 2048)),
        ("lim_topk_dst", (12, 1, 2048)),
        ("lim_topk_misses", (12,)),
        ("lim_miss_src", (3, 32768)),
        ("lim_miss_dst", (3, 32768)),
        ("lim_misses", (3,)),
        ("copy_sfa_reuse_logical_lens", (3,)),
        ("copy_sfa_reuse_cache_tokens", (3,)),
    ):
        setattr(impl, name, torch.full(shape, -999, dtype=torch.int32, device="npu"))
    impl.lim_reuse_request_count = 0
    impl.lim_key_scale = None
    # Group bookkeeping normally filled by the model runner after loading
    # (empty group + inline mode: no side-stream launch).
    impl._lim_share_members = []
    impl.use_side_stream_onboard = False
    indexer = SimpleNamespace(
        enable_sparse_li_c8=False,
        k_cache=SimpleNamespace(kv_cache=[torch.empty((1, 128, 1, 128), dtype=torch.bfloat16, device="npu")]),
    )
    query = torch.empty((12, 32, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.empty((12, 32), dtype=torch.bfloat16, device="npu")
    with patch(MODULE + ".torch.ops._C_ascend.npu_fused_lightning_indexer_manage", create=True) as lim:
        impl._lim_select(query, weights, indexer, SimpleNamespace(block_table=cm.block_table_tensor))
        assert lim.call_args.args[10].data_ptr() == metadata.lim_request_state.data_ptr()
        assert metadata.lim_request_state.cpu().tolist() == [-1, -3, -3]
    bank = 0 if draft_index is None else 1
    assert builder.lim_last_cache[bank, 1].item() == 8192
    if draft_index == 0:
        assert impl.lim_reuse_request_count == 3
        assert impl.copy_sfa_reuse_logical_lens.cpu().tolist() == [8323, 500, 0]
        assert impl.copy_sfa_reuse_cache_tokens.cpu().tolist() == [8192, 0, 2048]
    else:
        assert impl.lim_reuse_request_count == 0
        assert impl.copy_sfa_reuse_logical_lens.cpu().tolist() == [-999] * 3
        assert impl.copy_sfa_reuse_cache_tokens.cpu().tolist() == [-999] * 3


def test_reuse_extent_is_prepared_once_per_draft_round():
    builder = make_builder()
    storage = builder.copy_sfa_vectors["reuse_logical_lens"]
    storage.fill_(-999)
    cm = common([4, 8, 12], [500, 10371, 0], pools=(1, 0, 0), active=(True, True, False))
    target = populate(builder, cm)
    assert target.copy_sfa_reuse_logical_lens is None
    assert (storage == -999).all().item()

    first = populate(builder, cm, draft_index=0)
    assert first.copy_sfa_reuse_logical_lens.cpu().tolist() == [500, 8323, 0]
    address = first.copy_sfa_reuse_logical_lens.data_ptr()
    saved = storage.clone()
    for step in (1, 2):
        later = populate(
            builder,
            common([1, 2, 3], [500 + step, 10371 + step, 0], pools=(1, 0, 0), active=(True, True, False)),
            draft_index=step,
            reuse_topk=True,
        )
        assert later.copy_sfa_reuse_logical_lens is None
        torch.testing.assert_close(storage, saved)

    # A new round refreshes step 0 in place, including changed activity.
    next_cm = common([4, 8, 12], [504, 10375, 0], pools=(1, 0, 0), active=(True, True, False))
    assert populate(builder, next_cm).copy_sfa_reuse_logical_lens is None
    torch.testing.assert_close(storage, saved)
    next_cm.req_topk_buffer_active[1] = False
    next_first = populate(builder, next_cm, draft_index=0)
    assert next_first.copy_sfa_reuse_logical_lens.data_ptr() == address
    assert next_first.copy_sfa_reuse_logical_lens.cpu().tolist() == [504, 0, 0]
    assert (storage[0] == -999).all().item()
    assert (storage[2:] == -999).all().item()


def test_short_row_dense_geometry_in_mixed_batch():
    builder = make_builder()
    # Row 0: short (aligned prefix 4992 < hot 8192), row 1: long.
    cm = common([4, 8], [5000, 10371])
    metadata = populate(builder, cm)
    assert metadata.copy_sfa_prefix_lens.cpu().tolist() == [4992, 10240]
    # Short rows run copy-SFA's dense mode (C == 0) and see the whole
    # sequence; long rows keep the full hot budget.
    assert metadata.copy_sfa_cache_tokens.cpu().tolist() == [0, 8192]
    assert metadata.copy_sfa_logical_lens.cpu().tolist() == [5000, 8323]
    assert metadata.copy_sfa_reuse_logical_lens is None
    # Short row: identity block table for every stride block, zero tail, and
    # front-to-back device slots (token p -> row slot p).
    stride_blocks = 8192 // 128 + 2
    assert metadata.copy_sfa_hbm_block_table[0].cpu().tolist() == [1 * stride_blocks + b for b in range(stride_blocks)]
    assert metadata.copy_sfa_tail_lengths[0].cpu().tolist() == [0, 0]
    assert metadata.copy_sfa_device_slots[:4].cpu().tolist() == [1 * (8192 + 256) + 4996 + p for p in range(4)]
    # Long row keeps the ring-tail geometry.
    long_ring = metadata.copy_sfa_hbm_block_table[1, 64:66].cpu().tolist()
    assert long_ring == [
        stride_blocks - 2 + (10240 // 128 + 64 - 64) % 2,
        stride_blocks - 2 + (10240 // 128 + 65 - 64) % 2,
    ]
    assert metadata.copy_sfa_tail_lengths[1].cpu().tolist() == [127, 0]
    assert metadata.copy_sfa_device_slots[4:].cpu().tolist() == [8192 + (10367 + p) % 256 for p in range(4)]


def test_short_lifecycle_minus3_minus2_minus1():
    builder = make_builder()
    # Short rows always run -3 (dense, C == 0): the row content is provided
    # by the PD dense D2D / the eager full-row fill, not by a -2 rebuild.
    cm = common([4], [5000], pools=(1,), active=(True,))
    for _ in range(3):
        assert populate(builder, cm).lim_request_state.cpu().tolist() == [-3]
    # Growth past the hot budget: the cache flip (0 -> hot) forces the -2
    # offload init, then -1 steady state.
    cm.seq_lens[0] = 8196
    cm.req_topk_buffer_stable_prefixes[0] = 8192
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-2]
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-1]
    # Rollback below the budget: directly back to -3; the runner separately
    # refills the row because the sparse layout is unreadable in dense mode.
    cm.seq_lens[0] = 5000
    cm.req_topk_buffer_stable_prefixes[0] = 4992
    assert populate(builder, cm).lim_request_state.cpu().tolist() == [-3]


def test_tiny_row_stays_minus3_without_legal_init():
    builder = make_builder()
    # L < 2048 has no legal -2 (operator contract), so the row must stay -3;
    # in PD the read thread has already populated the dense content.
    cm = common([4], [500], pools=(1,), active=(True,))
    for _ in range(3):
        assert populate(builder, cm).lim_request_state.cpu().tolist() == [-3]


@pytest.mark.parametrize("draft_index", [None, 0], ids=["target", "draft0"])
def test_inactive_capture_becomes_active_on_graph_replay(draft_index):
    builder = make_builder()
    cm = common([4, 8], [0, 0], pools=(0, 0), active=(False, False))
    metadata = populate(builder, cm, draft_index=draft_index)
    # Private pools 4 and 5; positive cache budgets avoid copy-SFA's cold-fill predicate.
    assert metadata.copy_sfa_pool_entries.cpu().tolist() == [4, 5]
    assert metadata.copy_sfa_cache_tokens.cpu().tolist() == [2048, 2048]
    assert metadata.copy_sfa_logical_lens.cpu().tolist() == [0, 0]
    if draft_index == 0:
        assert metadata.copy_sfa_reuse_logical_lens.cpu().tolist() == [0, 0]
    else:
        assert metadata.copy_sfa_reuse_logical_lens is None
    assert metadata.copy_sfa_tail_lengths.count_nonzero().item() == 0
    assert metadata.copy_sfa_device_slots.min().item() >= 4 * (8192 + 256)
    # Model capture only consumes the persistent state address. Metadata
    # preparation updates its contents before every replay, including padding.
    observed = torch.empty((3, 2), dtype=torch.int32, device="npu")
    observed_slots = torch.empty_like(metadata.slot_mapping)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        observed[0].copy_(metadata.lim_request_state)
        observed[1].copy_(metadata.copy_sfa_logical_lens)
        if metadata.copy_sfa_reuse_logical_lens is not None:
            observed[2].copy_(metadata.copy_sfa_reuse_logical_lens)
        else:
            observed[2].zero_()
        observed_slots.copy_(metadata.slot_mapping)
    graph.replay()
    assert observed.cpu().tolist() == [[-3, -3], [0, 0], [0, 0]]
    assert observed_slots.cpu().tolist() == [-1] * 8
    cm.seq_lens.copy_(torch.tensor([10371, 0], dtype=torch.int32, device="npu"))
    cm.req_topk_buffer_stable_prefixes.copy_(torch.tensor([10240, 0], dtype=torch.int32, device="npu"))
    cm.req_topk_buffer_active[0] = True
    cm.req_topk_buffer_slots[0] = 1
    # Real scheduling regenerates mappings before metadata preparation.
    cm.slot_mapping.copy_(torch.arange(16, dtype=torch.int64, device="npu") + 256)
    populate(builder, cm, draft_index=draft_index)
    graph.replay()
    reuse = [8323, 0] if draft_index == 0 else [0, 0]
    assert observed.cpu().tolist() == [[-2, -3], [8323, 0], reuse]
    assert observed_slots.cpu().tolist() == [256, 257, 258, 259, -1, -1, -1, -1]
    populate(builder, cm, draft_index=draft_index)
    graph.replay()
    assert observed.cpu().tolist() == [[-1, -3], [8323, 0], reuse]
    cm.req_topk_buffer_active.fill_(False)
    populate(builder, cm, draft_index=draft_index)
    graph.replay()
    assert observed.cpu().tolist() == [[-3, -3], [0, 0], [0, 0]]
    assert observed_slots.cpu().tolist() == [-1] * 8
    bank = 0 if draft_index is None else 1
    assert builder.lim_last_cache[bank, 1].item() == 8192


def test_eager_sp_padding_uses_private_tail_and_exact_query_count():
    builder = make_builder()
    cm = common([4, 5], [10371, 8321])
    cm.num_input_tokens = 8  # padded for TP8, only five actual query rows
    metadata = populate(builder, cm)
    assert metadata.num_decode_tokens == 5
    assert metadata.slot_mapping.cpu().tolist() == [128, 129, 130, 131, 132, -1, -1, -1]
    private_start = builder.copy_sfa_pool_capacity * (8192 + 256)
    assert metadata.copy_sfa_device_slots[5:].min().item() >= private_start
    assert metadata.copy_sfa_device_slots[:5].max().item() < private_start


def test_main_and_indexer_slots_preserve_independent_layouts():
    builder = make_builder()
    # An inactive row between two real rows plus SP padding: validity must
    # follow request ownership, not a contiguous real-token prefix.
    cm = common([2, 4, 5], [10371, 0, 500], pools=(1, 0, 0), active=(True, False, True))
    cm.num_input_tokens = 8
    index_slots = torch.arange(8, dtype=torch.int64, device="npu") + 1024
    index_address = index_slots.data_ptr()
    index_builder = AscendSFAIndexerMetadataBuilder.__new__(AscendSFAIndexerMetadataBuilder)
    index_builder._slot_capacity = 16
    index_builder._lim_token_masks = {}
    metadata = populate(builder, cm)
    with patch(
        "vllm_ascend.attention.indexer.get_ascend_config",
        return_value=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(use_fused_copy_sfa=True)),
    ):
        index_builder._mask_lim_slot_mapping(cm, index_slots, "test")
    assert metadata.slot_mapping.cpu().tolist() == [128, 129, -1, -1, 132, -1, -1, -1]
    assert index_slots.cpu().tolist() == [1024, 1025, -1, -1, 1028, -1, -1, -1]
    assert index_slots.data_ptr() == index_address
    assert metadata.copy_sfa_logical_lens.cpu().tolist() == [8195, 0, 500]
    assert metadata.copy_sfa_reuse_logical_lens is None
    assert metadata.copy_sfa_tail_lengths[1].count_nonzero().item() == 0

    # Without fused_copy_sfa request ownership the normal indexer is unchanged.
    cm.req_topk_buffer_active = None
    index_slots.fill_(7)
    with patch(
        "vllm_ascend.attention.indexer.get_ascend_config",
        return_value=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(use_fused_copy_sfa=True)),
    ):
        index_builder._mask_lim_slot_mapping(cm, index_slots, "test")
    assert index_slots.cpu().tolist() == [7] * 8


def test_pool_ownership_survives_compaction_and_dummy_run():
    import numpy as np

    slots: np.ndarray = np.zeros(4, dtype=np.int32)
    active: np.ndarray = np.zeros(4, dtype=np.bool_)
    states = CopySfaRequestStates()

    def prepare(req_ids, *, dummy=False):
        restore_tails, dense_fills, invalidated = states.prepare(
            req_ids=req_ids,
            live_req_ids=req_ids,
            slots=slots,
            active=active,
            prebound_slots={},
            computed_tokens=None,
            padded_reqs=3,
            block_size=128,
            hot_tokens=8192,
            dummy=dummy,
            lim_cache_histories=(),
        )
        assert restore_tails is False
        assert dense_fills == {}
        return invalidated

    assert prepare(["a", "b"]) == (0, 1)
    assert slots[:3].tolist() == [0, 1, 6]
    assert active[:3].tolist() == [True, True, False]
    # Removing a compacts b; new c may reuse a's slot, with explicit invalidation.
    assert prepare(["b", "c"]) == (0,)
    assert slots[:3].tolist() == [1, 0, 6]
    assert active[:3].tolist() == [True, True, False]
    prepare(["b", "c"], dummy=True)
    assert slots[:3].tolist() == [4, 5, 6]
    assert active[:3].tolist() == [False, False, False]
    prepare(["b", "c"])
    assert active[:3].tolist() == [True, True, False]
    # The draft-only dummy path needs no ownership maps or model runner.
    prepare_copy_sfa_dummy_slots(slots, active, 3)
    assert slots[:3].tolist() == [4, 5, 6]
    assert active[:3].tolist() == [False, False, False]
    prepare(["b", "c"])
    assert slots[:2].tolist() == [1, 0]
    assert active[:2].tolist() == [True, True]


def test_draft_metadata_remains_valid_until_its_step_executes():
    builder = make_builder()
    first = populate(builder, common([4, 8], [10371, 8324]), draft_index=0)
    saved = {
        name: value.clone()
        for name, value in vars(first).items()
        if name.startswith(("copy_sfa_", "lim_")) and isinstance(value, torch.Tensor)
    }
    # The proposer builds both subsequent Q1 steps before executing the Q4
    # first step. Neither query prefixes nor tail/copy geometry may alias.
    second = populate(builder, common([1, 2], [10372, 8325]), draft_index=1)
    third = populate(builder, common([1, 2], [10373, 8326]), draft_index=2)
    torch.npu.synchronize()
    for name, expected in saved.items():
        torch.testing.assert_close(getattr(first, name), expected)
        if name == "copy_sfa_reuse_logical_lens":
            assert second.copy_sfa_reuse_logical_lens is None
            assert third.copy_sfa_reuse_logical_lens is None
            continue
        addresses = {getattr(md, name).data_ptr() for md in (first, second, third)}
        assert len(addresses) == 3, name
    assert first.copy_sfa_query_ends.cpu().tolist() == [4, 8]
    assert second.copy_sfa_seq_lens.cpu().tolist() == [10372, 8325]
    assert third.copy_sfa_seq_lens.cpu().tolist() == [10373, 8326]

    # A captured consumer must continue reading its own stable step address.
    observed = torch.empty_like(first.copy_sfa_query_ends)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        observed.copy_(first.copy_sfa_query_ends)
    for ends, lengths in (([4, 5], [10374, 8327]), ([4, 8], [10375, 8328])):
        populate(builder, common(ends, lengths), draft_index=0)
        populate(builder, common([1, 2], [10376, 8329]), draft_index=1)
        populate(builder, common([1, 2], [10377, 8330]), draft_index=2)
        graph.replay()
        assert observed.cpu().tolist() == ends


def test_normal_decode_skips_restore_descriptors_and_reuses_block_table():
    builder = make_builder()
    cm = common([4], [10371], pools=(1,), active=(True,))
    cm.copy_sfa_restore_tails = False
    md = populate(builder, cm)
    assert md.copy_sfa_copy_src_offsets is None
    assert md.copy_sfa_source_block_table.data_ptr() == cm.block_table_tensor.data_ptr()
    assert md.copy_sfa_logical_lens.cpu().tolist() == [8323]
    cm.copy_sfa_restore_tails = True
    restored = populate(builder, cm)
    assert restored.copy_sfa_copy_src_offsets is not None
    assert restored.copy_sfa_tail_lengths.cpu().tolist() == [[127, 0]]
    cm.copy_sfa_restore_tails = False
    assert populate(builder, cm).copy_sfa_copy_src_offsets is None


def test_host_buffers_are_persistent_and_device_lengths_are_authoritative():
    builder = make_builder()
    cm = common([4], [10371], pools=(1,), active=(True,))
    md = populate(builder, cm)
    addresses = {
        name: (buffers[0].cpu.data_ptr(), buffers[0].gpu.data_ptr()) for name, buffers in builder.copy_sfa_host.items()
    }
    cm.seq_lens_cpu.fill_(1)
    cm._seq_lens_cpu.fill_(1048576)
    cm.seq_lens.fill_(10368)
    changed = populate(builder, cm)
    assert changed.copy_sfa_seq_lens.cpu().tolist() == [10368]
    assert changed.copy_sfa_prefix_lens.cpu().tolist() == [10240]
    assert changed.copy_sfa_logical_lens.cpu().tolist() == [8320]
    assert changed.copy_sfa_device_slots.cpu().tolist() == [8448 + 8192 + p % 256 for p in range(10364, 10368)]
    assert changed.copy_sfa_query_ends.data_ptr() == md.copy_sfa_query_ends.data_ptr()
    assert addresses == {
        name: (buffers[0].cpu.data_ptr(), buffers[0].gpu.data_ptr()) for name, buffers in builder.copy_sfa_host.items()
    }


def test_copy_sfa_host_inputs_never_fall_back_to_device_to_host_copy():
    builder = make_builder()
    cm = common([4], [10371], pools=(1,), active=(True,))
    cm.req_topk_buffer_slots = cm.req_topk_buffer_slots.to("npu")
    with pytest.raises(RuntimeError, match="must be CPU tensors"):
        populate(builder, cm)


if __name__ == "__main__":
    unittest.main()
