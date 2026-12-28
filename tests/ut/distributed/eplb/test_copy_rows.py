# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.eplb import copy_rows
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.ops.triton.copy_rows import (
    _BLOCK_BYTES,
    _MAX_CHUNKS,
    BYTES_PER_UINT64,
    partition_u64_chunks,
)


class _ParameterizedCastView(list):
    """Per-expert view requiring a parameterized NZ cast to rebuild."""

    nz_cast_spec = object()


def _stacked_views(num_views: int, num_rows: int, cols: int = 8) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    dst = [torch.zeros(num_rows, cols, dtype=torch.float32) for _ in range(num_views)]
    src = [torch.arange(num_rows * cols, dtype=torch.float32).reshape(num_rows, cols) + 1 for _ in range(num_views)]
    return dst, src


class PartitionU64ChunksTest(unittest.TestCase):
    def test_empty_and_zero_byte_inputs(self):
        self.assertEqual(partition_u64_chunks([], [], [], 48), ([], [], []))
        self.assertEqual(partition_u64_chunks([64], [128], [0], 48), ([], [], []))

    def test_small_tasks_stay_single_chunk(self):
        srcs = [1024, 4096]
        dsts = [8192, 16384]
        sizes = [64, 128]
        chunk_srcs, chunk_dsts, chunk_elems = partition_u64_chunks(srcs, dsts, sizes, num_vectorcores=48)
        self.assertEqual(chunk_srcs, srcs)
        self.assertEqual(chunk_dsts, dsts)
        self.assertEqual(chunk_elems, [8, 16])

    def test_large_tasks_split_across_vector_cores_on_block_boundaries(self):
        row_bytes = 4 * 1024 * 1024  # 4 MiB per row
        srcs = [0x10000, 0x1000000]
        dsts = [0x2000000, 0x3000000]
        sizes = [row_bytes, row_bytes]
        chunk_srcs, chunk_dsts, chunk_elems = partition_u64_chunks(srcs, dsts, sizes, num_vectorcores=16)

        self.assertGreaterEqual(len(chunk_srcs), 16)
        self.assertLessEqual(len(chunk_srcs), _MAX_CHUNKS)
        self.assertEqual(sum(e * BYTES_PER_UINT64 for e in chunk_elems), 2 * row_bytes)

        # Verify every byte of both source intervals is covered contiguously.
        covered_task0 = [(s, s + e * BYTES_PER_UINT64) for s, e in zip(chunk_srcs, chunk_elems) if s < 0x1000000]
        self.assertEqual(covered_task0[0][0], srcs[0])
        self.assertEqual(covered_task0[-1][1], srcs[0] + row_bytes)
        for prev, nxt in zip(covered_task0, covered_task0[1:]):
            self.assertEqual(prev[1], nxt[0])
            self.assertEqual((prev[1] - prev[0]) % _BLOCK_BYTES, 0)

    def test_max_chunks_task_count_skips_splitting(self):
        n = _MAX_CHUNKS + 4
        srcs = [i * 1024 for i in range(n)]
        dsts = [(n + i) * 1024 for i in range(n)]
        sizes = [1024] * n
        chunk_srcs, chunk_dsts, chunk_elems = partition_u64_chunks(srcs, dsts, sizes, num_vectorcores=48)
        self.assertEqual(len(chunk_srcs), n)
        self.assertEqual(chunk_dsts, dsts)
        self.assertEqual(chunk_elems, [128] * n)


class NpuCopyRowsTest(unittest.TestCase):
    def setUp(self):
        self.triton_mock = MagicMock(name="launch_triton_copy_rows")
        self.sdma_mock = MagicMock(name="swap_blocks_batch")
        self.fallback_mock = MagicMock(name="fallback_copy_rows")

        patchers = [
            patch.object(copy_rows, "can_launch_triton_copy_rows", return_value=True),
            patch.object(copy_rows, "launch_triton_copy_rows", self.triton_mock),
            patch.object(copy_rows, "_batch_memcpy_op", side_effect=lambda: self.sdma_mock),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_triton_fast_path_batches_all_views_and_rows_in_one_launch(self):
        dst, src = _stacked_views(2, 4, cols=8)

        copy_rows.npu_copy_rows(dst, [0, 3], src, [1, 1], fallback=self.fallback_mock)

        self.triton_mock.assert_called_once()
        self.sdma_mock.assert_not_called()
        self.fallback_mock.assert_not_called()
        src_ptrs, dst_ptrs, nbytes, device = self.triton_mock.call_args.args
        self.assertEqual(
            src_ptrs,
            [src[0][1].data_ptr(), src[0][1].data_ptr(), src[1][1].data_ptr(), src[1][1].data_ptr()],
        )
        self.assertEqual(
            dst_ptrs,
            [dst[0][0].data_ptr(), dst[0][3].data_ptr(), dst[1][0].data_ptr(), dst[1][3].data_ptr()],
        )
        self.assertEqual(nbytes, [32, 32, 32, 32])
        self.assertEqual(device, dst[0].device)

    def test_expert_tensor_list_qualifies_for_triton_batch_copy(self):
        dst = [EplbExpertTensorList([torch.zeros(8, dtype=torch.float32) for _ in range(3)])]
        src = [EplbExpertTensorList([torch.ones(8, dtype=torch.float32) for _ in range(3)])]

        copy_rows.npu_copy_rows(dst, [0, 2], src, [2, 1], fallback=self.fallback_mock)

        self.triton_mock.assert_called_once()
        self.fallback_mock.assert_not_called()
        src_ptrs, dst_ptrs, nbytes, _ = self.triton_mock.call_args.args
        self.assertEqual(src_ptrs, [src[0][2].data_ptr(), src[0][1].data_ptr()])
        self.assertEqual(dst_ptrs, [dst[0][0].data_ptr(), dst[0][2].data_ptr()])
        self.assertEqual(nbytes, [32, 32])

    def test_add_model_self_copy_issues_single_u64_triton_warmup(self):
        dst, _ = _stacked_views(2, 4, cols=16)

        copy_rows.npu_copy_rows(dst, [0], dst, [0], fallback=self.fallback_mock)

        self.triton_mock.assert_called_once()
        src_ptrs, dst_ptrs, nbytes, _ = self.triton_mock.call_args.args
        self.assertEqual(src_ptrs, [dst[0][0].data_ptr()])
        self.assertEqual(dst_ptrs, [dst[0][0].data_ptr()])
        self.assertEqual(nbytes, [BYTES_PER_UINT64])
        self.sdma_mock.assert_not_called()
        self.fallback_mock.assert_not_called()

    def test_sdma_backend_uses_cpu_tables_under_default_device_and_skips_self_copy(self):
        dst, src = _stacked_views(2, 3, cols=8)

        with torch.device("meta"):
            copy_rows.npu_copy_rows(dst, [0, 2], src, [1, 2], backend="sdma", fallback=self.fallback_mock)

        self.triton_mock.assert_not_called()
        self.sdma_mock.assert_called_once()
        for table in self.sdma_mock.call_args.args[:3]:
            self.assertEqual(table.device.type, "cpu")
            self.assertEqual(table.dtype, torch.int64)
        self.assertEqual(self.sdma_mock.call_args.args[3], copy_rows._DIRECTION_D2D)

        self.sdma_mock.reset_mock()
        copy_rows.npu_copy_rows(dst, [0, 1], dst, [0, 1], backend="sdma", fallback=self.fallback_mock)
        self.sdma_mock.assert_not_called()

    def test_per_view_partial_fallback_keeps_healthy_views_on_fast_path(self):
        good_dst = torch.zeros(3, 8, dtype=torch.float32)
        good_src = torch.ones(3, 8, dtype=torch.float32)
        transposed_dst = torch.zeros(3, 4, 8, dtype=torch.float32).transpose(1, 2)
        transposed_src = torch.ones(3, 4, 8, dtype=torch.float32).transpose(1, 2)

        copy_rows.npu_copy_rows(
            [good_dst, transposed_dst],
            [0, 2],
            [good_src, transposed_src],
            [1, 0],
            fallback=self.fallback_mock,
        )

        self.triton_mock.assert_called_once()
        src_ptrs, dst_ptrs, _, _ = self.triton_mock.call_args.args
        self.assertEqual(src_ptrs, [good_src[1].data_ptr(), good_src[0].data_ptr()])
        self.assertEqual(dst_ptrs, [good_dst[0].data_ptr(), good_dst[2].data_ptr()])

        self.fallback_mock.assert_called_once_with([transposed_dst], [0, 2], [transposed_src], [1, 0])

    def test_invalid_layouts_fall_back_to_format_aware_copy(self):
        gap_dst = torch.zeros(2, 8, dtype=torch.float32)[:, :4]
        gap_src = torch.ones(2, 8, dtype=torch.float32)[:, :4]
        param_dst = _ParameterizedCastView([torch.zeros(8, dtype=torch.float32) for _ in range(2)])
        param_src = _ParameterizedCastView([torch.ones(8, dtype=torch.float32) for _ in range(2)])
        mismatch_dst = torch.zeros(2, 8, dtype=torch.float32)
        mismatch_src = torch.ones(2, 8, dtype=torch.float64)

        for dst_view, src_view in (
            (gap_dst, gap_src),
            (param_dst, param_src),
            (mismatch_dst, mismatch_src),
        ):
            self.triton_mock.reset_mock()
            self.fallback_mock.reset_mock()
            copy_rows.npu_copy_rows([dst_view], [0], [src_view], [1], fallback=self.fallback_mock)
            self.triton_mock.assert_not_called()
            self.fallback_mock.assert_called_once()

    def test_npu_format_mismatch_and_padded_storage_fall_back(self):
        dst, src = _stacked_views(1, 2, cols=8)

        with patch.object(copy_rows, "_view_npu_format", side_effect=[29, 2]):
            copy_rows.npu_copy_rows(dst, [0], src, [1], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.fallback_mock.assert_called_once()

        self.fallback_mock.reset_mock()
        with patch.object(copy_rows, "_storage_matches_logical", return_value=False):
            copy_rows.npu_copy_rows(dst, [0], src, [1], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.fallback_mock.assert_called_once()

    def test_war_and_waw_address_hazards_fall_back_to_serial(self):
        dst, src = _stacked_views(1, 4, cols=8)

        # WAR hazard: row 1 is both written and read in the same batch.
        copy_rows.npu_copy_rows(dst, [0, 1], dst, [1, 2], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.fallback_mock.assert_called_once()

        # WAW hazard: duplicate destination slot 0.
        self.fallback_mock.reset_mock()
        copy_rows.npu_copy_rows(dst, [0, 0], src, [1, 2], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.fallback_mock.assert_called_once()

    def test_unaligned_contiguous_view_routes_to_sdma_or_fallback(self):
        # 5 bytes per row is contiguous but not 8-byte aligned.
        dst = [torch.zeros(3, 5, dtype=torch.uint8)]
        src = [torch.ones(3, 5, dtype=torch.uint8)]

        copy_rows.npu_copy_rows(dst, [0, 2], src, [1, 0], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.sdma_mock.assert_called_once()
        self.fallback_mock.assert_not_called()

        # Without the C++ extension, the unaligned view falls back cleanly.
        self.sdma_mock.reset_mock()
        with patch.object(copy_rows, "_batch_memcpy_op", return_value=None):
            copy_rows.npu_copy_rows(dst, [0, 2], src, [1, 0], fallback=self.fallback_mock)
        self.fallback_mock.assert_called_once_with(dst, [0, 2], src, [1, 0])

    def test_missing_triton_and_extension_falls_back_to_serial(self):
        dst, src = _stacked_views(1, 3, cols=8)

        with (
            patch.object(copy_rows, "can_launch_triton_copy_rows", return_value=False),
            patch.object(copy_rows, "_batch_memcpy_op", return_value=None),
        ):
            copy_rows.npu_copy_rows(dst, [0, 2], src, [2, 1], fallback=self.fallback_mock)

        self.triton_mock.assert_not_called()
        self.sdma_mock.assert_not_called()
        self.fallback_mock.assert_called_once_with(dst, [0, 2], src, [2, 1])

    def test_empty_selection_is_a_noop(self):
        dst, src = _stacked_views(1, 2, cols=8)
        copy_rows.npu_copy_rows(dst, [], src, [], fallback=self.fallback_mock)
        copy_rows.npu_copy_rows([], [0], [], [0], fallback=self.fallback_mock)
        self.triton_mock.assert_not_called()
        self.sdma_mock.assert_not_called()
        self.fallback_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
