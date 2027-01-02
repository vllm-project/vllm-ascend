# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import Mock, patch

import torch

from vllm_ascend.distributed.eplb import copy_rows
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.ops.triton.copy_rows import BYTES_PER_UINT64, partition_u64_chunks
from vllm_ascend.quantization.nz import fp4_packed_nz


class PartitionU64ChunksTest(unittest.TestCase):
    def test_chunks_cover_each_row_including_the_tail(self):
        size = 4 * 1024 * 1024 + 8
        src, dst = [0x10000, 0x1000000], [0x2000000, 0x3000000]
        chunks = partition_u64_chunks(src, dst, [size, size], num_vectorcores=16)
        covered = 0
        for s, d, elems in zip(*chunks, strict=True):
            row, offset = divmod(covered, size)
            self.assertEqual((s, d), (src[row] + offset, dst[row] + offset))
            length = elems * BYTES_PER_UINT64
            self.assertLessEqual(offset + length, size)
            covered += length
        self.assertEqual(covered, 2 * size)


class NpuCopyRowsTest(unittest.TestCase):
    def setUp(self):
        def mock_op(name, module=copy_rows):
            patcher = patch.object(module, name)
            self.addCleanup(patcher.stop)
            return patcher.start()

        self.can_launch = mock_op("can_launch_triton_copy_rows")
        self.can_launch.return_value = True
        self.launch = mock_op("launch_triton_copy_rows")
        self.sdma = mock_op("_C_ascend", torch.ops).swap_blocks_batch
        self.src = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        self.dst = torch.zeros_like(self.src)

    def test_unregistered_fp4_falls_back_and_scales_stay_batched(self):
        def views(values):
            weights = EplbExpertTensorList((row.clone() for row in values), fp4_packed_nz())
            scales = EplbExpertTensorList(row.clone() for row in values)
            return weights, scales

        weights, scales = views(self.dst.byte())
        src_weights, src_scales = views(self.src.byte())
        targets, sources = [0, 2, 3], [0, 2, 0]
        copy_rows.npu_copy_rows([weights, scales], targets, [src_weights, src_scales], sources)

        for i, j in zip(targets, sources):
            self.assertTrue(torch.equal(weights[i], src_weights[j]))
        self.launch.assert_called_once_with(
            [src_scales[i].data_ptr() for i in sources],
            [scales[i].data_ptr() for i in targets],
            [8] * 3,
            self.dst.device,
        )
        self.sdma.assert_not_called()

    def test_self_copy_only_warms_up_triton(self):
        views = [EplbExpertTensorList(self.src, fp4_packed_nz()), self.dst]
        ptr = self.dst.data_ptr()
        fallback = Mock()
        copy_rows.npu_copy_rows(views, [0], views, [0], fallback=fallback)
        fallback.assert_not_called()
        copy_rows.npu_copy_rows(views, [0, 1], views, [0, 1], backend="sdma")
        self.launch.assert_called_once_with([ptr], [ptr], [BYTES_PER_UINT64], self.dst.device)
        self.sdma.assert_not_called()

    def test_registered_fp4_shares_source_and_rejects_replaced_views(self):
        def views():
            return [
                EplbExpertTensorList((torch.zeros(16, dtype=torch.uint8) for _ in range(3)), fp4_packed_nz()),
                EplbExpertTensorList(torch.zeros(8, dtype=torch.uint8) for _ in range(3)),
            ]

        src, dst, other = views(), views(), views()
        with patch.object(copy_rows, "is_npu_view", return_value=True):
            layout = copy_rows.ExpertBufferLayout(src)
            self.assertIs(layout.bind(src), src)
            buffer = layout.bind(dst)
            second = layout.bind(other)

        self.assertIs(buffer._src, second._src)
        self.assertIs(buffer._sizes, second._sizes)

        with (
            patch.object(torch.npu, "current_device", return_value=src[0][0].device.index),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
            patch.object(copy_rows, "PIN_MEMORY", False),
            patch.object(copy_rows, "launch_packed_copy_rows") as launch,
        ):
            with patch.object(torch.Tensor, "data_ptr", side_effect=AssertionError("unexpected address lookup")):
                copy_rows.npu_copy_rows(dst, [2, 0], buffer, [1, 1])
            launch.assert_called_once()
            table, _ = launch.call_args.args
            self.assertEqual(table[0].tolist(), [[v[1].data_ptr() for v in src]] * 2)
            self.assertEqual(table[1].tolist(), [[v[i].data_ptr() for v in dst] for i in (2, 0)])
            self.assertEqual(table[2].tolist(), [[2, 1]] * 2)

            copy_rows.npu_copy_rows(other, [2], second, [1])
            self.assertEqual(launch.call_args.args[0][1, 0].tolist(), [v[2].data_ptr() for v in other])

            with self.assertRaises(TypeError):
                dst[0][2] = other[0][2]
            dst[0] = other[0]
            dst[0][2].fill_(1)
            copy_rows.npu_copy_rows(dst, [2], buffer, [1])
            self.assertTrue(torch.equal(dst[0][2], src[0][1]))
            self.assertEqual(launch.call_count, 2)
            self.launch.assert_not_called()

    def test_unaligned_rows_use_cpu_sdma_tables(self):
        src = torch.ones(3, 5, dtype=torch.uint8)
        dst = torch.zeros_like(src)
        with torch.device("meta"):
            copy_rows.npu_copy_rows([dst], [0, 2], [src], [1, 0])
        src_ptrs, dst_ptrs, sizes, direction = self.sdma.call_args.args
        for table in (src_ptrs, dst_ptrs, sizes):
            self.assertEqual((table.device.type, table.dtype), ("cpu", torch.int64))
        self.assertEqual(sizes.tolist(), [5, 5])
        self.assertEqual(direction, copy_rows._DIRECTION_D2D)
        self.launch.assert_not_called()

    def test_missing_sdma_preserves_row_mapping(self):
        self.can_launch.return_value = False
        with patch.object(torch, "ops", object()), patch.object(copy_rows, "importlib"):
            copy_rows.npu_copy_rows([self.dst], [0, 2], [self.src], [2, 1])
        self.assertTrue(torch.equal(self.dst[[0, 2]], self.src[[2, 1]]))
        self.assertEqual(self.dst[1].count_nonzero(), 0)

    def test_unsafe_layouts_use_format_aware_copy(self):
        for case, dst, src in (
            ("row gap", self.dst[:, :4], self.src[:, :4]),
            ("dtype mismatch", self.dst, self.src.double()),
        ):
            with self.subTest(case=case):
                self.dst.zero_()
                copy_rows.npu_copy_rows([dst], [0], [src], [1])
                self.assertTrue(torch.equal(dst[0], src[1]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()

    def test_metadata_errors_skip_warmup_and_fall_back_to_copy(self):
        src = [EplbExpertTensorList([torch.arange(8, dtype=torch.uint8)])]
        dst = [EplbExpertTensorList([torch.zeros_like(src[0][0])])]
        for size, fmt in ((RuntimeError, None), (None, TypeError)):
            with (
                self.subTest(size=size, fmt=fmt),
                patch.object(torch.Tensor, "device", Mock(type="npu")),
                patch.object(copy_rows.torch_npu, "get_storage_size", return_value=8, side_effect=size, create=True),
                patch.object(copy_rows.torch_npu, "get_npu_format", side_effect=fmt, create=True),
            ):
                dst[0][0].zero_()
                buffer = copy_rows.ExpertBufferLayout(src).bind(dst)
                self.assertIs(buffer, src)
                copy_rows.npu_copy_rows(dst, [0], dst, [0])
                copy_rows.npu_copy_rows(dst, [0], buffer, [0])
                self.assertTrue(torch.equal(dst[0][0], src[0][0]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()

    def test_address_hazards_preserve_serial_order(self):
        for case, targets, sources, expected in (
            ("write after read", [0, 1], [1, 2], [1, 2]),
            ("read after write", [1, 0], [2, 1], [2, 2]),
            ("write after write", [0, 0], [1, 2], [2, 1]),
        ):
            with self.subTest(case=case):
                weights = self.src.clone()
                copy_rows.npu_copy_rows([weights], targets, [weights], sources)
                self.assertTrue(torch.equal(weights[:2], self.src[expected]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()
