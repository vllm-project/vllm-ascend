# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.eplb import workspace_copy


class _ParameterizedCastView(list):
    """Per-expert view that needs a parameterized NZ cast to be rebuilt."""

    nz_cast_spec = object()


def _views(num_views: int, num_rows: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    dst = [torch.zeros(num_rows, 8) for _ in range(num_views)]
    src = [torch.ones(num_rows, 8) for _ in range(num_views)]
    return dst, src


class CopyRowsSwapBlocksTest(unittest.TestCase):
    def setUp(self):
        self.op = MagicMock(name="swap_blocks_batch")
        patcher = patch.object(workspace_copy, "_batch_memcpy_op", side_effect=lambda: self.op)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _copy(self, dst, src, dst_rows, src_rows) -> bool:
        return workspace_copy.copy_rows_swap_blocks(dst, dst_rows, src, src_rows)

    def test_one_call_covers_every_view_and_row(self):
        dst, src = _views(2, 3)

        self.assertTrue(self._copy(dst, src, [0, 2], [1, 2]))

        self.op.assert_called_once()
        src_ptrs, dst_ptrs, sizes, direction = self.op.call_args.args
        self.assertEqual(direction, workspace_copy._D2D)
        # Two views times two rows, in (view, row) order.
        self.assertEqual(
            dst_ptrs.tolist(),
            [
                dst[0][0].data_ptr(),
                dst[0][2].data_ptr(),
                dst[1][0].data_ptr(),
                dst[1][2].data_ptr(),
            ],
        )
        self.assertEqual(
            src_ptrs.tolist(),
            [
                src[0][1].data_ptr(),
                src[0][2].data_ptr(),
                src[1][1].data_ptr(),
                src[1][2].data_ptr(),
            ],
        )
        # Each row is eight float32.
        self.assertEqual(sizes.tolist(), [32, 32, 32, 32])

    def test_metadata_tensors_stay_on_cpu_under_a_default_device(self):
        dst, src = _views(1, 2)

        # An ambient default device must not leak into the host-side tables.
        with torch.device("meta"):
            self.assertTrue(self._copy(dst, src, [0], [1]))

        for metadata in self.op.call_args.args[:3]:
            self.assertEqual(metadata.device.type, "cpu")

    def test_aliased_rows_are_skipped(self):
        dst, _ = _views(1, 3)

        self.assertTrue(self._copy(dst, dst, [0, 1], [0, 1]))

        self.op.assert_not_called()

    def test_empty_selection_touches_nothing(self):
        dst, src = _views(1, 2)

        self.assertTrue(self._copy(dst, src, [], []))

        self.op.assert_not_called()

    def test_non_contiguous_rows_fall_back(self):
        transposed = torch.zeros(2, 4, 8).transpose(1, 2)
        self.assertFalse(transposed[0].is_contiguous())

        self.assertFalse(self._copy([transposed], [transposed.clone()], [0], [0]))

        self.op.assert_not_called()

    def test_rows_with_a_gap_fall_back(self):
        # Rows are contiguous, but they do not sit nbytes apart: a raw block
        # copy would drag the gap bytes into the destination.
        padded = torch.zeros(2, 8)[:, :4]
        self.assertTrue(padded[0].is_contiguous())
        self.assertNotEqual(padded[1].data_ptr() - padded[0].data_ptr(), padded[0].nbytes)

        self.assertFalse(self._copy([padded], [padded.clone()], [0], [0]))

        self.op.assert_not_called()

    def test_mismatched_schema_falls_back(self):
        cases = (
            ([torch.zeros(2, 8)], [torch.ones(2, 9)], [1], [1]),
            ([torch.zeros(2, 8)], [torch.ones(2, 8, dtype=torch.float64)], [1], [1]),
        )
        for dst, src, dst_rows, src_rows in cases:
            with self.subTest(dst_shape=dst[0].shape, src_shape=src[0].shape, src_dtype=src[0].dtype):
                # Shape/dtype mismatch is rejected per row pair.
                self.assertFalse(self._copy(dst, src, dst_rows, src_rows))

        self.op.assert_not_called()

    def test_parameterized_nz_cast_falls_back(self):
        dst = [_ParameterizedCastView([torch.zeros(8), torch.zeros(8)])]
        src = [_ParameterizedCastView([torch.ones(8), torch.ones(8)])]

        self.assertFalse(self._copy(dst, src, [0], [0]))

        self.op.assert_not_called()

    def test_missing_extension_falls_back(self):
        dst, src = _views(1, 2)

        with patch.object(workspace_copy, "_batch_memcpy_op", return_value=None):
            self.assertFalse(self._copy(dst, src, [0], [0]))

        self.op.assert_not_called()

    def test_mismatched_npu_format_falls_back(self):
        # ND destination vs FRACTAL_NZ source: a raw byte copy would be wrong.
        dst, src = _views(1, 2)
        formats = {id(dst[0]): 2, id(src[0]): 29}

        with (
            patch.object(torch.Tensor, "device", MagicMock(type="npu")),
            patch.object(workspace_copy.torch_npu, "get_storage_size", side_effect=lambda t: t.numel(), create=True),
            patch.object(workspace_copy.torch_npu, "get_npu_format", side_effect=lambda t: formats[id(t)], create=True),
        ):
            self.assertFalse(self._copy(dst, src, [0], [0]))

        self.op.assert_not_called()


class PhysicallyPackedRowsTest(unittest.TestCase):
    """The packing probe decides whether a row may move as one raw block."""

    def test_plain_tensor_is_packed(self):
        self.assertTrue(workspace_copy._rows_are_physically_packed(torch.zeros(4, 8)))

    def test_single_row_is_trivially_packed(self):
        self.assertTrue(workspace_copy._rows_are_physically_packed(torch.zeros(1, 8)))

    def test_gapped_rows_are_not_packed(self):
        padded = torch.zeros(2, 8)[:, :4]
        self.assertFalse(workspace_copy._rows_are_physically_packed(padded))

    def test_per_expert_list_samples_its_first_element(self):
        # An EplbExpertTensorList allocates every expert separately, so the
        # probe samples one element instead of walking all of them.
        experts = [torch.zeros(4, 8) for _ in range(3)]
        self.assertTrue(workspace_copy._view_supports_raw_copy(experts))

        gapped = torch.zeros(2, 8)[:, :4]
        self.assertFalse(workspace_copy._view_supports_raw_copy([gapped]))

    def test_empty_list_is_accepted(self):
        self.assertTrue(workspace_copy._view_supports_raw_copy([]))

    def test_npu_storage_size_must_match_numel(self):
        # A FRACTAL_NZ weight whose dims are not tile-aligned carries padding:
        # get_storage_size reports more elements than numel, even though
        # data_ptr()/nbytes follow the logical view.
        tensor = torch.zeros(2, 8)  # 16 elements
        with patch.object(torch.Tensor, "device", MagicMock(type="npu")):
            with patch.object(workspace_copy.torch_npu, "get_storage_size", return_value=24, create=True):
                self.assertFalse(workspace_copy._storage_matches_logical(tensor))
            with patch.object(workspace_copy.torch_npu, "get_storage_size", return_value=16, create=True):
                self.assertTrue(workspace_copy._storage_matches_logical(tensor))

    def test_padded_npu_view_falls_back_to_copy_(self):
        view = torch.zeros(2, 8)  # 16 elements, padded storage would be 24
        with (
            patch.object(torch.Tensor, "device", MagicMock(type="npu")),
            patch.object(workspace_copy.torch_npu, "get_storage_size", return_value=24, create=True),
        ):
            self.assertFalse(workspace_copy._view_supports_raw_copy(view))


if __name__ == "__main__":
    unittest.main()
