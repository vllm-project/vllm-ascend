#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import inspect
import itertools
import unittest
from collections.abc import Iterator
from unittest.mock import Mock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton import static_quantize as sq
from vllm_ascend.ops.triton.static_quantize_tiling import (
    DMA_ALIGNMENT_BYTES,
    MAX_BLOCK_ROWS,
    UB_RESERVE_BYTES,
    QuantizeTilingPlan,
    _quantize_tile_bounds,
    _quantize_tiling,
    _quantize_ub_bytes,
)


def _covered_indices(plan: QuantizeTilingPlan, rows: int, width: int) -> Iterator[int]:
    for core in range(plan.num_cores):
        row_start = core // plan.column_cores * plan.row_factor
        column_start = core % plan.column_cores * plan.column_factor
        row_end = min(row_start + plan.row_factor, rows)
        column_end = min(column_start + plan.column_factor, width)
        for column_tile in range(0, column_end - column_start, plan.block_cols):
            for row_batch in range(row_start, row_end, plan.block_rows):
                for row in range(row_batch, min(row_batch + plan.block_rows, row_end)):
                    for column in range(
                        column_start + column_tile,
                        min(column_start + column_tile + plan.block_cols, column_end),
                    ):
                        yield row * width + column


class QuantizeTilingTests(unittest.TestCase):
    def _make_plan(
        self,
        rows: int,
        width: int,
        element_bytes: int = 2,
        parameter_bytes: int = 2,
        cores: int = 48,
        ub: int = 196608,
    ) -> QuantizeTilingPlan:
        return _quantize_tiling(rows, width, element_bytes, parameter_bytes, cores, ub)

    def test_small_rows_use_resource_sized_tasks(self) -> None:
        # Small-row decode batches avoid splitting UB-sized rows across excess cores.
        for rows, width, cores, column_factor in (
            (6, 8192, 6, 8192),
            (6, 2048, 6, 2048),
            (7, 16384, 14, 8192),
            (1, 65536, 8, 8192),
        ):
            plan = self._make_plan(rows, width)
            self.assertEqual((plan.num_cores, plan.column_factor), (cores, column_factor))
            self.assertEqual(sorted(_covered_indices(plan, rows, width)), list(range(rows * width)))

        # Larger UB increases block_cols and reduces required column cores.
        normal = self._make_plan(3, 16384)
        larger_ub = self._make_plan(3, 16384, ub=393216)
        self.assertEqual((normal.num_cores, larger_ub.num_cores), (6, 3))
        self.assertGreater(larger_ub.block_cols, normal.block_cols)

        for cores in (7, 13, 48):
            plan = self._make_plan(5, 8193, cores=cores)
            self.assertLessEqual(plan.num_cores, cores)
            self.assertEqual(sorted(_covered_indices(plan, 5, 8193)), list(range(5 * 8193)))

    def test_multi_row_prefill_and_smaller_ub(self) -> None:
        large = self._make_plan(257, 16387, cores=7)
        small = self._make_plan(257, 16387, cores=7, ub=8192)
        self.assertEqual(
            (large.num_cores, large.row_factor, large.column_factor, large.column_cores),
            (small.num_cores, small.row_factor, small.column_factor, small.column_cores),
        )
        self.assertLess(small.block_cols, large.block_cols)
        self.assertGreater(small.column_factor, small.block_cols)

        prefill = self._make_plan(513, 2048, cores=48)
        self.assertGreater(prefill.block_rows, 1)
        self.assertEqual(prefill.block_cols, 2048)
        self.assertTrue(prefill.full_columns)
        self.assertEqual(sorted(_covered_indices(prefill, 513, 2048)), list(range(513 * 2048)))

        many_rows = self._make_plan(513, 17, cores=1)
        self.assertEqual(many_rows.row_factor, 513)
        self.assertEqual(many_rows.block_rows, MAX_BLOCK_ROWS)
        self.assertEqual(set(_covered_indices(many_rows, 513, 17)), set(range(513 * 17)))

        trimmed = self._make_plan(67, 17, cores=48)
        self.assertEqual((trimmed.num_cores, trimmed.row_factor, trimmed.column_cores), (34, 2, 1))
        self.assertEqual(trimmed.block_rows, 2)

        with self.assertRaisesRegex(RuntimeError, "UB cannot hold"):
            self._make_plan(1, 17, ub=1)

    def test_core_and_ub_tails_cover_every_output_once(self) -> None:
        cases = (
            (1, 1),
            (1, 31),
            (2, 33),
            (3, 257),
            (7, 1536),
            (67, 17),
            (5, 8193),
            (129, 2048),
            (1, 65539),
        )
        for rows, width in cases:
            for cores, element_bytes, ub in itertools.product((1, 7, 48), (2, 4), (8192, 196608)):
                with self.subTest(rows=rows, width=width, cores=cores, dtype_bytes=element_bytes, ub=ub):
                    plan = self._make_plan(rows, width, element_bytes, element_bytes, cores, ub)
                    covered = list(_covered_indices(plan, rows, width))
                    self.assertEqual(len(covered), rows * width)
                    self.assertEqual(set(covered), set(range(rows * width)))
                    self.assertLessEqual(plan.num_cores, cores)
                    self.assertGreater(plan.num_cores, 0)
                    self.assertEqual(plan.block_cols & (plan.block_cols - 1), 0)
                    self.assertEqual(plan.block_cols % DMA_ALIGNMENT_BYTES, 0)
                    self.assertEqual(plan.block_rows & (plan.block_rows - 1), 0)
                    self.assertGreaterEqual(plan.block_rows, 1)
                    self.assertLessEqual(plan.block_rows, MAX_BLOCK_ROWS)
                    self.assertEqual(plan.full_columns, width % plan.block_cols == 0)
                    self.assertLessEqual(
                        _quantize_ub_bytes(plan.block_rows, plan.block_cols, element_bytes, element_bytes),
                        ub - UB_RESERVE_BYTES,
                    )
                    if plan.full_columns:
                        for col_core in range(plan.column_cores):
                            col_start = col_core * plan.column_factor
                            col_end = min(col_start + plan.column_factor, width)
                            self.assertGreater(col_end - col_start, 0)
                            self.assertEqual((col_end - col_start) % plan.block_cols, 0)


class StaticQuantizeKernelTests(unittest.TestCase):
    def test_warmup_keys_registration_and_dynamic_row_launch(self) -> None:
        registry = make_registry()
        sq.register_static_quantize_warmup(torch.bfloat16, 2048)
        self.assertEqual(len(registry), 0)
        with registry.activate():
            sq.register_static_quantize_warmup(torch.bfloat16, 2048)
            sq.register_static_quantize_warmup(torch.bfloat16, 2048)
        self.assertEqual(len(registry), 1)

        if hasattr(sq._static_quantize_kernel, "params"):
            params = {p.name: p for p in sq._static_quantize_kernel.params}
            for name in ("num_rows", "num_cols", "row_factor", "column_factor", "column_cores"):
                self.assertTrue(params[name].do_not_specialize)
            for name in ("x_ptr", "reciprocal_ptr", "offset_ptr"):
                self.assertTrue(params[name].do_not_specialize_on_alignment)

        owner = sq.StaticQuantizeKernel()
        kernel = Mock()
        kernel.arg_names = list(inspect.signature(getattr(owner.kernel, "fn", owner.kernel)).parameters)
        launch = Mock()
        kernel.__getitem__ = Mock(return_value=launch)
        owner.kernel = kernel

        with (
            patch.object(sq, "_STATIC_QUANTIZE_KERNEL", owner),
            patch.object(sq, "init_device_properties_triton"),
            patch.object(sq, "get_ub_size_bytes", return_value=196608),
            patch.object(sq, "get_vectorcore_num", return_value=48),
            patch.object(sq, "is_internal_npu_format", return_value=False),
        ):
            block_cols, max_block_rows = _quantize_tile_bounds(2048, 2, 2, 196608)
            self.assertEqual((block_cols, max_block_rows), (2048, 4))
            keys = owner.get_warmup_keys(dtype=torch.bfloat16, width=2048)
            self.assertEqual([key.block_rows for key in keys], [1, 2, 4])
            self.assertTrue(all(key.block_cols == 2048 and key.full_columns for key in keys))
            for key in keys:
                owner.compile(key)
            self.assertEqual(kernel.warmup.call_count, len(keys))
            kernel.__getitem__.assert_not_called()
            self.assertTrue(all(call.kwargs["enable_fp_fusion"] is False for call in kernel.warmup.call_args_list))
            self.assertTrue(all(call.kwargs["multibuffer"] is False for call in kernel.warmup.call_args_list))

            reciprocal = torch.ones(2048, dtype=torch.bfloat16)
            offset = torch.zeros(2048, dtype=torch.bfloat16)
            warmed = set(keys)
            for rows in (1, 3, 6, 17, 65, 129, 513):
                launch.reset_mock()
                x = torch.ones((rows, 2048), dtype=torch.bfloat16)
                out = sq.quantize(x, reciprocal, offset)
                self.assertEqual((out.shape, out.dtype), (x.shape, torch.int8))
                kwargs = launch.call_args.kwargs
                self.assertIs(kwargs["reciprocal_ptr"], reciprocal)
                self.assertIs(kwargs["offset_ptr"], offset)
                self.assertEqual((kwargs["num_rows"], kwargs["num_cols"]), (rows, 2048))
                runtime_key = owner.CompileKey(
                    x_dtype=x.dtype,
                    param_dtype=reciprocal.dtype,
                    block_rows=kwargs["BLOCK_ROWS"],
                    block_cols=kwargs["BLOCK_COLS"],
                    full_columns=kwargs["FULL_COLUMNS"],
                )
                self.assertIn(runtime_key, warmed)

    def test_fast_path_fallback_and_empty_early_exit(self) -> None:
        reciprocal = torch.ones(8, dtype=torch.bfloat16)
        offset = torch.zeros(8, dtype=torch.bfloat16)
        with (
            patch.object(sq, "_STATIC_QUANTIZE_KERNEL") as kernel,
            patch.object(sq, "is_internal_npu_format", return_value=False),
            patch.object(sq.torch_npu, "npu_quantize", create=True) as native,
        ):
            for shape in ((0, 8), (5, 0)):
                out = sq.quantize(torch.empty(shape, dtype=torch.bfloat16), reciprocal, offset)
                self.assertEqual((out.shape, out.dtype), (shape, torch.int8))
                self.assertTrue(out.is_contiguous())
            kernel.assert_not_called()
            native.assert_not_called()

        fallback_inputs = (
            torch.ones(8, dtype=torch.bfloat16),
            torch.ones((2, 2, 8), dtype=torch.bfloat16),
            torch.ones((4, 16), dtype=torch.bfloat16)[:, ::2],
            torch.ones((4, 8), dtype=torch.float64),
        )
        for x in fallback_inputs:
            with (
                patch.object(sq, "_STATIC_QUANTIZE_KERNEL") as kernel,
                patch.object(sq, "is_internal_npu_format", return_value=False),
                patch.object(sq.torch_npu, "npu_quantize", create=True, return_value="native") as native,
            ):
                self.assertEqual(sq.quantize(x, reciprocal, offset), "native")
                native.assert_called_once_with(x, reciprocal, offset, torch.qint8, -1, False)
                kernel.assert_not_called()

        x = torch.ones((4, 8), dtype=torch.bfloat16)
        with (
            patch.object(sq, "_STATIC_QUANTIZE_KERNEL") as kernel,
            patch.object(sq, "is_internal_npu_format", return_value=True),
            patch.object(sq.torch_npu, "npu_quantize", create=True, return_value="native") as native,
        ):
            self.assertEqual(sq.quantize(x, reciprocal, offset), "native")
            native.assert_called_once_with(x, reciprocal, offset, torch.qint8, -1, False)
            kernel.assert_not_called()
