# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch contracts for the native-only input preparation wrappers."""

from importlib.util import find_spec
from unittest import TestCase
from unittest.mock import MagicMock, patch

import pytest
import torch

if find_spec("vllm_ascend.ops.triton.hy_v4_flash.rope") is None:
    pytest.skip("requires shared RoPE helpers from #25711", allow_module_level=True)

from vllm_ascend.ops.triton.hy_v4_flash import native_inputs


class TestNativeInputs(TestCase):
    def test_embedding_preserves_strides_and_skips_empty_input(self):
        weight = torch.empty(9, 1030)[:, ::2]
        output = torch.empty(6, 1030)[:, ::2]
        kernel = MagicMock()
        with patch.object(native_inputs, "_target_embedding_prepare_kernel", kernel):
            for rows in (0, 1, 3):
                with self.subTest(rows=rows):
                    kernel.reset_mock()
                    ids = torch.empty(rows * 2, dtype=torch.int64)[::2]
                    output.fill_(-1)
                    kernel.__getitem__.return_value.side_effect = lambda *args, rows=rows: args[2][:rows].fill_(7)
                    native_inputs.prepare_target_embeddings(ids, weight, output)
                    if not rows:
                        kernel.__getitem__.assert_not_called()
                        continue
                    kernel.__getitem__.assert_called_once_with((rows, 3))
                    kernel.__getitem__.return_value.assert_called_once_with(
                        ids, weight, output, 2, 1030, 2, 1030, 2, 515, 256
                    )
                    self.assertTrue(output[:rows].eq(7).all())
                    self.assertTrue(output[rows:].eq(-1).all())

    def test_rope_uses_mapping_extent_and_preallocated_output_stride(self):
        positions = torch.empty(3, 24, dtype=torch.int64)[:, ::2]
        inputs = [torch.empty(5) for _ in range(7)]
        kernel = MagicMock()
        with patch.object(native_inputs, "_prepare_hy4_rope_positions", kernel):
            native_inputs.prepare_prefill_positions(positions, *inputs, 262144)
        kernel.__getitem__.assert_called_once_with((5,))
        kernel.__getitem__.return_value.assert_called_once_with(
            positions, *inputs, DIMS=3, STRIDE=24, ROW=262144, BLOCK=1024
        )

    def test_launch_failure_keeps_its_diagnostic(self):
        with patch.object(native_inputs, "_target_embedding_prepare_kernel") as kernel:
            kernel.__getitem__.return_value.side_effect = RuntimeError("compiler diagnostic")
            with self.assertRaisesRegex(RuntimeError, "compiler diagnostic"):
                native_inputs.prepare_target_embeddings(
                    torch.zeros(1, dtype=torch.int64), torch.empty(1, 4), torch.empty(1, 4)
                )
