# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU host contracts; compiled iHC arithmetic is tested by the NPU E2E suite."""

from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.hy_v4_flash import ihc


class TestIhc(TestCase):
    def test_decode_tail_keeps_native_sigmoid_sum_and_output_rounding(self):
        hidden = torch.zeros(2, 4, 3072, dtype=torch.bfloat16)
        probabilities = torch.tensor([-1.0, 0.0, 1.0, 2.0]).expand(2, -1)

        def logits(*args, **options):
            args[4].copy_(probabilities)
            args[5].fill_(0.5)
            self.assertIs(options["enable_fp_fusion"], False)

        def weighted(*args, **options):
            torch.testing.assert_close(args[1], probabilities.sigmoid(), rtol=0, atol=0)
            torch.testing.assert_close(args[2], torch.full((2, 4), 0.5).sigmoid(), rtol=0, atol=0)
            args[3].copy_(torch.arange(4).reshape(1, 4, 1).expand_as(hidden))
            args[4].fill_(7)
            self.assertEqual(args[8:10], (2.0, 1e-6))
            self.assertIs(options["enable_fp_fusion"], False)

        with (
            patch.object(ihc, "_ihc_pre_gate_logits_kernel") as gate_kernel,
            patch.object(ihc, "_ihc_pre_weighted_channels_kernel") as weight_kernel,
        ):
            gate_kernel.__getitem__.return_value.side_effect = logits
            weight_kernel.__getitem__.return_value.side_effect = weighted
            output, gates = ihc.fused_ihc_pre_tail(
                hidden, torch.zeros(2, 8), torch.ones(2, 1), torch.ones(2), torch.zeros(8), 2.0, 1e-6
            )
        self.assertEqual(output.shape, (2, 3072))
        self.assertEqual(output.dtype, hidden.dtype)
        self.assertTrue(output.eq(6).all() and gates.eq(7).all())
        self.assertFalse(hidden.any())
