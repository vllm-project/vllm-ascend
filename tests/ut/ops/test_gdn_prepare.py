# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm_ascend.ops.gdn_prepare import use_ascendc_prepare


class TestGDNPrepare(unittest.TestCase):
    def test_supported_layout(self):
        layer = SimpleNamespace(
            head_k_dim=128, head_v_dim=128, num_k_heads=16, num_v_heads=48, tp_size=2, gqa_interleaved_layout=False
        )
        with patch("vllm_ascend.ops.gdn_prepare.load_prepare") as load:
            self.assertFalse(use_ascendc_prepare(layer, False))
            for field, value in (
                ("head_v_dim", 64),
                ("num_v_heads", 112),
                ("tp_size", 3),
                ("gqa_interleaved_layout", True),
                ("num_k_heads", 10),
            ):
                with self.subTest(field=field), patch.object(layer, field, value):
                    self.assertFalse(use_ascendc_prepare(layer, True))
            load.assert_not_called()
            self.assertTrue(use_ascendc_prepare(layer, True))
            load.assert_called_once_with()
