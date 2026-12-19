# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from vllm_ascend.ops import gbsa

CANN_GBSA_MODULE = "cann_ops_transformer.ops.attention.generic_block_sparse_attention"


class TestGBSABindings(TestCase):
    def setUp(self):
        self.native_ops = SimpleNamespace()
        torch = SimpleNamespace(ops=SimpleNamespace(_C_ascend=self.native_ops))
        torch_patch = patch.object(gbsa, "torch", torch)
        torch_patch.start()
        self.addCleanup(torch_patch.stop)
        self.cann = SimpleNamespace(
            generic_block_sparse_attention=Mock(),
            generic_block_sparse_attention_metadata=Mock(),
        )
        modules = patch.dict(sys.modules, {CANN_GBSA_MODULE: self.cann})
        modules.start()
        self.addCleanup(modules.stop)
        gbsa._gbsa_attention_op.cache_clear()
        self.addCleanup(gbsa._gbsa_attention_op.cache_clear)

    def test_native_metadata_needs_no_cann_metadata_symbol(self):
        self.native_ops.npu_generic_block_sparse_attention_metadata = Mock()
        del self.cann.generic_block_sparse_attention_metadata

        gbsa.check_gbsa_bindings()

        self.native_ops.npu_generic_block_sparse_attention_metadata.assert_not_called()
        self.cann.generic_block_sparse_attention.assert_not_called()

    def test_native_metadata_takes_priority_after_fallback(self):
        gbsa.check_gbsa_bindings()
        self.assertIs(gbsa._gbsa_metadata_op(), self.cann.generic_block_sparse_attention_metadata)
        self.cann.generic_block_sparse_attention_metadata.assert_not_called()
        self.native_ops.npu_generic_block_sparse_attention_metadata = Mock()
        self.assertIs(gbsa._gbsa_metadata_op(), self.native_ops.npu_generic_block_sparse_attention_metadata)

    def test_missing_attention_can_be_retried(self):
        attention = self.cann.generic_block_sparse_attention
        del self.cann.generic_block_sparse_attention
        with self.assertRaisesRegex(RuntimeError, r"generic_block_sparse_attention\b") as raised:
            gbsa.check_gbsa_bindings()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

        self.cann.generic_block_sparse_attention = attention
        gbsa.check_gbsa_bindings()
        del self.cann.generic_block_sparse_attention
        self.assertIs(gbsa._gbsa_attention_op(), attention)

    def test_missing_both_metadata_providers(self):
        del self.cann.generic_block_sparse_attention_metadata
        with self.assertRaisesRegex(RuntimeError, "generic_block_sparse_attention_metadata") as raised:
            gbsa.check_gbsa_bindings()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_load_errors_preserve_cause(self):
        for error in (OSError("missing library"), RuntimeError("registration failed")):
            with self.subTest(error=error), patch.object(gbsa, "_gbsa_attention_op", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, r"generic_block_sparse_attention\b") as raised:
                    gbsa.check_gbsa_bindings()
                self.assertIs(raised.exception.__cause__, error)
