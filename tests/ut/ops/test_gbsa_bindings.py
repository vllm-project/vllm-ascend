# SPDX-License-Identifier: Apache-2.0

import builtins
import sys
from types import ModuleType, SimpleNamespace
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

        self.cann = ModuleType(CANN_GBSA_MODULE)
        self.cann.generic_block_sparse_attention = Mock()
        self.cann.generic_block_sparse_attention_metadata = Mock()
        modules_patch = patch.dict(
            sys.modules,
            {
                "cann_ops_transformer": ModuleType("cann_ops_transformer"),
                CANN_GBSA_MODULE: self.cann,
            },
        )
        modules_patch.start()
        self.addCleanup(modules_patch.stop)

    def test_native_metadata_needs_no_cann_metadata_symbol(self):
        self.native_ops.npu_generic_block_sparse_attention_metadata = Mock()
        del self.cann.generic_block_sparse_attention_metadata

        gbsa.check_gbsa_bindings()

        self.native_ops.npu_generic_block_sparse_attention_metadata.assert_not_called()
        self.cann.generic_block_sparse_attention.assert_not_called()

    def test_cann_metadata_fallback(self):
        gbsa.check_gbsa_bindings()

        self.cann.generic_block_sparse_attention_metadata.assert_not_called()
        self.cann.generic_block_sparse_attention.assert_not_called()

    def test_missing_attention_when_top_level_package_imports(self):
        self.native_ops.npu_generic_block_sparse_attention_metadata = Mock()
        del self.cann.generic_block_sparse_attention
        self.assertIs(builtins.__import__("cann_ops_transformer"), sys.modules["cann_ops_transformer"])
        self.assertTrue(callable(gbsa.generic_block_sparse_attention))

        with self.assertRaisesRegex(RuntimeError, r"generic_block_sparse_attention\b") as raised:
            gbsa.check_gbsa_bindings()

        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_missing_both_metadata_providers(self):
        del self.cann.generic_block_sparse_attention_metadata

        with self.assertRaisesRegex(RuntimeError, "generic_block_sparse_attention_metadata") as raised:
            gbsa.check_gbsa_bindings()

        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_shared_library_load_error_preserves_cause(self):
        self.native_ops.npu_generic_block_sparse_attention_metadata = Mock()
        load_error = OSError("missing CANN shared library")
        real_import = builtins.__import__

        def import_with_load_error(name, *args, **kwargs):
            if name == CANN_GBSA_MODULE:
                raise load_error
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=import_with_load_error),
            self.assertRaisesRegex(RuntimeError, "matching CANN") as raised,
        ):
            gbsa.check_gbsa_bindings()

        self.assertIs(raised.exception.__cause__, load_error)
