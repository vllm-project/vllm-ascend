# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.hy_v4_flash import hy4_keypool


def _flashinfer(**operators):
    return SimpleNamespace(hy_v4=SimpleNamespace(**operators))


class TestHy4IndexPool(unittest.TestCase):
    def test_pki_admission_for_expanded_paged_geometry(self):
        query = torch.zeros((16 * 6, 16, 128), dtype=torch.bfloat16)
        pages = torch.empty((2, 16, 1, 128), dtype=torch.float8_e4m3fn)
        table = torch.zeros((16, 16384), dtype=torch.int32)
        with (
            patch.object(hy4_keypool, "is_950", return_value=True),
            patch.object(hy4_keypool, "_flashinfer_ops_available", return_value=True),
        ):
            self.assertTrue(hy4_keypool.supports_decode_pki(query, pages, table, 262144, 4))
            self.assertFalse(hy4_keypool.supports_decode_pki(query, pages, table, 262145, 4))
            self.assertFalse(
                hy4_keypool.supports_decode_pki(query, pages, torch.zeros((16, 16385), dtype=torch.int32), 262144, 4)
            )

    def test_pool_adapter_preserves_parameters_and_fp32_inputs(self):
        raw = torch.arange(2 * 4 * 128, dtype=torch.float32).reshape(2, 128, 4).transpose(1, 2)
        wk = torch.eye(128)
        gate = torch.zeros_like(wk)
        ape = torch.zeros((4, 128))
        expected = raw.mean(dim=1)

        def pool(hidden, value_projection, gate_projection, position_bias, **kwargs):
            self.assertEqual(hidden.shape, (1, 8, 128))
            self.assertTrue(hidden.is_contiguous())
            self.assertEqual(hidden.dtype, torch.float32)
            self.assertIs(value_projection, wk)
            self.assertIs(gate_projection, gate)
            self.assertIs(position_bias, ape)
            self.assertEqual(kwargs["cmp_ratio"], 4)
            return hidden.reshape(2, 4, 128).mean(dim=1).unsqueeze(0)

        with patch.dict(sys.modules, {"flashinfer": _flashinfer(key_pool_norm=pool)}):
            torch.testing.assert_close(hy4_keypool.pool_complete_groups(raw, wk, gate, ape), expected)


class TestFlashInferAvailability(unittest.TestCase):
    def setUp(self):
        hy4_keypool._flashinfer_ops_available.cache_clear()
        hy4_keypool._pki_metadata.cache_clear()
        self.addCleanup(hy4_keypool._flashinfer_ops_available.cache_clear)
        self.addCleanup(hy4_keypool._pki_metadata.cache_clear)

    def test_independent_operator_availability(self):
        op = Mock()
        raw = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
        projection = torch.zeros((256, 128))
        ape, gamma = torch.zeros((4, 128)), torch.ones(128)
        query = torch.zeros((1, 16, 128), dtype=torch.bfloat16)
        pages = torch.empty((1, 16, 1, 128), dtype=torch.float8_e4m3fn)
        table = torch.zeros((1, 1), dtype=torch.int32)
        cases = (
            (None, (False, False)),
            (SimpleNamespace(), (False, False)),
            (_flashinfer(key_pool_norm=op), (True, False)),
            (_flashinfer(pool_key_indexer=op), (False, False)),
            (_flashinfer(pool_key_indexer_metadata=op), (False, False)),
            (_flashinfer(pool_key_indexer=op, pool_key_indexer_metadata=op), (False, True)),
            (_flashinfer(key_pool_norm=op, pool_key_indexer=op, pool_key_indexer_metadata=op), (True, True)),
            (_flashinfer(key_pool_norm=None, pool_key_indexer=op, pool_key_indexer_metadata=0), (False, False)),
        )
        for module, expected in cases:
            with (
                self.subTest(expected=expected, module=module),
                patch.dict(sys.modules, {"flashinfer": module}),
                patch.object(hy4_keypool, "is_950", return_value=True),
            ):
                hy4_keypool._flashinfer_ops_available.cache_clear()
                self.assertEqual(hy4_keypool.supports_decode_keypool(raw, projection, ape, gamma), expected[0])
                self.assertEqual(hy4_keypool.supports_decode_pki(query, pages, table, 16, 4), expected[1])
                self.assertEqual(
                    hy4_keypool.supports_prefill_pki(query, 1, 2048, 512, tp_shard=False, ratio=4, budget=511),
                    expected[1],
                )
                self.assertEqual(hy4_keypool._flashinfer_ops_available.cache_info().misses, 2)

    def test_import_failures_other_than_missing_flashinfer_propagate(self):
        original_import = builtins.__import__
        for error in (
            ModuleNotFoundError("missing dependency", name="flashinfer_dependency"),
            RuntimeError("broken ABI"),
        ):

            def fail_flashinfer(name, *args, _error=error, **kwargs):
                if name == "flashinfer":
                    raise _error
                return original_import(name, *args, **kwargs)

            for enabled in (hy4_keypool.keypool_enabled, hy4_keypool.pki_enabled):
                with (
                    self.subTest(error=error, enabled=enabled),
                    patch("builtins.__import__", side_effect=fail_flashinfer),
                ):
                    with self.assertRaises(type(error)) as raised:
                        enabled()
                    self.assertIs(raised.exception, error)

    def test_operator_execution_errors_propagate(self):
        raw = torch.zeros((1, 4, 128))
        projection = torch.eye(128)
        ape = torch.zeros((4, 128))
        query = (torch.zeros((1, 16, 128)), torch.ones((1, 16)))
        pool = (torch.zeros((1, 1, 128)), torch.ones((1, 1)))
        weights = torch.ones((1, 16))
        for operator in ("key_pool_norm", "pool_key_indexer_metadata", "pool_key_indexer"):
            failure = RuntimeError("kernel execution failed")
            module = _flashinfer(
                key_pool_norm=Mock(),
                pool_key_indexer_metadata=Mock(return_value=torch.zeros(2176)),
                pool_key_indexer=Mock(),
            )
            setattr(module.hy_v4, operator, Mock(side_effect=failure))
            with (
                self.subTest(operator=operator),
                patch.dict(sys.modules, {"flashinfer": module}),
                patch.object(torch.npu, "current_stream", return_value=SimpleNamespace(npu_stream=1)),
            ):
                hy4_keypool._pki_metadata.cache_clear()
                with self.assertRaises(RuntimeError) as raised:
                    if operator == "key_pool_norm":
                        hy4_keypool.pool_complete_groups(raw, projection, projection, ape)
                    else:
                        hy4_keypool.pool_key_indices(query, weights, pool, 4, 4, 2048)
                self.assertIs(raised.exception, failure)
