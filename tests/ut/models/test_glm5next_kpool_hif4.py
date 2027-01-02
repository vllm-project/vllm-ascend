# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-Next's use of the existing packed-HiF4 indexer helpers."""

import sys
import types
import unittest
from unittest.mock import patch

import torch


class KPoolHiF4SharedHelperTest(unittest.TestCase):
    def test_query_packing_delegates_to_shared_helper_and_passes_pool_counts(self):
        import vllm_ascend.attention.indexer_kpool as backend_module

        op = backend_module.Glm5NextKPoolIndexerBackend.__new__(backend_module.Glm5NextKPoolIndexerBackend)
        op.head_dim = 128
        rows, heads = 2, 3
        q_values = torch.randn(rows, heads, op.head_dim, dtype=torch.bfloat16)
        weights = torch.randn(rows, heads, dtype=torch.bfloat16)
        key_values = torch.empty(1, 64, 1, 64, dtype=torch.uint8)
        key_scales = torch.empty(1, 64, 1, 2, dtype=torch.float32)
        block_table = torch.tensor([[0, -1]])
        scoring = types.SimpleNamespace(
            cum_query_lens=torch.tensor([1, 2], dtype=torch.int32),
            seq_lens=torch.tensor([3, 4], dtype=torch.int32),
            positions=torch.tensor([6, 7]),
        )
        packed = torch.arange(rows * heads * 64, dtype=torch.int64).to(torch.uint8).reshape(rows, heads, 64)
        scales = torch.randn(rows, heads, 2)
        seen_quant_shape = []
        seen_quant_force_hif4 = []

        def quantize(values, *, force_hif4=False):
            seen_quant_shape.append(tuple(values.shape))
            seen_quant_force_hif4.append(force_hif4)
            return packed.reshape(-1, 64), scales.reshape(-1, 2)

        expected = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2)
        seen = []

        def select(*args, **kwargs):
            seen.append((args, kwargs))
            return expected

        fake_device_op = types.ModuleType("vllm_ascend.device.device_op")
        fake_device_op.DeviceOperator = types.SimpleNamespace(select_kpool_hif4_pools=select)
        with (
            patch.object(backend_module.indexer_c4, "quantize", quantize),
            patch.dict(sys.modules, {fake_device_op.__name__: fake_device_op}),
        ):
            indices = op._select_kpool_hif4(q_values, weights, key_values, key_scales, scoring, block_table, 2)

        self.assertTrue(torch.equal(indices, expected))
        self.assertEqual(seen_quant_shape, [(rows * heads, op.head_dim)])
        self.assertEqual(seen_quant_force_hif4, [True])
        args, kwargs = seen[0]
        self.assertTrue(torch.equal(args[0], packed))
        self.assertTrue(torch.equal(args[1], scales))
        self.assertIs(args[2], weights)
        self.assertIs(args[4], key_scales)
        self.assertIs(args[5], block_table)
        self.assertIs(args[6], scoring.cum_query_lens)
        self.assertIs(args[7], scoring.seq_lens)
        self.assertEqual(kwargs, {"head_dim": op.head_dim, "topk": 2})

    def test_hif4_plane_validation_uses_shared_cache_geometry(self):
        import vllm_ascend.attention.indexer_kpool as backend_module

        op = backend_module.Glm5NextKPoolIndexerBackend.__new__(backend_module.Glm5NextKPoolIndexerBackend)
        op.head_dim = 128
        values = torch.empty(2, 3, 1, 64, dtype=torch.uint8)
        scales = torch.empty(2, 3, 1, 2, dtype=torch.float32)
        op._validate_kpool_hif4_planes(values, scales)

        invalid = (
            ("values dtype", torch.empty(2, 3, 1, 64, dtype=torch.int8), scales, "packed uint8"),
            ("values rank", torch.empty(2, 3, 64, dtype=torch.uint8), scales, "values must be bound"),
            ("values width", torch.empty(2, 3, 1, 63, dtype=torch.uint8), scales, "values must be bound"),
            ("missing scales", values, None, "scales must be bound"),
            ("scales dtype", values, scales.to(torch.float16), "scales must be bound"),
            ("scales width", values, torch.empty(2, 3, 1, 1, dtype=torch.float32), "scales must be bound"),
        )
        for case, plane_values, plane_scales, message in invalid:
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, message):
                op._validate_kpool_hif4_planes(plane_values, plane_scales)

    def test_hif4_scoring_gate_uses_delivered_indexer_capability(self):
        import vllm_ascend.attention.indexer_kpool as backend_module

        op = backend_module.Glm5NextKPoolIndexerBackend.__new__(backend_module.Glm5NextKPoolIndexerBackend)
        torch.nn.Module.__init__(op)
        op.kpool_hif4 = True
        empty = torch.empty(1)
        metadata = backend_module.AscendIndexerKPoolMetadata(
            block_table=empty,
            slot_mapping=empty,
            seq_lens=empty,
            positions=empty,
            block_size=128,
            compress_ratio=4,
        )
        checked = []

        def supports(capability):
            checked.append(capability)
            return False

        profile = types.SimpleNamespace(supports=supports)
        with (
            patch.object(backend_module, "get_current_hardware_profile", return_value=profile),
            patch.object(
                backend_module,
                "get_forward_context",
                side_effect=AssertionError("scoring read request state"),
            ),
            self.assertRaisesRegex(NotImplementedError, "delivered indexer quant\\+QLI capability"),
        ):
            op.forward(empty, empty, empty, metadata, compute_topk=True)
        self.assertEqual(checked, [backend_module.HardwareCapability.INDEXER_QUANT_CACHE_DELIVERED])


if __name__ == "__main__":
    unittest.main()
