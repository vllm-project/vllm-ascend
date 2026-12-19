# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the EPLB scale-down weight reload builders.

Pins the checkpoint readers (fused/split gate-up, sharded down projections),
the per-quant reload definitions and the definition lookup precedence, plus
the kernel-format cast dispatch. The end-to-end reload equivalence lives in
test_eplb_w4a8_reload.py.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD
from vllm_ascend.worker.sentinel import eplb_quant_schemes as schemes


def _method(cls, **attrs):
    """Bare instance of a quant method class without running its __init__."""
    method = object.__new__(cls)
    for name, value in attrs.items():
        setattr(method, name, value)
    return method


class TestWantedSuffixes(unittest.TestCase):
    def test_every_reload_key_is_declared(self):
        expected = {
            "gate_up_proj.weight",
            "gate_proj.weight",
            "up_proj.weight",
            "gate_up_proj.weight_scale",
            "gate_proj.weight_scale",
            "up_proj.weight_scale",
            "gate_up_proj.scale_bias",
            "gate_proj.scale_bias",
            "up_proj.scale_bias",
            "down_proj.weight",
            "down_proj.weight_scale",
            "down_proj.scale_bias",
        }
        self.assertEqual(set(schemes._WANTED_SUFFIXES), expected)
        # weight_offset is never consumed by the MoE apply path.
        self.assertNotIn("weight_offset", schemes._WANTED_SUFFIXES)


class TestGateUpReader(unittest.TestCase):
    def setUp(self):
        self.source = schemes._gate_up("weight")

    def test_fused_checkpoint_is_split_and_reconcatenated(self):
        fused = torch.arange(16, dtype=torch.float32).reshape(8, 2)
        tensors = {"gate_up_proj.weight": fused}
        out = self.source(tensors, tp_rank=0, tp_size=1)
        self.assertTrue(torch.equal(out, fused))

    def test_split_checkpoint_matches_fused_layout(self):
        gate = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        up = gate + 100
        tensors = {"gate_proj.weight": gate, "up_proj.weight": up}
        out = self.source(tensors, tp_rank=0, tp_size=1)
        self.assertTrue(torch.equal(out, torch.cat([gate, up], dim=0)))

    def test_tensor_parallel_rank_shards_gate_and_up_rows(self):
        gate = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        up = gate + 100
        tensors = {"gate_proj.weight": gate, "up_proj.weight": up}
        # Each rank holds 2 of the 4 rows; the fused pair keeps gate-then-up.
        rank1 = self.source(tensors, tp_rank=1, tp_size=2)
        expected = torch.cat([gate.narrow(0, 2, 2), up.narrow(0, 2, 2)], dim=0)
        self.assertTrue(torch.equal(rank1, expected))
        rank0 = self.source(tensors, tp_rank=0, tp_size=2)
        self.assertTrue(torch.equal(rank0, torch.cat([gate[:2], up[:2]], dim=0)))


class TestDownProjReader(unittest.TestCase):
    def setUp(self):
        self.tensor = torch.arange(32, dtype=torch.float32).reshape(4, 8)

    def test_unsharded_reader_returns_the_full_tensor(self):
        tensors = {"down_proj.weight": self.tensor}
        source = schemes._down_proj("weight")
        self.assertTrue(torch.equal(source(tensors, 0, 1), self.tensor))
        # shard=False disables column sharding even with tp_size > 1.
        self.assertTrue(torch.equal(source(tensors, 1, 2), self.tensor))

    def test_sharded_reader_columns_follow_tp_rank(self):
        tensors = {"down_proj.weight": self.tensor}
        source = schemes._down_proj("weight", shard=True)
        rank1 = source(tensors, 1, 2)
        self.assertTrue(torch.equal(rank1, self.tensor.narrow(1, 4, 4)))
        # tp_size == 1 keeps the whole tensor regardless of the shard flag.
        self.assertTrue(torch.equal(source(tensors, 0, 1), self.tensor))


class TestStackTransformAdapter(unittest.TestCase):
    def test_transform_receives_a_single_expert_stack(self):
        seen = []

        def transform(stack):
            seen.append(tuple(stack.shape))
            return stack * 2

        convert = schemes._apply_stack_transform_to_one_expert(transform)
        expert = torch.ones(3, 4)
        out = convert(expert)
        # The stack transform sees a leading batch dimension of one.
        self.assertEqual(seen, [(1, 3, 4)])
        self.assertEqual(out.shape, (3, 4))
        self.assertTrue(torch.equal(out, expert * 2))


class TestReloadDefinitions(unittest.TestCase):
    def test_pipeline_registry_shape(self):
        self.assertEqual(schemes._MOE_WEIGHT_NAMES, ("w13_weight", "w2_weight"))
        self.assertEqual(set(schemes._UNQUANTIZED_DEFINITION.pipelines), {"w13_weight", "w2_weight"})
        dynamic = set(schemes._W8A8_DYNAMIC_DEFINITION.pipelines)
        self.assertIn("w13_weight_scale_fp32", dynamic)
        self.assertIn("w2_weight_scale", dynamic)
        fused = set(schemes._W8A8_FUSED_DEFINITION.pipelines)
        self.assertIn("fused_w1_scale", fused)
        self.assertIn("fused_w2_scale", fused)
        w4a8 = set(schemes._W4A8_ASCEND_DEFINITION.pipelines)
        self.assertEqual(
            w4a8,
            {
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
                "w13_scale_bias",
                "w2_scale_bias",
            },
        )
        # Lookup order matters: unquantized first, then W8A8, then W4A8.
        self.assertEqual(
            [definition.quant_method for definition in schemes._RELOAD_DEFINITIONS],
            [
                AscendUnquantizedFusedMoEMethod,
                AscendW8A8DynamicFusedMoEMethod,
                AscendW4A8DynamicFusedMoEMethod,
            ],
        )

    def test_matches_requires_exact_method_type(self):
        unquant = schemes._UNQUANTIZED_DEFINITION
        self.assertTrue(unquant.matches(_method(AscendUnquantizedFusedMoEMethod)))
        self.assertFalse(unquant.matches(_method(AscendW8A8DynamicFusedMoEMethod)))
        self.assertFalse(unquant.matches(object()))

    def test_w4a8_matches_only_modelslim_sub_format(self):
        definition = schemes._W4A8_ASCEND_DEFINITION
        slim = _method(AscendW4A8DynamicFusedMoEMethod, quant_method=ASCEND_QUANTIZATION_METHOD)
        self.assertTrue(definition.matches(slim))
        compressed = _method(AscendW4A8DynamicFusedMoEMethod, quant_method="compressed-tensors")
        self.assertFalse(definition.matches(compressed))


class TestFindReloadDefinition(unittest.TestCase):
    def _layer(self, quant_method, **attrs):
        return SimpleNamespace(quant_method=quant_method, **attrs)

    def test_unquantized_layer_uses_the_unquantized_definition(self):
        layer = self._layer(_method(AscendUnquantizedFusedMoEMethod))
        self.assertIs(schemes._find_reload_definition(layer), schemes._UNQUANTIZED_DEFINITION)

    def test_nested_quant_method_wrapper_is_unwrapped(self):
        inner = _method(AscendUnquantizedFusedMoEMethod)
        layer = self._layer(SimpleNamespace(quant_method=inner))
        self.assertIs(schemes._find_reload_definition(layer), schemes._UNQUANTIZED_DEFINITION)

    def test_w8a8_fused_list_selects_the_fused_definition(self):
        method = _method(AscendW8A8DynamicFusedMoEMethod)
        plain = self._layer(method)
        self.assertIs(schemes._find_reload_definition(plain), schemes._W8A8_DYNAMIC_DEFINITION)
        fused_layer = self._layer(method, fused_w1_scale_list=[torch.ones(1)])
        self.assertIs(schemes._find_reload_definition(fused_layer), schemes._W8A8_FUSED_DEFINITION)

    def test_w4a8_modelslim_layer_resolves(self):
        method = _method(AscendW4A8DynamicFusedMoEMethod, quant_method=ASCEND_QUANTIZATION_METHOD)
        layer = self._layer(method)
        self.assertIs(schemes._find_reload_definition(layer), schemes._W4A8_ASCEND_DEFINITION)

    def test_unsupported_sub_formats_raise_with_hints(self):
        # W4A8 with a non-ModelSlim checkpoint explains the supported format.
        compressed = _method(AscendW4A8DynamicFusedMoEMethod, quant_method="compressed-tensors")
        with self.assertRaises(NotImplementedError) as ctx:
            schemes._find_reload_definition(self._layer(compressed))
        message = str(ctx.exception)
        self.assertIn("AscendW4A8DynamicFusedMoEMethod", message)
        self.assertIn("msModelSlim", message)
        self.assertIn("compressed-tensors", message)
        # Completely unknown quant methods fall back to the generic hint.
        with self.assertRaises(NotImplementedError) as ctx:
            schemes._find_reload_definition(self._layer(object()))
        self.assertIn("not implemented for quant method", str(ctx.exception))
        self.assertIn("unknown", str(ctx.exception))


class TestCastWeightsToNz(unittest.TestCase):
    def test_unquantized_path_uses_weight_nz_mode(self):
        weight = torch.ones(4, 4)
        sentinel = object()
        with patch.object(schemes, "maybe_trans_nz", return_value=sentinel) as trans_nz:
            out = schemes._cast_weights_to_nz(schemes._UNQUANTIZED_DEFINITION, weight)
        self.assertIs(out, sentinel)
        trans_nz.assert_called_once_with(weight)

    def test_quantized_path_casts_to_fractal_nz(self):
        weight = torch.ones(4, 4)
        with patch.object(torch_npu, "npu_format_cast") as cast:
            out = schemes._cast_weights_to_nz(schemes._W8A8_DYNAMIC_DEFINITION, weight)
        cast.assert_called_once_with(weight, schemes.ACL_FORMAT_FRACTAL_NZ)
        self.assertIs(out, cast.return_value)


if __name__ == "__main__":
    unittest.main()