"""Exercise the port's host decisions without importing vLLM or an NPU runtime.

The AST loader executes the actual production functions with explicit dependency
doubles. Run this file directly with Python, or collect it with the unit suite.
These checks do not execute CANN operators or validate numerical precision.
"""

import ast
import inspect
import unittest
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]


def load_functions(path, names, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            definitions.append(node)
        elif isinstance(node, ast.ClassDef):
            definitions.extend(
                child for child in node.body if isinstance(child, ast.FunctionDef) and child.name in names
            )
    if {node.name for node in definitions} != set(names):
        raise AssertionError("Requested production functions were not found")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    isolated = ast.fix_missing_locations(ast.Module(body=[future, *definitions], type_ignores=[]))
    exec(compile(isolated, str(path), "exec"), namespace)
    return namespace


class Quant(Enum):
    NONE = auto()
    W4A8MXFP = auto()
    W8A8MXFP = auto()
    W4A4MXFP = auto()


class TensorDouble:
    def __init__(self, shape, dtype="uint8", contiguous=True):
        self.shape = shape
        self.dtype = dtype
        self.contiguous = contiguous

    @property
    def ndim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.contiguous

    def stride(self):
        return ()

    def view(self, dtype):
        return TensorDouble(self.shape, dtype, self.contiguous)


class TestMegaMoEPort(unittest.TestCase):
    def setUp(self):
        self.shared = load_functions(
            "vllm_ascend/ops/fused_moe/mega_moe.py",
            [
                "supports_mega_moe_shared_experts",
                "_as_tensor_list",
                "_view_mxfp_scales_as_e8m0",
                "_validate_shared_mxfp_layout",
                "build_mega_moe_shared_kwargs",
            ],
            {
                "signature": inspect.signature,
                "Parameter": inspect.Parameter,
                "logger": Mock(),
                "torch": SimpleNamespace(uint8="uint8"),
                "QuantType": Quant,
                "_TORCH_FLOAT8_E8M0FNU_DTYPE": "e8m0",
                "_MEGA_MOE_SUPPORTED_SHARED_QUANTS": {Quant.W4A8MXFP, Quant.W8A8MXFP},
                "_FP4_PACK_FACTOR": 2,
                "_MXFP_SCALE_BLOCK_SIZE": 64,
                "_MXFP_SCALE_MULTIPLIER": 2,
                "_FLOAT8_E4M3FN_WEIGHT_TYPE": 24,
            },
        )

    def test_shared_operator_requires_explicit_keyword_abi(self):
        def supported(
            *,
            shared_l1_weights,
            shared_l2_weights,
            shared_l1_weights_sf,
            shared_l2_weights_sf,
            shared_weight1_type,
            shared_weight2_type,
        ):
            pass

        def legacy(*args, **kwargs):
            pass

        probe = self.shared["supports_mega_moe_shared_experts"]
        self.assertTrue(probe(supported))
        self.assertFalse(probe(legacy))
        self.assertFalse(probe(object()))

    def payload(self, quant=Quant.W4A8MXFP):
        pack = 2 if quant == Quant.W4A8MXFP else 1
        return SimpleNamespace(
            hidden_states=TensorDouble((4, 128)),
            quant=SimpleNamespace(quant_type=Quant.W4A8MXFP),
            shared_weights=SimpleNamespace(
                w1=[TensorDouble((128, 128 // pack))],
                w2=[TensorDouble((128, 64 // pack))],
                w1_scale=[TensorDouble((128, 2, 2))],
                w2_scale=[TensorDouble((128, 1, 2))],
                quant_type=quant,
            ),
        )

    def test_fp8_shared_weights_have_independent_type_from_fp4_routed_weights(self):
        kwargs = self.shared["build_mega_moe_shared_kwargs"](self.payload(Quant.W8A8MXFP), 64, 296)
        self.assertEqual(kwargs["shared_weight1_type"], 24)
        self.assertEqual(kwargs["shared_weight2_type"], 24)
        self.assertEqual(kwargs["shared_l1_weights_sf"][0].dtype, "e8m0")

    def test_fp4_shared_weights_use_routed_fp4_type(self):
        kwargs = self.shared["build_mega_moe_shared_kwargs"](self.payload(), 64, 296)
        self.assertEqual(kwargs["shared_weight1_type"], 296)

    def test_incompatible_layout_fails_before_operator_call(self):
        payload = self.payload()
        payload.shared_weights.w1[0].shape = (1, 256, 64)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.shared["build_mega_moe_shared_kwargs"](payload, 64, 296)

    def test_stacked_shared_tensors_are_rejected_for_per_expert_routed_layout(self):
        for name in ("w1", "w2", "w1_scale", "w2_scale"):
            with self.subTest(name=name):
                payload = self.payload()
                tensor = getattr(payload.shared_weights, name)[0]
                tensor.shape = (1, *tensor.shape)
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    self.shared["build_mega_moe_shared_kwargs"](payload, 64, 296)

    def test_noncontiguous_weights_are_rejected(self):
        payload = self.payload()
        payload.shared_weights.w1[0].contiguous = False
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.shared["build_mega_moe_shared_kwargs"](payload, 64, 296)

    def test_invalid_scale_dtype_is_rejected(self):
        payload = self.payload()
        payload.shared_weights.w2_scale[0].dtype = "float32"
        with self.assertRaisesRegex(RuntimeError, "FLOAT8_E8M0"):
            self.shared["build_mega_moe_shared_kwargs"](payload, 64, 296)

    def test_missing_shared_weights_preserve_routed_only_call(self):
        payload = self.payload()
        payload.shared_weights = None
        self.assertEqual(self.shared["build_mega_moe_shared_kwargs"](payload, 64, 296), {})
