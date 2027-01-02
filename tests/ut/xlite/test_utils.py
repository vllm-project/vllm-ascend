# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the xlite integration utilities.

The xlite C extension is NPU-only, so this module stubs ``xlite._C`` with the
minimal Model/ModelConfig stand-ins and exercises the pure-Python helpers:
dummy-tensor bookkeeping, tensor repr pruning, the attribute-setting mixin
and the layer-weight extraction matrix.
"""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

# Stub the NPU-only extension before importing the module under test.
if "xlite._C" not in sys.modules:
    _xlite = types.ModuleType("xlite")
    _xlite_c = types.ModuleType("xlite._C")

    class Model:
        __slots__ = ("num_experts", "dtype")

    class ModelConfig:
        __slots__ = ("model_type",)

    _xlite_c.Model = Model
    _xlite_c.ModelConfig = ModelConfig
    _xlite._C = _xlite_c
    sys.modules["xlite"] = _xlite
    sys.modules["xlite._C"] = _xlite_c

from vllm_ascend.xlite import utils as xutils  # noqa: E402


class TestDummyTensors(unittest.TestCase):
    def setUp(self):
        self._original_dummy = xutils._DUMMY_TENSOR

    def tearDown(self):
        xutils._DUMMY_TENSOR = self._original_dummy

    def test_empty_and_tagged_tensors_are_dummy(self):
        self.assertTrue(xutils.is_dummy_tensor(torch.empty(0)))
        tagged = torch.empty(0)
        tagged.numel()  # sanity: empty tensors are dummy without any tag
        real = torch.ones(4)
        self.assertFalse(xutils.is_dummy_tensor(real))
        xutils.set_dummy_tensor(real[:0])
        self.assertTrue(xutils.is_dummy_tensor(real[:0]))

    def test_set_dummy_tensor_rebinds_and_tags(self):
        replacement = torch.empty(2, 0)
        xutils.set_dummy_tensor(replacement)
        self.assertIs(xutils._DUMMY_TENSOR, replacement)
        self.assertTrue(xutils.is_dummy_tensor(replacement))
        # A previously issued placeholder stays recognisable after the rebind.
        issued = torch.empty(0)
        xutils.set_dummy_tensor(issued)
        self.assertTrue(xutils.is_dummy_tensor(replacement))

    def test_has_real_tensor(self):
        empty = torch.empty(0)
        real = torch.ones(3)
        self.assertFalse(xutils.has_real_tensor([empty, torch.empty(1, 0)]))
        self.assertTrue(xutils.has_real_tensor([empty, real]))

    def test_as_cache_tuple_wraps_single_and_iterables(self):
        single = torch.ones(2)
        self.assertEqual(xutils.as_cache_tuple(single), (single,))
        items = [single, torch.zeros(1)]
        self.assertEqual(xutils.as_cache_tuple(items), (single, torch.zeros(1)))
        pair = (single, single)
        self.assertEqual(xutils.as_cache_tuple(pair), pair)

    def test_transform_weights_skips_placeholders(self):
        real = torch.ones(2, 2)
        dummy = torch.empty(0)
        seen = []

        def double(tensor):
            seen.append(tensor)
            return tensor * 2

        result = xutils.transform_weights([real, dummy], double)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(result[0], real * 2))
        # The placeholder is passed through untouched.
        self.assertIs(result[1], dummy)


class TestTensorRepr(unittest.TestCase):
    def test_bool_follows_nonempty_tensor_semantics(self):
        self.assertFalse(xutils._TensorRepr(torch.empty(0)))
        self.assertTrue(xutils._TensorRepr(torch.ones(1)))
        # Sequences are false only when every tensor is empty.
        self.assertFalse(xutils._TensorRepr([torch.empty(0), torch.empty(2, 0)]))
        self.assertTrue(xutils._TensorRepr([torch.empty(0), torch.ones(1)]))
        self.assertFalse(xutils._TensorRepr([[torch.empty(0)], [torch.empty(1, 0)]]))
        self.assertTrue(xutils._TensorRepr([[torch.empty(0)], [torch.ones(2)]]))
        # Non-tensor values are always truthy.
        self.assertTrue(xutils._TensorRepr(42))
        self.assertTrue(xutils._TensorRepr([1, 2]))

    def test_single_tensor_repr_layout(self):
        t = torch.zeros(2, 3)
        self.assertEqual(repr(xutils._TensorRepr(t)), "Tensor(shape=(2, 3), dtype=float32)")
        # Non-contiguous tensors also report their strides.
        strided = torch.arange(8)[::2]
        self.assertEqual(
            repr(xutils._TensorRepr(strided)),
            "Tensor(shape=(4,), stride=(2,), dtype=int64)",
        )

    def test_empty_and_flat_list_reprs(self):
        self.assertEqual(repr(xutils._TensorRepr([])), "TensorList(len=0)")
        items = [torch.zeros(2), torch.ones(3)]
        expected = (
            "TensorList(len=2, items=[Tensor(shape=(2,), dtype=float32), "
            "Tensor(shape=(3,), dtype=float32)])"
        )
        self.assertEqual(repr(xutils._TensorRepr(items)), expected)

    def test_two_dimensional_list_repr(self):
        grid = [[torch.zeros(1, 2)], [torch.ones(1)]]
        text = repr(xutils._TensorRepr(grid))
        self.assertTrue(text.startswith("TensorList2D(len=2, items=["))
        self.assertIn("TensorList(len=1, items=[Tensor(shape=(1, 2), dtype=float32)])", text)
        self.assertEqual(repr(xutils._TensorRepr([[]])), "TensorList2D(len=1, items=[TensorList(len=0)])")

    def test_pruning_caps_items_and_collapses_duplicates(self):
        tensors = [torch.zeros(1), torch.ones(1), torch.full((1,), 2.0), torch.full((1,), 3.0)]
        repr_obj = xutils._TensorRepr(tensors, max_it=2)
        text = repr(repr_obj)
        # Only the first two items plus an ellipsis survive.
        self.assertIn("TensorList(len=4, items=[Tensor(shape=(1,), dtype=float32), ", text)
        self.assertTrue(text.endswith("...])"))
        # max_it <= 0 shows everything.
        full = repr(xutils._TensorRepr(tensors, max_it=0))
        self.assertNotIn("...", full)
        self.assertEqual(full.count("Tensor(shape=(1,)"), 4)

    def test_duplicate_entries_collapse_to_ellipsis(self):
        empty = torch.empty(0)
        other = torch.ones(1)
        text = repr(xutils._TensorRepr([empty, other, empty], max_it=3))
        # The repeated repr is replaced by a single ellipsis marker.
        self.assertEqual(text.count("..."), 1)
        self.assertIn("Tensor(shape=(0,), dtype=float32)", text)

    def test_non_tensor_values_use_stdlib_repr(self):
        self.assertEqual(repr(xutils._TensorRepr(42)), "42")
        self.assertEqual(repr(xutils._TensorRepr("abc")), "'abc'")


class _FakeModel(xutils.AttributeSetterMixin):
    """Mixin applied to a plain object: every attribute is 'missing'."""


class _SlotModel(xutils.AttributeSetterMixin):
    __slots__ = ("num_experts", "dtype")


class TestAttributeSetterMixin(unittest.TestCase):
    def test_missing_attribute_warns_by_default(self):
        model = _FakeModel()
        logger = MagicMock()
        with patch.object(_FakeModel, "_logger", logger):
            model.some_missing_attr = "hello"
        logger.warning.assert_called_once()
        self.assertIn("some_missing_attr", logger.warning.call_args[0][2])
        # Nothing was stored anywhere.
        self.assertFalse(hasattr(model, "some_missing_attr"))

    def test_missing_attribute_raise_and_ignore_modes(self):
        model = _FakeModel()
        with patch.object(_FakeModel, "_on_missing_attr", "raise"):
            with self.assertRaises(AttributeError):
                model.nope = 1

        logger = MagicMock()
        ignoring = _FakeModel()
        with patch.object(_FakeModel, "_on_missing_attr", "ignore"), patch.object(_FakeModel, "_logger", logger):
            ignoring.nope = 1
        logger.warning.assert_not_called()

    def test_missing_logger_never_raises(self):
        model = _FakeModel()
        with patch.object(_FakeModel, "_logger", None):
            model.nope = 1  # warn mode without a logger is a no-op

    def test_existing_attributes_are_stored(self):
        model = _SlotModel()
        model.num_experts = 42
        model.dtype = torch.float32
        self.assertEqual(model.num_experts, 42)
        self.assertEqual(model.dtype, torch.float32)

    def test_condition_gates_assignment_and_yields_self(self):
        model = _SlotModel()
        with model.condition(lambda v: isinstance(v, int) and v > 0) as ctx:
            self.assertIs(ctx, model)
            model.num_experts = 100
            model.num_experts = -1  # blocked by the condition
        self.assertEqual(model.num_experts, 100)
        # The condition is restored after the context exits.
        model.num_experts = -5
        self.assertEqual(model.num_experts, 100)

    def test_nested_conditions_combine_with_and(self):
        model = _SlotModel()
        with model.condition(lambda v: v > 0):
            with model.condition(lambda v: v < 1000):
                model.num_experts = 50  # passes both
                model.num_experts = 2000  # blocked by the inner condition
            # The inner condition is gone; the outer still applies.
            model.num_experts = 300
            model.num_experts = -1
        self.assertEqual(model.num_experts, 300)

    def test_condition_restored_after_exception(self):
        model = _SlotModel()
        with self.assertRaises(RuntimeError):
            with model.condition(lambda v: False):
                raise RuntimeError("boom")
        model.num_experts = 7
        self.assertEqual(model.num_experts, 7)

    def test_conditions_are_thread_local(self):
        first, second = _SlotModel(), _SlotModel()
        with first.condition(lambda v: False):
            second.num_experts = 3  # other instances are unaffected
        self.assertEqual(second.num_experts, 3)
        with first.condition(lambda v: False):
            first.num_experts = 1
        self.assertFalse(hasattr(first, "num_experts"))

    def test_mixin_must_be_first_parent(self):
        with self.assertRaises(TypeError):

            class Bad(_SlotModel, xutils.AttributeSetterMixin):
                pass

    def test_repr_lists_public_state(self):
        model = _SlotModel()
        model.num_experts = 8
        model.dtype = "float32"
        text = repr(model)
        self.assertTrue(text.startswith("_SlotModel("))
        self.assertIn("num_experts=8", text)
        self.assertIn("dtype='float32'", text)


class TestNestedAttrAccess(unittest.TestCase):
    def setUp(self):
        self.obj = SimpleNamespace(a=SimpleNamespace(b=SimpleNamespace(c=7)), leaf=3)

    def test_nested_path_resolution(self):
        self.assertEqual(xutils.get_nested_attr(self.obj, "a", "b", "c"), 7)
        self.assertEqual(xutils.get_nested_attr(self.obj, "leaf"), 3)
        # No attributes returns the root itself.
        self.assertIs(xutils.get_nested_attr(self.obj), self.obj)

    def test_missing_path_returns_default(self):
        self.assertIsNone(xutils.get_nested_attr(self.obj, "a", "missing", "c"))
        self.assertEqual(xutils.get_nested_attr(self.obj, "nope", default=-1), -1)
        self.assertEqual(xutils.get_nested_attr(self.obj, "a", default="fallback"), self.obj.a)

    def test_raises_mode_reports_full_path(self):
        with self.assertRaisesRegex(AttributeError, r"has no attribute a\.missing\.c"):
            xutils.get_nested_attr(self.obj, "a", "missing", "c", raises=True)

    def test_dotted_attr_wrapper(self):
        self.assertEqual(xutils.get_dotted_attr(self.obj, "a.b.c"), 7)
        self.assertIsNone(xutils.get_dotted_attr(self.obj, "a.b.nope"))
        self.assertEqual(xutils.get_dotted_attr(self.obj, "x.y", default=0), 0)
        with self.assertRaises(AttributeError):
            xutils.get_dotted_attr(self.obj, "x.y", raises=True)


class _Layer(nn.Module):
    def __init__(self, dim=4, with_q_norm=False, with_shards=False):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(dim, dim, bias=False)
        if with_q_norm:
            self.self_attn.q_norm = nn.Parameter(torch.ones(dim))
        if with_shards:
            self.shards = [nn.Parameter(torch.full((dim,), float(i))) for i in range(3)]
            self.n_keep = 2


class TestGetLayerWeights(unittest.TestCase):
    def test_dotted_extraction_across_layers(self):
        layers = [_Layer(), _Layer()]
        weights = xutils.get_layer_weights(layers, "self_attn.q_proj.weight")
        self.assertEqual(len(weights), 2)
        for layer, weight in zip(layers, weights):
            self.assertTrue(torch.equal(weight, layer.self_attn.q_proj.weight))

    def test_candidate_fallback_on_missing_attr(self):
        layers = [_Layer(with_q_norm=True)]
        weights = xutils.get_layer_weights(
            layers, "self_attn.absent.weight", "self_attn.q_norm.weight"
        )
        self.assertEqual(len(weights), 1)
        self.assertTrue(torch.equal(weights[0], layers[0].self_attn.q_norm))

    def test_no_candidate_returns_empty_list(self):
        self.assertEqual(xutils.get_layer_weights([_Layer()], "self_attn.absent.weight"), [])

    def test_non_string_attr_raises_type_error(self):
        with self.assertRaises(TypeError):
            xutils.get_layer_weights([_Layer()], 42)

    def test_mask_preserves_length_and_fills_placeholders(self):
        layers = [_Layer(), _Layer(with_q_norm=True), _Layer()]
        mask = [True, False, True]
        weights = xutils.get_layer_weights(layers, "self_attn.q_norm.weight", mask=mask)
        self.assertEqual(len(weights), 3)
        # Masked-in layer without the attribute, and the masked-out layer,
        # both receive the placeholder.
        self.assertTrue(xutils.is_dummy_tensor(weights[0]))
        self.assertTrue(torch.equal(weights[1], layers[1].self_attn.q_norm))
        self.assertTrue(xutils.is_dummy_tensor(weights[2]))

    def test_mask_requires_bools_of_matching_length(self):
        layers = [_Layer(), _Layer()]
        with self.assertRaisesRegex(ValueError, "same length"):
            xutils.get_layer_weights(layers, "self_attn.q_proj.weight", mask=[True])
        with self.assertRaisesRegex(ValueError, "list of booleans"):
            xutils.get_layer_weights(layers, "self_attn.q_proj.weight", mask=[1, 0])

    def test_mask_and_flattening_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "Cannot specify both"):
            xutils.get_layer_weights(
                [_Layer()], "self_attn.q_proj.weight", mask=[True], secondary_flattening="n_keep"
            )

    def test_secondary_flattening_by_count_attribute(self):
        layers = [_Layer(with_shards=True), _Layer(with_shards=True)]
        weights = xutils.get_layer_weights(
            layers, "self_attn.shards", secondary_flattening="n_keep"
        )
        # Each layer keeps its first 2 of 3 shard parameters.
        self.assertEqual(len(weights), 4)
        self.assertTrue(torch.equal(weights[0], layers[0].shards[0]))
        self.assertTrue(torch.equal(weights[1], layers[0].shards[1]))

    def test_secondary_flattening_by_slice(self):
        layers = [_Layer(with_shards=True)]
        weights = xutils.get_layer_weights(layers, "self_attn.shards", secondary_flattening=slice(1, 3))
        self.assertEqual(len(weights), 2)
        self.assertTrue(torch.equal(weights[0], layers[0].shards[1]))
        self.assertTrue(torch.equal(weights[1], layers[0].shards[2]))

    def test_invalid_secondary_flattening_type(self):
        with self.assertRaisesRegex(ValueError, "Invalid type for secondary_flattening"):
            xutils.get_layer_weights([_Layer()], "self_attn.shards", secondary_flattening=3)

    def test_post_processor_skips_dummy_placeholders(self):
        layers = [_Layer(), _Layer()]
        calls = []

        def double(tensor):
            calls.append(tensor)
            return tensor * 2

        weights = xutils.get_layer_weights(
            layers, "self_attn.q_norm.weight", mask=[True, False], post_processor=double
        )
        # Only the real weight goes through the transform.
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(weights[0], layers[0].self_attn.q_norm * 2))
        self.assertTrue(xutils.is_dummy_tensor(weights[1]))

    def test_non_contiguous_weights_are_rejected(self):
        layer = _Layer()
        # Replace the weight with a transposed (non-contiguous) view.
        with torch.no_grad():
            layer.self_attn.q_proj.weight = nn.Parameter(torch.randn(4, 4).t())
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            xutils.get_layer_weights([layer], "self_attn.q_proj.weight")
        # The check can be disabled explicitly.
        weights = xutils.get_layer_weights([layer], "self_attn.q_proj.weight", check_is_contiguous=False)
        self.assertFalse(weights[0].is_contiguous())


class TestXliteModelWrappers(unittest.TestCase):
    def test_wrappers_extend_extension_bases(self):
        self.assertTrue(issubclass(xutils.XModel, xutils.Model))
        self.assertTrue(issubclass(xutils.XModelConfig, xutils.ModelConfig))
        self.assertTrue(issubclass(xutils.XModel, xutils.AttributeSetterMixin))


if __name__ == "__main__":
    unittest.main()