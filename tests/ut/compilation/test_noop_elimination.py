# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the no-op view elimination compilation pass.

Builds raw :mod:`torch.fx` graphs with stand-in ``val`` metadata (only a
``shape`` attribute is read) and pins the view detection, the dimension
equivalence gate and the rewiring/erasure behaviour of the pass.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.fx

from vllm_ascend.compilation.passes import noop_elimination
from vllm_ascend.compilation.passes.noop_elimination import NoOpEliminationPass


def _make_pass() -> NoOpEliminationPass:
    # The pass keeps no instance state; skip the VllmInductorPass constructor.
    return object.__new__(NoOpEliminationPass)


def _fake_meta(shape):
    return SimpleNamespace(shape=list(shape))


def _build_graph(
    *,
    output_shape=(2, 3),
    op="call_method",
    target="view",
    view_meta=True,
    node_input=True,
    input_meta=True,
):
    graph = torch.fx.Graph()
    placeholder_meta = {"val": _fake_meta((2, 3))} if input_meta else {}
    x = graph.create_node("placeholder", "x", meta=placeholder_meta)
    view_args = (x,) if node_input else ("literal",)
    view_meta_dict = {"val": _fake_meta(output_shape)} if view_meta else {}
    view = graph.create_node(op, target, args=view_args, meta=view_meta_dict)
    out = graph.create_node("call_function", torch.ops.aten.sin.default, args=(view,))
    return graph, x, view, out


class TestIsViewLike(unittest.TestCase):
    def test_method_and_aten_view_targets(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")

        def node(op, target):
            return graph.create_node(op, target, args=(x,))

        self.assertTrue(NoOpEliminationPass._is_view_like(node("call_method", "view")))
        self.assertTrue(NoOpEliminationPass._is_view_like(node("call_method", "reshape")))
        self.assertTrue(
            NoOpEliminationPass._is_view_like(node("call_function", torch.ops.aten.view.default))
        )
        self.assertTrue(
            NoOpEliminationPass._is_view_like(node("call_function", torch.ops.aten.reshape.default))
        )

    def test_non_view_targets_are_not_view_like(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x")
        self.assertFalse(NoOpEliminationPass._is_view_like(graph.create_node("call_method", "permute", args=(x,))))
        self.assertFalse(NoOpEliminationPass._is_view_like(graph.create_node("call_method", "slice", args=(x,))))
        self.assertFalse(
            NoOpEliminationPass._is_view_like(graph.create_node("call_function", torch.ops.aten.sin.default, args=(x,)))
        )
        # Placeholder and module calls are never view-like.
        self.assertFalse(NoOpEliminationPass._is_view_like(x))
        self.assertFalse(NoOpEliminationPass._is_view_like(graph.create_node("call_module", "linear", args=(x,))))


class TestDimensionEquivalence(unittest.TestCase):
    def test_dims_equivalent_compares_static_values(self):
        self.assertTrue(NoOpEliminationPass._dims_equivalent(2, 2))
        self.assertFalse(NoOpEliminationPass._dims_equivalent(2, 3))

    def test_all_dims_equivalent_rejects_rank_mismatch(self):
        pass_obj = _make_pass()
        self.assertTrue(pass_obj._all_dims_equivalent((2, 3), (2, 3)))
        self.assertTrue(pass_obj._all_dims_equivalent((), ()))
        # Same element count but different ranks.
        self.assertFalse(pass_obj._all_dims_equivalent((2, 3), (6,)))
        # Same rank but one differing dimension.
        self.assertFalse(pass_obj._all_dims_equivalent((2, 3), (2, 4)))
        # Generators are accepted as iterables.
        self.assertTrue(pass_obj._all_dims_equivalent(iter((4,)), iter((4,))))


class TestNoOpEliminationCall(unittest.TestCase):
    def test_equivalent_view_is_removed_and_rewired(self):
        graph, x, view, out = _build_graph()
        with patch.object(noop_elimination, "logger") as logger:
            _make_pass()(graph)
        # The consumer now reads the placeholder directly.
        self.assertIs(out.args[0], x)
        self.assertNotIn(view, list(graph.nodes))
        logger.debug.assert_called_once_with("NoOpEliminationPass removed %s no-op views", 1)

    def test_aten_function_view_is_removed(self):
        graph, x, view, out = _build_graph(op="call_function", target=torch.ops.aten.reshape.default)
        _make_pass()(graph)
        self.assertIs(out.args[0], x)
        self.assertNotIn(view, list(graph.nodes))

    def test_shape_mismatch_keeps_the_view(self):
        graph, x, view, out = _build_graph(output_shape=(6,))
        with patch.object(noop_elimination, "logger") as logger:
            _make_pass()(graph)
        self.assertIs(out.args[0], view)
        self.assertIn(view, list(graph.nodes))
        logger.debug.assert_called_once_with("NoOpEliminationPass removed %s no-op views", 0)

    def test_missing_val_metadata_keeps_the_view(self):
        graph, x, view, out = _build_graph(view_meta=False)
        _make_pass()(graph)
        self.assertIs(out.args[0], view)

    def test_missing_input_metadata_keeps_the_view(self):
        graph, x, view, out = _build_graph(input_meta=False)
        _make_pass()(graph)
        self.assertIs(out.args[0], view)

    def test_metadata_without_shape_keeps_the_view(self):
        graph = torch.fx.Graph()
        x = graph.create_node("placeholder", "x", meta={"val": _fake_meta((2, 3))})
        # The output val exists but exposes no shape attribute.
        view = graph.create_node("call_method", "view", args=(x,), meta={"val": object()})
        graph.create_node("call_function", torch.ops.aten.sin.default, args=(view,))
        _make_pass()(graph)
        self.assertIn(view, list(graph.nodes))

    def test_non_node_input_keeps_the_view(self):
        graph, x, view, out = _build_graph(node_input=False)
        _make_pass()(graph)
        self.assertIs(out.args[0], view)

    def test_non_view_ops_are_untouched(self):
        graph, x, view, out = _build_graph(target="permute")
        _make_pass()(graph)
        self.assertIs(out.args[0], view)
        self.assertIn(view, list(graph.nodes))

    def test_accepts_graph_wrapper_objects(self):
        graph, x, view, out = _build_graph()
        wrapper = SimpleNamespace(graph=graph)
        _make_pass()(wrapper)
        self.assertIs(out.args[0], x)
        self.assertNotIn(view, list(graph.nodes))


if __name__ == "__main__":
    unittest.main()