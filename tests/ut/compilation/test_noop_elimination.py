# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from vllm_ascend.compilation.passes.noop_elimination import NoOpEliminationPass


def _make_pass() -> NoOpEliminationPass:
    return NoOpEliminationPass.__new__(NoOpEliminationPass)


def _meta_val(shape: tuple, dtype: torch.dtype = torch.float16) -> SimpleNamespace:
    return SimpleNamespace(shape=shape, dtype=dtype)


@pytest.mark.parametrize(
    ("op", "target"),
    [
        ("call_method", "view"),
        ("call_method", "reshape"),
        ("call_function", torch.ops.aten.view.default),
        ("call_function", torch.ops.aten.reshape.default),
    ],
)
@pytest.mark.parametrize("as_graph_module", [False, True])
def test_eliminates_same_shape_and_dtype_view_like_nodes(op, target, as_graph_module):
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((4, 8), torch.bfloat16)

    args = (x, [4, 8]) if op == "call_function" else (x, 4, 8)
    view_node = graph.create_node(op, target, args=args)
    view_node.meta["val"] = _meta_val((4, 8), torch.bfloat16)
    out = graph.output(view_node)

    pass_ = _make_pass()
    graph_or_gm = fx.GraphModule(torch.nn.Module(), graph) if as_graph_module else graph
    pass_(graph_or_gm)

    nodes = list(graph.nodes)
    assert view_node not in nodes
    assert out.args == (x,)


@pytest.mark.parametrize("target_dtype", [torch.int16, torch.bfloat16])
def test_preserves_same_shape_dtype_view_bitcast(target_dtype):
    """x.view(new_dtype) with identical shape reinterprets bits and is not a no-op."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((4, 8), torch.float16)

    bitcast = graph.call_method("view", args=(x, target_dtype))
    bitcast.meta["val"] = _meta_val((4, 8), target_dtype)
    out = graph.output(bitcast)

    _make_pass()(graph)

    assert bitcast in list(graph.nodes)
    assert out.args == (bitcast,)

    # Verify runtime execution also preserves the reinterpreted dtype.
    gm = fx.GraphModule(torch.nn.Module(), graph)
    inp = torch.randn(4, 8).to(dtype=torch.float16)
    result = gm(inp)
    assert result.dtype == target_dtype
    assert torch.equal(result, inp.view(target_dtype))


@pytest.mark.parametrize("output_shape", [(2, 16), (32,), (4, 4, 2)])
def test_preserves_shape_changing_views(output_shape):
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((4, 8), torch.float16)

    reshaped = graph.call_function(torch.ops.aten.reshape.default, args=(x, list(output_shape)))
    reshaped.meta["val"] = _meta_val(output_shape, torch.float16)
    out = graph.output(reshaped)

    _make_pass()(graph)

    assert reshaped in list(graph.nodes)
    assert out.args == (reshaped,)


def test_eliminates_chained_noop_views():
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((4, 8), torch.float16)

    v1 = graph.call_method("view", args=(x, 4, 8))
    v1.meta["val"] = _meta_val((4, 8), torch.float16)
    v2 = graph.call_function(torch.ops.aten.reshape.default, args=(v1, [4, 8]))
    v2.meta["val"] = _meta_val((4, 8), torch.float16)
    out = graph.output(v2)

    _make_pass()(graph)

    nodes = list(graph.nodes)
    assert v1 not in nodes
    assert v2 not in nodes
    assert out.args == (x,)


def test_symbolic_shapes_eliminate_equal_and_preserve_unknown():
    shape_env = ShapeEnv()
    s0 = shape_env.create_unbacked_symint()
    s1 = shape_env.create_unbacked_symint()

    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((s0, 16), torch.bfloat16)

    same_sym = graph.call_function(torch.ops.aten.view.default, args=(x, [s0, 16]))
    same_sym.meta["val"] = _meta_val((s0, 16), torch.bfloat16)

    unknown_sym = graph.call_function(torch.ops.aten.view.default, args=(same_sym, [s1, 16]))
    unknown_sym.meta["val"] = _meta_val((s1, 16), torch.bfloat16)

    out = graph.output(unknown_sym)

    _make_pass()(graph)

    nodes = list(graph.nodes)
    assert same_sym not in nodes
    assert unknown_sym in nodes
    assert unknown_sym.args[0] is x
    assert out.args == (unknown_sym,)


def test_skips_nodes_with_missing_meta_empty_args_or_non_node_input():
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = _meta_val((4, 8), torch.float16)

    missing_meta = graph.call_method("view", args=(x, 4, 8))
    non_node_input = graph.call_function(torch.ops.aten.reshape.default, args=(123, [4, 8]))
    non_node_input.meta["val"] = _meta_val((4, 8), torch.float16)
    empty_args = graph.call_function(torch.ops.aten.view.default, args=())
    empty_args.meta["val"] = _meta_val((4, 8), torch.float16)
    no_dtype_meta = graph.call_method("reshape", args=(x, 4, 8))
    no_dtype_meta.meta["val"] = SimpleNamespace(shape=(4, 8))
    other_op = graph.call_function(torch.ops.aten.relu.default, args=(x,))
    other_op.meta["val"] = _meta_val((4, 8), torch.float16)
    graph.output((missing_meta, non_node_input, empty_args, no_dtype_meta, other_op))

    _make_pass()(graph)

    nodes = list(graph.nodes)
    for node in (missing_meta, non_node_input, empty_args, no_dtype_meta, other_op):
        assert node in nodes
