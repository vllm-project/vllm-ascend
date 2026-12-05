# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import importlib.util
import operator
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch._inductor.pattern_matcher as pm
from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config import VllmConfig

from vllm_ascend.compilation import graph_fusion_pass_manager as managers
from vllm_ascend.ops.triton.pad_rows import pad_rows


@torch.library.custom_op("row_padding_test::write_output", mutates_args=("output",))
def _write_output(x: torch.Tensor, output: torch.Tensor) -> None:
    output.copy_(x)


@_write_output.register_fake
def _write_output_fake(x, output):
    return None


def _reference_padding(x, pad_rows):
    return torch.cat((x, x.new_zeros((pad_rows, x.shape[1]))))


@pytest.fixture
def patterns(monkeypatch):
    stubbed = importlib.util.find_spec("npugraph_ex") is None and importlib.util.find_spec("torchair") is None
    if stubbed:
        monkeypatch.setitem(sys.modules, "npugraph_ex", MagicMock())
    module = importlib.import_module("vllm_ascend.compilation.passes.output_row_padding")
    base = importlib.import_module("vllm_ascend.compilation.passes.base_pattern")
    backend = pm.PatternMatcherPass()
    registrations = []

    def register_backend(**kwargs):
        pm.register_replacement(**kwargs, trace_fn=pm.fwd_only, pass_dicts=backend)
        registrations.append(kwargs)

    monkeypatch.setattr(base, "_registered_patterns", set())
    monkeypatch.setattr(base.nge, "register_replacement", register_backend)
    monkeypatch.setattr(module, "get_tp_group", lambda: SimpleNamespace(world_size=16, unique_name="tp:0"))
    monkeypatch.setattr(module, "pad_rows", _reference_padding)
    config = VllmConfig()
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    config.device_config.device = torch.device("cpu")
    return module, config, backend, registrations


def _graph(
    rows=2,
    pad_rows=14,
    *,
    value=0.0,
    dim=0,
    group="tp:0",
    buffer=True,
    device="npu:0",
    stream=None,
    extra_reader=False,
    functionalized=False,
):
    graph = torch.fx.Graph()
    fake = FakeTensorMode()

    def call(target, args, shape, kwargs=None):
        node = graph.call_function(target, args, kwargs or {})
        with fake:
            node.meta["val"] = torch.empty(shape, dtype=torch.bfloat16)
        return node

    x = graph.placeholder("x")
    with fake:
        x.meta["val"] = torch.empty((rows, 8), dtype=torch.bfloat16)
    source = x
    if buffer:
        output = call(
            torch.ops.aten.empty.memory_format,
            ([rows, 8],),
            (rows, 8),
            {"device": device, "dtype": torch.bfloat16},
        )
        if functionalized:
            written = graph.call_function(
                auto_functionalized_v2,
                (torch.ops.row_padding_test.write_output.default,),
                {"x": x, "_output_base_index": 0, "_all_bases": [output]},
            )
            output = call(operator.getitem, (written, 1), (rows, 8))
        else:
            call(torch.ops.aten.copy_.default, (output, x), (rows, 8))
        detached = call(torch.ops.aten.detach.default, (output,), (rows, 8))
        source = call(torch.ops.aten.reshape.default, (detached, [-1, 8]), (rows, 8))
    padded = call(torch.ops.aten.constant_pad_nd.default, (source, [0, 0, 0, pad_rows], value), (rows + pad_rows, 8))
    reduced = call(torch.ops.vllm.reduce_scatter.default, (padded, dim, 16, group), ((rows + pad_rows) // 16, 8))
    if stream is not None:
        padded.meta["stream_label"] = stream
    graph.output((reduced, padded) if extra_reader else reduced)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize(
    "backend_name,rows,pad_rows,functionalized",
    [
        ("fx", 2, 14, False),
        ("fx", 2, 14, True),
        ("npugraph_ex", 2, 14, False),
        ("npugraph_ex", 2, 14, True),
        ("fx", 15, 1, False),
        ("fx", 16, 0, False),
    ],
)
def test_pattern_hits_and_preserves_output(patterns, backend_name, rows, pad_rows, functionalized):
    module, config, backend, _ = patterns
    fusion = module.OutputRowPaddingPass(config)
    matcher = fusion.pattern_match_passes if backend_name == "fx" else backend
    graph = _graph(rows, pad_rows, functionalized=functionalized)
    assert matcher.apply(graph.graph) == int(pad_rows > 0)
    if pad_rows > 0:
        assert any(node.target == torch.ops.aten.cat.default for node in graph.graph.nodes)
    # Compare every row; the two-card test covers the collective itself.
    for node in list(graph.graph.nodes):
        if node.target == torch.ops.aten.empty.memory_format:
            node.kwargs = {**node.kwargs, "device": "cpu"}
        if node.target == torch.ops.vllm.reduce_scatter.default:
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
    graph.graph.lint()
    graph.recompile()
    x = torch.arange(rows * 8, dtype=torch.bfloat16).reshape(rows, 8)
    expected = torch.nn.functional.pad(x, (0, 0, 0, pad_rows))
    torch.testing.assert_close(graph(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend_name,kwargs",
    [
        ("fx", {"value": 1.0}),
        ("fx", {"value": -0.0}),
        ("fx", {"dim": 1}),
        ("fx", {"group": "tp:1"}),
        ("fx", {"buffer": False}),
        ("fx", {"device": "cpu"}),
        ("fx", {"extra_reader": True}),
        ("npugraph_ex", {"device": "cpu"}),
        ("npugraph_ex", {"stream": 1}),
    ],
)
def test_unrelated_patterns_are_preserved(patterns, backend_name, kwargs):
    module, config, backend, _ = patterns
    fusion = module.OutputRowPaddingPass(config)
    matcher = fusion.pattern_match_passes if backend_name == "fx" else backend
    assert matcher.apply(_graph(**kwargs).graph) == 0


def test_each_graph_gets_patterns(patterns):
    module, config, _, registrations = patterns
    for _ in range(2):
        fusion = module.OutputRowPaddingPass(config)
        assert fusion.pattern_match_passes.apply(_graph().graph) == 1
    assert len(registrations) == 1


def test_manager_registers_row_padding(patterns, monkeypatch):
    module, config, backend, _ = patterns
    config.parallel_config.tensor_parallel_size = 16
    options = SimpleNamespace(fuse_norm_quant=False, fuse_qknorm_rope=False, fuse_muls_add=False)
    monkeypatch.setattr(
        "vllm_ascend.ascend_config.get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=options)
    )
    monkeypatch.setattr(managers, "HAS_TRITON", True)
    monkeypatch.setattr(managers, "enable_sp", lambda config: False)
    manager = managers.GraphFusionPassManager()
    manager.configure(config)
    assert len(manager.passes) == 1
    assert isinstance(manager.passes[0], module.OutputRowPaddingPass)
    assert backend.apply(_graph().graph) == 1


@pytest.mark.parametrize(
    "has_triton,shape,requires_grad",
    [(False, (6, 4), False), (True, (6, 4), True), (True, (2, 3, 4), False)],
    ids=["no-triton", "gradient", "higher-rank"],
)
def test_padding_fallback(monkeypatch, has_triton, shape, requires_grad):
    monkeypatch.setattr("vllm_ascend.ops.triton.pad_rows.HAS_TRITON", has_triton)
    x = torch.arange(24, dtype=torch.float32).reshape(shape).requires_grad_(requires_grad)
    y = pad_rows(x, 2)
    gold = torch.nn.functional.pad(x, (0, 0, 0, 2))
    assert torch.equal(y, gold)
    assert y.data_ptr() != x.data_ptr()
    if requires_grad:
        assert torch.equal(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))
