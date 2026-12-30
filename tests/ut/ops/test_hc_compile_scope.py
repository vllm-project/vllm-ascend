# SPDX-License-Identifier: Apache-2.0

import ast
import contextvars
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch


def test_hc_scope_fullgraph_and_eager():
    s = (Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py").read_text()
    t = ast.parse(s)
    f = next(x for x in t.body if isinstance(x, ast.FunctionDef) and x.name == "_hc_decomposed_scope_active")
    state = contextvars.ContextVar("capture", default=False)
    ns = {"torch": torch, "_in_aclgraph_capture_or_warmup": lambda: state.get()}
    exec(compile(ast.Module(body=[f], type_ignores=[]), "production_hc_guard", "exec"), ns)
    guard = ns["_hc_decomposed_scope_active"]
    assert guard() is False
    token = state.set(True)
    assert guard() is True
    state.reset(token)

    def fn(x):
        return x + 1 if guard() else x - 1

    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    assert torch.equal(compiled(torch.ones(3)), torch.full((3,), 2.0))


def test_hc_combine_mix_dynamic_dispatch(monkeypatch):
    """Dispatch by concrete rows at runtime and preserve residual rows through padding."""
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/hc.py"
    names = {
        "_valid_hc_residual_offset",
        "_can_prepare_hc_prefill_mix",
        "_try_hc_prefill",
        "_hc_combine_mix",
        "_hc_combine_mix_fake",
        "_textgr_mix",
    }
    nodes = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    streams, hidden, rank, down_cols = 4, 32, 16, 32
    width = streams * hidden

    def outputs(x, block, injection, gamma, down, up, eps):
        return x.clone(), x[:, :hidden].clone(), x[:, : streams if down.shape[0] > rank else 0].clone()

    def textgr(x, down, up, *, w_gate, **kwargs):
        assert down.shape == (rank, width)
        if w_gate is None:
            return (x[..., :hidden].clone(),)
        assert w_gate.shape == (streams, width) and w_gate.storage_offset() == rank * width
        return x[..., :hidden].clone(), x[..., :streams].clone()

    prefill, fallback = Mock(side_effect=outputs), Mock(side_effect=textgr)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "text_gated_residual", fallback, raising=False)
    scope = {
        "torch": torch,
        "_hc_prefill_supported": lambda: True,
        "hc_prefill": SimpleNamespace(
            supports_mix_columns=lambda *_: True,
            supports_mix_rows=lambda rows, width, rank: rows >= 3072,
            _launch_mix=prefill,
        ),
        "is_internal_npu_format": lambda t: False,
        "_hc_dense_input": lambda t: t,
        "_hc_combine_final": lambda x, *_: x.clone(),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)

    # Bind the production runtime dispatcher and fake implementation without an NPU.
    op = torch.library.custom_op(
        "hc_compile_test::combine_mix", scope["_hc_combine_mix"], mutates_args=(), device_types="cpu"
    )
    op.register_fake(scope["_hc_combine_mix_fake"])
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def run(*inputs):
        result = op(*inputs, 1e-6)
        return result, tuple(t.shape for t in result)

    compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
    gamma = torch.empty(width, dtype=torch.float32)
    down = torch.empty(down_cols, width, dtype=torch.bfloat16)
    up = torch.empty(width, rank, dtype=torch.bfloat16)
    for rows, block_rows, expect_prefill, final in [
        (1024, 1024, False, False),
        (3073, 3073, True, False),
        (6144, 6144, True, False),
        (3073, 3072, False, False),
        (3073, 3073, True, True),
        (3073, 3072, False, True),
        (1024, 1024, False, True),
    ]:
        prefill.reset_mock()
        fallback.reset_mock()
        residual = down.new_empty((rows, width))
        block = down.new_empty((block_rows, hidden))
        injection = down.new_empty((rows, streams))
        result, shapes = compiled(residual, block, injection, gamma, down[:rank] if final else down, up)
        assert prefill.called is expect_prefill
        assert fallback.called is not expect_prefill
        expected = (residual.shape, (rows, hidden), (rows, 0 if final else streams))
        assert shapes == tuple(t.shape for t in result) == expected
        if fallback.called:
            assert (fallback.call_args.kwargs["w_gate"] is None) == final
        # Dynamo can guard on row equality and trace a second graph for a partial block.
        if rows == block_rows and not final:
            assert len(graphs) == 1
