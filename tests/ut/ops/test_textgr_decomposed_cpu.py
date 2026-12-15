# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify the decomposed TextGR contract without importing vLLM on the host."""

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    "rows,width,channels,rank", [(1, 11, 3, 7), (8, 32, 4, 16), (12, 32, 4, 16), (16, 32, 4, 16), (19, 73, 2, 33)]
)
@pytest.mark.parametrize("with_gate", [False, True])
def test_textgr_decomposition_preserves_bf16_boundaries(rows, width, channels, rank, with_gate):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_textgr_decomposed_mix"
    )

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        return (x.float() * gate.float().sigmoid()).reshape(rows, count, width).mean(1).to(x.dtype)

    scope = {"torch": torch, "F": F, "_hc_silu": hc_silu, "_hc_gate_mix": hc_gate_mix}
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"
    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), scope)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    rng = torch.Generator().manual_seed(319)
    hidden = width * channels
    normalized = torch.randn((rows, hidden), generator=rng, dtype=torch.bfloat16) * 0.2
    # Keep the disposable fused down/gate padding poisoned to detect accidental use.
    down = torch.randn((rank + (channels + 3 if with_gate else 0), hidden), generator=rng, dtype=torch.bfloat16)
    down *= 0.1
    if with_gate:
        down[rank + channels :] = torch.nan
    up = torch.randn((hidden, rank), generator=rng, dtype=torch.bfloat16) * 0.1
    mixed, injection = scope[node.name](normalized, down, up, rank, channels, with_gate)
    rank_ref = F.linear(normalized.double(), down[:rank].double()).to(normalized.dtype)
    divided = rank_ref.double() / channels
    activated_ref = (divided * divided.sigmoid()).to(normalized.dtype)
    gate_ref = F.linear(activated_ref.double(), up.double()).to(normalized.dtype).double().sigmoid()
    mixed_ref = (normalized.double() * gate_ref).reshape(rows, channels, width).mean(1).to(normalized.dtype)
    torch.testing.assert_close(mixed, mixed_ref, atol=1e-4, rtol=8e-3)
    if with_gate:
        logits_ref = F.linear(normalized.double(), down[rank : rank + channels].double()).to(normalized.dtype)
        injection_ref = (2 * (logits_ref.double() / channels).sigmoid()).to(normalized.dtype)
        torch.testing.assert_close(injection, injection_ref, atol=0, rtol=0)
    else:
        assert injection is None


@pytest.mark.parametrize(
    ("previous_block", "padded", "with_gate"),
    [(False, False, True), (True, False, True), (True, True, False)],
)
def test_compiled_textgr_dispatches_by_runtime_rows(previous_block, padded, with_gate):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    functions = {"_textgr_compiled_mix", "_textgr_compiled_mix_fake"}
    selected = [
        node
        for node in nodes
        if (isinstance(node, ast.FunctionDef) and node.name in functions)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_HC_COMPILED_DECODE_MAX_ROWS" for t in node.targets)
        )
    ]

    def combine(x, block, injection, hc_count):
        assert x.shape[0] == block.shape[0] == injection.shape[0]
        return x + (block[:, None, :] * injection[:, :, None]).flatten(1)

    def fuse(x, block, injection, gamma, eps, hc_count):
        combined = combine(x, block, injection, hc_count)
        return combined, combined * 0.5

    def mix(x, offset, has_gate):
        return x[:, :32] + offset, x[:, :4].clone() if has_gate else None

    norm = Mock(side_effect=lambda x, *args: x)
    fused = Mock(side_effect=fuse)
    unfused = Mock(side_effect=combine)
    decomposed = Mock(side_effect=lambda x, down, up, rank, count, gate, **kwargs: mix(x, 2, gate))
    stock = Mock(side_effect=lambda x, down, up, gate, *args: mix(x, 1, gate is not None))
    scope = {
        "torch": torch,
        "_grouped_gemma_rmsnorm": norm,
        "_hc_combine_final_norm": fused,
        "combine_final": unfused,
        "_textgr_decomposed_mix": decomposed,
        "_textgr_cann_mix": stock,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    graphs = []

    def backend(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    library = torch.library.Library("textgr_runtime_test", "DEF")
    op = scope["_textgr_compiled_mix"]
    library.define("mix" + torch.library.infer_schema(op, mutates_args=()))
    library.impl("mix", op, "CPU")
    torch.library.register_fake("textgr_runtime_test::mix", scope["_textgr_compiled_mix_fake"], lib=library)
    dispatch = torch.ops.textgr_runtime_test.mix
    down = torch.ones((16, 128), dtype=torch.bfloat16)
    up = torch.ones((128, 16), dtype=torch.bfloat16)
    gate = torch.ones((4, 128), dtype=torch.bfloat16) if with_gate else None
    gamma = torch.ones(128)

    def forward(x):
        previous = x[:-1] if padded else x
        block = previous[:, :32] if previous_block else None
        injection = x[:, :4] if previous_block else None
        return dispatch(x, down, up, gate, down, up, gamma, 1e-6, 4, block, injection)

    compiled = torch.compile(forward, backend=backend, dynamic=True, fullgraph=True)
    fast_rows = (8, 9, 12, 16)
    stock_rows = (32, 17)
    for rows in (*stock_rows, *fast_rows):
        x = torch.ones((rows, 128), dtype=torch.bfloat16)
        combined, mixed, injection = compiled(x)
        expected_residual = x.clone()
        if previous_block:
            updated_rows = rows - int(padded)
            expected_residual[:updated_rows] += 1
            torch.testing.assert_close(combined, expected_residual)
        else:
            assert combined.shape == (0,)
        expected_mix = expected_residual[:, :32]
        if rows in fast_rows and previous_block and not padded:
            expected_mix = expected_mix * 0.5
        torch.testing.assert_close(mixed, expected_mix + (1 if rows in stock_rows else 2))
        assert injection.shape == ((rows, 4) if with_gate else (0,))
    assert len(graphs) == 1
    assert stock.call_count == len(stock_rows)
    fused_calls = len(fast_rows) if previous_block and not padded else 0
    assert fused.call_count == fused_calls
    assert unfused.call_count == (len(stock_rows) + len(fast_rows)) * int(previous_block) - fused_calls
    assert norm.call_count == len(fast_rows) - fused_calls
    assert decomposed.call_count == len(fast_rows)

    # Non-unit inner strides must stay on CANN even below the row cutoff.
    strided = torch.ones((12, 256), dtype=torch.bfloat16)[:, ::2]
    op(strided, down, up, gate, down, up, gamma, 1e-6, 4)
    assert stock.call_count == len(stock_rows) + 1
    assert decomposed.call_count == len(fast_rows)

    # Zero and one can specialize separately in Dynamo. Check dispatch directly.
    for rows in (0, 1):
        op(torch.ones((rows, 128), dtype=torch.bfloat16), down, up, gate, down, up, gamma, 1e-6, 4)
    assert stock.call_count == len(stock_rows) + 2
    assert decomposed.call_count == len(fast_rows) + 1
