# SPDX-License-Identifier: Apache-2.0

import ast
import builtins
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("lengths", [[], [0], [1], [64, 65, 129], [0, 1, 0, 64]])
@pytest.mark.parametrize("chunk_size", [32, 64, 1216])
def test_native_chunk_metadata(dtype, lengths, chunk_size):
    helpers = runpy.run_path(str(ROOT / "vllm_ascend/ops/gdn_metadata.py"))
    cu = torch.tensor([0, *lengths], dtype=dtype).cumsum(0).to(dtype)
    counts = [(n + chunk_size - 1) // chunk_size for n in lengths]
    # Match the existing kernel utility's compact nonempty sequence numbering.
    rows = []
    sequence = 0
    for count in counts:
        if count:
            rows.extend([[sequence, i] for i in range(count)])
            sequence += 1
    expected = torch.tensor(rows, dtype=dtype).reshape(-1, 2)
    torch.testing.assert_close(helpers["prepare_chunk_indices"](cu, chunk_size), expected)
    offsets, update = [0], [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
        update.append(update[-1] + count + 1)
    assert helpers["prepare_chunk_offsets"](cu, chunk_size).tolist() == offsets
    assert helpers["prepare_update_chunk_offsets"](cu, chunk_size).tolist() == update
    assert helpers["prepare_final_chunk_indices"](cu, chunk_size).tolist() == [n - 1 for n in update[1:]]


@pytest.mark.parametrize("supported", [False, True])
def test_shared_builder_defers_fused_gdn_import(supported):
    source = ROOT / "vllm_ascend/attention/gdn_attn_builder.py"
    tree = ast.parse(source.read_text())
    # Importing the shared builder itself must not load an optional kernel.
    assert not any(
        isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vllm_ascend.ops.triton")
        for node in tree.body
    )
    wrapper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_gdn")
    calls = []
    original_import = builtins.__import__

    def import_kernel(name, *args, **kwargs):
        if name == "vllm_ascend.ops.triton.mamba.gdn_prepare":
            assert supported, "Unsupported device imported a fused GDN kernel"
            return SimpleNamespace(prepare_gdn=lambda *a, **kw: calls.append((a, kw)))
        return original_import(name, *args, **kwargs)

    scope: dict[str, Any] = {
        "supports_triton": lambda: supported,
        "__builtins__": {**vars(builtins), "__import__": import_kernel},
    }
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), str(source), "exec"), scope)
    if supported:
        scope["prepare_gdn"](1, flag=True)
        assert calls == [((1,), {"flag": True})]
    else:
        with pytest.raises(RuntimeError, match="requires Triton"):
            scope["prepare_gdn"](1)
        assert calls == []
