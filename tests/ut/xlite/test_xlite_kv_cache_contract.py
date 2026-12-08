# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Regression test: aliased shared-indexer caches must not shift xlite's positional binding.

The xlite modules import ``torch_npu``/``xlite._C`` at module level, so the real
``get_kv_caches``/``extract_kv_cache`` sources are AST-extracted and driven on plain CPU tensors.
"""

import ast
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
N_LAYERS, FULL = 8, (0, 1, 4)
KV_LORA_RANK, ROPE_DIM, INDEX_DIM = 16, 4, 8


def _fn_of(tree: ast.Module, cls_name: str, fn_name: str) -> ast.FunctionDef:
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)


def _load_dsa_extraction() -> tuple[Any, Any]:
    class SuperToV3(ast.NodeTransformer):
        """Rewrite the DSA ``super()`` call into a direct V3 call."""

        def visit_Call(self, node: Any) -> Any:
            self.generic_visit(node)
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "extract_kv_cache"
                and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "super"
            ):
                node.func = ast.Name(id="_v3_extract", ctx=ast.Load())
                node.args = [ast.Name(id="self", ctx=ast.Load()), *node.args]
            return node

    xlite_tree = ast.parse((ROOT / "vllm_ascend/xlite/xlite.py").read_text(encoding="utf-8"))
    utils_tree = ast.parse((ROOT / "vllm_ascend/xlite/utils.py").read_text(encoding="utf-8"))
    v32 = SuperToV3().visit(_fn_of(xlite_tree, "DeepseekV32XliteModel", "extract_kv_cache"))
    v32.name = "_v32_extract"
    ast.fix_missing_locations(v32)
    get_kv_caches = next(n for n in utils_tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_kv_caches")
    body = [get_kv_caches, _fn_of(xlite_tree, "DeepseekV3XliteModel", "extract_kv_cache"), v32]
    namespace: dict[str, Any] = {
        "_DUMMY_TENSOR": object(),
        "Callable": Callable,
        "KVCacheInput": list,
        "torch": torch,
        "Any": Any,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "xlite.py", "exec"), namespace)
    namespace["_v3_extract"] = namespace["extract_kv_cache"]
    return namespace["_v32_extract"], namespace["_DUMMY_TENSOR"]


def test_shared_indexer_aliases_bind_to_their_full_layers():
    extract, dummy = _load_dsa_extraction()
    worker = SimpleNamespace(
        xlite_config=SimpleNamespace(
            n_layers=N_LAYERS,
            kv_lora_rank=KV_LORA_RANK,
            rope_head_dim=ROPE_DIM,
            index_head_dim=INDEX_DIM,
            index_full_mask=[i in FULL for i in range(N_LAYERS)],
        )
    )
    # The flat handoff carries one indexer entry per DSA layer; shared layers alias
    # the preceding full indexer's storage (x unique + y aliased tensors).
    uniques: list[torch.Tensor] = []
    index_entries: list[torch.Tensor] = []
    for i in range(N_LAYERS):
        if i in FULL:
            uniques.append(torch.zeros(2, 4, 1, INDEX_DIM))
            index_entries.append(uniques[-1])
        elif uniques:
            index_entries.append(uniques[-1])
    mla = [(torch.zeros(2, 4, 1, KV_LORA_RANK), torch.zeros(2, 4, 1, ROPE_DIM)) for _ in range(N_LAYERS)]
    result = extract(worker, index_entries + [t for pair in mla for t in pair])
    assert len(result) == N_LAYERS
    expected_index = iter(uniques)
    for i, (nope, rope, index) in enumerate(result):
        assert nope is mla[i][0] and rope is mla[i][1]
        assert index is (next(expected_index) if i in FULL else dummy)
