# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-only unit tests for Split-KV tree attention mask, validation, and KV commit wrappers."""

import ast
from pathlib import Path

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import tree_attn_merge
from vllm_ascend.ops.triton.spec_decode.tree_attn_merge import (
    build_tree_attn_mask,
    fused_tree_attn_merge,
)
from vllm_ascend.ops.triton.spec_decode.tree_kv_commit import tree_commit_kv_cache
from vllm_ascend.worker.v2.spec_decode.tree import T_MAX, chain, comb_tree


def test_tree_attn_merge_does_not_import_torch_npu_at_top_level():
    tree = ast.parse(Path(tree_attn_merge.__file__).read_text(encoding="utf-8"))
    top_level_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
    assert all(not mod.startswith("torch_npu") for mod in top_level_imports)


def test_build_tree_attn_mask_comb16_and_ragged_batch():
    c16 = comb_tree(5, (3, 3, 2, 2))
    c3 = chain(3)
    parent = torch.tensor(c16 + c3, dtype=torch.int32)
    qsl = torch.tensor([0, 16, 19], dtype=torch.int32)
    mask = build_tree_attn_mask(parent, qsl, t_max=T_MAX)
    assert mask.shape == (19, T_MAX)
    assert mask.dtype == torch.bool

    # Root attends only to itself; spine node 5 attends to 0..5.
    assert mask[0].nonzero().flatten().tolist() == [0]
    assert mask[5].nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5]
    # Depth-3 side branch leaf (node 15): ancestors 0, 1, 2, 3, 14, 15.
    assert mask[15].nonzero().flatten().tolist() == [0, 1, 2, 3, 14, 15]
    # Second request (chain of 3) attends only to request-relative ancestors.
    assert mask[18].nonzero().flatten().tolist() == [0, 1, 2]


def test_fused_tree_attn_merge_empty_batch_and_validation_errors():
    q_empty = torch.empty(0, 8, 64)
    kv_empty = torch.empty(0, 2, 64)
    lse_empty = torch.empty(0, 8)
    mask_empty = torch.empty(0, T_MAX, dtype=torch.int8)
    qsl_empty = torch.zeros(1, dtype=torch.int32)
    out = fused_tree_attn_merge(q_empty, kv_empty, kv_empty, q_empty, lse_empty, mask_empty, qsl_empty, scale=0.125)
    assert out.shape == (0, 8, 64)

    q = torch.zeros(4, 8, 64)
    kv = torch.zeros(4, 2, 64)
    lse = torch.zeros(4, 8)
    mask = torch.ones(4, T_MAX, dtype=torch.int8)
    qsl = torch.tensor([0, 4], dtype=torch.int32)

    with pytest.raises(ValueError, match="divisible"):
        fused_tree_attn_merge(q, torch.zeros(4, 3, 64), torch.zeros(4, 3, 64), q, lse, mask, qsl, scale=0.125)

    with pytest.raises(ValueError, match="power of two"):
        fused_tree_attn_merge(
            torch.zeros(4, 8, 48),
            torch.zeros(4, 2, 48),
            torch.zeros(4, 2, 48),
            torch.zeros(4, 8, 48),
            lse,
            mask,
            qsl,
            scale=0.125,
        )

    with pytest.raises(ValueError, match="tree_mask"):
        fused_tree_attn_merge(q, kv, kv, q, lse, torch.ones(4, 8, dtype=torch.int8), qsl, scale=0.125)

    with pytest.raises(ValueError, match="out_prefix"):
        fused_tree_attn_merge(q, kv, kv, torch.zeros(4, 4, 64), lse, mask, qsl, scale=0.125)


def test_tree_commit_kv_cache_empty_batch_and_validation_errors():
    k_src = torch.zeros(4, 4, 64)
    k_cache = torch.zeros(8, 16, 4, 64)
    addrs = torch.empty(0, dtype=torch.int64)
    qsl = torch.zeros(1, dtype=torch.int32)
    empty_acc = torch.empty(0, 6, dtype=torch.int32)
    empty_i32 = torch.empty(0, dtype=torch.int32)
    empty_bt = torch.empty(0, 4, dtype=torch.int32)

    # Zero layers / zero batch returns cleanly without launching Triton.
    tree_commit_kv_cache(k_src, k_cache, addrs, addrs, addrs, addrs, qsl, empty_acc, empty_i32, empty_i32, empty_bt)

    with pytest.raises(ValueError, match="head dimensions"):
        tree_commit_kv_cache(
            k_src,
            torch.zeros(8, 16, 2, 64),
            addrs,
            addrs,
            addrs,
            addrs,
            qsl,
            empty_acc,
            empty_i32,
            empty_i32,
            empty_bt,
        )

    with pytest.raises(ValueError, match="power of two"):
        tree_commit_kv_cache(
            torch.zeros(4, 4, 48),
            torch.zeros(8, 16, 4, 48),
            addrs,
            addrs,
            addrs,
            addrs,
            qsl,
            empty_acc,
            empty_i32,
            empty_i32,
            empty_bt,
        )

    with pytest.raises(ValueError, match="pointer tables"):
        tree_commit_kv_cache(
            k_src,
            k_cache,
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            qsl,
            empty_acc,
            empty_i32,
            empty_i32,
            empty_bt,
        )

    with pytest.raises(ValueError, match="query_start_loc"):
        tree_commit_kv_cache(
            k_src,
            k_cache,
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(1, 6, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, 4, dtype=torch.int32),
        )
