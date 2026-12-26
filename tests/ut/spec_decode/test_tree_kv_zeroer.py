# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the A5 allocation and zeroer adapters on page-strided CPU arrays."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
V2 = ROOT / "worker/v2"


class Pages(np.ndarray):
    device = "cpu"

    def numel(self):
        return self.size


@dataclass
class Group:
    layer_names: list[str]


class CoreZeroer:
    """Mirror the core divisibility check and virtual page addressing."""

    def __init__(self, device, *, static_forward_context, num_blocks, **kwargs):
        self.views = [layer.kv_cache for layer in static_forward_context.values()]
        self.blocks = num_blocks
        for view in self.views:
            assert view.shape[0] % num_blocks == 0, "invalid kernel block count"

    def zero_block_ids(self, ids):
        for view in self.views:
            ratio = view.shape[0] // self.blocks
            for i in ids:
                view[i * ratio : (i + 1) * ratio] = 0


@pytest.fixture(scope="module")
def api():
    # Import only host definitions, avoiding the NPU plugin and vLLM imports.
    scope = dict(torch=NS(Tensor=Pages), KVBlockZeroer=CoreZeroer, SimpleNamespace=NS, replace=replace)
    for path, names in (
        (ROOT / "models/deepseek_v41/cache_config.py", {"tree_worker_allocation"}),
        (V2 / "utils.py", {"AscendV2KVBlockZeroer", "logical_kv_cache"}),
        (V2 / "model_runner.py", {"_init_tree_copy_views"}),
    ):
        module = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [n for n in ast.walk(module) if getattr(n, "name", None) in names]
        exec(compile(ast.Module(nodes, []), str(path), "exec"), scope)
    return NS(**scope)


@pytest.mark.parametrize("logical,extra", [(38821, 17), (7, 2), (4, 4)])
def test_zero_and_copy_views_leave_tree_tail_intact(api, logical, extra, monkeypatch):
    physical = logical + extra
    pool = np.full((physical, 12), 7, dtype=np.uint8).view(Pages)
    caches = {
        "long_kv_cache": pool[:, :4],
        "swa_cache_layer": pool[:, :3],
        "k_cache": (pool[:, 4:6], pool[:, 6:7]),
        "k_cache_folded": pool[:, 7:9],
        "mtp.swa_cache_layer": [pool[:, 9:10]],
        "state": pool[:, 10:],
    }
    layers = {name: NS(kv_cache=cache) for name, cache in caches.items()}
    config = NS(compilation_config=NS(static_forward_context=layers))
    offsets = dict(long_kv_cache=0, swa_cache_layer=1, k_cache=0, k_cache_folded=0)
    group = Group(list(caches))
    plan = NS(num_blocks=logical, kv_cache_groups=[group])
    scope = api.tree_worker_allocation.__globals__
    monkeypatch.setitem(scope, "tree_tail_layout", lambda *_: (extra, 0, offsets))
    monkeypatch.setitem(
        scope,
        "place_deepseek_v41_cache",
        lambda cfg, groups, n: NS(num_blocks=n, kv_cache_tensors=[NS(layers=[name]) for name in caches]),
    )
    api.tree_worker_allocation(config, plan, NS())
    assert layers["swa_cache_layer"].tree_scratch_base == logical + 1
    assert plan.num_blocks == logical

    zeroer = api.AscendV2KVBlockZeroer("cpu", [group], [128], layers, logical)
    runner = NS(
        device="cpu",
        kv_cache_config=plan,
        compilation_config=config.compilation_config,
        kv_caches_by_layer={**caches, "alias": caches["long_kv_cache"]},
    )
    api._init_tree_copy_views(runner, {"alias": "long_kv_cache"})
    views = [view for delegate in zeroer._zeroers for view in delegate.views]
    assert len(views) == 7 and len(runner.kv_caches) == 8
    for view in views + runner.kv_caches:
        assert view.shape[0] == logical and view.strides[0] == pool.strides[0]
        assert np.shares_memory(view, pool)
    assert all(layers[name].kv_cache is cache for name, cache in caches.items())
    assert caches["long_kv_cache"].shape[0] == physical
    zeroer.zero_block_ids([0, logical - 1])
    assert np.all(pool[[0, logical - 1]] == 0)
    assert np.all(pool[1 : logical - 1] == 7)
    assert np.all(pool[logical:] == 7)


@pytest.mark.parametrize("blocks", [7, 23, 25, 28])
def test_bad_tree_component_rejected_even_if_divisible(api, blocks):
    layer = NS(tree_cache_blocks=(7, 24), kv_cache=(np.ones(24).view(Pages), np.ones(blocks).view(Pages)))
    with pytest.raises(AssertionError, match="k_cache.*expected 24 physical"):
        api.AscendV2KVBlockZeroer("cpu", [Group(["k_cache"])], [128], {"k_cache": layer}, 7)


def test_stale_logical_count_and_excluded_components(api):
    layer = NS(tree_cache_blocks=(7, 24), kv_cache=[np.ones(24).view(Pages), np.ones(3).view(Pages)])
    args = ("cpu", [Group(["k_cache"])], [128], {"k_cache": layer})
    excluded = {("k_cache", 1)}
    with pytest.raises(AssertionError, match="expected 24 physical and 7 logical"):
        api.AscendV2KVBlockZeroer(*args, 8, excluded_cache_components=excluded)
    zeroer = api.AscendV2KVBlockZeroer(*args, 7, excluded_cache_components=excluded)
    zeroer.zero_block_ids([0])
    assert layer.kv_cache[0][0] == 0 and np.all(layer.kv_cache[1] == 1)


def test_ordinary_cache_retains_core_validation_and_virtual_pages(api):
    layer = NS(kv_cache=np.ones(24).view(Pages))
    args = ("cpu", [Group(["long_kv_cache"])], [64], {"long_kv_cache": layer})
    with pytest.raises(AssertionError, match="invalid kernel block count"):
        api.AscendV2KVBlockZeroer(*args, 7)
    zeroer = api.AscendV2KVBlockZeroer(*args, 12)
    zeroer.zero_block_ids([11])
    assert np.all(layer.kv_cache[:22] == 1)
    assert np.all(layer.kv_cache[22:] == 0)
