# SPDX-License-Identifier: Apache-2.0
import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

_SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/tree_apc.py"
_SPEC = importlib.util.spec_from_file_location("tree_apc_batch_reference", _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


@pytest.mark.parametrize("batch", [1, 2, 8, 64])
@pytest.mark.parametrize("nodes", [2, 3, 5])
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("conv_dtype", [torch.bfloat16, torch.float32])
def test_batch_matches_original_with_strides_and_reuse(batch, nodes, dim_first, conv_dtype):
    generator = torch.Generator().manual_seed(771 + batch + nodes)
    width, channels, physical_pages = 4, 7, batch * nodes + 5
    shape = (
        (physical_pages, channels, width + nodes - 2) if dim_first else (physical_pages, width + nodes - 2, channels)
    )
    # Preserve non-unit outer/channel strides and padding; all source and
    # destination active pages are distinct, including across requests.
    storage = torch.randn((*shape, 2), generator=generator).to(conv_dtype)
    reference_storage = storage.clone()
    conv, reference_conv = storage[..., 0], reference_storage[..., 0]
    temporal_storage = torch.randn((physical_pages, 2, 3, 4, 2), generator=generator)
    reference_temporal_storage = temporal_storage.clone()
    temporal, reference_temporal = temporal_storage[..., 0], reference_temporal_storage[..., 0]
    pages = torch.randperm(physical_pages - 2, generator=generator)[: batch * nodes].reshape(batch, nodes) + 1
    paths = torch.full((batch, nodes), -1, dtype=torch.int32)
    paths[:, 0] = 0
    paths[:, 1] = nodes - 1
    if nodes > 2:
        paths[1::2, 1] = 1
        paths[1::2, 2] = nodes - 1
    saved_pages, saved_paths = pages.clone(), paths.clone()
    for _ in range(2):
        for row in range(batch):
            root = pages[row, :1].long()
            page = reference_conv.index_select(0, root)
            canonical = page[0].transpose(0, 1) if dim_first else page[0]
            _MODULE.linearize_gdn_tree_state(canonical, reference_temporal, pages[row], paths[row], width)
            reference_conv.index_copy_(0, root, page)
        _MODULE.linearize_gdn_tree_batch(conv, temporal, pages, paths, width, dim_first)
        torch.testing.assert_close(storage, reference_storage, rtol=0, atol=0)
        torch.testing.assert_close(temporal_storage, reference_temporal_storage, rtol=0, atol=0)
    torch.testing.assert_close(pages, saved_pages, rtol=0, atol=0)
    torch.testing.assert_close(paths, saved_paths, rtol=0, atol=0)


def test_batch_rejects_wrong_shape_and_accepts_empty_requests():
    conv = torch.zeros((3, 6, 2))
    temporal = torch.zeros((3, 2, 2))
    with pytest.raises(ValueError):
        _MODULE.linearize_gdn_tree_batch(conv, temporal, torch.zeros((1, 0)), torch.zeros((1, 0)), 4, False)
    with pytest.raises(ValueError):
        _MODULE.linearize_gdn_tree_batch(conv, temporal, torch.zeros((1, 2)), torch.zeros((1, 3)), 4, False)
    _MODULE.linearize_gdn_tree_batch(
        conv, temporal, torch.empty((0, 2), dtype=torch.long), torch.empty((0, 2), dtype=torch.long), 4, False
    )


@pytest.mark.parametrize("counts", [(2,) * 64, (1, 2, 4, 2, 1, 4, 2, 1, 4), (-1, 2, 0, 4), (2,), ()])
@pytest.mark.parametrize("dim_first", [False, True])
def test_actual_caller_matches_scalar_and_reuses_groups(monkeypatch, counts, dim_first):
    """Run the actual caller method with CPU cache objects, not a rewrite."""
    source = _SOURCE.with_name("tree_state.py")
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_linearize_gdn_state")
    package = types.ModuleType("_gdn_batch_cpu")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "_gdn_batch_cpu", package)
    monkeypatch.setitem(sys.modules, "_gdn_batch_cpu.tree_apc", _MODULE)
    utils = types.ModuleType("vllm.model_executor.layers.mamba.mamba_utils")
    utils.is_conv_state_dim_first = lambda: dim_first
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    namespace = {"torch": torch, "np": np, "__package__": package.__name__}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    caller = namespace[method.name]
    max_nodes = max((c + 1 for c in counts if c >= 0), default=1)
    spec_rows = sum(c >= 0 for c in counts)
    page_count = max(3, spec_rows * max_nodes + 3)
    shape = (page_count, 7, max_nodes + 2) if dim_first else (page_count, max_nodes + 2, 7)
    conv = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape).to(torch.bfloat16)
    temporal = torch.arange(page_count * 24, dtype=torch.float32).reshape(page_count, 2, 3, 4)
    pages = torch.arange(1, spec_rows * max_nodes + 1).reshape(spec_rows, max_nodes)
    path = torch.zeros((len(counts), max_nodes), dtype=torch.int32)
    for row, count in enumerate(counts):
        if count > 0:
            path[row, 1] = count
            path[row, 2:] = -1

    def make_state(enabled):
        layer = types.SimpleNamespace(prefix="gdn.0", kv_cache=(conv.clone(), temporal.clone()))
        return types.SimpleNamespace(
            gdn_batched_apc=enabled,
            counts_host=counts,
            gdn_apc_group_key=None,
            gdn_apc_groups=[],
            gdn_layers=[layer],
            gdn_metadata={layer.prefix: types.SimpleNamespace(spec_state_indices_tensor=pages)},
            width=4,
        )

    actual, reference = make_state(True), make_state(False)
    batch = types.SimpleNamespace()
    for _ in range(2):
        caller(reference, batch, path)
        caller(actual, batch, path)
        for x, y in zip(actual.gdn_layers[0].kv_cache, reference.gdn_layers[0].kv_cache):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
