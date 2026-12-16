# SPDX-License-Identifier: Apache-2.0
"""CPU checks for managed INT8 pages and the production model handoff.

Only framework construction and device kernels are stubbed. Load the actual
classes/methods to exercise aliasing, page reuse and Q-scale propagation.
Run standalone with --confcutdir=tests/ut/models on a CPU-only machine.
"""

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "vllm_ascend/models/step5"


def cache_scope():
    scope: dict[str, Any] = {"__name__": __name__}
    path = SOURCES / "summary_cache.py"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    return scope


def load_node(path, name, scope, parent=None):
    tree: ast.Module | ast.ClassDef = ast.parse(path.read_text(encoding="utf-8"))
    if parent is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == parent)
    node = next(node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec"), scope)
    return scope[name]


def test_strided_pages_keep_data_and_scale_in_the_same_backing():
    scope = cache_scope()
    raw = torch.full((3 * 8192 + 32,), 91, dtype=torch.uint8)
    pages = torch.as_strided(raw, (3, 1, 16, 288), (8192, 4608, 288, 1), storage_offset=32)
    cache = scope["bind_int8_summary_cache"](pages)
    assert cache.mean.shape == (3, 16, 256)
    assert cache.scale.shape == (3, 16, 1)
    assert cache.mean.stride() == (8192, 288, 1)
    assert cache.scale.stride() == (4096, 144, 1)
    cache.mean[1, 7].fill_(-127)
    cache.scale[1, 7].fill_(0.125)
    assert torch.equal(pages[1, 0, 7, :256], torch.full((256,), 129, dtype=torch.uint8))
    assert pages[1, 0, 7, 256:258].view(torch.float16).item() == 0.125
    assert torch.all(pages[1, 0, 7, 258:] == 91)
    assert torch.all(pages[1, 0, 6] == 91)
    assert torch.all(pages[0] == 91)
    assert torch.all(raw[:32] == 91)


def test_whole_page_copy_and_recycle_include_scale():
    bind = cache_scope()["bind_int8_summary_cache"]
    pages = torch.zeros((3, 1, 16, 288), dtype=torch.uint8)
    cache = bind(pages)
    cache.mean[0].fill_(17)
    cache.scale[0].fill_(0.25)
    pages[1].copy_(pages[0])
    torch.testing.assert_close(cache.mean[1], cache.mean[0], rtol=0, atol=0)
    torch.testing.assert_close(cache.scale[1], cache.scale[0], rtol=0, atol=0)
    pages[0].zero_()
    assert torch.all(cache.mean[0] == 0) and torch.all(cache.scale[0] == 0)
    assert torch.all(cache.mean[1] == 17) and torch.all(cache.scale[1] == 0.25)


@pytest.mark.parametrize("kind", ["dtype", "width", "row_stride", "page_stride", "offset"])
def test_reject_unsafe_summary_backing(kind):
    raw = torch.zeros(20000, dtype=torch.uint8)
    pages = raw[:9216].view(2, 1, 16, 288)
    if kind == "dtype":
        pages = pages.to(torch.int8)
    elif kind == "width":
        pages = pages[..., :256]
    elif kind == "row_stride":
        pages = torch.as_strided(raw, (2, 1, 16, 288), (6000, 4800, 300, 1))
    elif kind == "page_stride":
        pages = torch.as_strided(raw, (2, 1, 16, 288), (4609, 4608, 288, 1))
    else:
        pages = torch.as_strided(raw, (2, 1, 16, 288), (4608, 4608, 288, 1), storage_offset=1)
    with pytest.raises((TypeError, ValueError)):
        cache_scope()["bind_int8_summary_cache"](pages)


@dataclass(frozen=True)
class Spec:
    block_size: int = 128
    head_size: int = 256
    num_kv_heads: int = 1
    head_size_v: int = 0
    dtype: torch.dtype = torch.uint8
    tokens_per_state: int = 8

    @property
    def page_size_bytes(self):
        return self.block_size // self.tokens_per_state * self.head_size


class BaseSummaryLayer:
    def __init__(self, *, prefix, target_impl, static_forward_context):
        self.layer_name = prefix
        self._target_impl = target_impl

    def get_kv_cache_spec(self, config):
        return Spec()

    def bind_kv_cache(self, cache):
        self.kv_cache = cache
        self._target_impl.summary_cache = SimpleNamespace(mean=cache[:, 0])


@pytest.mark.parametrize("dtype, row_bytes", [("int8", 288), ("fp8", 256)])
def test_production_layer_spec_and_bind(dtype, row_bytes):
    scope = cache_scope()
    scope.update(
        Step5SparseSummaryCacheLayer=BaseSummaryLayer,
        replace=replace,
        get_current_hardware_profile=lambda: SimpleNamespace(step5_indexer_dtype=dtype),
    )
    cls = load_node(SOURCES / "sparse_attention.py", "AscendStep5SparseSummaryCacheLayer", scope)
    target = SimpleNamespace()
    layer = cls(prefix="model.layer.sparse_summary_cache", target_impl=target, static_forward_context={})
    spec = layer.get_kv_cache_spec(None)
    assert spec == replace(Spec(), head_size=row_bytes)
    assert spec.page_size_bytes == 16 * row_bytes
    backing = torch.zeros((2, 1, 16, row_bytes), dtype=torch.uint8)
    layer.bind_kv_cache(backing)
    assert layer.kv_cache is backing
    assert target.summary_layer_name == layer.layer_name
    if dtype == "int8":
        assert target.summary_cache.mean.dtype == torch.int8
        assert target.summary_cache.scale.dtype == torch.float16
        assert target.summary_cache.scale.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    else:
        assert target.summary_cache.mean.dtype == torch.uint8
        assert not hasattr(target.summary_cache, "scale")


@pytest.mark.parametrize("dtype", ["int8", "fp8"])
def test_model_folds_query_scale_once_without_moving_signed_weights_before_relu(dtype):
    q = torch.zeros((2, 512), dtype=torch.bfloat16)
    k = torch.zeros((2, 256), dtype=torch.bfloat16)
    z = torch.zeros_like(k)
    scale = torch.tensor([[0.125, 0.5], [0.25, 1.0]], dtype=torch.float16)
    fused = Mock(return_value=(q, k, z))
    quant = Mock(return_value=(q.view(2, 2, 256).to(torch.int8), scale))
    scope = dict(
        torch=torch,
        get_current_hardware_profile=lambda: SimpleNamespace(step5_indexer_dtype=dtype),
        fused_indexer_qkz_norm_rope=fused,
        quantize_step5_indexer_query=quant,
    )
    finish = load_node(SOURCES / "model.py", "_finish_indexer", scope, parent="AscendStep5DSAAttention")
    raw_weights = torch.tensor([[-2.0, 3.0], [5.0, -7.0]], dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.ones(256), bias=torch.zeros(256), variance_epsilon=1e-6, zero_centered=True)
    obj = SimpleNamespace(
        sparse_config=SimpleNamespace(proxy_dim=256),
        num_kv_heads=1,
        sparse_indexer_w=lambda _: (raw_weights, None),
        sparse_indexer_q_norm=norm,
        sparse_indexer_k_norm=norm,
        sparse_indexer_rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros((2, 32)), rotary_dim=32),
    )
    out_q, out_k, out_z, weights = finish(obj, torch.arange(2), torch.zeros((2, 4)), q, k, z)
    expected = raw_weights.float().view(2, 1, 2) * (2**-0.5)
    if dtype == "int8":
        expected = expected * scale.float().view(2, 1, 2)
        assert out_q.dtype == torch.int8
        quant.assert_called_once()
        assert fused.call_args.kwargs["q_output_dtype"] == torch.bfloat16
    else:
        quant.assert_not_called()
        assert fused.call_args.kwargs["q_output_dtype"] == torch.float8_e4m3fn
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
    assert weights[0, 0, 0] < 0 and weights[1, 0, 1] < 0
    assert out_k.dtype == out_z.dtype == torch.bfloat16


def test_hardware_profile_selects_int8_only_for_a3_and_keeps_gbsa_precision():
    scope: dict[str, Any] = {"__name__": __name__}
    hardware = ROOT / "vllm_ascend/device/hardware.py"
    exec(compile(hardware.read_text(encoding="utf-8"), str(hardware), "exec"), scope)
    scope["get_device_config"] = lambda: SimpleNamespace(_device_type=scope["AscendDeviceType"].A3)
    profile = ROOT / "vllm_ascend/device/hardware_profile.py"
    tree = ast.parse(profile.read_text(encoding="utf-8"))
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vllm_ascend."))
    ]
    exec(compile(tree, str(profile), "exec"), scope)
    device = scope["AscendDeviceType"]
    get_profile = scope["get_hardware_profile"]
    assert get_profile(device.A3).step5_indexer_dtype == "int8"
    assert get_profile(device.A3).step5_gbsa_softmax_precision == 0
    for family in (device.A2, device.A5, device._310P):
        assert get_profile(family).step5_indexer_dtype == "fp8"
        assert get_profile(family).step5_gbsa_softmax_precision == 1
