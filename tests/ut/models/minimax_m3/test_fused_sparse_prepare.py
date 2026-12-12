# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3SparseAttention
from vllm_ascend.models.minimax_m3.msa_m3 import (
    minimax_m3_fused_sparse_forward,
    minimax_m3_fused_sparse_forward_fake,
)


def make_layer():
    norm = SimpleNamespace(variance_epsilon=1e-6, weight=torch.zeros(128))
    return SimpleNamespace(
        main_kv_cache_format="native",
        use_dspark=False,
        kv_cache_torch_dtype=torch.bfloat16,
        indexer=SimpleNamespace(impl=SimpleNamespace(use_mxfp4=False)),
        indexer_proj=None,
        head_dim=128,
        idx_head_dim=128,
        rotary_emb=SimpleNamespace(is_neox_style=True, rotary_dim=64),
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
    )


@pytest.mark.parametrize(
    "unsupported",
    [None, "dtype", "cpu", "positions", "heads", "rope", "eps", "triton", "large_batch", "cache_dtype", "int8_cache"],
)
@pytest.mark.parametrize("use_dspark", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fusion_guard(unsupported, use_dspark, cache_dtype):
    layer = make_layer()
    layer.use_dspark = use_dspark
    layer.kv_cache_torch_dtype = cache_dtype
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    positions = torch.zeros(4, dtype=torch.int64)
    if unsupported == "dtype":
        hidden.dtype = torch.float16
    elif unsupported == "cpu":
        hidden.device.type = "cpu"
    elif unsupported == "positions":
        positions = positions.view(2, 2)
    elif unsupported == "heads":
        layer.idx_head_dim = 64
    elif unsupported == "rope":
        layer.rotary_emb.is_neox_style = False
    elif unsupported == "eps":
        layer.k_norm = SimpleNamespace(variance_epsilon=1e-5)
    elif unsupported == "large_batch":
        hidden.shape = (262145, 128)
    elif unsupported == "cache_dtype":
        layer.kv_cache_torch_dtype = torch.float8_e5m2
    elif unsupported == "int8_cache":
        layer.kv_cache_torch_dtype = torch.int8
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", unsupported != "triton"):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(layer, positions, hidden) == (unsupported is None)


def test_fused_forward_skips_materialized_prepare_and_insert():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1536, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=None,
        _sparse_prepare=Mock(side_effect=AssertionError("separate prepare must not run")),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused:
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.qkv_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, None)
    assert output.shape == (4, 1024) and output.dtype == hidden.dtype
    layer._sparse_prepare.assert_not_called()


@pytest.mark.parametrize(
    "tokens, supported",
    [
        (512, True),
        (513, True),
        (8192, True),
        (32768, True),
        (65536, True),
        (131072, True),
        (262144, True),
        (262145, False),
    ],
)
def test_fusion_token_limit(tokens, supported):
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(tokens, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert (
            MiniMaxM3SparseAttention._can_fuse_sparse_prepare(make_layer(), torch.arange(tokens), hidden) == supported
        )


def test_separate_index_projection_uses_fusion_without_concatenation():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1280, dtype=torch.bfloat16)
    index_qk = torch.randn(4, 256, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=Mock(return_value=(index_qk, None)),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with (
        patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused,
        patch("torch.cat", side_effect=AssertionError("projections must not be concatenated")),
    ):
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.indexer_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, index_qk)

    guard_layer = make_layer()
    guard_layer.indexer_proj = layer.indexer_proj
    hidden_meta = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(guard_layer, positions, hidden_meta)


def test_fused_op_dummy_does_not_touch_cache():
    output = torch.ones(4, 1024)
    context = SimpleNamespace(attn_metadata=None, no_compile_layers={})
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(torch.empty(4, 1536), torch.arange(4), output, "missing")
    assert torch.count_nonzero(output) == 0


def test_fused_op_routes_to_layer_and_fake_has_no_side_effects():
    layer = SimpleNamespace(_run_fused_sparse_attention=Mock())
    context = SimpleNamespace(attn_metadata={}, no_compile_layers={"layer": layer})
    qkv, positions, output = torch.empty(4, 1536), torch.arange(4), torch.ones(4, 1024)
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(qkv, positions, output, "layer")
        minimax_m3_fused_sparse_forward_fake(qkv, positions, output, "layer")
    layer._run_fused_sparse_attention.assert_called_once_with(qkv, positions, output, None)
    assert torch.all(output == 1)


@pytest.mark.parametrize("use_dspark", [False, True])
def test_fused_cache_insert_precedes_indexer_and_attention(use_dspark):
    layer = make_layer()
    layer.use_dspark = use_dspark
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 8, 1, 1
    layer.kv_cache = torch.empty(2, 4, 16, 1, 128)
    index_cache = torch.empty(4, 16, 128)
    order = []

    def run_indexer(query):
        order.append("index")
        return "topk"

    layer.indexer = Mock(side_effect=run_indexer)
    layer.indexer.impl = SimpleNamespace(use_mxfp4=False)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=[index_cache])
    layer.impl = SimpleNamespace(forward=Mock(side_effect=lambda *args: order.append("attention")))
    layer._insert_kv = Mock(side_effect=AssertionError("duplicate cache insertion"))
    layer.rotary_emb.cos_sin_cache = torch.empty(32, 64)
    main_slots, index_slots = torch.tensor([3, -1, 8]), torch.tensor([7, 2, -1])
    context = SimpleNamespace(
        attn_metadata={
            "main": SimpleNamespace(slot_mapping=main_slots, num_actual_tokens=3, num_prefills=0),
            "index": SimpleNamespace(slot_mapping=index_slots),
        }
    )
    q, iq = torch.empty(4, 1024), torch.empty(4, 128)

    def run_kernel(*args, **kwargs):
        order.append("insert")
        return q, iq

    kernel = Mock(side_effect=run_kernel)
    module = SimpleNamespace(minimax_qknorm_rope_cache=kernel)
    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": module}),
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.wait_for_kv_layer_from_connector",
            side_effect=lambda name: order.append("wait"),
        ),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.maybe_save_kv_layer_to_connector",
            side_effect=lambda name, cache: order.append("save"),
        ),
    ):
        MiniMaxM3SparseAttention._run_fused_sparse_attention(layer, torch.empty(4, 1536), torch.arange(4), q)
    assert order == ["wait", "insert", "index", "attention", "save"]
    assert kernel.call_args.args[10] is main_slots
    assert kernel.call_args.args[11] is index_slots
    assert kernel.call_args.args[12] == 3
    assert kernel.call_args.kwargs["query_fp8"] is False
    layer._insert_kv.assert_not_called()


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("num_prefills", [0, 1])
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_union", [False, True])
def test_fused_query_precision_follows_actual_cache_and_consumer(cache_dtype, num_prefills, index_dtype, use_union):
    layer = make_layer()
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 8, 1, 1
    layer.kv_cache = (
        torch.empty(2, 16, 1, 128, dtype=cache_dtype),
        torch.empty(2, 16, 1, 128, dtype=cache_dtype),
    )
    layer.rotary_emb.cos_sin_cache = torch.empty(32, 64)
    layer.indexer = Mock(return_value="topk")
    layer.indexer.impl = SimpleNamespace(use_mxfp4=False)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=[torch.empty(2, 16, 128, dtype=index_dtype)])
    layer.impl = SimpleNamespace(forward=Mock(), use_union_attention=use_union)
    slots = torch.arange(4)
    context = SimpleNamespace(
        attn_metadata={
            "main": SimpleNamespace(slot_mapping=slots, num_actual_tokens=4, num_prefills=num_prefills),
            "index": SimpleNamespace(slot_mapping=slots),
        }
    )
    query_fp8 = cache_dtype == torch.float8_e4m3fn and (num_prefills == 0 or use_union)
    query = torch.empty(4, 1024, dtype=torch.float8_e4m3fn if query_fp8 else torch.bfloat16)
    index_query = torch.empty(4, 128, dtype=index_dtype)
    kernel = Mock(return_value=(query, index_query))
    with (
        patch.dict(
            "sys.modules",
            {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": SimpleNamespace(minimax_qknorm_rope_cache=kernel)},
        ),
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
    ):
        output = torch.empty(4, 1024, dtype=torch.bfloat16)
        MiniMaxM3SparseAttention._run_fused_sparse_attention(
            layer, torch.empty(4, 1536, dtype=torch.bfloat16), slots, output
        )
    assert kernel.call_args.kwargs["has_prefill"] == (num_prefills > 0)
    assert kernel.call_args.kwargs["query_fp8"] == query_fp8
    layer.indexer.assert_called_once_with(index_query)
    assert layer.impl.forward.call_args.args[1] is query
    assert layer.impl.forward.call_args.args[-1] is output
