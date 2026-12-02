# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.kimi_dsl_qsfa import load_kimi_dsl_qsfa
from vllm_ascend.device.device_op import A5DeviceAdaptor


@pytest.fixture
def arena(monkeypatch):
    def run(**kwargs):
        query = kwargs["query"]
        output = query[..., :512].clone()
        if kwargs["return_softmax_lse"]:
            tokens, heads = query.shape[:2]
            # ARENA returns two nonoverlapping views into one allocation.
            stats = torch.arange(2 * tokens * heads, dtype=torch.float32).view(2, 1, tokens, heads)
            return output, stats[0], stats[1]
        empty = torch.empty(0, dtype=torch.float32)
        return output, empty, empty

    kernel = Mock(side_effect=run)
    package = ModuleType("ops")
    module = ModuleType("ops.kv_quant_sparse_flash_attention")
    module.kv_quant_sparse_flash_attention = kernel
    package.kv_quant_sparse_flash_attention = module
    monkeypatch.setitem(sys.modules, "ops", package)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    load_kimi_dsl_qsfa.cache_clear()
    yield kernel
    load_kimi_dsl_qsfa.cache_clear()


def test_missing_arena_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "ops.kv_quant_sparse_flash_attention", None)
    load_kimi_dsl_qsfa.cache_clear()
    try:
        assert load_kimi_dsl_qsfa() is None
    finally:
        load_kimi_dsl_qsfa.cache_clear()


def make_inputs(heads):
    query = torch.randn(3, heads, 576, dtype=torch.bfloat16)
    # Leave space before the first physical page and in between pages. A
    # contiguous copy or a reconstructed base pointer changes KV addresses.
    cache = torch.empty(8, 128, 1, 656, dtype=torch.float8_e4m3fn)[1::2]
    impl = SimpleNamespace(
        is_kimi_k31=True,
        tp_size=8,
        scale=0.125,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sfa_qsfa_tile_size=128,
        kimi_dsl_qsfa_sinks=torch.full((128,), -torch.inf),
    )
    table = torch.tensor([[3, 0], [1, 2]]).T
    # Exercise int64 scheduler metadata and non-contiguous index planes.
    indices = torch.tensor([[1, 0, 0], [0, -1, 1], [-1, -1, -1]]).T.unsqueeze(1)
    cu_q = torch.tensor([1, -1, 3, -1])[::2]
    kv_lens = torch.tensor([2, -1, 8, -1])[::2]
    return query, dict(
        sfa_impl=impl,
        ql_nope=query[..., :512],
        q_pe=query[..., 512:],
        kv_cache=(cache,),
        topk_indices=indices,
        attn_metadata=SimpleNamespace(block_table=table, num_prefills=0, pcp_has_global_prefill=False),
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=kv_lens,
    )


@pytest.mark.parametrize(
    ("heads", "kernel_heads", "use_dcp"),
    [(8, 8, False), (12, 64, False), (12, 64, True), (64, 64, True), (96, 96, True), (128, 128, True)],
)
def test_recipe_inputs_and_outputs(arena, heads, kernel_heads, use_dcp):
    query, kwargs = make_inputs(heads)
    sparse_mode = 0 if use_dcp else 3
    # DCP receives its own gathered, already-packed query and local block table.
    table = kwargs["attn_metadata"].block_table.flip(0) if use_dcp else kwargs["attn_metadata"].block_table
    result = A5DeviceAdaptor.execute_sparse_flash_attention_process(
        **kwargs,
        packed_query=query if use_dcp else None,
        block_table=table if use_dcp else None,
        sparse_mode=sparse_mode,
        return_lse=use_dcp,
    )

    arena.assert_called_once()
    args = arena.call_args.kwargs
    assert args["query"].shape == (3, kernel_heads, 576)
    assert args["query"].is_contiguous()
    torch.testing.assert_close(args["query"][:, :heads], query)
    assert torch.count_nonzero(args["query"][:, heads:]) == 0
    if use_dcp and heads == kernel_heads:
        assert args["query"].data_ptr() == query.data_ptr()
    cache = kwargs["kv_cache"][0]
    for kv in (args["key"], args["value"]):
        assert kv.data_ptr() == cache.data_ptr()
        assert kv.shape == cache.shape
        assert kv.stride() == cache.stride()
        assert kv.dtype == cache.dtype
    assert args["sinks"].data_ptr() == kwargs["sfa_impl"].kimi_dsl_qsfa_sinks.data_ptr()
    assert args["sinks"].shape == (kernel_heads,)
    assert args["sinks"].dtype == torch.float32
    assert torch.isneginf(args["sinks"]).all()
    for name, expected in (
        ("block_table", table),
        ("sparse_indices", kwargs["topk_indices"]),
        ("actual_seq_lengths_query", kwargs["actual_seq_lengths_query"]),
        ("actual_seq_lengths_kv", kwargs["actual_seq_lengths_key"]),
    ):
        assert args[name].is_contiguous()
        torch.testing.assert_close(args[name], expected.int())
    assert (args["sparse_mode"], args["return_softmax_lse"]) == (sparse_mode, use_dcp)
    assert (args["layout_query"], args["layout_kv"], args["attention_mode"]) == ("TND", "PA_BSND", 2)
    assert (args["key_quant_mode"], args["value_quant_mode"], args["quant_scale_repo_mode"]) == (2, 2, 1)
    assert (args["rope_head_dim"], args["tile_size"], args["sparse_block_size"]) == (64, 128, 1)
    assert args["scale_value"] == kwargs["sfa_impl"].scale
    if use_dcp:
        output, maximum, total = result
        stats = torch.arange(2 * 3 * kernel_heads, dtype=torch.float32).view(2, 1, 3, kernel_heads)
        torch.testing.assert_close(maximum, stats[0, :, :, :heads])
        torch.testing.assert_close(total, stats[1, :, :, :heads])
    else:
        output = result
    torch.testing.assert_close(output, query[..., :512])


@pytest.mark.parametrize("cp_kind", ["pcp", "dsa_cp"])
def test_cp_prefill_uses_token_local_metadata(arena, cp_kind):
    _, kwargs = make_inputs(12)
    metadata = kwargs["attn_metadata"]
    metadata.num_prefills = 1
    metadata.pcp_has_global_prefill = cp_kind == "pcp"
    metadata.dsa_cp_context = object() if cp_kind == "dsa_cp" else None
    A5DeviceAdaptor.execute_sparse_flash_attention_process(**kwargs)
    arena.assert_called_once()
    torch.testing.assert_close(
        arena.call_args.kwargs["actual_seq_lengths_query"], kwargs["actual_seq_lengths_query"].int()
    )


@pytest.mark.parametrize("unsupported", ["no_sinks", "e5m2", "row_width", "page_size", "row_stride", "tp_mixed"])
def test_unsupported_recipe_uses_native_attn(arena, monkeypatch, unsupported):
    query, kwargs = make_inputs(12)
    cache = kwargs["kv_cache"][0]
    if unsupported == "no_sinks":
        del kwargs["sfa_impl"].kimi_dsl_qsfa_sinks
    elif unsupported == "tp_mixed":
        kwargs["attn_metadata"].num_prefills = 1
    elif unsupported == "e5m2":
        cache = cache.view(torch.float8_e5m2)
    elif unsupported == "row_width":
        cache = cache[..., :640]
    elif unsupported == "page_size":
        cache = torch.empty(2, 1025, 1, 656, dtype=cache.dtype)
    else:
        cache = torch.empty(4, 128, 1, 672, dtype=cache.dtype)[..., :656]
    kwargs["kv_cache"] = (cache,)
    expected = query[..., :512]
    native = Mock(return_value=(expected, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention_vllm", native, raising=False)
    actual = A5DeviceAdaptor.execute_sparse_flash_attention_process(**kwargs)
    assert actual is expected
    native.assert_called_once()
    assert native.call_args.kwargs["key"] is cache
    arena.assert_not_called()
