# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for MiniMax M3 sparse attention layer wiring in ``msa_m3``."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import local_visible_lengths
from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.minimax_m3 import MiniMaxM3SparseAttention, MiniMaxM3SparseForCausalLM
from vllm_ascend.models.minimax_m3 import msa_m3 as msa_m3_module
from vllm_ascend.models.minimax_m3.minimax_m3 import (
    _cast_for_cache,
    _resolve_layer_kv_cache_dtype,
    _resolve_layer_kv_cache_dtypes,
    _scatter_index_cache,
)
from vllm_ascend.models.minimax_m3.msa_m3 import (
    AscendMiniMaxM3IndexerBackend,
    AscendMiniMaxM3IndexerCache,
    AscendMiniMaxM3IndexerDecodeMetadata,
    AscendMiniMaxM3IndexerImpl,
    AscendMiniMaxM3IndexerLinear,
    AscendMiniMaxM3IndexerMetadata,
    AscendMiniMaxM3IndexerMetadataBuilder,
    AscendMiniMaxM3IndexerPrefillMetadata,
    AscendMiniMaxM3SparseBackend,
    AscendMiniMaxM3SparseDecodeMetadata,
    AscendMiniMaxM3SparseImpl,
    AscendMiniMaxM3SparseMetadata,
    AscendMiniMaxM3SparseMetadataBuilder,
    AscendMiniMaxM3SparsePrefillMetadata,
    _register_m3_sparse_packed_modules,
    _sparse_proj_quant_type,
    _use_fused_qkv_indexer,
    minimax_m3_sparse_forward,
)
from vllm_ascend.models.minimax_m3.ops import msa_m3_npu as msa_m3_npu_module
from vllm_ascend.models.minimax_m3.ops import msa_m3_union as union_module
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    _as_ascendc_index_kv_cache,
    _decode_gbsa_block_counts,
    _index_key_scale,
    _minimax_m3_index_score,
    _minimax_m3_index_score_topk,
    minimax_m3_index_decode,
    minimax_m3_index_prefill,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    minimax_m3_sparse_attn_decode as minimax_m3_sparse_attn_decode_npu,
)
from vllm_ascend.ops.triton.msa import msa_m3_index_postprocess
from vllm_ascend.ops.triton.msa import remap_index_slots as remap_slots_module
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import FP32_INDEX_SENTINEL
from vllm_ascend.utils import AscendDeviceType


@pytest.mark.parametrize(
    ("device_type", "kv_dtype", "expected_precision"),
    [
        (AscendDeviceType.A3, torch.bfloat16, 0),
        (AscendDeviceType.A5, torch.bfloat16, 1),
        (AscendDeviceType.A3, torch.float8_e4m3fn, 1),
        (AscendDeviceType.A5, torch.float8_e4m3fn, 1),
        (AscendDeviceType.A3, torch.float16, 0),
        (AscendDeviceType.A5, torch.float16, 0),
    ],
)
def test_gbsa_softmax_precision_dtype_scope(device_type, kv_dtype, expected_precision, monkeypatch):
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    assert msa_m3_npu_module._gbsa_softmax_precision(kv_dtype) == expected_precision


@pytest.fixture
def mock_gbsa_ops(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    gbsa_metadata_op = MagicMock()
    gbsa_metadata_op.return_value = torch.zeros(1024, dtype=torch.int32)
    gbsa_attention_op = MagicMock()
    gbsa_ops_module = ModuleType("cann_ops_transformer.ops")
    gbsa_ops_module.generic_block_sparse_attention_metadata = gbsa_metadata_op  # type: ignore[attr-defined]
    gbsa_ops_module.generic_block_sparse_attention = gbsa_attention_op  # type: ignore[attr-defined]
    transformer_module = ModuleType("cann_ops_transformer")
    transformer_module.generic_block_sparse_attention_metadata = gbsa_metadata_op  # type: ignore[attr-defined]
    transformer_module.generic_block_sparse_attention = gbsa_attention_op  # type: ignore[attr-defined]
    transformer_module.ops = gbsa_ops_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", transformer_module)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", gbsa_ops_module)
    return gbsa_metadata_op, gbsa_attention_op


@pytest.fixture(autouse=True)
def reset_union_availability(monkeypatch: pytest.MonkeyPatch):
    # Optional packages are explicitly enabled by the Union integration fixture.
    monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops.index.union_sparse_gen.union_sparse_gen", None)
    msa_m3_module._can_use_union_attention.cache_clear()
    yield
    msa_m3_module._can_use_union_attention.cache_clear()


@pytest.fixture
def mock_union_ops(monkeypatch: pytest.MonkeyPatch, mock_gbsa_ops):
    nn_ops = ModuleType("cann_ops_nn")
    nn_ops.union_sparse_gen_launch = MagicMock(  # type: ignore[attr-defined]
        return_value=(torch.zeros(1), torch.zeros(1), torch.zeros(1))
    )
    monkeypatch.setitem(sys.modules, "cann_ops_nn", nn_ops)
    builders = (MagicMock(), MagicMock())
    for name, builder_name, builder in (
        (
            "cann_ops_nn.ops.index.union_sparse_gen.union_sparse_gen",
            "union_sparse_gen_builder",
            builders[0],
        ),
        (
            "cann_ops_transformer.ops.attention.generic_block_sparse_attention.generic_block_sparse_attention",
            "generic_block_sparse_attention_op_builder",
            builders[1],
        ),
    ):
        module = ModuleType(name)
        setattr(module, builder_name, builder)
        monkeypatch.setitem(sys.modules, name, module)
    return nn_ops.union_sparse_gen_launch, *mock_gbsa_ops, builders  # type: ignore[attr-defined]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_gbsa_prefix_normalization_preserves_valid_selection(dtype: torch.dtype, strided: bool) -> None:
    # Positive values beyond ``count`` are residual data; sorting must not
    # promote them into the valid selection.
    source = torch.tensor([[[8, 3, 99, 2], [4, -1, 9, -1], [6, 2, 1, 0], [5, 4, 3, 2]]], dtype=dtype)
    counts = torch.tensor([[2, 1, 4, 0]], dtype=torch.int32)
    if strided:
        storage = torch.zeros((*source.shape[:-1], source.shape[-1] * 2), dtype=dtype)
        storage[..., ::2].copy_(source)
        source = storage[..., ::2]
        count_storage = torch.zeros((1, counts.shape[-1] * 2), dtype=counts.dtype)
        count_storage[..., ::2].copy_(counts)
        counts = count_storage[..., ::2]
        assert not source.is_contiguous()
        assert not counts.is_contiguous()
    original, original_counts = source.clone(), counts.clone()

    normalized = msa_m3_npu_module._sort_valid_gbsa_prefix(source, counts)

    expected = torch.tensor([[[3, 8, -1, -1], [4, -1, -1, -1], [0, 1, 2, 6], [-1, -1, -1, -1]]], dtype=torch.int32)
    torch.testing.assert_close(normalized, expected, rtol=0, atol=0)
    assert normalized.dtype == torch.int32
    assert normalized.is_contiguous()
    assert torch.equal(source, original)
    assert torch.equal(counts, original_counts)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("tokens", [16, 64])
def test_gbsa_prefix_normalization_uses_float32_sort(dtype: torch.dtype, tokens: int) -> None:
    source = torch.tensor([1040, 0, 513, 99], dtype=dtype).repeat(1, tokens, 1)
    counts = torch.full((1, tokens), 3, dtype=torch.int32)
    with patch.object(torch, "sort", wraps=torch.sort) as sort:
        normalized = msa_m3_npu_module._sort_valid_gbsa_prefix(source, counts)
    assert sort.call_count == 1
    assert sort.call_args.args[0].dtype == torch.float32
    expected = torch.tensor([0, 513, 1040, -1], dtype=torch.int32).repeat(1, tokens, 1)
    torch.testing.assert_close(normalized, expected, rtol=0, atol=0)
    assert normalized.is_contiguous()


@dataclass
class BatchSpec:
    seq_lens: list[int]
    query_lens: list[int]
    name: str = "unnamed"

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)


def _create_common_attn_metadata(
    batch_spec: BatchSpec,
    block_size: int,
    device: torch.device,
) -> AscendCommonAttentionMetadata:
    query_start_loc = torch.zeros(
        batch_spec.batch_size + 1,
        dtype=torch.int32,
        device=device,
    )
    query_start_loc[1:] = torch.tensor(
        batch_spec.query_lens,
        dtype=torch.int32,
        device=device,
    ).cumsum(0)
    query_start_loc_cpu = query_start_loc.cpu()
    num_tokens = sum(batch_spec.query_lens)

    seq_lens = torch.tensor(batch_spec.seq_lens, dtype=torch.int32, device=device)
    seq_lens_cpu = seq_lens.cpu()
    max_seq_len = int(seq_lens_cpu.max())
    context_lens = [batch_spec.seq_lens[i] - batch_spec.query_lens[i] for i in range(batch_spec.batch_size)]
    num_computed_tokens_cpu = torch.tensor(context_lens, dtype=torch.int32)
    max_blocks = (max(batch_spec.seq_lens) + block_size - 1) // block_size
    block_table_tensor = torch.arange(
        batch_spec.batch_size * max_blocks,
        dtype=torch.int32,
        device=device,
    ).view(batch_spec.batch_size, max_blocks)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    return AscendCommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        _seq_lens_cpu=seq_lens_cpu,
        _num_computed_tokens_cpu=num_computed_tokens_cpu,
        num_reqs=batch_spec.batch_size,
        num_actual_tokens=num_tokens,
        max_query_len=max(batch_spec.query_lens),
        max_seq_len=max_seq_len,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        causal=True,
    )


def _make_vllm_config(
    *,
    max_num_batched_tokens: int = 8192,
) -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(indexer_decode_cp=False),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "layer0.attn.index_cache": SimpleNamespace(local_blocks=1),
                "layer0.attn": SimpleNamespace(
                    num_heads=4,
                    num_kv_heads=2,
                    head_dim=128,
                    topk_blocks=16,
                    main_kv_cache_format="native",
                ),
            }
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
    )


def _make_sparse_builder(
    device: torch.device,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    *,
    impl: AscendMiniMaxM3SparseImpl | None = None,
) -> AscendMiniMaxM3SparseMetadataBuilder:
    vllm_config = _make_vllm_config()
    layer = vllm_config.compilation_config.static_forward_context["layer0.attn"]
    if impl is not None:
        layer.num_heads = impl.num_heads
        layer.num_kv_heads = impl.num_kv_heads
        layer.main_kv_cache_format = impl.main_kv_cache_format
    vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=7, parallel_drafting=False)
    vllm_config.speculative_config = SimpleNamespace(
        num_speculative_tokens=7, max_num_new_slots_for_drafting=0, parallel_drafting=False
    )
    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=layer.num_kv_heads,
        head_size=128,
        head_size_v=128,
        dtype=kv_cache_dtype,
    )
    return AscendMiniMaxM3SparseMetadataBuilder(
        spec,
        ["layer0.attn"],
        vllm_config,
        device,
    )


def _make_indexer_builder(
    device: torch.device,
    *,
    tp_size: int = 1,
) -> AscendMiniMaxM3IndexerMetadataBuilder:
    vllm_config = _make_vllm_config()
    vllm_config.parallel_config.tensor_parallel_size = tp_size
    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        head_size_v=128,
        dtype=torch.bfloat16,
    )
    return AscendMiniMaxM3IndexerMetadataBuilder(
        spec,
        ["layer0.attn.index_cache"],
        vllm_config,
        device,
    )


def test_minimax_m3_sparse_custom_op_registered() -> None:
    assert hasattr(torch.ops.vllm, "minimax_m3_sparse_forward")


def test_sparse_backend_get_name() -> None:
    assert AscendMiniMaxM3SparseBackend.get_name() == "ASCEND_MINIMAX_M3_SPARSE"
    assert AscendMiniMaxM3SparseBackend.is_sparse() is True


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
@pytest.mark.parametrize("heads", [1, 2])
def test_sparse_backend_binds_token_major_views(layout, heads):
    spec = AttentionSpec(block_size=128, num_kv_heads=heads, head_size=128, dtype=torch.bfloat16)
    pages = torch.zeros((2, heads, 128, 512), dtype=torch.uint8)
    layer = SimpleNamespace()
    layer.bind_kv_cache = lambda views: setattr(layer, "kv_cache", views)
    AscendMiniMaxM3SparseBackend.bind_kv_cache(layer, pages, spec, SimpleNamespace(kv_cache_layout=layout))

    key, value = layer.kv_cache
    assert key.shape == value.shape == (2, 128, heads, 128)
    key[1, 3, -1, 5] = 7
    value[1, 3, -1, 5] = 9
    physical = pages.view(torch.bfloat16).view(2, 2, heads, 128, 128)
    if layout == "LBNHC":
        physical = physical.view(2, 2, 128, heads, 128).transpose(2, 3)
    assert physical[1, :, -1, 3, 5].tolist() == [7, 9]


@pytest.mark.parametrize("heads,layout", [(2, "LBNHC"), (1, "LBHNC")])
def test_sparse_rebind_drops_previous_hnd_transfer_view(heads, layout):
    from vllm_ascend.attention.kv_cache_binding import resolve_connector_kv_caches

    # A layer without a cache setter must also support rebind without detach.
    layer = SimpleNamespace()
    layer.bind_kv_cache = lambda views: setattr(layer, "kv_cache", views)

    def bind(num_heads, page_layout):
        spec = AttentionSpec(block_size=128, num_kv_heads=num_heads, head_size=128, dtype=torch.bfloat16)
        page = torch.empty((2, num_heads, 128, 512), dtype=torch.uint8)
        AscendMiniMaxM3SparseBackend.bind_kv_cache(layer, page, spec, SimpleNamespace(kv_cache_layout=page_layout))
        return resolve_connector_kv_caches({"owner": page}, {"owner": layer})["owner"]

    old = bind(2, "LBHNC")
    assert old is not layer.kv_cache
    current = bind(heads, layout)
    assert current is layer.kv_cache
    assert current[0].data_ptr() != old[0].data_ptr()


@pytest.mark.parametrize("rows", [0, 2])
def test_prefill_gather_metadata_accepts_empty_padded_batch(rows):
    builder = object.__new__(AscendMiniMaxM3IndexerMetadataBuilder)
    builder.block_size, builder.index_page_shards, builder.index_page_rank = 128, 4, 0
    gather_page_ids, gathered_block_table = builder._build_prefill_gather_metadata(
        torch.full((rows, 4), -1, dtype=torch.int32), torch.zeros(rows, dtype=torch.int32)
    )
    assert gather_page_ids.shape == (0,) and gather_page_ids.dtype == torch.int64
    assert gathered_block_table.shape == (rows, 0) and gathered_block_table.dtype == torch.int32


@patch("vllm_ascend.models.minimax_m3.msa_m3.get_current_vllm_config")
def test_indexer_cache_uses_sfa_indexer_spec(mock_get_vllm_config: MagicMock) -> None:
    mock_get_vllm_config.return_value = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    vllm_config = _make_vllm_config()
    vllm_config.cache_config = SimpleNamespace(block_size=128)

    index_cache = AscendMiniMaxM3IndexerCache(
        head_dim=128,
        prefix="layer0.attn.index_cache",
    )
    spec = index_cache.get_kv_cache_spec(vllm_config)
    old_full_spec = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        head_size_v=128,
        dtype=torch.bfloat16,
    )

    assert type(spec) is AscendSFAIndexerCacheSpec
    assert spec.page_size_bytes * 2 == old_full_spec.page_size_bytes
    # CP divides logical tokens across ranks before Core maps local kernel slots.
    sharded = AscendSFAIndexerCacheSpec(
        block_size=512, indexer_cp_size=2, num_kv_heads=1, head_size=128, dtype=spec.dtype
    )
    backing = torch.zeros(4, 2, 128, 128, dtype=spec.dtype)
    pages = backing[:, 1:]
    AscendMiniMaxM3IndexerBackend.bind_kv_cache(index_cache, pages, sharded)
    (keys,) = index_cache.kv_cache
    assert keys.shape == (4, 128, 128)
    assert keys.data_ptr() == pages.data_ptr() and keys.stride(0) == pages.stride(0)
    keys[2].fill_(7)
    assert backing[2, 1].eq(7).all()
    assert not backing[:, 0].any() and not backing[[0, 1, 3], 1].any()
    assert AscendMiniMaxM3IndexerBackend.get_kv_cache_shape(
        num_blocks=4,
        block_size=128,
        num_kv_heads=1,
        head_size=128,
    ) == (4, 128, 128)


@patch(
    "vllm_ascend.models.minimax_m3.minimax_m3.kv_cache_dtype_str_to_dtype",
    return_value=torch.bfloat16,
)
def test_m3_kv_cache_dtype_skip_layers_keeps_gqa_bf16_and_msa_fp8(
    mock_kv_dtype: MagicMock,
) -> None:
    cache_config = SimpleNamespace(
        cache_dtype="fp8",
        kv_cache_dtype_skip_layers=["0", "1", "2"],
    )
    model_config = SimpleNamespace(dtype=torch.bfloat16)

    assert _resolve_layer_kv_cache_dtype(cache_config, "model.layers.0.self_attn") == "auto"
    assert _resolve_layer_kv_cache_dtype(cache_config, "model.layers.2.self_attn") == "auto"
    assert _resolve_layer_kv_cache_dtype(cache_config, "model.layers.3.self_attn") == "fp8"
    assert _resolve_layer_kv_cache_dtype(cache_config, "model.layers.59.self_attn") == "fp8"
    assert _resolve_layer_kv_cache_dtypes(
        cache_config,
        "model.layers.0.self_attn",
        model_config,
    ) == ("auto", torch.bfloat16)
    assert _resolve_layer_kv_cache_dtypes(
        cache_config,
        "model.layers.2.self_attn",
        model_config,
    ) == ("auto", torch.bfloat16)
    assert _resolve_layer_kv_cache_dtypes(
        cache_config,
        "model.layers.3.self_attn",
        model_config,
    ) == ("fp8", torch.float8_e4m3fn)
    assert _resolve_layer_kv_cache_dtypes(
        cache_config,
        "model.layers.59.self_attn",
        model_config,
    ) == ("fp8", torch.float8_e4m3fn)
    assert mock_kv_dtype.call_count == 2


def test_m3_fixed_scale_fp8_cache_cast_clamps_e4m3_range() -> None:
    source = torch.tensor([-500.0, -1.0, 1.0, 500.0], dtype=torch.float32)
    cache = torch.empty(1, dtype=torch.float8_e4m3fn)

    actual = _cast_for_cache(source, cache)

    assert actual.dtype == torch.float8_e4m3fn
    assert torch.equal(actual.float(), torch.tensor([-448.0, -1.0, 1.0, 448.0]))


@pytest.mark.parametrize(("replicas", "head"), [(1, 1), (2, 0)])
@patch("vllm_ascend.models.minimax_m3.minimax_m3.get_tensor_model_parallel_rank", return_value=1)
def test_m3_c8_v_scale_follows_v_projection_head(_rank, replicas, head):
    layer = SimpleNamespace(
        qkv_proj=SimpleNamespace(num_kv_head_replicas=replicas), total_num_kv_heads=2, num_kv_heads=1, head_dim=4
    )
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    param = torch.nn.Parameter(torch.empty(1, 4), requires_grad=False)
    MiniMaxM3SparseAttention._load_int8_v_scale(layer, param, weight.flatten())
    torch.testing.assert_close(param, weight[head : head + 1])


@patch("vllm_ascend.models.minimax_m3.msa_m3.get_current_vllm_config")
def test_m3_indexer_cache_spec_follows_resolved_fp8_dtype(mock_get_vllm_config: MagicMock) -> None:
    mock_get_vllm_config.return_value = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    vllm_config = _make_vllm_config()
    vllm_config.cache_config = SimpleNamespace(block_size=128)
    index_cache = AscendMiniMaxM3IndexerCache(
        head_dim=128,
        prefix="model.layers.3.self_attn.attn.index_cache",
        kv_cache_dtype="fp8",
        kv_cache_torch_dtype=torch.float8_e4m3fn,
    )

    spec = index_cache.get_kv_cache_spec(vllm_config)

    assert spec.dtype == torch.float8_e4m3fn
    assert spec.cache_dtype_str == "fp8"


def test_a5_decode_topk_keeps_fused_postprocess_fast_path() -> None:
    source_path = Path(msa_m3_index_postprocess.__file__).with_name("msa_m3_index_topk.py")
    source = source_path.read_text(encoding="utf-8")
    decode_source = source[source.index("def minimax_m3_index_decode(") :]

    assert "_decode_index_score_pad_tail_kernel" not in source
    assert "score = torch.full(" in decode_source
    assert "_, topk_idx_raw = torch.topk(score, k=topk" in decode_source
    assert "_index_topk_postprocess_kernel" in decode_source
    assert "return topk_idx, select_num_idx" in decode_source


@pytest.mark.parametrize("sorted_output", [False, True])
@pytest.mark.parametrize("provided_output", [False, True])
def test_a5_decode_postprocess_dispatch_preserves_output_buffer(sorted_output, provided_output) -> None:
    from vllm_ascend.ops.triton.msa import msa_m3_index_topk as a5_ops

    query_len, heads, topk, requests = 4, 2, 16, 3
    tokens = requests * query_len
    query = torch.zeros(tokens, heads, 128, dtype=torch.bfloat16)
    cache = torch.zeros(8, 128, 128, dtype=torch.bfloat16)
    table = torch.zeros(requests, 8, dtype=torch.int32)
    lengths = torch.tensor([129, 257, 0], dtype=torch.int32)
    output = torch.full((heads, tokens + 4, topk), -99, dtype=torch.int32) if provided_output else None
    score_kernel, legacy_post, sorted_post = MagicMock(), MagicMock(), MagicMock()

    def populate_scores(*args, **kwargs):
        scores = args[2]
        scores.copy_(torch.arange(scores.shape[-1], dtype=torch.float32))

    score_kernel.__getitem__.return_value.side_effect = populate_scores
    with (
        patch.object(a5_ops, "_decode_qk_score_kernel", score_kernel),
        patch.object(a5_ops, "_index_topk_postprocess_kernel", legacy_post),
        patch.object(a5_ops, "_index_topk_sorted_postprocess_kernel", sorted_post),
        patch.object(a5_ops, "_decode_qk_score_target_programs", return_value=32),
        patch.object(
            a5_ops.triton, "next_power_of_2", side_effect=lambda value: 1 << (value - 1).bit_length(), create=True
        ),
    ):
        indices, counts = a5_ops.minimax_m3_index_decode(
            query,
            cache,
            table,
            lengths,
            1024,
            topk,
            0,
            1,
            heads,
            query_len,
            out=output,
            sort_indices=sorted_output,
        )
    assert indices.shape == (heads, tokens, topk)
    assert counts.shape == (heads, tokens)
    assert indices.dtype == counts.dtype == torch.int32
    if output is not None:
        assert indices.data_ptr() == output.data_ptr()
        assert indices.stride() == output.stride()
        assert torch.all(output[:, tokens:] == -99)
    if sorted_output:
        legacy_post.__getitem__.assert_not_called()
        sorted_post.__getitem__.assert_called_once_with((3, heads))
        launch = sorted_post.__getitem__.return_value.call_args
        assert launch.args[1] is indices
        assert launch.args[10:13] == indices.stride()
        assert launch.kwargs["ROWS"] == 4
        assert launch.kwargs["TILE"] == 32
        assert launch.kwargs["SENTINEL"] == float(FP32_INDEX_SENTINEL)
    else:
        sorted_post.__getitem__.assert_not_called()
        legacy_post.__getitem__.assert_called_once_with((tokens, heads))


def test_a5_sorted_decode_empty_batch_skips_kernels() -> None:
    from vllm_ascend.ops.triton.msa import msa_m3_index_topk as a5_ops

    with patch.object(a5_ops, "_decode_qk_score_kernel") as score:
        indices, counts = a5_ops.minimax_m3_index_decode(
            torch.empty(0, 1, 128),
            torch.empty(1, 128, 128),
            torch.empty(0, 1, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            128,
            16,
            0,
            1,
            1,
            1,
            sort_indices=True,
        )
    score.__getitem__.assert_not_called()
    assert indices.shape == (1, 0, 16)
    assert counts.shape == (1, 0)


@pytest.mark.parametrize("invalid", ["dtype", "capacity", "fp32_range"])
def test_a5_sorted_decode_rejects_invalid_buffers_before_launch(invalid) -> None:
    from vllm_ascend.ops.triton.msa import msa_m3_index_topk as a5_ops

    output = torch.empty(1, 1, 16, dtype=torch.int64 if invalid == "dtype" else torch.int32)
    if invalid == "capacity":
        output = output[:, :0]
    maximum = ((1 << 24) + 1) * 128 if invalid == "fp32_range" else 128
    with patch.object(a5_ops, "_decode_qk_score_kernel") as score, pytest.raises(ValueError):
        a5_ops.minimax_m3_index_decode(
            torch.empty(1, 1, 128),
            torch.empty(1, 128, 128),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            maximum,
            16,
            0,
            1,
            1,
            1,
            out=output,
            sort_indices=True,
        )
    score.__getitem__.assert_not_called()


def test_a3_decode_topk_uses_fused_prepare_and_postprocess() -> None:
    source_path = Path(msa_m3_index_postprocess.__file__)
    source = source_path.read_text(encoding="utf-8")

    assert "def _ascendc_decode_score_prepare_kernel(" in source
    assert "_, raw_indices = torch.topk(prepared, k=topk" in source
    assert "def _ascendc_decode_topk_postprocess_kernel(" in source
    assert "return indices, counts" in source


@pytest.mark.parametrize("topk", [3, 16, 32])
def test_decode_ordering_launches_share_exact_fp32_sentinel(topk: int) -> None:
    ops = msa_m3_index_postprocess
    general, batched = MagicMock(), MagicMock()
    with (
        patch.object(ops, "_ascendc_decode_score_prepare_kernel"),
        patch.object(ops, "_ascendc_decode_topk_postprocess_kernel", general),
        patch.object(ops, "_ascendc_decode_topk_sorted_batched_kernel", batched),
        patch.object(
            ops.triton, "next_power_of_2", side_effect=lambda value: 1 << (value - 1).bit_length(), create=True
        ),
    ):
        ops.index_decode_topk_fused(
            torch.zeros(1, 8, 32), torch.tensor([129, 257], dtype=torch.int32), 4, topk, 32, sort_indices=True
        )
    selected, unused = (batched, general) if topk == 16 else (general, batched)
    unused.__getitem__.assert_not_called()
    assert selected.__getitem__.return_value.call_args.kwargs["SENTINEL"] == float(FP32_INDEX_SENTINEL)


@pytest.mark.parametrize("logical_blocks,accepted", [(1 << 24, True), ((1 << 24) + 1, False)])
def test_sorted_decode_exact_fp32_id_boundary(logical_blocks: int, accepted: bool) -> None:
    # A zero-token tensor checks the public range guard without a large allocation.
    score = torch.empty((1, 0, logical_blocks), dtype=torch.float32)
    context = torch.empty(0, dtype=torch.int32)
    if accepted:
        indices, counts = msa_m3_index_postprocess.index_decode_topk_fused(
            score, context, 1, 16, logical_blocks, sort_indices=True
        )
        assert indices.shape == (1, 0, 16) and counts.shape == (1, 0)
    else:
        with pytest.raises(ValueError, match="exactly representable"):
            msa_m3_index_postprocess.index_decode_topk_fused(score, context, 1, 16, logical_blocks, sort_indices=True)


@patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context")
def test_minimax_m3_sparse_forward_dispatches_to_layer(
    mock_get_forward_context: MagicMock,
) -> None:
    layer = MagicMock()
    layer._run_sparse_attention = MagicMock()
    mock_get_forward_context.return_value = MagicMock(
        attn_metadata={"layer.attn": object()},
        no_compile_layers={"layer.attn": layer},
    )

    q = torch.randn(2, 32, 128)
    k = torch.randn(2, 2, 128)
    v = torch.randn(2, 2, 128)
    index_q = torch.randn(2, 2, 128)
    index_k = torch.randn(2, 128)
    out = torch.empty(2, 32 * 128)

    minimax_m3_sparse_forward(q, k, v, index_q, index_k, out, "layer.attn")

    layer._run_sparse_attention.assert_called_once_with(q, k, v, index_q, index_k, out)


@patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context")
def test_minimax_m3_sparse_forward_zeros_output_without_dict_metadata(
    mock_get_forward_context: MagicMock,
) -> None:
    mock_get_forward_context.return_value = MagicMock(attn_metadata=None)
    out = torch.ones(2, 32 * 128)
    minimax_m3_sparse_forward(
        torch.randn(2, 32, 128),
        torch.randn(2, 2, 128),
        torch.randn(2, 2, 128),
        torch.randn(2, 2, 128),
        torch.randn(2, 128),
        out,
        "layer.attn",
    )
    assert torch.all(out == 0)


@pytest.mark.parametrize(
    "batch_spec",
    [
        BatchSpec(seq_lens=[129, 257], query_lens=[129, 257], name="prefill_only"),
        BatchSpec(seq_lens=[130, 131], query_lens=[1, 1], name="decode_only"),
    ],
    ids=lambda case: case.name,
)
def test_sparse_metadata_builder(batch_spec: BatchSpec, mock_gbsa_ops) -> None:
    device = torch.device("cpu")
    builder = _make_sparse_builder(device)
    common = _create_common_attn_metadata(batch_spec, block_size=128, device=device)
    metadata = builder.build(0, common)

    assert metadata.num_actual_tokens == sum(batch_spec.query_lens)
    assert metadata.num_decodes + metadata.num_prefills == batch_spec.batch_size
    if batch_spec.name == "decode_only":
        assert metadata.num_decodes == batch_spec.batch_size
        assert metadata.prefill is None
        assert metadata.decode is not None
        assert metadata.decode.decode_query_len == 1
    else:
        assert metadata.num_prefills == batch_spec.batch_size
        assert metadata.decode is None
        assert metadata.prefill is not None
        assert metadata.prefill.max_kv_blocks == 3
        assert metadata.prefill.cu_seqlens_q.data_ptr() == builder.prefill_cu_seqlens_q_buffer.data_ptr()
        rebuilt = builder.build(0, common)
        assert rebuilt.prefill is not None
        assert rebuilt.prefill.cu_seqlens_q.data_ptr() == metadata.prefill.cu_seqlens_q.data_ptr()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_unsupported_fp8_cache_rejected_before_union_loading(monkeypatch, mock_union_ops, device_type):
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    with pytest.raises(TypeError, match="FP8 sparse attention is not supported on this device"):
        AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "fp8", topk_blocks=16, sparse_block_size=128)
    for builder in mock_union_ops[-1]:
        builder.load.assert_not_called()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
@pytest.mark.parametrize("cache_dtype", ["int8", torch.int8])
def test_unsupported_union_dtype_does_not_load_extensions(monkeypatch, mock_union_ops, device_type, cache_dtype):
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    assert not msa_m3_module._can_use_union_attention(cache_dtype, 16, 1, 128, 128)
    for builder in mock_union_ops[-1]:
        builder.load.assert_not_called()


def test_a3_int8_prefill_keeps_native_dispatch(monkeypatch, mock_union_ops):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    counts = MagicMock(side_effect=AssertionError("INT8 must not prepare Union counts"))
    monkeypatch.setattr(msa_m3_module, "prefill_topk_counts_cpu", counts)
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "int8", topk_blocks=16, sparse_block_size=128)
    builder = _make_sparse_builder(torch.device("cpu"), torch.int8, impl=impl)
    common = _create_common_attn_metadata(BatchSpec([257], [17]), 128, torch.device("cpu"))
    md = builder.build(0, common)
    assert not impl.use_union_attention and not builder.union_topk_count_buffers
    assert md.prefill.union_gbsa_metadata is None and md.prefill.union_topk_counts is None
    native, union = MagicMock(), MagicMock()
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn", native)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", union)
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    query = torch.empty(17, 16 * 128, dtype=torch.bfloat16)
    cache = (
        torch.empty(3, 128, 1, 128, dtype=torch.int8),
        torch.empty(3, 128, 1, 128, dtype=torch.int8),
        torch.ones(3, 1, 128, 1),
    )
    indices = torch.zeros(1, 17, 16, dtype=torch.int32)
    layer = SimpleNamespace(layer_name="attn", int8_v_scale=torch.ones(1, 128), int8_p_scale=torch.full((1,), 127.0))
    output = torch.empty_like(query)
    assert impl.forward(layer, query, cache, (None, indices, None), output) is output
    native.assert_called_once()
    assert native.call_args.args[0].dtype == torch.bfloat16
    assert native.call_args.args[1] is cache and native.call_args.args[2] is indices

    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    valid_counts = (indices >= 0).sum(-1, dtype=torch.int32)
    with patch.object(msa_m3_module, "_minimax_m3_sparse_attn_gbsa") as gbsa:
        impl.forward(layer, query, cache, (None, (indices, valid_counts), None), output)
    kwargs = gbsa.call_args.kwargs
    assert kwargs["ordered_counts"] is valid_counts and kwargs["gbsa_metadata_cache"] is not None
    torch.testing.assert_close(kwargs["int8_k_scale"], cache[2].squeeze(-1))
    assert kwargs["int8_v_scale"] is layer.int8_v_scale and kwargs["int8_p_scale"] is layer.int8_p_scale
    union.assert_not_called()
    counts.assert_not_called()
    for extension in mock_union_ops[-1]:
        extension.load.assert_not_called()


def test_fp8_fallback_prefill_uses_native_union_on_a5(monkeypatch, mock_union_ops):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    impl = AscendMiniMaxM3SparseImpl(
        16, 128, 0.5, 1, "fp8", topk_blocks=16, sparse_block_size=128, main_kv_cache_format="fp8_fallback"
    )
    assert impl.use_union_attention
    builder = _make_sparse_builder(torch.device("cpu"), torch.float8_e4m3fn, impl=impl)
    common = _create_common_attn_metadata(BatchSpec([4096], [50]), 128, torch.device("cpu"))
    md = builder.build(0, common)
    assert md.prefill.union_gbsa_metadata is not None
    assert md.prefill.compact_block_table is None
    assert mock_union_ops[1].call_args.kwargs["quant_mode"] == 5


def test_fp8_fallback_without_union_reuses_only_fused_topk(monkeypatch, mock_gbsa_ops):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    impl = AscendMiniMaxM3SparseImpl(
        16, 128, 0.5, 1, "fp8", topk_blocks=16, sparse_block_size=128, main_kv_cache_format="fp8_fallback"
    )
    builder = _make_sparse_builder(torch.device("cpu"), torch.float8_e4m3fn, impl=impl)
    common = _create_common_attn_metadata(BatchSpec([4096], [50]), 128, torch.device("cpu"))
    md = builder.build(0, common)
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    native = MagicMock()
    run = MagicMock(side_effect=lambda q, *args, **kwargs: torch.zeros_like(q))
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn", native)
    monkeypatch.setattr(msa_m3_npu_module, "_run_generic_block_sparse_attention", run)
    query = torch.empty(50, 16 * 128, dtype=torch.bfloat16)
    cache = torch.empty(2, 32, 128, 1, 128, dtype=torch.float8_e4m3fn)
    indices = torch.arange(16, dtype=torch.int32).repeat(1, 50, 1)
    counts = torch.full((1, 50), 16, dtype=torch.int32)

    def forward(selected):
        return impl.forward(
            SimpleNamespace(layer_name="attn"), query, cache, (None, selected, None), torch.empty_like(query)
        )

    forward((indices, counts))
    args, kwargs = run.call_args
    assert args[3] is indices and args[5] is counts
    assert args[6].dtype == torch.int64 and kwargs["indices_are_sorted"]
    schedule = kwargs["gbsa_metadata_cache"]
    assert schedule is not None
    forward((indices + 1, counts))
    assert run.call_args.args[6] is args[6]
    assert run.call_args.kwargs["gbsa_metadata_cache"] is schedule
    native.assert_not_called()
    md = builder.build(0, common)
    forward((indices, counts))
    assert run.call_args.kwargs["gbsa_metadata_cache"] is not schedule

    # No count, incompatible count layout, strided IDs and an unfused producer
    # must continue to use the ordinary normalization path.
    forward(indices)
    forward((indices, counts.long()))
    forward((indices, counts[:, :-1]))
    forward((indices.repeat_interleave(2, dim=-1)[..., ::2], counts))
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", False)
    forward((indices, counts))
    assert native.call_count == 5 and run.call_count == 3


@pytest.mark.parametrize(
    "cache_format,drafts,extra,decode",
    [("a8c4", 15, 0, True), ("a8c4", 16, 0, False), ("a8c4", 15, 1, False), ("native", 16, 0, True)],
)
def test_speculative_gbsa_query_limit(monkeypatch, mock_union_ops, mock_gbsa_ops, cache_format, drafts, extra, decode):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    device = torch.device("cpu")
    config = _make_vllm_config()
    config.speculative_config = SimpleNamespace(num_speculative_tokens=drafts, max_num_new_slots_for_drafting=extra)
    layer = config.compilation_config.static_forward_context["layer0.attn"]
    layer.num_heads, layer.num_kv_heads, layer.main_kv_cache_format = 16, 1, cache_format
    spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, head_size_v=128, dtype=torch.float8_e4m3fn)
    main = AscendMiniMaxM3SparseMetadataBuilder(spec, ["layer0.attn"], config, device)
    indexer = AscendMiniMaxM3IndexerMetadataBuilder(spec, ["layer0.attn.index_cache"], config, device)
    query = 1 + drafts + extra
    common = _create_common_attn_metadata(BatchSpec([257], [query]), 128, device)
    md = main.build(0, common)
    idx = indexer.build(0, common)
    assert md.num_decode_tokens == idx.num_decode_tokens == (query if decode else 0)
    assert md.num_prefill_tokens == idx.num_prefill_tokens == (0 if decode else query)
    mode8 = [c.kwargs["max_seqlen_q"] for c in mock_gbsa_ops[0].call_args_list if c.kwargs["quant_mode"] == 8]
    assert mode8 == ([16] if cache_format == "a8c4" and decode else [])
    support = msa_m3_module.AttentionCGSupport
    expected = support.UNIFORM_BATCH if decode else support.UNIFORM_SINGLE_TOKEN_DECODE
    assert main.get_cudagraph_support(config, spec) == expected
    if not decode:
        assert md.prefill.compact_block_table is not None


@pytest.mark.parametrize("query", [50, 2048])
def test_compact_union_shares_only_full_physical_pages(monkeypatch, mock_union_ops, query):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    impl = AscendMiniMaxM3SparseImpl(
        16, 128, 0.5, 1, "fp8", topk_blocks=16, sparse_block_size=128, main_kv_cache_format="a8c4"
    )
    builder = _make_sparse_builder(torch.device("cpu"), torch.float8_e4m3fn, impl=impl)
    common = _create_common_attn_metadata(BatchSpec([32767, 32768], [query, query]), 128, torch.device("cpu"))
    table = common.block_table_tensor
    table[1, :120] = table[0, :120]
    table[1, -1] = table[0, -1]  # Partial in request 0.
    original = table.clone()
    prefill = builder.build(0, common).prefill
    torch.testing.assert_close(table, original)
    expected = torch.arange(512, dtype=torch.int32).view(2, 256)
    if query <= 64:
        assert prefill.compact_source_table is None
    else:
        expected[1, :120] = expected[0, :120]
        original[1, :120] = -2
        torch.testing.assert_close(prefill.compact_source_table, original)
    torch.testing.assert_close(prefill.compact_block_table, expected)


@pytest.mark.parametrize("page_limit", [2, 5, 6])
def test_compact_union_prefill_workspace_boundary(monkeypatch, mock_union_ops, page_limit):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(msa_m3_module, "_MAX_COMPACT_UNION_PAGES", page_limit)
    impl = AscendMiniMaxM3SparseImpl(
        16, 128, 0.5, 1, "fp8", topk_blocks=16, sparse_block_size=128, main_kv_cache_format="a8c4"
    )
    builder = _make_sparse_builder(torch.device("cpu"), torch.float8_e4m3fn, impl=impl)
    # Two requests padded to three pages each, even though only five pages are live.
    common = _create_common_attn_metadata(BatchSpec([137, 257], [9, 17]), 128, torch.device("cpu"))
    md = builder.build(0, common)
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    union, streaming = MagicMock(), MagicMock()
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", union)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn", streaming)
    unpack = MagicMock()
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.minimax_m3.ops.msa_m3_triton", SimpleNamespace(unpack_compact_prefill=unpack)
    )
    query = torch.zeros(26, 16 * 128, dtype=torch.bfloat16)
    cache = torch.empty(2, 6, 128, 1, 80, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(1, 26, 16, dtype=torch.int32)
    counts = torch.ones(1, 26, dtype=torch.int32)
    layer = SimpleNamespace(layer_name="attn")
    impl.forward(layer, query, cache, (None, (indices, counts), None), torch.empty_like(query))
    assert layer._compact_a8c4_planes is cache
    assert not hasattr(impl, "_compact_a8c4_views")
    if page_limit < 3:
        unpack.assert_not_called()
        union.assert_not_called()
        streaming.assert_called_once()
        assert streaming.call_args.kwargs["dequant_scale"] is not None
        return
    streaming.assert_not_called()
    if page_limit < 6:
        # The joint workspace is too large but each request fits independently.
        assert unpack.call_count == union.call_count == 2
        for i, (length, pages) in enumerate(((9, 2), (17, 3))):
            args, kwargs = union.call_args_list[i]
            unpack_kwargs = unpack.call_args_list[i].kwargs
            assert unpack_kwargs["topk_idx"] is args[2]
            assert unpack_kwargs["max_query_len"] == length
            torch.testing.assert_close(unpack_kwargs["cu_seqlens_q"], torch.tensor([0, length], dtype=torch.int32))
            assert args[0].shape[0] == args[2].shape[1] == args[11].shape[0] == length
            torch.testing.assert_close(args[3], torch.arange(pages, dtype=torch.int32).view(1, pages))
            torch.testing.assert_close(args[4], torch.tensor([0, length], dtype=torch.int64))
            assert args[7] == pages and args[8] == length
            assert kwargs["select_num_idx"].shape == (1, length)
        return
    unpack.assert_called_once()
    assert unpack.call_args.args[2] is md.prefill.block_table
    union.assert_called_once()
    args, kwargs = union.call_args
    assert args[0].dtype == torch.float8_e4m3fn and args[1] is unpack.return_value
    torch.testing.assert_close(args[3], torch.arange(6, dtype=torch.int32).view(2, 3))
    assert args[12] is md.prefill.compact_union_gbsa_metadata[(16, 16)]
    assert mock_union_ops[1].call_args.kwargs["quant_mode"] == 5
    assert kwargs["select_num_idx"] is counts and kwargs["indices_are_sorted"]


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn])
@pytest.mark.parametrize("query_lens", [[1, 9, 17], [8]], ids=["mixed", "decode_only"])
def test_union_prefill_keeps_native_decode(monkeypatch, mock_union_ops, kv_dtype, query_lens):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    union_gen, metadata_op, attention_op, builders = mock_union_ops
    # Fresh operator outputs expose accidental replacement of captured buffers.
    metadata_op.side_effect = lambda *args, **kwargs: torch.full((1024,), metadata_op.call_count, dtype=torch.int32)
    attention_op.side_effect = lambda q, *args, **kwargs: (
        torch.zeros(q.shape, dtype=kwargs["attention_out_dtype"]),
        None,
    )
    cache_dtype = "fp8_e4m3" if kv_dtype == torch.float8_e4m3fn else str(kv_dtype).removeprefix("torch.")
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, cache_dtype, topk_blocks=16, sparse_block_size=128)
    for extension_builder in builders:
        extension_builder.load.assert_called_once()
    builder = _make_sparse_builder(torch.device("cpu"), kv_dtype, impl=impl)
    common = _create_common_attn_metadata(
        BatchSpec(seq_lens=[257] * len(query_lens), query_lens=query_lens), 128, torch.device("cpu")
    )
    md = builder.build(0, common)
    assert builder.reuse_decode_gbsa_metadata
    assert bool(builder.decode_gbsa_metadata_buffers) is (kv_dtype != torch.float16)
    monkeypatch.setattr(
        msa_m3_module,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"attn": md, "attn_next": md}),
    )
    metadata_calls_before_forward = metadata_op.call_count
    union = MagicMock(wraps=union_module.minimax_m3_sparse_attn_union)
    native_decode = MagicMock()
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", union)
    monkeypatch.setattr(
        msa_m3_module, "minimax_m3_sparse_attn", MagicMock(side_effect=AssertionError("native prefill must not run"))
    )
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_decode", native_decode)
    q_dtype = torch.float16 if kv_dtype == torch.float16 else torch.bfloat16
    q = torch.zeros((sum(query_lens), 16 * 128), dtype=q_dtype)
    selections = (
        torch.zeros((1, md.num_decode_tokens, 16), dtype=torch.int32),
        torch.zeros((1, sum(query_lens) - md.num_decode_tokens, 16), dtype=torch.int32),
        torch.ones((1, md.num_decode_tokens), dtype=torch.int32),
    )
    output = torch.empty_like(q)
    kv = (torch.zeros((9, 128, 1, 128), dtype=kv_dtype), torch.zeros((9, 128, 1, 128), dtype=kv_dtype))
    assert impl.forward(SimpleNamespace(layer_name="attn"), q, kv, selections, output) is output
    native_decode.assert_called_once()
    dec_args, dec_kwargs = native_decode.call_args
    assert dec_args[0].shape == (md.num_decode_tokens, 16, 128)
    assert dec_args[2] is selections[0]
    assert dec_args[8] == query_lens[0]
    assert dec_kwargs["select_num_idx"] is selections[2]
    assert dec_kwargs["cu_seqlens_q"] is md.decode.cu_seqlens_q
    assert dec_kwargs["gbsa_metadata_cache"] is md.decode.gbsa_metadata_cache
    assert dec_kwargs["dequant_scale"] is impl._dequant_scale
    assert (impl._dequant_scale is not None) is (kv_dtype == torch.float8_e4m3fn)
    if not md.num_prefills:
        union.assert_not_called()
        union_gen.assert_not_called()
        attention_op.assert_not_called()
        assert not any(call.kwargs.get("mask_mode") == 3 for call in metadata_op.call_args_list)
        return
    assert md.prefill.num_union_groups == 5  # ceil(9/8) + ceil(17/8), not ceil(26/8).
    assert md.prefill.cu_seqlens_q_int64.dtype == torch.int64
    assert md.prefill.cu_seqlens_q_int64.is_contiguous()
    schedule = md.prefill.union_gbsa_metadata[(16, 16)]
    assert metadata_op.call_count == metadata_calls_before_forward
    union.assert_called_once()
    pre_args = union.call_args.args
    assert pre_args[0].shape == (26, 16, 128)
    assert pre_args[6:10] == (5, 3, 17, 257)
    assert pre_args[2] is selections[1]
    assert pre_args[12] is schedule
    union_gen.assert_called_once()
    call = union_gen.call_args
    assert call.args[1].dtype == torch.int32
    assert call.args[2] is md.prefill.cu_seqlens_q_int64
    assert call.args[3] is None
    assert call.kwargs["block_shape"] == [1, 128]
    assert call.kwargs["union_size"] == 8
    assert call.kwargs["mask_type"] == 1
    attention_op.assert_called_once()
    call = attention_op.call_args
    assert call.args[0].dtype == kv_dtype
    assert call.kwargs["quant_mode"] == (5 if kv_dtype == torch.float8_e4m3fn else 0)
    assert call.kwargs["attention_out_dtype"] == q_dtype
    assert call.kwargs["metadata"] is schedule

    # A second layer has different sparse selections but shares this batch's schedule.
    next_impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, cache_dtype, topk_blocks=16, sparse_block_size=128)
    next_selections = (selections[0], torch.ones_like(selections[1]), selections[2])
    assert next_impl.forward(SimpleNamespace(layer_name="attn_next"), q, kv, next_selections, output) is output
    assert union_gen.call_count == attention_op.call_count == native_decode.call_count == 2
    assert metadata_op.call_count == metadata_calls_before_forward
    assert attention_op.call_args.kwargs["metadata"] is schedule
    assert torch.all(union_gen.call_args.args[0] == 1)

    schedule_before_rebuild = schedule.clone()
    rebuilt = builder.build(0, _create_common_attn_metadata(BatchSpec([513], [33]), 128, torch.device("cpu")))
    assert rebuilt.prefill.union_gbsa_metadata[(16, 16)].data_ptr() == schedule.data_ptr()
    assert rebuilt.prefill.cu_seqlens_q_int64.data_ptr() == md.prefill.cu_seqlens_q_int64.data_ptr()
    torch.testing.assert_close(rebuilt.prefill.cu_seqlens_q_int64, torch.tensor([0, 33], dtype=torch.int64))
    assert not torch.equal(schedule, schedule_before_rebuild)
    union_metadata_calls = [call for call in metadata_op.call_args_list if call.kwargs.get("mask_mode") == 3]
    assert len(union_metadata_calls) == 2
    assert union_metadata_calls[-1].args[0].shape == (1, 5, 5)


@pytest.mark.parametrize("query_len", [1, 2, 4, 8])
@pytest.mark.parametrize("batch_size", [0, 1, 10, 128, 512])
def test_sparse_decode_prefix_matches_cumsum(batch_size: int, query_len: int) -> None:
    builder = _make_sparse_builder(torch.device("cpu"))
    prefix = builder._get_decode_cu_seqlens_q(batch_size, query_len)
    expected = torch.cat(
        [torch.zeros(1, dtype=torch.int64), torch.full((batch_size,), query_len, dtype=torch.int64).cumsum(0)]
    )
    assert prefix.dtype == torch.int64
    torch.testing.assert_close(prefix, expected, rtol=0, atol=0)


def test_sparse_decode_prefix_keeps_captured_buffers_alive() -> None:
    builder = _make_sparse_builder(torch.device("cpu"))
    captured = builder._get_decode_cu_seqlens_q(10, 4)
    expected = captured.clone()
    # Other graph sizes and query lengths must not overwrite captured storage.
    for batch_size in (1, 128, builder.context_len_buffer.numel() // 4):
        assert builder._get_decode_cu_seqlens_q(batch_size, 4).data_ptr() == captured.data_ptr()
        assert builder._get_decode_cu_seqlens_q(batch_size, 1).data_ptr() != captured.data_ptr()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.parametrize("topk", [8, 16, 32])
@pytest.mark.parametrize(
    "query_lens,seq_lens",
    [([], []), ([0], [0]), ([1], [1]), ([129], [129]), ([7, 9, 129], [127, 136, 2177]), ([8000], [131072])],
)
def test_union_topk_counts_include_causal_boundary_and_prefix(query_lens, seq_lens, topk):
    counts = union_module.prefill_topk_counts_cpu(torch.tensor(query_lens), torch.tensor(seq_lens), topk)
    # Independent scalar reference: enumerate blocks containing visible tokens.
    expected = []
    for query_len, seq_len in zip(query_lens, seq_lens):
        for offset in range(query_len):
            last_visible_token = seq_len - query_len + offset
            expected.append(min(topk, last_visible_token // 128 + 1))
    assert counts.dtype == torch.int32
    assert counts.is_contiguous()
    torch.testing.assert_close(counts, torch.tensor([expected], dtype=torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize(
    "query_lens,seq_lens,topk",
    [([2], [1], 16), ([-1], [2], 16), ([1], [1], 0), ([1], [1, 2], 16), ([[1]], [[1]], 16)],
)
def test_union_topk_counts_reject_invalid_metadata(query_lens, seq_lens, topk):
    with pytest.raises(ValueError):
        union_module.prefill_topk_counts_cpu(torch.tensor(query_lens), torch.tensor(seq_lens), topk)


def test_union_topk_counts_reject_device_metadata():
    with pytest.raises(ValueError, match="CPU metadata"):
        union_module.prefill_topk_counts_cpu(torch.empty(1, device="meta"), torch.ones(1), 16)


@pytest.mark.parametrize("fused_topk", [False, True])
@pytest.mark.parametrize("ascendc_prefill", [False, True])
def test_union_counts_prepared_once_per_batch_and_reused(monkeypatch, mock_union_ops, fused_topk, ascendc_prefill):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", ascendc_prefill)
    monkeypatch.setattr(msa_m3_module, "_can_use_index_score_topk_fusion", lambda topk: fused_topk)
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "bfloat16", topk_blocks=16, sparse_block_size=128)
    builder = _make_sparse_builder(torch.device("cpu"), impl=impl)
    batch = BatchSpec(seq_lens=[50, 257, 2057], query_lens=[1, 129, 9])
    with patch.object(msa_m3_module, "prefill_topk_counts_cpu", wraps=union_module.prefill_topk_counts_cpu) as prepare:
        md = builder.build(0, _create_common_attn_metadata(batch, 128, torch.device("cpu")))
        prepare.assert_not_called()
    if not (fused_topk and ascendc_prefill):
        assert not builder.union_topk_count_buffers
        assert md.prefill.union_topk_counts == {}
        return
    indices = torch.zeros((1, 138, 16), dtype=torch.int32)
    with patch.object(msa_m3_module, "prefill_topk_counts_cpu", wraps=union_module.prefill_topk_counts_cpu) as prepare:
        counts = md.prefill.get_union_topk_counts(16, indices)
        assert md.prefill.get_union_topk_counts(16, indices) is counts
        prepare.assert_called_once()
    host_counts = md.prefill.union_topk_counts_cpu[16]
    original_host_counts = host_counts.clone()
    torch.testing.assert_close(counts, torch.tensor([[2] * 128 + [3] + [16] * 9], dtype=torch.int32))
    assert counts.data_ptr() == builder.union_topk_count_buffers[16].data_ptr()
    assert counts.is_contiguous()
    # Layer calls share the tensor and perform no per-layer count derivation.
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    union = MagicMock()
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", union)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_decode", MagicMock())
    query = torch.empty(sum(batch.query_lens), 16 * 128)
    selection = (torch.zeros((1, 1, 16), dtype=torch.int32), indices, torch.ones((1, 1), dtype=torch.int32))
    kv = (torch.empty(1, 128, 1, 128), torch.empty(1, 128, 1, 128))
    for _ in range(2):
        impl.forward(SimpleNamespace(layer_name="attn"), query, kv, selection, torch.empty_like(query))
        assert union.call_args.kwargs["select_num_idx"] is counts
        assert union.call_args.kwargs["indices_are_sorted"] is True
    # A different selector-head geometry must keep the original fallback.
    impl.forward(
        SimpleNamespace(layer_name="attn"),
        query,
        kv,
        (selection[0], indices.expand(2, -1, -1), selection[2]),
        torch.empty_like(query),
    )
    assert union.call_args.kwargs["select_num_idx"] is None
    assert union.call_args.kwargs["indices_are_sorted"] is False
    rebuilt = builder.build(0, _create_common_attn_metadata(BatchSpec([129], [129]), 128, torch.device("cpu")))
    refreshed = rebuilt.prefill.get_union_topk_counts(16, indices[:, :129])
    assert refreshed.data_ptr() == counts.data_ptr()
    assert rebuilt.prefill.union_topk_counts_cpu[16] is not host_counts
    torch.testing.assert_close(host_counts, original_host_counts)
    torch.testing.assert_close(refreshed, torch.tensor([[1] * 128 + [2]], dtype=torch.int32))


@pytest.mark.parametrize("with_counts", [False, True])
@pytest.mark.parametrize("use_union", [False, True])
def test_prefill_operator_counts_reach_attention_without_cpu_preparation(
    monkeypatch, mock_union_ops, with_counts, use_union
):
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    monkeypatch.setattr(msa_m3_module, "_can_use_index_score_topk_fusion", lambda topk: True)
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    common = _create_common_attn_metadata(BatchSpec([257], [129]), 128, torch.device("cpu"))
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "auto", topk_blocks=16, sparse_block_size=128)
    main_md = _make_sparse_builder(torch.device("cpu"), impl=impl).build(0, common)
    index_md = _make_indexer_builder(torch.device("cpu")).build(0, common)
    indexer = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(indexer)
    indexer.num_index_heads, indexer.index_head_dim, indexer.topk_blocks = 1, 4, 16
    indexer.init_blocks, indexer.local_blocks = 0, 1
    indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=torch.empty(4, 128, 4))
    indices = torch.zeros((1, 129, 16), dtype=torch.int32)
    device_counts = torch.full((1, 129), 2, dtype=torch.int32)
    result = (indices, device_counts) if with_counts else indices
    monkeypatch.setattr(msa_m3_module, "minimax_m3_index_prefill_ascendc", MagicMock(return_value=result))
    context = SimpleNamespace(attn_metadata={"index": index_md, "attn": main_md}, additional_kwargs={})
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: context)
    union, fallback = MagicMock(), MagicMock()
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", union)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn", fallback)
    impl.use_union_attention = use_union
    prepare = MagicMock(wraps=union_module.prefill_topk_counts_cpu)
    monkeypatch.setattr(msa_m3_module, "prefill_topk_counts_cpu", prepare)
    # Prove that native counts do not touch the reserved fallback device buffer.
    main_md.prefill.union_topk_counts[16].fill_(-77)
    query = torch.empty(129, 16 * 128)
    kv = (torch.empty(4, 128, 1, 128), torch.empty(4, 128, 1, 128))
    for _ in range(2):
        selection = indexer.forward(torch.empty(129, 4))
        assert selection[1] is result
        impl.forward(SimpleNamespace(layer_name="attn"), query, kv, selection, torch.empty_like(query))
    assert prepare.call_count == int(use_union and not with_counts)
    if use_union:
        assert union.call_args.args[2] is indices
        counts = union.call_args.kwargs["select_num_idx"]
        if with_counts:
            assert counts is device_counts
            assert main_md.prefill.union_topk_counts_cpu == {}
            assert (main_md.prefill.union_topk_counts[16] == -77).all()
        else:
            assert counts is main_md.prefill.union_topk_counts[16]
        assert union.call_args.kwargs["indices_are_sorted"] is True
        fallback.assert_not_called()
    else:
        assert fallback.call_args.args[2] is indices
        union.assert_not_called()


@pytest.mark.parametrize("invalid", ["dtype", "shape", "device", "stride"])
def test_union_recounts_and_sorts_indices_when_native_counts_are_invalid(monkeypatch, mock_union_ops, invalid):
    union_gen, _, attention, _ = mock_union_ops
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    monkeypatch.setattr(msa_m3_module, "_can_use_index_score_topk_fusion", lambda topk: True)
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "bfloat16", topk_blocks=16, sparse_block_size=128)
    common = _create_common_attn_metadata(BatchSpec([384], [9]), 128, torch.device("cpu"))
    md = _make_sparse_builder(torch.device("cpu"), impl=impl).build(0, common)
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    # Unsorted IDs and different valid lengths distinguish recount+sort from both fast paths.
    indices = torch.full((1, 9, 16), -1, dtype=torch.int32)
    indices[0, 0, :2] = torch.tensor([2, 0])
    indices[0, 1, 0] = 1
    counts = torch.zeros((1, 9), dtype=torch.int32)
    if invalid == "dtype":
        counts = counts.long()
    elif invalid == "shape":
        counts = counts[:, :2]
    elif invalid == "device":
        counts = counts.to("meta")
    else:
        counts = torch.zeros((1, 18), dtype=torch.int32)[:, ::2]
    q = torch.zeros(9, 16 * 128)
    kv = (torch.empty(3, 128, 1, 128), torch.empty(3, 128, 1, 128))
    attention.return_value = (q.view(9, 16, 128), None)

    impl.forward(SimpleNamespace(layer_name="attn"), q, kv, (None, (indices, counts), None), torch.empty_like(q))

    normalized, recounted = union_gen.call_args.args[:2]
    expected = indices.clone()
    expected[0, 0, :2] = torch.tensor([0, 2])
    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(recounted, torch.tensor([[2, 1] + [0] * 7], dtype=torch.int32))
    assert md.prefill.union_topk_counts_cpu == {}


def test_lazy_union_count_inputs_survive_runner_cpu_buffer_reuse(monkeypatch, mock_union_ops):
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    monkeypatch.setattr(msa_m3_module, "_can_use_index_score_topk_fusion", lambda topk: True)
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "auto", topk_blocks=16, sparse_block_size=128)
    common = _create_common_attn_metadata(BatchSpec([256], [129]), 128, torch.device("cpu"))
    md = _make_sparse_builder(torch.device("cpu"), impl=impl).build(0, common)
    common._seq_lens_cpu.fill_(129)
    common.query_start_loc_cpu.zero_()
    counts = md.prefill.get_union_topk_counts(16, torch.empty(1, 129, 16, dtype=torch.int32))
    torch.testing.assert_close(counts, torch.tensor([[1] + [2] * 128], dtype=torch.int32))


@pytest.mark.parametrize("ordered", [False, True])
def test_union_passes_ordered_indices_and_counts_without_preparation(monkeypatch, mock_union_ops, ordered):
    union_gen, _, attention, _ = mock_union_ops
    q = torch.zeros(2, 8, 128)
    attention.return_value = (q.clone(), None)
    counts = torch.tensor([[2, 1]], dtype=torch.int32)
    indices = torch.tensor([[[0, 2, -1, -1], [1, -1, -1, -1]]], dtype=torch.int32)
    if not ordered:
        indices = indices.flip(-1)
    normalize = MagicMock(wraps=union_module._sort_valid_gbsa_prefix)
    monkeypatch.setattr(union_module, "_sort_valid_gbsa_prefix", normalize)
    with patch.object(torch.Tensor, "sum", side_effect=AssertionError("provided counts must be reused")):
        union_module.minimax_m3_sparse_attn_union(
            q,
            (torch.zeros(3, 128, 1, 128), torch.zeros(3, 128, 1, 128)),
            indices,
            torch.tensor([[0, 1, 2]], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int64),
            torch.tensor([257], dtype=torch.int32),
            1,
            3,
            2,
            257,
            0.5,
            torch.empty_like(q),
            torch.zeros(1024, dtype=torch.int32),
            select_num_idx=counts,
            indices_are_sorted=ordered,
        )
    assert union_gen.call_args.args[1] is counts
    if ordered:
        normalize.assert_not_called()
        assert union_gen.call_args.args[0] is indices
    else:
        normalize.assert_called_once_with(indices, counts)


@pytest.mark.parametrize("invalid", ["count_dtype", "count_shape", "count_stride", "index_dtype", "index_stride"])
def test_union_rejects_invalid_ordered_input_before_launch(mock_union_ops, invalid):
    indices = torch.zeros((1, 2, 16), dtype=torch.int32)
    counts = torch.ones((1, 2), dtype=torch.int32)
    if invalid == "count_dtype":
        counts = counts.long()
    elif invalid == "count_shape":
        counts = counts[:, :1]
    elif invalid == "count_stride":
        counts = torch.ones((1, 4), dtype=torch.int32)[:, ::2]
    elif invalid == "index_dtype":
        indices = indices.long()
    else:
        indices = indices[..., ::2]
    q = torch.zeros((2, 8, 128))
    with pytest.raises(ValueError, match="(counts|indices)"):
        union_module.minimax_m3_sparse_attn_union(
            q,
            (torch.empty(2, 128, 1, 128), torch.empty(2, 128, 1, 128)),
            indices,
            torch.zeros((1, 2), dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int64),
            torch.tensor([256], dtype=torch.int32),
            1,
            2,
            2,
            256,
            0.5,
            q,
            torch.empty(1024, dtype=torch.int32),
            select_num_idx=counts,
            indices_are_sorted=True,
        )
    mock_union_ops[0].assert_not_called()


@pytest.mark.parametrize("batch_size,query_len", [(-1, 4), (8193, 4), (1, 0), (1, 9)])
def test_sparse_decode_prefix_rejects_invalid_dimensions(batch_size: int, query_len: int) -> None:
    builder = _make_sparse_builder(torch.device("cpu"))
    with pytest.raises(ValueError, match="Invalid uniform decode"):
        builder._get_decode_cu_seqlens_q(batch_size, query_len)


@pytest.mark.parametrize("query_len", [0, 1, 4])
def test_sparse_metadata_builder_forwards_uniform_decode_prefix(
    monkeypatch: pytest.MonkeyPatch, query_len: int, mock_gbsa_ops
) -> None:
    device = torch.device("cpu")
    builder = _make_sparse_builder(device)
    batch_size = 2
    common = _create_common_attn_metadata(
        BatchSpec(seq_lens=[65536] * batch_size, query_lens=[query_len] * batch_size), 128, device
    )
    monkeypatch.setattr(
        msa_m3_module, "split_decodes_and_prefills", lambda *args, **kwargs: (batch_size, 0, batch_size * query_len, 0)
    )
    metadata = builder.build(0, common)
    assert metadata.decode is not None
    if query_len == 0:
        assert metadata.num_decodes == 0
        assert metadata.decode.cu_seqlens_q is None
        assert builder.decode_cu_seqlens_q_buffers  # Buffers already exist before the first build.
    else:
        expected = common.query_start_loc.to(torch.int64)
        torch.testing.assert_close(metadata.decode.cu_seqlens_q, expected, rtol=0, atol=0)
        assert builder.build(0, common).decode.cu_seqlens_q.data_ptr() == metadata.decode.cu_seqlens_q.data_ptr()


@pytest.mark.parametrize(
    "batch_spec",
    [
        BatchSpec(seq_lens=[129, 257], query_lens=[129, 257], name="prefill_only"),
        BatchSpec(seq_lens=[130, 131], query_lens=[1, 1], name="decode_only"),
    ],
    ids=lambda case: case.name,
)
def test_indexer_metadata_builder(batch_spec: BatchSpec) -> None:
    device = torch.device("cpu")
    builder = _make_indexer_builder(device)
    common = _create_common_attn_metadata(batch_spec, block_size=128, device=device)
    metadata = builder.build(0, common)
    assert metadata.slot_mapping is common.slot_mapping

    assert metadata.num_actual_tokens == sum(batch_spec.query_lens)
    assert metadata.num_decodes + metadata.num_prefills == batch_spec.batch_size
    if msa_m3_module._USE_ASCENDC_INDEX_SCORE_PREFILL:
        assert metadata.causal_mask is not None
        assert metadata.causal_mask.shape == (2048, 2048)
    else:
        assert metadata.causal_mask is None
    if batch_spec.name == "decode_only":
        assert metadata.num_decodes == batch_spec.batch_size
        assert metadata.prefill is None
        assert metadata.decode is not None
        if msa_m3_module._USE_ASCENDC_INDEX_SCORE_DECODE:
            assert metadata.decode.start_loc is not None
            assert metadata.decode.context_lens is not None
            assert metadata.decode.start_loc.dtype == torch.int32
            assert torch.equal(metadata.decode.start_loc, metadata.decode.context_lens // 128)
            assert builder.decode_start_loc_buffer is not None
            assert metadata.decode.start_loc.data_ptr() == builder.decode_start_loc_buffer.data_ptr()
            rebuilt = builder.build(0, common)
            assert rebuilt.decode is not None
            assert rebuilt.decode.start_loc is not None
            assert rebuilt.decode.start_loc.data_ptr() == metadata.decode.start_loc.data_ptr()
        else:
            assert metadata.decode.start_loc is None
            assert builder.decode_start_loc_buffer is None
    else:
        assert metadata.num_prefills == batch_spec.batch_size
        assert metadata.decode is None
        assert metadata.prefill is not None
        if msa_m3_module._USE_ASCENDC_INDEX_SCORE_PREFILL:
            assert metadata.prefill.start_loc is not None
            assert metadata.prefill.context_lens is not None
            assert torch.equal(
                metadata.prefill.start_loc,
                metadata.prefill.context_lens // 128,
            )
            assert builder.prefill_start_loc_buffer is not None
            assert metadata.prefill.start_loc.data_ptr() == builder.prefill_start_loc_buffer.data_ptr()
        else:
            assert metadata.prefill.start_loc is None
            assert builder.prefill_start_loc_buffer is None
        assert metadata.prefill.cu_seqlens_q.data_ptr() == builder.prefill_cu_seqlens_q_buffer.data_ptr()
        rebuilt = builder.build(0, common)
        assert rebuilt.prefill is not None
        assert rebuilt.prefill.cu_seqlens_q.data_ptr() == metadata.prefill.cu_seqlens_q.data_ptr()
        if msa_m3_module._USE_ASCENDC_INDEX_SCORE_PREFILL:
            assert metadata.prefill.start_loc is not None
            assert rebuilt.prefill.start_loc is not None
            assert rebuilt.prefill.start_loc.data_ptr() == metadata.prefill.start_loc.data_ptr()


@pytest.mark.parametrize("num_slots", [0, 1, 256, 257])
def test_remap_index_slots_launch_and_output_buffer(num_slots):
    source = torch.arange(num_slots, dtype=torch.int64)
    output = torch.empty_like(source)
    with patch.object(remap_slots_module, "_remap_index_slots_kernel") as kernel:
        assert remap_slots_module.remap_index_slots(source, output, 4, 1) is output
    if num_slots:
        kernel.__getitem__.assert_called_once_with(((num_slots + 255) // 256,))
        kernel.__getitem__.return_value.assert_called_once_with(source, output, num_slots, 1, 4, 128, 256)
    else:
        kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("tp,n,cann", [(2, 1, True), (4, 1, False), (4, 1, True), (4, 2, True)])
@pytest.mark.parametrize(
    "seq_lens,query_lens,split,local_blocks",
    [
        ([131, 259], [8, 8], (2, 0, 16, 0), 1),
        ([131, 259, 513], [8, 8, 257], (2, 1, 16, 257), 1),
        ([513], [257], (0, 1, 0, 257), 1),
        ([131, 0], [8, 8], (2, 0, 8, 0), 1),
        ([0], [8], (1, 0, 0, 0), 1),
        ([0, 513], [0, 257], (1, 1, 0, 257), 1),
        ([128, 129], [1, 1], (2, 0, 2, 0), 0),
        ([2052, 0], [8, 8], (2, 0, 8, 0), 0),
    ],
    ids=[
        "decode",
        "mixed",
        "prefill",
        "padded_decode",
        "zero_decode",
        "zero_decode_prefill",
        "unforced_tail",
        "unforced_spec",
    ],
)
def test_sharded_indexer_metadata_routes_lengths_and_preserves_buffers(
    monkeypatch, tp, n, cann, seq_lens, query_lens, split, local_blocks
):
    config, device, rank = _make_vllm_config(), torch.device("cpu"), tp - 1
    config.compilation_config.static_forward_context["layer0.attn.index_cache"].local_blocks = local_blocks
    config.scheduler_config.max_num_seqs = 4
    for name, value in (
        ("get_indexer_cp_size", lambda _: tp),
        ("get_tensor_model_parallel_rank", lambda: rank),
        ("_USE_ASCENDC_INDEX_SCORE_PREFILL", False),
        ("_USE_ASCENDC_INDEX_SCORE_DECODE", cann),
        ("split_decodes_and_prefills", lambda *a, **k: split),
    ):
        monkeypatch.setattr(msa_m3_module, name, value)

    remap = MagicMock()
    prepare = MagicMock()
    monkeypatch.setattr(msa_m3_module, "prepare_index_decode", prepare)
    monkeypatch.setattr(msa_m3_module, "remap_index_slots", remap)
    span = 128 * tp * n
    spec = AscendSFAIndexerCacheSpec(
        block_size=span, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, indexer_cp_size=tp
    )
    builder = AscendMiniMaxM3IndexerMetadataBuilder(spec, ["layer0.attn.index_cache"], config, device)
    group = AttentionGroup(
        backend=AscendMiniMaxM3IndexerBackend,
        layer_names=["layer0.attn.index_cache"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        kernel_block_size=128,
        metadata_builders=[builder],
    )
    persistent = [
        builder.context_len_buffer,
        builder.local_seq_lens_buffer,
        builder.local_page_limit_buffer,
        builder.index_slot_mapping,
    ]
    assert len({tensor.data_ptr() for tensor in persistent}) == len(persistent)
    from vllm_ascend.worker.v2.attn_metadata import initialize_kernel_block_table_buffers

    common = _create_common_attn_metadata(BatchSpec(seq_lens, query_lens), span, device)
    initialize_kernel_block_table_buffers([group], len(seq_lens), [common.block_table_tensor.shape[1]])
    common.num_actual_tokens = split[2] + split[3]
    common.slot_mapping = torch.cat((torch.arange(common.num_actual_tokens) * 128 + 127, torch.full((3,), -1)))
    query_len = max(query_lens[0], 1)
    active, addresses = split[2] // query_len, None
    input_lengths = common.seq_lens.clone()
    for step in range(2):
        remap.reset_mock()
        prepare.reset_mock()
        builder.local_page_limit_buffer.fill_(-1)
        common.block_table_tensor.add_(step)
        metadata = (
            group.build_metadata_for_cudagraph_capture(common)
            if step and not split[1]
            else group.build_metadata(common)
        )
        assert (metadata.num_decodes, metadata.num_prefills) == (active, split[1])
        torch.testing.assert_close(common.seq_lens, input_lengths, rtol=0, atol=0)
        assert metadata.slot_mapping.data_ptr() == builder.index_slot_mapping.data_ptr()
        assert metadata.slot_mapping.numel() == common.slot_mapping.numel()
        decode = metadata.decode
        if active:
            assert decode.context_lens.data_ptr() == builder.context_len_buffer.data_ptr()
            assert decode.local_seq_lens.data_ptr() == builder.local_seq_lens_buffer.data_ptr()
            assert decode.local_page_limits.data_ptr() == builder.local_page_limit_buffer.data_ptr()
            assert decode.local_page_limits.numel() == active * query_len
            slots = common.slot_mapping, metadata.slot_mapping
            lens = decode.seq_lens, decode.context_lens, decode.local_seq_lens
            prepare.assert_called_once_with(
                *slots, *lens, builder.local_page_limit_buffer, tp, rank, query_len, local_blocks
            )
            remap.assert_not_called()
        else:
            prepare.assert_not_called()
            remap.assert_called_once_with(common.slot_mapping, metadata.slot_mapping, tp, rank)
            assert not builder.local_page_limit_buffer.any()
        buffers = [metadata.slot_mapping, builder.context_len_buffer]
        if metadata.prefill is not None:
            buffers += [metadata.prefill.cu_seqlens_q, metadata.prefill.context_lens]
        if active:
            assert n != 1 or decode.block_table.data_ptr() == common.block_table_tensor.data_ptr()
            buffers += [
                decode.block_table,
                decode.local_seq_lens,
                decode.local_page_limits,
                decode.context_lens,
                decode.cu_seqlens_q,
            ]
            if decode.start_loc is not None:
                buffers.append(decode.start_loc)
        else:
            assert metadata.decode is None or metadata.decode.seq_lens.numel() == 0
        pointers = [tensor.data_ptr() for tensor in buffers]
        assert addresses is None or pointers == addresses
        addresses = pointers


def test_sparse_metadata_builder_fia_padded_dummy_request(mock_gbsa_ops) -> None:
    """FIA mixed-batch padding can append a dummy request beyond max_num_seqs."""
    device = torch.device("cpu")
    batch_size = 16
    query_len = 128
    batch_spec = BatchSpec(
        seq_lens=[1024] * batch_size,
        query_lens=[query_len] * batch_size,
        name="prefill_only",
    )
    common = _create_common_attn_metadata(batch_spec, block_size=128, device=device)

    padded_query_start_loc = torch.zeros(batch_size + 2, dtype=torch.int32, device=device)
    padded_query_start_loc[: batch_size + 1] = common.query_start_loc
    padded_query_start_loc[batch_size + 1] = common.query_start_loc[batch_size]
    padded_query_start_loc_cpu = padded_query_start_loc.cpu()

    padded_common = AscendCommonAttentionMetadata(
        query_start_loc=padded_query_start_loc,
        query_start_loc_cpu=padded_query_start_loc_cpu,
        seq_lens=common.seq_lens,
        _seq_lens_cpu=common._seq_lens_cpu,
        _num_computed_tokens_cpu=common._num_computed_tokens_cpu,
        num_reqs=batch_size + 1,
        num_actual_tokens=common.num_actual_tokens,
        max_query_len=common.max_query_len,
        max_seq_len=common.max_seq_len,
        block_table_tensor=common.block_table_tensor,
        slot_mapping=common.slot_mapping,
        causal=True,
    )

    sparse_builder = _make_sparse_builder(device)
    sparse_metadata = sparse_builder.build(0, padded_common)
    assert sparse_metadata.num_prefills == batch_size
    assert sparse_metadata.num_decodes == 0
    assert sparse_metadata.prefill is not None
    assert sparse_metadata.prefill.seq_lens.shape[0] == batch_size
    assert sparse_metadata.prefill.context_lens.shape[0] == batch_size

    indexer_builder = _make_indexer_builder(device)
    indexer_metadata = indexer_builder.build(0, padded_common)
    assert indexer_metadata.num_prefills == batch_size
    assert indexer_metadata.prefill is not None
    assert indexer_metadata.prefill.context_lens.shape[0] == batch_size


def test_indexer_metadata_builder_trims_graph_padded_spec_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", True)
    device = torch.device("cpu")
    common = _create_common_attn_metadata(
        BatchSpec(
            seq_lens=[132] * 16,
            query_lens=[4] * 16,
            name="padded_spec_decode",
        ),
        block_size=128,
        device=device,
    )
    common.num_actual_tokens = 60
    builder = _make_indexer_builder(device, tp_size=4)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.msa_m3.split_decodes_and_prefills",
            return_value=(16, 0, 60, 0),
        ),
    ):
        first = builder.build(0, common)
        second = builder.build(0, common)

    assert first.num_decodes == 15
    assert first.num_decode_tokens == 60
    assert first.decode is not None
    assert first.decode.cu_seqlens_q is not None
    assert first.decode.cu_seqlens_q.shape == (16,)
    assert first.decode.cu_seqlens_q[-1] == 60
    assert first.decode.block_table is not None
    assert first.decode.block_table.shape[0] == 15
    assert first.decode.context_lens is not None
    assert first.decode.context_lens.shape == (15,)
    assert second.decode is not None
    assert second.decode.block_table is not None
    assert second.decode.context_lens is not None
    assert second.decode.cu_seqlens_q is not None
    assert first.decode.block_table.data_ptr() == second.decode.block_table.data_ptr()
    assert first.decode.context_lens.data_ptr() == second.decode.context_lens.data_ptr()
    assert first.decode.cu_seqlens_q.data_ptr() == second.decode.cu_seqlens_q.data_ptr()


def test_sparse_proj_quant_type_falls_back_to_language_model_prefix() -> None:
    quant_config = SimpleNamespace(quant_description={"language_model.model.layers.0.self_attn.q_proj.weight": "w8a8"})

    assert _sparse_proj_quant_type(quant_config, "model.layers.0.self_attn", "q_proj") == "w8a8"


def test_use_fused_qkv_indexer_returns_false_for_mixed_qkv_and_indexer_quant() -> None:
    quant_config = SimpleNamespace(
        quant_description={
            "model.layers.0.self_attn.q_proj.weight": "w8a8",
            "model.layers.0.self_attn.k_proj.weight": "w8a8",
            "model.layers.0.self_attn.v_proj.weight": "w8a8",
            "model.layers.0.self_attn.index_q_proj.weight": "int8",
            "model.layers.0.self_attn.index_k_proj.weight": "int8",
        }
    )

    assert _use_fused_qkv_indexer(quant_config, "model.layers.0.self_attn") is False


def test_use_fused_qkv_indexer_rejects_mismatched_index_quant_types() -> None:
    quant_config = SimpleNamespace(
        quant_description={
            "model.layers.0.self_attn.q_proj.weight": "w8a8",
            "model.layers.0.self_attn.k_proj.weight": "w8a8",
            "model.layers.0.self_attn.v_proj.weight": "w8a8",
            "model.layers.0.self_attn.index_q_proj.weight": "int8",
            "model.layers.0.self_attn.index_k_proj.weight": "fp16",
        }
    )

    with pytest.raises(ValueError, match="index_q/index_k quantization types differ"):
        _use_fused_qkv_indexer(quant_config, "model.layers.0.self_attn")


def test_register_m3_sparse_packed_modules_adds_split_indexer_mapping() -> None:
    quant_config = SimpleNamespace(packed_modules_mapping={})

    _register_m3_sparse_packed_modules(quant_config, fused_qkv_indexer=False)

    assert quant_config.packed_modules_mapping == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "indexer_proj": ["index_q_proj", "index_k_proj"],
    }


def test_sparse_prepare_bypasses_fused_qkv_norm_rope_on_a5() -> None:
    source = inspect.getsource(MiniMaxM3SparseAttention._sparse_prepare)

    assert "qkv_rmsnorm_rope" in source
    assert "get_ascend_device_type() == AscendDeviceType.A5" in source
    assert 'main_qkv.device.type != "npu"' in source
    assert "1.0 + self.q_norm.weight" in source


def test_index_score_uses_ascendc_prefill_and_decode_on_all_devices() -> None:
    module_source = inspect.getsource(msa_m3_module)
    a5_branch_start = module_source.index(
        "if get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED:"
    )
    a5_branch_end = module_source.index("\n\ndef _active_decode_num_reqs", a5_branch_start)
    import_branches = module_source[a5_branch_start:a5_branch_end]

    can_use_cann_index_score = msa_m3_module._cann_index_score_available()
    assert msa_m3_module._CANN_INDEX_SCORE_AVAILABLE is can_use_cann_index_score
    assert msa_m3_module._USE_ASCENDC_INDEX_SCORE_PREFILL is can_use_cann_index_score
    assert msa_m3_module._USE_ASCENDC_INDEX_SCORE_DECODE is can_use_cann_index_score
    assert "msa_m3_index_topk" in import_branches
    assert "from vllm_ascend.models.minimax_m3.ops.msa_m3_triton import" in import_branches
    assert "_CANN_INDEX_SCORE_AVAILABLE" in module_source


def _make_mrv2_padding_context(
    *,
    is_padding: bool = True,
    num_tokens: int = 1,
    tokens_across_dp: tuple[int, ...] = (370, 1),
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> SimpleNamespace:
    return SimpleNamespace(
        is_padding=torch.full((num_tokens,), is_padding, dtype=torch.bool),
        dp_metadata=SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor(tokens_across_dp),
        ),
        additional_kwargs={},
        cudagraph_runtime_mode=cudagraph_mode,
    )


def test_a5_indexer_forward_keeps_triton_decode_branch() -> None:
    """The A5 Triton decode branch stays patched-reachable as a rollback path."""
    impl = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(impl)
    impl.num_index_heads = 1
    impl.num_kv_heads = 1
    impl.index_head_dim = 4
    impl.topk_blocks = 2
    impl.init_blocks = 1
    impl.local_blocks = 1
    impl.scale = 0.5
    impl.index_cache = cast(
        AscendMiniMaxM3IndexerCache,
        SimpleNamespace(
            prefix="layer.attn.index_cache",
            kv_cache=torch.zeros(4, 128, 4),
        ),
    )
    decode = AscendMiniMaxM3IndexerDecodeMetadata(
        seq_lens=torch.tensor([129], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        max_seq_len=129,
        decode_query_len=1,
    )
    metadata = AscendMiniMaxM3IndexerMetadata(
        seq_lens=decode.seq_lens,
        max_seq_len=decode.max_seq_len,
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    expected = torch.zeros(1, 1, 2, dtype=torch.int32)
    expected_select_num_idx = torch.ones(1, 1, dtype=torch.int32)

    with (
        patch.object(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", False),
        patch.object(msa_m3_module, "_TRITON_DECODE_SUPPORTS_SORTED_INDICES", True),
        patch.object(
            msa_m3_module,
            "get_forward_context",
            return_value=SimpleNamespace(
                attn_metadata={impl.index_cache.prefix: metadata},
            ),
        ),
        patch.object(
            msa_m3_module,
            "minimax_m3_index_decode",
            return_value=(expected, expected_select_num_idx),
            create=True,
        ) as mock_decode,
    ):
        actual, prefill, select_num_idx = impl.forward(torch.zeros(1, 4))

    assert actual is expected
    assert prefill is None
    assert select_num_idx is expected_select_num_idx
    mock_decode.assert_called_once()
    decode_args = mock_decode.call_args.args
    assert torch.equal(decode_args[0], torch.zeros(1, 1, 4))
    assert decode_args[1] is impl.index_cache.kv_cache
    assert decode_args[2] is decode.block_table
    assert decode_args[3] is decode.seq_lens
    assert decode_args[4:] == (
        decode.max_seq_len,
        impl.topk_blocks,
        impl.init_blocks,
        impl.local_blocks,
        impl.num_kv_heads,
        decode.decode_query_len,
    )
    assert mock_decode.call_args.kwargs == {"sm_scale": impl.scale, "sort_indices": True}


def test_triton_indexer_forward_accepts_single_return_value() -> None:
    """Accept the single-tensor indexer decode result."""
    impl = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(impl)
    impl.num_index_heads = 1
    impl.num_kv_heads = 1
    impl.index_head_dim = 4
    impl.topk_blocks = 2
    impl.init_blocks = 1
    impl.local_blocks = 1
    impl.scale = 0.5
    impl.index_cache = cast(
        AscendMiniMaxM3IndexerCache,
        SimpleNamespace(
            prefix="layer.attn.index_cache",
            kv_cache=torch.zeros(4, 128, 4),
        ),
    )
    decode = AscendMiniMaxM3IndexerDecodeMetadata(
        seq_lens=torch.tensor([129], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        max_seq_len=129,
        decode_query_len=1,
    )
    metadata = AscendMiniMaxM3IndexerMetadata(
        seq_lens=decode.seq_lens,
        max_seq_len=decode.max_seq_len,
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    expected = torch.zeros(1, 1, 2, dtype=torch.int32)

    with (
        patch.object(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", False),
        patch.object(msa_m3_module, "_TRITON_DECODE_SUPPORTS_SORTED_INDICES", False),
        patch.object(
            msa_m3_module,
            "get_forward_context",
            return_value=SimpleNamespace(
                attn_metadata={impl.index_cache.prefix: metadata},
            ),
        ),
        patch.object(
            msa_m3_module,
            "minimax_m3_index_decode",
            return_value=expected,
            create=True,
        ) as mock_decode,
    ):
        actual, prefill, select_num_idx = impl.forward(torch.zeros(1, 4))

    assert actual is expected
    assert prefill is None
    assert select_num_idx is None
    mock_decode.assert_called_once()
    decode_args = mock_decode.call_args.args
    assert torch.equal(decode_args[0], torch.zeros(1, 1, 4))
    assert decode_args[1] is impl.index_cache.kv_cache
    assert decode_args[2] is decode.block_table
    assert decode_args[3] is decode.seq_lens
    assert decode_args[4:] == (
        decode.max_seq_len,
        impl.topk_blocks,
        impl.init_blocks,
        impl.local_blocks,
        impl.num_kv_heads,
        decode.decode_query_len,
    )
    assert mock_decode.call_args.kwargs == {"sm_scale": impl.scale}


def test_a3_indexer_forward_receives_fused_select_counts() -> None:
    impl = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(impl)
    impl.num_index_heads = 1
    impl.num_kv_heads = 1
    impl.index_head_dim = 4
    impl.block_size = 128
    impl.topk_blocks = 2
    impl.init_blocks = 1
    impl.local_blocks = 1
    impl.scale = 0.5
    impl.index_cache = cast(
        AscendMiniMaxM3IndexerCache,
        SimpleNamespace(
            prefix="layer.attn.index_cache",
            kv_cache=torch.zeros(4, 128, 4),
        ),
    )
    decode = AscendMiniMaxM3IndexerDecodeMetadata(
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([129], dtype=torch.int32),
        context_lens=torch.tensor([128], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        start_loc=torch.tensor([1], dtype=torch.int32),
        max_seq_len=129,
        decode_query_len=1,
    )
    metadata = AscendMiniMaxM3IndexerMetadata(
        seq_lens=decode.seq_lens,
        max_seq_len=decode.max_seq_len,
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        causal_mask=torch.zeros(1, 1, dtype=torch.bool),
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    expected = torch.zeros(1, 1, 2, dtype=torch.int32)
    expected_select_num_idx = torch.ones(1, 1, dtype=torch.int32)

    with (
        patch.object(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", True),
        patch.object(
            msa_m3_module,
            "get_forward_context",
            return_value=SimpleNamespace(
                attn_metadata={impl.index_cache.prefix: metadata},
            ),
        ),
        patch.object(
            msa_m3_module,
            "minimax_m3_index_decode_ascendc",
            return_value=(expected, expected_select_num_idx),
        ),
    ):
        actual, prefill, select_num_idx = impl.forward(torch.zeros(1, 4))

    assert actual is expected
    assert prefill is None
    assert select_num_idx is expected_select_num_idx


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize(("tp", "rank"), [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_a5_indexer_forward_keeps_original_prefill_path(tp, rank, int8) -> None:
    impl = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(impl)
    impl.num_index_heads = 4 if tp > 1 else 1
    impl.num_kv_heads = impl.num_index_heads // tp
    impl.index_head_dim = 4
    impl.topk_blocks = 2
    impl.init_blocks = 1
    impl.local_blocks = 1
    impl.scale = 0.5
    impl.index_cache = cast(
        AscendMiniMaxM3IndexerCache,
        SimpleNamespace(
            prefix="layer.attn.index_cache",
            kv_cache=torch.zeros(4, 128, 4),
        ),
    )
    prefill_metadata = AscendMiniMaxM3IndexerPrefillMetadata(
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([129], dtype=torch.int32),
        context_lens=torch.tensor([128], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=129,
        gather_page_ids=torch.tensor([0, 1]) if tp > 1 else None,
    )
    metadata = AscendMiniMaxM3IndexerMetadata(
        seq_lens=prefill_metadata.seq_lens,
        max_seq_len=prefill_metadata.max_seq_len,
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        num_actual_tokens=1,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=1,
        prefill=prefill_metadata,
    )
    iq = torch.arange(impl.num_index_heads * 4).view(1, -1).float() if tp > 1 else torch.zeros(1, 4)
    score = torch.zeros(impl.num_kv_heads, 1, 2)
    expected = torch.zeros(impl.num_kv_heads, 1, 2, dtype=torch.int32)
    group = MagicMock(world_size=tp, rank_in_group=rank)
    group.all_gather.return_value = torch.zeros(2 * tp, 128, 4)
    if int8:
        impl.index_cache.kv_cache = (
            torch.arange(4 * 128 * 4).view(4, 128, 4).to(torch.int8),
            torch.arange(4 * 128, dtype=torch.float32).view(4, 128, 1),
        )
        group.all_gather.side_effect = lambda tensor, dim: torch.cat([tensor] * tp, dim)

    with (
        patch.object(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", int8),
        patch.object(msa_m3_module, "get_tp_group", return_value=group),
        patch.object(
            msa_m3_module,
            "get_forward_context",
            return_value=SimpleNamespace(
                attn_metadata={impl.index_cache.prefix: metadata},
            ),
        ),
        patch.object(
            msa_m3_module,
            "minimax_m3_index_prefill_ascendc" if int8 else "minimax_m3_index_score",
            return_value=expected if int8 else score,
            create=True,
        ) as mock_score,
        patch.object(
            msa_m3_module,
            "minimax_m3_index_topk",
            return_value=expected,
            create=True,
        ) as mock_topk,
    ):
        decode, actual, select_num_idx = impl.forward(iq)

    assert decode is None
    assert actual is expected
    assert select_num_idx is None
    mock_score.assert_called_once()
    score_args = mock_score.call_args.args
    if tp == 1:
        assert torch.equal(score_args[0], torch.zeros(1, 1, 4))
        assert score_args[1] is impl.index_cache.kv_cache
    else:
        first_head = rank * impl.num_kv_heads
        assert torch.equal(score_args[0], iq.view(1, -1, 4)[:, first_head : first_head + impl.num_kv_heads])
        if int8:
            for actual_cache, source_cache in zip(score_args[1], impl.index_cache.kv_cache):
                torch.testing.assert_close(actual_cache, torch.cat([source_cache[:2]] * tp), rtol=0, atol=0)
        else:
            assert score_args[1] is group.all_gather.return_value
    assert score_args[2] is prefill_metadata.block_table
    assert score_args[3] is prefill_metadata.cu_seqlens_q
    assert score_args[4] is prefill_metadata.seq_lens
    assert score_args[5] is prefill_metadata.context_lens
    if int8:
        assert score_args[6:] == (prefill_metadata.start_loc, metadata.causal_mask)
        mock_topk.assert_not_called()
        return
    assert score_args[6:] == (
        prefill_metadata.max_query_len,
        prefill_metadata.max_seq_len,
        impl.num_kv_heads,
        impl.scale,
    )
    mock_topk.assert_called_once_with(
        score,
        prefill_metadata.cu_seqlens_q,
        prefill_metadata.context_lens,
        prefill_metadata.max_query_len,
        impl.topk_blocks,
        impl.init_blocks,
        impl.local_blocks,
    )


@patch(
    "vllm_ascend.models.minimax_m3.minimax_m3.get_ascend_device_type",
    return_value=AscendDeviceType.A5,
)
@patch(
    "vllm_ascend.models.minimax_m3.minimax_m3.torch_npu.npu_scatter_pa_cache",
    create=True,
)
def test_scatter_index_cache_uses_pa_cache_on_a5(
    mock_scatter_pa_cache: MagicMock,
    _mock_device_type: MagicMock,
) -> None:
    cache = torch.zeros(2, 128, 4, dtype=torch.bfloat16)
    updates = torch.randn(3, 4, dtype=torch.bfloat16)
    slots = torch.tensor([0, 129, -1], dtype=torch.int64)

    _scatter_index_cache(cache, updates, slots)

    mock_scatter_pa_cache.assert_called_once()
    key, actual_slots = mock_scatter_pa_cache.call_args.args
    key_cache = mock_scatter_pa_cache.call_args.kwargs["key_cache"]
    assert key.shape == (3, 1, 4)
    assert key.dtype == torch.bfloat16
    assert key.is_contiguous()
    assert torch.equal(actual_slots, slots)
    assert actual_slots.is_contiguous()
    assert key_cache.shape == (2, 128, 1, 4)
    assert key_cache.data_ptr() == cache.data_ptr()


@patch(
    "vllm_ascend.models.minimax_m3.minimax_m3.get_ascend_device_type",
    return_value=AscendDeviceType.A2,
)
def test_scatter_index_cache_keeps_legacy_op_off_a5(_mock_device_type: MagicMock) -> None:
    cache = torch.zeros(2, 128, 4, dtype=torch.bfloat16)
    updates = torch.randn(3, 4, dtype=torch.bfloat16)
    slots = torch.tensor([0, 1, 2], dtype=torch.int64)

    with patch.object(
        torch.ops._C_ascend,
        "npu_scatter_nd_update_sk",
        create=True,
    ) as mock_scatter_nd_update:
        _scatter_index_cache(cache, updates, slots)

    mock_scatter_nd_update.assert_called_once()
    flat_cache, actual_slots, actual_updates = mock_scatter_nd_update.call_args.args
    assert flat_cache.shape == (256, 4)
    assert actual_slots.shape == (3, 1)
    assert torch.equal(actual_updates, updates)


@patch("vllm_ascend.models.minimax_m3.minimax_m3.logger.warning")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.AscendMiniMaxM3Indexer")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.AscendMiniMaxM3IndexerLinear")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.AscendMiniMaxM3SparseImpl")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.kv_cache_dtype_str_to_dtype")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.get_current_vllm_config")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.GemmaRMSNorm")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.get_rope")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.RowParallelLinear")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.QKVParallelLinear")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.AscendMiniMaxM3QKVParallelLinearWithIndexer")
@patch("vllm_ascend.models.minimax_m3.minimax_m3.get_tensor_model_parallel_world_size", return_value=1)
def test_sparse_attention_uses_split_indexer_projection_when_quant_types_differ(
    _mock_tp_size: MagicMock,
    mock_fused_qkv_linear: MagicMock,
    mock_qkv_linear: MagicMock,
    mock_row_linear: MagicMock,
    mock_get_rope: MagicMock,
    mock_rms_norm: MagicMock,
    mock_get_vllm_config: MagicMock,
    mock_kv_dtype: MagicMock,
    mock_sparse_impl: MagicMock,
    mock_indexer_linear: MagicMock,
    mock_indexer: MagicMock,
    _mock_logger_warning: MagicMock,
) -> None:
    mock_qkv_linear.return_value = SimpleNamespace(name="split_qkv")
    mock_fused_qkv_linear.return_value = SimpleNamespace(name="fused_qkv")
    mock_row_linear.return_value = SimpleNamespace(name="o_proj")
    mock_get_rope.return_value = SimpleNamespace(is_neox_style=True)
    mock_rms_norm.side_effect = lambda *args, **kwargs: SimpleNamespace(
        weight=torch.zeros(1),
        variance_epsilon=kwargs.get("eps", 1e-6),
    )
    mock_get_vllm_config.return_value = SimpleNamespace(
        model_config=SimpleNamespace(),
        attention_config=SimpleNamespace(indexer_decode_cp=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
    )
    mock_kv_dtype.return_value = torch.bfloat16
    mock_sparse_impl.return_value = SimpleNamespace(name="impl")
    split_indexer_proj = SimpleNamespace(name="indexer_proj")
    runtime_indexer = SimpleNamespace(name="runtime_indexer")
    mock_indexer_linear.return_value = split_indexer_proj
    mock_indexer.return_value = runtime_indexer
    quant_config = SimpleNamespace(
        quant_description={
            "model.layers.0.self_attn.q_proj.weight": "w8a8",
            "model.layers.0.self_attn.k_proj.weight": "w8a8",
            "model.layers.0.self_attn.v_proj.weight": "w8a8",
            "model.layers.0.self_attn.index_q_proj.weight": "int8",
            "model.layers.0.self_attn.index_k_proj.weight": "int8",
        },
        packed_modules_mapping={},
    )

    layer = MiniMaxM3SparseAttention(
        hidden_size=128,
        num_heads=8,
        num_kv_heads=2,
        rotary_dim=128,
        head_dim=16,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        quant_config=quant_config,
        prefix="model.layers.0.self_attn",
        sparse_cfg={
            "sparse_num_index_heads": 2,
            "sparse_index_dim": 16,
            "sparse_topk_blocks": 8,
            "sparse_block_size": 128,
        },
    )

    assert layer._use_fused_qkv_indexer is False
    assert layer.qkv_proj.name == "split_qkv"
    assert layer.indexer_proj is split_indexer_proj
    assert layer.indexer is runtime_indexer
    assert quant_config.packed_modules_mapping["qkv_proj"] == [
        "q_proj",
        "k_proj",
        "v_proj",
    ]
    assert quant_config.packed_modules_mapping["indexer_proj"] == [
        "index_q_proj",
        "index_k_proj",
    ]


def test_indexer_linear_weight_loader_uses_first_index_k_shard_for_all_ranks() -> None:
    layer = object.__new__(AscendMiniMaxM3IndexerLinear)
    layer.index_q_size = 2
    layer.index_k_size = 1
    layer.tp_rank = 3
    layer.num_index_head_replicas = 2

    param = torch.nn.Parameter(torch.zeros(3, 4))
    param.output_dim = 0
    loaded_weight = torch.arange(12, dtype=torch.float32).view(3, 4)

    layer.weight_loader(param, loaded_weight, "index_k")

    assert torch.equal(param.data[2:3], loaded_weight[:1])


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("parallel_config.tensor_parallel_size", 2, None),
        ("parallel_config.tensor_parallel_size", 4, None),
        (
            "model_config.hf_text_config.sparse_attention_config",
            {"sparse_num_index_heads": 4, "sparse_attention_freq": [1, 1]},
            None,
        ),
        ("model_config.hf_text_config.sparse_attention_config", {"sparse_num_index_heads": 4}, "all-MSA"),
        ("model_config.hf_text_config.layer_types", ["full_attention", "minimax_m3_sparse"], "all-MSA"),
        ("model_config.hf_text_config.index_n_heads", 8, "four index heads"),
        ("parallel_config.tensor_parallel_size", 1, "TP2 or TP4"),
        ("parallel_config.tensor_parallel_size", 8, "TP2 or TP4"),
        ("cache_config.block_size", 64, "--block-size 128"),
        ("parallel_config.cp_kv_cache_interleave_size", 64, "--cp-kv-cache-interleave-size 128"),
        ("parallel_config.decode_context_parallel_size", 2, "DCP=1"),
        ("parallel_config.prefill_context_parallel_size", 2, "PCP=1"),
        (
            "kv_transfer_config",
            SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
            "dedicated prefill producer",
        ),
        ("attention_config.indexer_decode_cp", False, None),
    ],
)
def test_indexer_cp_validates_before_text_model_loading(monkeypatch, field, value, error):
    config = _make_vllm_config()
    config.model_config.hf_text_config = SimpleNamespace(
        num_hidden_layers=2, index_n_heads=4, layer_types=["minimax_m3_sparse"] * 2
    )
    config.attention_config.indexer_decode_cp = True
    config.parallel_config.tensor_parallel_size = 4
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.cp_kv_cache_interleave_size = 128
    config.cache_config, config.kv_transfer_config = SimpleNamespace(block_size=128), None
    parent, _, name = field.rpartition(".")
    monkeypatch.setattr(attrgetter(parent)(config) if parent else config, name, value, raising=False)
    before = vars(config.parallel_config).copy()
    if not config.attention_config.indexer_decode_cp:
        config.cache_config = object()
    if error:
        with pytest.raises(ValueError, match=error):
            MiniMaxM3SparseForCausalLM.__init__(object.__new__(MiniMaxM3SparseForCausalLM), vllm_config=config)
    else:
        msa_m3_module._validate_indexer_cp_config(config)
    assert vars(config.parallel_config) == before


@pytest.mark.parametrize("tp,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("checkpoint_dtype", [torch.int64, torch.uint8, torch.float8_e8m0fnu])
def test_indexer_cp_weight_loaders_preserve_main_shards_and_full_index_query(
    monkeypatch, tp, rank, packed, checkpoint_dtype
):
    monkeypatch.setattr(msa_m3_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(msa_m3_module, "get_parallel_op", lambda *args: (None, None, None))
    monkeypatch.setattr(
        msa_m3_module.AscendColumnParallelLinear, "__init__", lambda self, **kw: torch.nn.Module.__init__(self)
    )
    if packed:
        layer = msa_m3_module.AscendMiniMaxM3QKVParallelLinearWithIndexer(8, 4, 8, 4, 4, 4, replicate_index_query=True)
        rows: tuple[int, ...] = (32, 16, 16, 16, 4)
    else:
        layer = AscendMiniMaxM3IndexerLinear(8, 4, 128, replicate_index_query=True)
        rows = (512, 128)

    # At TP=4 the smallest Q shard has 8 rows. Width 33 covers all bytes without repeating at rank boundaries.
    width = 8 if checkpoint_dtype == torch.int64 else 33
    storage_dtype = torch.uint8 if checkpoint_dtype == torch.float8_e8m0fnu else checkpoint_dtype
    parts = [(torch.arange(n * width) + i).to(storage_dtype).reshape(n, width) for i, n in enumerate(rows)]
    local = [part.chunk(tp)[rank] for part in parts[:3]] + parts[3:] if packed else parts
    layer.tp_size, layer.tp_rank = tp, rank
    expected, offset = torch.cat(local), 0
    param = torch.nn.Parameter(torch.empty_like(expected), requires_grad=False)
    param.output_dim = 0
    shard_ids = layer.shard_ids if packed else ("index_q", "index_k")
    for shard, weight, piece in zip(shard_ids, parts, local):
        checkpoint = weight.view(checkpoint_dtype)
        layer.weight_loader(param, checkpoint, shard)
        v2 = MagicMock()
        layer.weight_loader_v2(v2, checkpoint, shard)
        args = v2.load_qkv_weight.call_args.kwargs
        assert (args["shard_offset"], args["shard_size"], args["tp_rank"]) == (offset, len(piece), rank)
        source_rank = rank if shard == "q" else rank // args["num_heads"]
        assert torch.equal(weight.narrow(0, source_rank * len(piece), len(piece)), piece)
        offset += len(piece)
    assert torch.equal(param, expected)


def test_ascendc_index_cache_converts_runtime_shape_to_bbnd() -> None:
    index_key_cache = torch.zeros(4, 128, 128)

    actual = _as_ascendc_index_kv_cache(index_key_cache)

    assert actual.shape == (4, 128, 1, 128)
    assert actual.data_ptr() == index_key_cache.data_ptr()


def test_ascendc_index_cache_unwraps_runtime_tuple() -> None:
    index_key_cache = torch.zeros(4, 128, 128)

    actual = _as_ascendc_index_kv_cache((index_key_cache,))

    assert actual.shape == (4, 128, 1, 128)
    assert actual.data_ptr() == index_key_cache.data_ptr()


def test_cann_index_score_forwards_metadata_operands() -> None:
    idx_q = torch.zeros(1, 2, 128)
    index_key_cache = torch.zeros(4, 128, 128)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([129], dtype=torch.int32)
    start_loc = torch.tensor([1], dtype=torch.int32)
    causal_mask = torch.zeros(2048, 2048, dtype=torch.int8)
    expected = torch.zeros(2, 1, 4)

    mock_index_score = MagicMock(return_value=expected)
    with patch.dict("sys.modules", {"cann_ops_transformer.ops": SimpleNamespace(msa_index_score=mock_index_score)}):
        actual, counts = _minimax_m3_index_score_topk(
            idx_q,
            index_key_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            start_loc,
            causal_mask,
            topk=8,
            init_blocks=2,
            local_blocks=3,
        )

    assert actual is expected
    assert counts.tolist() == [[4], [4]]
    mock_index_score.assert_called_once()
    args, kwargs = mock_index_score.call_args
    assert args[0] is idx_q
    assert args[1].shape == (4, 128, 1, 128)
    assert args[1].data_ptr() == index_key_cache.data_ptr()
    assert args[2] is start_loc
    assert kwargs["block_table"] is block_table
    assert kwargs["atten_mask"] is causal_mask
    assert kwargs["actual_seq_qlen"] is cu_seqlens_q
    assert kwargs["actual_seq_klen"] is seq_lens
    assert kwargs["layout_key"] == "BBND"
    assert kwargs["sparse_mode"] == 3
    assert kwargs["return_choice"] == 1
    assert kwargs["topk"] == 8
    assert kwargs["init_blocks"] == 2
    assert kwargs["local_blocks"] == 3


def test_cann_index_score_casts_query_to_fp8_cache_dtype() -> None:
    idx_q = torch.ones(1, 2, 128, dtype=torch.bfloat16)
    index_key_cache = torch.zeros(4, 128, 128, dtype=torch.float8_e4m3fn)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([129], dtype=torch.int32)
    start_loc = torch.tensor([1], dtype=torch.int32)
    expected = torch.zeros(2, 1, 4)

    mock_index_score = MagicMock(return_value=expected)
    with patch.dict("sys.modules", {"cann_ops_transformer.ops": SimpleNamespace(msa_index_score=mock_index_score)}):
        actual = _minimax_m3_index_score(
            idx_q,
            index_key_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            start_loc,
            None,
        )

    assert actual is expected
    args, kwargs = mock_index_score.call_args
    assert args[0].dtype == torch.float8_e4m3fn
    assert args[1].dtype == torch.float8_e4m3fn
    assert "scale" not in kwargs


def test_cann_index_score_uses_dense_mode_without_mask() -> None:
    idx_q = torch.zeros(1, 2, 128)
    index_key_cache = torch.zeros(4, 128, 128)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([128], dtype=torch.int32)
    start_loc = torch.tensor([1], dtype=torch.int32)

    mock_index_score = MagicMock(return_value=torch.zeros(2, 1, 4))
    with patch.dict("sys.modules", {"cann_ops_transformer.ops": SimpleNamespace(msa_index_score=mock_index_score)}):
        _minimax_m3_index_score(
            idx_q,
            index_key_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            start_loc,
            None,
        )

    kwargs = mock_index_score.call_args.kwargs
    assert kwargs["atten_mask"] is None
    assert kwargs["sparse_mode"] == 0
    assert kwargs["init_blocks"] == 0
    assert kwargs["local_blocks"] == 0


@pytest.mark.parametrize(
    ("max_seq_len", "expected_score_width"),
    [
        (1, 16),
        (128, 16),
        (129, 16),
        (2048, 16),
        (2049, 32),
        (133000, 1040),
    ],
)
def test_ascendc_index_prefill_limits_score_width_for_topk(
    max_seq_len: int,
    expected_score_width: int,
) -> None:
    idx_q = torch.zeros(1, 2, 128)
    index_key_cache = torch.zeros(4, 128, 128)
    block_table = torch.arange(1040, dtype=torch.int32).view(1, 1040)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([129], dtype=torch.int32)
    context_lens = torch.tensor([128], dtype=torch.int32)
    start_loc = torch.tensor([1], dtype=torch.int32)
    causal_mask = torch.zeros(2048, 2048, dtype=torch.int8)
    score = torch.zeros(2, 1, 1040)
    expected = torch.zeros(2, 1, 2, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ) as mock_score,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_prefill_topk",
            return_value=expected,
        ) as mock_topk,
    ):
        actual = minimax_m3_index_prefill(
            idx_q,
            index_key_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            context_lens,
            start_loc,
            causal_mask,
            max_query_len=1,
            max_seq_len=max_seq_len,
            topk=2,
            init_blocks=1,
            local_blocks=1,
        )

    assert actual is expected
    mock_score.assert_called_once_with(
        idx_q,
        index_key_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        start_loc,
        causal_mask,
        init_blocks=1,
        local_blocks=1,
    )
    mock_topk.assert_called_once()
    topk_args = mock_topk.call_args.args
    limited_score = topk_args[0]
    assert limited_score.shape == (2, 1, expected_score_width)
    assert limited_score.data_ptr() == score.data_ptr()
    assert topk_args[1] is cu_seqlens_q
    assert topk_args[2] is context_lens
    assert topk_args[3:] == (1, 2, 1, 1)


def test_ascendc_index_decode_returns_fused_select_counts() -> None:
    idx_q = torch.zeros(1, 2, 128)
    index_key_cache = torch.zeros(4, 128, 128)
    block_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([129], dtype=torch.int32)
    context_lens = torch.tensor([128], dtype=torch.int32)
    start_loc = torch.tensor([1], dtype=torch.int32)
    causal_mask = torch.zeros(2048, 2048, dtype=torch.int8)
    score = torch.zeros(2, 1, 4)
    expected = torch.zeros(2, 1, 2, dtype=torch.int32)
    expected_counts = torch.ones(2, 1, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ) as mock_score,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
            return_value=(expected, expected_counts),
        ) as mock_fused_topk,
    ):
        actual, counts = minimax_m3_index_decode(
            idx_q,
            index_key_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            context_lens,
            start_loc,
            causal_mask,
            topk=2,
            init_blocks=1,
            local_blocks=1,
            decode_query_len=1,
        )

    assert actual is expected
    assert counts is expected_counts
    mock_score.assert_called_once_with(
        idx_q,
        index_key_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        start_loc,
        causal_mask,
    )
    mock_fused_topk.assert_called_once_with(
        score,
        context_lens,
        1,
        2,
        block_table.shape[-1],
        init_blocks=1,
        local_blocks=1,
        sort_indices=False,
    )


def _index_score_test_operands(
    total_q: int = 2,
    max_blocks: int = 4,
    num_heads: int = 2,
) -> dict[str, torch.Tensor]:
    return {
        "idx_q": torch.zeros(total_q, num_heads, 128),
        "index_kv_cache": torch.zeros(max_blocks, 128, 128),
        "block_table": torch.arange(max_blocks, dtype=torch.int32).view(1, max_blocks),
        "cu_seqlens_q": torch.tensor([0, total_q], dtype=torch.int32),
        "seq_lens": torch.tensor([129], dtype=torch.int32),
        "context_lens": torch.tensor([128], dtype=torch.int32),
        "start_loc": torch.tensor([1], dtype=torch.int32),
        "causal_mask": torch.zeros(2048, 2048, dtype=torch.int8),
    }


def _index_score_call_operands(
    total_q: int = 2,
    max_blocks: int = 4,
    num_heads: int = 2,
) -> dict[str, torch.Tensor]:
    """Operands for ``_minimax_m3_index_score``, which has no ``context_lens``."""
    operands = _index_score_test_operands(total_q=total_q, max_blocks=max_blocks, num_heads=num_heads)
    operands.pop("context_lens")
    return operands


def _fused_index_topk_operands(
    total_q: int = 2,
    max_blocks: int = 4,
    num_heads: int = 2,
) -> dict[str, torch.Tensor]:
    """Operands for the fused TopK functions (``_minimax_m3_index_score_topk``)."""
    return _index_score_call_operands(total_q=total_q, max_blocks=max_blocks, num_heads=num_heads)


def _index_score_wrapper(*, with_return_choice: bool = True) -> MagicMock:
    """Model the CANN wrapper, with or without the fused-TopK ``return_choice``."""
    wrapper = MagicMock(name="msa_index_score")
    names = ["query", "key", "start_loc", "block_table"]
    if with_return_choice:
        names += ["return_choice", "topk"]
    wrapper.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names]
    )
    return wrapper


@pytest.fixture(params=[AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5], ids=["a2", "a3", "a5"])
def fused_index_ops(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """Install a CANN package with the fused TopK, once per device under test.

    The fusion gate reads no hardware capability, so these params exist to prove
    that A2/A3/A5 all take the same path rather than to steer it.
    """
    ops = SimpleNamespace(msa_index_score=_index_score_wrapper())
    # ``from cann_ops_transformer.ops import msa_index_score`` resolves through
    # sys.modules, so replacing both entries makes the import pick up the mock.
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    device_type = request.param
    monkeypatch.setattr(
        msa_m3_npu_module,
        "get_current_hardware_profile",
        lambda device=device_type: get_hardware_profile(device),
    )
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()
    yield ops.msa_index_score
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()


def test_topk_fusion_is_enabled_on_a2_a3_and_a5(
    monkeypatch: pytest.MonkeyPatch,
    fused_index_ops: MagicMock,
) -> None:
    """A2/A3/A5 all serve the fused TopK; the device no longer gates it.

    ``fused_index_ops`` is parametrized over the three devices. Asserting here
    that the gate never reads the hardware profile is what makes that claim
    real: a loop over device profiles would still pass if the gate branched on
    a capability that happens to be True everywhere.
    """
    queried: list[object] = []

    def _record_and_delegate(device: AscendDeviceType) -> object:
        queried.append(device)
        return get_hardware_profile(device)

    monkeypatch.setattr(
        msa_m3_npu_module,
        "get_current_hardware_profile",
        _record_and_delegate,
    )

    assert msa_m3_npu_module._can_use_index_score_topk_fusion(16) is True
    # The hardware capability is gone: the gate only checks topk alignment and
    # whether the installed operator exposes ``return_choice``.
    assert queried == []


def test_topk_fusion_requires_the_new_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older CANN package without ``return_choice`` keeps the separate path."""
    ops = SimpleNamespace(msa_index_score=_index_score_wrapper(with_return_choice=False))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=ops))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()

    assert msa_m3_npu_module._index_score_has_return_choice() is False
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(16) is False

    # Swapping in a newer operator with ``return_choice`` enables it immediately.
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()
    ops.msa_index_score = _index_score_wrapper()
    assert msa_m3_npu_module._index_score_has_return_choice() is True
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(16) is True

    msa_m3_npu_module._index_score_has_return_choice.cache_clear()


@pytest.mark.parametrize(
    "tp,dtype,topk,v1,v2,valid",
    [
        (4, torch.bfloat16, 16, True, False, True),
        (2, torch.int8, 16, False, True, True),
        (2, torch.bfloat16, 16, False, True, False),
        (4, torch.int8, 16, True, False, False),
        (4, torch.bfloat16, 12, True, True, False),
        (4, torch.int8, 12, True, True, False),
        (1, torch.int8, 12, False, False, True),
    ],
)
def test_sharded_indexer_checks_native_topk_at_initialization(monkeypatch, tp, dtype, topk, v1, v2, valid):
    config = _make_vllm_config()
    config.attention_config.indexer_decode_cp = tp > 1
    config.parallel_config.tensor_parallel_size = tp
    ops = SimpleNamespace(
        msa_index_score=_index_score_wrapper(with_return_choice=v1),
        msa_index_score_v2=_index_score_wrapper(with_return_choice=v2),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    monkeypatch.setattr(msa_m3_module, "get_current_vllm_config", lambda: config)
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()
    kwargs = dict(
        num_kv_heads=1,
        scale=1.0,
        topk_blocks=topk,
        sparse_block_size=128,
        num_index_heads=4,
        index_head_dim=128,
        prefix="ut",
        kv_cache_torch_dtype=dtype,
    )
    if valid:
        AscendMiniMaxM3IndexerImpl(**kwargs)
    else:
        with pytest.raises(ValueError, match="Indexer CP requires"):
            AscendMiniMaxM3IndexerImpl(**kwargs)
        assert "ut.index_cache" not in config.compilation_config.static_forward_context
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()


def test_topk_fusion_is_off_when_the_operator_is_unimportable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No ``cann_ops_transformer`` at all must not raise, just disable fusion."""
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", None)
    msa_m3_npu_module._index_score_has_return_choice.cache_clear()

    assert msa_m3_npu_module._index_score_has_return_choice() is False
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(16) is False

    msa_m3_npu_module._index_score_has_return_choice.cache_clear()


def test_index_score_requests_fused_topk_indices(fused_index_ops: MagicMock) -> None:
    operands = _index_score_call_operands()
    indices = torch.zeros(2, 2, 3, dtype=torch.int32)
    fused_index_ops.return_value = indices

    actual, counts = _minimax_m3_index_score_topk(**operands, topk=3, local_blocks=1)

    assert actual is indices
    assert counts.tolist() == [[3, 3], [3, 3]]
    kwargs = fused_index_ops.call_args.kwargs
    assert kwargs["return_choice"] == 1
    assert kwargs["topk"] == 3
    assert kwargs["layout_key"] == "BBND"
    assert kwargs["sparse_mode"] == 3
    # The operator applies the forced blocks before TopK, which is equivalent
    # to the separate path writing 1e30 / 1e29.
    assert kwargs["init_blocks"] == 0
    assert kwargs["local_blocks"] == 1


def test_index_score_uses_operator_sparse_count(fused_index_ops: MagicMock) -> None:
    operands = _index_score_call_operands()
    indices = torch.full((2, 2, 3), -1, dtype=torch.int32)
    sparse_count = torch.tensor([[1, 2], [0, 3]], dtype=torch.int32)
    fused_index_ops.return_value = (indices, sparse_count)

    actual, counts = _minimax_m3_index_score_topk(**operands, topk=3)

    assert actual is indices
    assert counts is sparse_count


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
def test_index_score_requests_local_values(fused_index_ops: MagicMock, monkeypatch, dtype) -> None:
    indices = torch.zeros(2, 2, 16, dtype=torch.int32)
    values = torch.randn(indices.shape)
    counts = torch.full((2, 2), 16, dtype=torch.int32)
    fused_index_ops.return_value = (indices, values, counts)
    operands, score_op = _index_score_call_operands(), fused_index_ops
    operands["idx_q"] = operands["idx_q"].to(torch.bfloat16)
    key = operands["index_kv_cache"].to(dtype)
    operands["index_kv_cache"] = key
    if dtype == torch.int8:
        scales = torch.arange(key.shape[0] * 128, dtype=torch.float32).view(-1, 128, 1) + 1
        operands["index_kv_cache"] = (key, scales)
        quantized, query_scale = operands["idx_q"].to(torch.int8), torch.ones(2, 2)
        monkeypatch.setattr(msa_m3_npu_module, "_quantize_index_int8", lambda _: (quantized, query_scale))
        score_op = MagicMock(return_value=fused_index_ops.return_value)
        monkeypatch.setattr(sys.modules["cann_ops_transformer.ops"], "msa_index_score_v2", score_op, raising=False)
    actual, scores = _minimax_m3_index_score_topk(**operands, topk=16, return_values=True)
    assert actual is indices and scores is values
    kwargs = score_op.call_args.kwargs
    assert kwargs["return_choice"] == 2 and kwargs["topk"] == 16
    assert kwargs["init_blocks"] == kwargs["local_blocks"] == 0
    if dtype == torch.int8:
        fused_index_ops.assert_not_called()
        assert score_op.call_args.args[0] is quantized and kwargs["query_scale"] is query_scale
        torch.testing.assert_close(kwargs["key_scale"], scales.transpose(1, 2), rtol=0, atol=0)
    else:
        assert score_op.call_args.args[0].dtype == dtype
        assert "query_scale" not in kwargs and "key_scale" not in kwargs


@pytest.mark.parametrize("error", [TypeError, RuntimeError])
def test_sharded_index_score_dispatch_and_errors(monkeypatch, fused_index_ops, error):
    failure = error("operator failure")
    fused_index_ops.side_effect = failure
    gather = MagicMock()
    monkeypatch.setattr(
        msa_m3_npu_module, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=3, all_gather=gather)
    )
    with pytest.raises(error, match="operator failure") as caught:
        msa_m3_npu_module.minimax_m3_index_decode_sharded(
            torch.empty(8, 4, 128),
            torch.empty(24, 128, 128),
            torch.arange(1, 13, dtype=torch.int32)[None],
            torch.tensor([12 * 128], dtype=torch.int32),
            torch.tensor([0, 8], dtype=torch.int32),
            torch.tensor([24 * 128 + 5], dtype=torch.int32),
            8,
            topk=16,
            init_blocks=0,
            local_blocks=1,
            local_page_limits=torch.full((8,), 5, dtype=torch.int32),
            local_start_loc=torch.zeros(1, dtype=torch.int32),
        )
    assert caught.value is failure
    gather.assert_not_called()
    assert fused_index_ops.call_args.kwargs["return_choice"] == 2


@pytest.mark.parametrize(
    "heads,tokens,packed_rows,local_only",
    [(4, 191, None, False), (4, 192, None, True), (5, 192, None, False), (4, 0, 10_000, False)],
)
def test_index_page_exchange(monkeypatch, heads, tokens, packed_rows, local_only):
    group = MagicMock(world_size=4)
    exchange = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    rows = heads * tokens if packed_rows is None else packed_rows
    packed = torch.empty(rows, 16, 2, dtype=torch.int32)
    _, owned = msa_m3_npu_module._exchange_index_pages(packed, tokens, group)
    assert owned is exchange.called is local_only
    assert group.all_gather.called is not local_only


def test_index_score_skips_derivation_when_counts_unused(fused_index_ops: MagicMock) -> None:
    operands = _index_score_call_operands()
    indices = torch.zeros(2, 2, 3, dtype=torch.int32)
    fused_index_ops.return_value = indices
    derive = MagicMock()

    with patch.object(msa_m3_npu_module, "_select_num_idx_from_topk", derive):
        actual, counts = _minimax_m3_index_score_topk(**operands, topk=3, need_counts=False)

    assert actual is indices
    assert counts is None
    derive.assert_not_called()


def test_index_score_keeps_operator_count_when_derivation_skipped(fused_index_ops: MagicMock) -> None:
    operands = _index_score_call_operands()
    indices = torch.zeros(2, 2, 3, dtype=torch.int32)
    sparse_count = torch.tensor([[1, 2], [0, 3]], dtype=torch.int32)
    fused_index_ops.return_value = (indices, sparse_count)
    derive = MagicMock()

    with patch.object(msa_m3_npu_module, "_select_num_idx_from_topk", derive):
        actual, counts = _minimax_m3_index_score_topk(**operands, topk=3, need_counts=False)

    assert actual is indices
    assert counts is sparse_count
    derive.assert_not_called()


def test_index_score_keeps_forcing_off_on_the_score_path(fused_index_ops: MagicMock) -> None:
    """The legacy path zeroes ``init_blocks`` / ``local_blocks`` and leaves
    forced-block handling to the separate TopK."""
    operands = _index_score_call_operands()
    fused_index_ops.return_value = torch.zeros(2, 2, 4)

    _minimax_m3_index_score(**operands, init_blocks=2, local_blocks=1)

    assert "return_choice" not in fused_index_ops.call_args.kwargs
    assert "topk" not in fused_index_ops.call_args.kwargs
    assert fused_index_ops.call_args.kwargs["init_blocks"] == 0
    assert fused_index_ops.call_args.kwargs["local_blocks"] == 0


def test_ascendc_index_prefill_uses_fused_topk(fused_index_ops: MagicMock) -> None:
    operands = _index_score_test_operands()
    indices = torch.zeros(2, 2, 8, dtype=torch.int32)
    fused_index_ops.return_value = indices

    with (
        patch("vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused") as mock_separate,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_prefill_topk",
        ) as mock_prefill_topk,
    ):
        actual = minimax_m3_index_prefill(
            **operands,
            max_query_len=2,
            max_seq_len=512,
            topk=8,
            init_blocks=0,
            local_blocks=0,
        )

    # The fused result is passed through unchanged: the operator already
    # writes -1 into the padding slots, so the adapter adds no second mask.
    torch.testing.assert_close(actual, indices, rtol=0, atol=0)
    # The fused path produces no score; TopK and sorting both happen inside
    # the operator.
    mock_prefill_topk.assert_not_called()
    mock_separate.assert_not_called()
    assert fused_index_ops.call_args.kwargs["return_choice"] == 1
    assert fused_index_ops.call_args.kwargs["topk"] == 8


def test_ascendc_index_prefill_preserves_operator_counts(fused_index_ops: MagicMock) -> None:
    indices = torch.zeros(2, 2, 8, dtype=torch.int32)
    counts = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    fused_index_ops.return_value = (indices, counts)
    with patch.object(msa_m3_npu_module, "_select_num_idx_from_topk") as derive:
        result = minimax_m3_index_prefill(
            **_index_score_test_operands(),
            max_query_len=2,
            max_seq_len=512,
            topk=8,
            init_blocks=0,
            local_blocks=0,
        )
    assert result[0] is indices and result[1] is counts
    derive.assert_not_called()


@pytest.mark.parametrize("cache_kind", ["bf16", "int8", "int8_with_scale"])
def test_ascendc_index_prefill_falls_back_for_unaligned_topk_or_int8(
    fused_index_ops: MagicMock,
    cache_kind: str,
) -> None:
    # Unaligned topk and INT8 caches both require the separate TopK. The INT8
    # cases use aligned topk so their cache-type gate is exercised. Forced blocks are
    # unrelated here: they are forwarded to the operator as-is (see the
    # multi-token test below).
    operands = _index_score_test_operands()
    topk = 4
    if cache_kind != "bf16":
        key = operands["index_kv_cache"].to(torch.int8)
        operands["index_kv_cache"] = (key, torch.ones(key.shape[:-1])) if cache_kind == "int8_with_scale" else key
        topk = 8
    score = torch.zeros(2, 2, 16)
    expected = torch.zeros(2, 2, topk, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ),
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_prefill_topk",
            return_value=expected,
        ) as mock_topk,
    ):
        actual = minimax_m3_index_prefill(
            **operands,
            max_query_len=2,
            max_seq_len=512,
            topk=topk,
            init_blocks=0,
            local_blocks=1,
        )

    assert actual is expected
    fused_index_ops.assert_not_called()
    mock_topk.assert_called_once()


def test_ascendc_index_prefill_falls_back_without_fused_topk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        msa_m3_npu_module,
        "_index_score_has_return_choice",
        lambda: False,
    )
    operands = _index_score_test_operands()
    score = torch.zeros(2, 2, 16)
    expected = torch.zeros(2, 2, 2, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ) as mock_score,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_prefill_topk",
            return_value=expected,
        ) as mock_topk,
    ):
        actual = minimax_m3_index_prefill(
            **operands,
            max_query_len=2,
            max_seq_len=512,
            topk=2,
            init_blocks=1,
            local_blocks=1,
        )

    assert actual is expected
    assert "topk" not in mock_score.call_args.kwargs
    mock_topk.assert_called_once()


@pytest.mark.parametrize("topk", [0, 129])
def test_fusion_gate_rejects_unsupported_k(fused_index_ops: MagicMock, topk: int) -> None:
    # The operator only accepts ``topk`` in 1..128; everything else takes the
    # separate path.
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(topk) is False


@pytest.mark.parametrize("topk", [1, 2, 4, 12, 17, 127])
def test_fusion_gate_rejects_unaligned_topk(fused_index_ops: MagicMock, topk: int) -> None:
    """Unaligned ``topk`` must not reach the operator.

    Measured on hardware (Ascend950DT, PR #15456 kernel): the kernel only uses
    full-row ``DataCopy`` write-back when ``k % 8 == 0`` and writes other cases
    slot by slot; with ``q_len > 1`` every row but the last reads uninitialised
    memory (garbage such as 1050427392 / -8388609). This asserts the adapter
    falls back to the separate path.

    ``fused_index_ops`` is required: without a package that exposes
    ``return_choice`` the gate short-circuits to ``False`` for every ``topk``, so
    the alignment check would go unexercised and the assertion would hold even
    if the alignment rule were broken.
    """
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(topk) is False


@pytest.mark.parametrize("topk", [8, 16, 24, 32, 128])
def test_fusion_gate_allows_aligned_topk(fused_index_ops: MagicMock, topk: int) -> None:
    """``k % 8 == 0`` was exact and deterministic in every measured shape."""
    assert msa_m3_npu_module._can_use_index_score_topk_fusion(topk) is True


def test_ascendc_index_prefill_uses_fused_topk_on_a2_a3(
    fused_index_ops: MagicMock,
) -> None:
    """A2/A3 serve the fused output too: an aligned ``topk`` takes the fused path."""
    operands = _index_score_test_operands()
    score = torch.zeros(2, 2, 64)
    expected = torch.zeros(2, 2, 16, dtype=torch.int32)
    fused_index_ops.return_value = expected

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ) as mock_score,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_prefill_topk",
        ) as mock_topk,
    ):
        actual = minimax_m3_index_prefill(
            **operands,
            max_query_len=2,
            max_seq_len=2048,
            topk=16,
            init_blocks=0,
            local_blocks=1,
        )

    assert actual is expected
    mock_score.assert_not_called()
    mock_topk.assert_not_called()
    fused_index_ops.assert_called_once()
    kwargs = fused_index_ops.call_args.kwargs
    assert kwargs["return_choice"] == 1
    assert kwargs["topk"] == 16
    assert kwargs["local_blocks"] == 1


def test_fused_index_topk_passes_topk_through(fused_index_ops: MagicMock) -> None:
    # Infershape always sets the last dim to ``topk``, so ``topk`` must not be
    # clamped down to the ``block_table`` width, which would make the output
    # narrower than GBSA expects. Whether padding slots are -1 is guaranteed
    # separately by the mask and must not gate the pass-through (on hardware
    # they are not always -1).
    operands = _fused_index_topk_operands(max_blocks=4)
    fused_index_ops.return_value = torch.zeros(2, 2, 8, dtype=torch.int32)

    actual, _ = _minimax_m3_index_score_topk(**operands, topk=8)

    assert fused_index_ops.call_args.kwargs["topk"] == 8
    assert tuple(actual.shape) == (2, 2, 8)


@pytest.mark.parametrize(
    ("init_blocks", "local_blocks"),
    [(0, 1), (0, 2), (1, 0), (4, 1)],
)
def test_fused_index_topk_forwards_forced_blocks(
    fused_index_ops: MagicMock,
    init_blocks: int,
    local_blocks: int,
) -> None:
    """Forced blocks must be forwarded to the operator on single-token decode.

    In its epilogue, ``ApplyLocalMaskUb`` raises the scores of the columns
    selected by ``init_blocks`` / ``local_blocks``, before TopK runs. When a
    request has a single query token, ``start_loc`` is that token's own block,
    which matches the per-token forced blocks of the separate path.

    MiniMax-M3.1 configures ``sparse_local_block: 1`` and decode is the main
    path, so without forwarding the fusion would rarely be used.
    """
    # total_q == batch == 2: one query token per request.
    operands = {
        "idx_q": torch.zeros(2, 2, 128),
        "index_kv_cache": torch.zeros(256, 128, 128),
        "block_table": torch.arange(256, dtype=torch.int32).view(1, 256).repeat(2, 1),
        "cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "seq_lens": torch.tensor([512, 512], dtype=torch.int32),
        "start_loc": torch.tensor([3, 3], dtype=torch.int32),
        "causal_mask": None,
    }
    fused_index_ops.return_value = torch.zeros(2, 2, 16, dtype=torch.int32)

    _minimax_m3_index_score_topk(
        **operands,
        topk=16,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )

    fused_index_ops.assert_called_once()
    kwargs = fused_index_ops.call_args.kwargs
    assert kwargs["init_blocks"] == init_blocks
    assert kwargs["local_blocks"] == local_blocks


def test_fused_index_topk_forwards_forced_blocks_for_multi_token_requests(
    fused_index_ops: MagicMock,
) -> None:
    """Multi-token requests with forced blocks take the fused path too.

    This used to fall back because the operator takes only one ``start_loc``
    (shared by the whole request) while the separate path computes a block
    index per token. Hardware measurements show that reasoning does not hold:
    the caller passes ``start_loc = floor(context / block_size)``, the block of
    the chunk's **first** token, which lies within every token's visible range,
    so the fusion never crosses any token's causal window.

    Measured (Ascend950DT, local_blocks=1, topk=16): identical for q_len=1, for
    prefill q_len=16/64/128, and for decode contexts <=1024 or >=5112 tokens;
    only for q_len=8 with a 2048-4096 token context does the TopK set of the
    chunk's last token swap one block. That difference is left to accuracy
    evaluation instead of being blocked wholesale by a gate.
    """
    # total_q=4, batch=1 -> one request with 4 tokens (prefill shape).
    operands = _fused_index_topk_operands(total_q=4, max_blocks=256)
    fused_index_ops.return_value = torch.zeros(2, 4, 16, dtype=torch.int32)

    _minimax_m3_index_score_topk(**operands, topk=16, local_blocks=1)

    fused_index_ops.assert_called_once()
    assert fused_index_ops.call_args.kwargs["local_blocks"] == 1


def test_fused_index_topk_allows_multi_token_requests_without_forced_blocks(
    fused_index_ops: MagicMock,
) -> None:
    """Multi-token is safe without forced blocks: no local_mask means no
    per-token semantic difference."""
    operands = _fused_index_topk_operands(total_q=4, max_blocks=256)
    fused_index_ops.return_value = torch.zeros(2, 4, 16, dtype=torch.int32)

    _minimax_m3_index_score_topk(**operands, topk=16)

    fused_index_ops.assert_called_once()
    assert fused_index_ops.call_args.kwargs["local_blocks"] == 0


def test_ascendc_index_decode_uses_fused_topk_for_speculative_decode(fused_index_ops: MagicMock) -> None:
    # Speculative decode (decode_query_len>1) now takes the fused path too.
    # ``topk`` is a multiple of 8: with q_len>1 an unaligned ``topk`` makes the
    # operator write back uninitialised memory, so the adapter falls back.
    operands = _index_score_test_operands(total_q=4)
    operands["seq_lens"] = torch.tensor([513, 513], dtype=torch.int32)
    indices = torch.tensor(
        [[[0, 1, -1, -1, -1, -1, -1, -1]] * 4 for _ in range(2)],
        dtype=torch.int32,
    )
    fused_index_ops.return_value = indices

    with patch(
        "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
    ) as mock_separate:
        actual, counts = minimax_m3_index_decode(
            **operands,
            topk=8,
            init_blocks=0,
            local_blocks=0,
            decode_query_len=2,
            sort_indices=True,
        )

    mock_separate.assert_not_called()
    fused_index_ops.assert_called_once()
    assert tuple(actual.shape) == (2, 4, 8)
    # Per-token visible block counts line up with [heads, tokens].
    counts_per_token = _decode_gbsa_block_counts(
        operands["seq_lens"],
        2,
        operands["idx_q"].shape[1],
        4,
        operands["block_table"].shape[-1],
    )
    assert counts_per_token.numel() == actual.shape[0] * actual.shape[1]
    assert counts.shape[0] == actual.shape[0]


def test_ascendc_index_decode_uses_fused_sorted_topk(fused_index_ops: MagicMock) -> None:
    operands = _index_score_test_operands()
    # With decode_query_len=1 each request holds one token, and ``seq_lens`` must
    # be filled per request so that the visible block count equals
    # min(topk, block_table width) and every slot below is valid.
    # ``topk`` is a multiple of 8: with q_len>1 an unaligned ``topk`` makes the
    # operator write back uninitialised memory.
    operands["seq_lens"] = torch.tensor([513, 513], dtype=torch.int32)
    # seq_lens=513 implies 5 visible blocks, but block_table is only 4 wide, so
    # the count is clamped to 4 and column indices stop at 3. With
    # sort_indices=True the ascending result is returned unchanged, so the
    # data below is given already sorted.
    indices = torch.tensor(
        [
            [[0, 1, 2, 3] + [-1] * 4, [0, 1, 2, 3] + [-1] * 4],
            [[0, 1, 2, 3] + [-1] * 4, [0, 1, 2, 3] + [-1] * 4],
        ],
        dtype=torch.int32,
    )
    fused_index_ops.return_value = indices

    with patch(
        "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
    ) as mock_separate:
        actual, counts = minimax_m3_index_decode(
            **operands,
            topk=8,
            init_blocks=0,
            local_blocks=0,
            decode_query_len=1,
            sort_indices=True,
        )

    # The mask returns a new tensor, so compare contents; the select count is
    # derived from the normalised indices.
    torch.testing.assert_close(actual, indices, rtol=0, atol=0)
    torch.testing.assert_close(counts, (actual >= 0).sum(dim=-1).to(torch.int32), rtol=0, atol=0)
    mock_separate.assert_not_called()


def test_ascendc_index_decode_passes_fused_slots_through(fused_index_ops: MagicMock) -> None:
    # Measured on hardware (96 configurations compared against torch.topk): the
    # operator's padding slots are already -1, so no second normalisation is
    # needed and the fused result goes to GBSA unchanged.
    operands = _index_score_test_operands()
    # Both requests get seq_lens=129 with decode_query_len=1, so each has 2
    # visible blocks.
    operands["seq_lens"] = torch.tensor([129, 129], dtype=torch.int32)
    raw = torch.tensor(
        [[[0, 1] + [-1] * 6, [1, 0] + [-1] * 6], [[0, 1] + [-1] * 6, [1, 0] + [-1] * 6]],
        dtype=torch.int32,
    )
    fused_index_ops.return_value = raw

    with patch(
        "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
    ) as mock_separate:
        actual, counts = minimax_m3_index_decode(
            **operands,
            topk=8,
            init_blocks=0,
            local_blocks=0,
            decode_query_len=1,
            sort_indices=True,
        )

    torch.testing.assert_close(actual, raw, rtol=0, atol=0)
    # The selected-block count only covers non-negative slots.
    torch.testing.assert_close(counts, (actual >= 0).sum(dim=-1).to(torch.int32), rtol=0, atol=0)
    assert counts.max().item() <= 2
    mock_separate.assert_not_called()


def test_ascendc_index_decode_falls_back_for_unaligned_topk(fused_index_ops: MagicMock) -> None:
    # topk=3 is not a multiple of the write-back alignment, so the fused path is
    # skipped and the separate TopK must be used.
    operands = _index_score_test_operands()
    score = torch.zeros(2, 2, 4)
    expected = torch.zeros(2, 2, 3, dtype=torch.int32)
    expected_counts = torch.ones(2, 2, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ),
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
            return_value=(expected, expected_counts),
        ) as mock_separate,
    ):
        actual, counts = minimax_m3_index_decode(
            **operands,
            topk=3,
            init_blocks=1,
            local_blocks=0,
            decode_query_len=1,
            sort_indices=True,
        )

    assert actual is expected
    assert counts is expected_counts
    fused_index_ops.assert_not_called()
    mock_separate.assert_called_once()


def test_ascendc_index_decode_keeps_separate_helpers_when_unsorted(
    fused_index_ops: MagicMock,
) -> None:
    # Unsorted output needs the separate path to rewrite the column indices, so
    # the TopK post-processing still runs.
    operands = _index_score_test_operands()
    score = torch.zeros(2, 2, 4)
    expected = torch.zeros(2, 2, 3, dtype=torch.int32)
    expected_counts = torch.ones(2, 2, dtype=torch.int32)

    with (
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu._minimax_m3_index_score",
            return_value=score,
        ) as mock_score,
        patch(
            "vllm_ascend.models.minimax_m3.ops.msa_m3_npu.index_decode_topk_fused",
            return_value=(expected, expected_counts),
        ) as mock_separate,
    ):
        actual, counts = minimax_m3_index_decode(
            **operands,
            topk=3,
            init_blocks=1,
            local_blocks=1,
            decode_query_len=1,
        )

    assert actual is expected
    assert counts is expected_counts
    assert "topk" not in mock_score.call_args.kwargs
    mock_separate.assert_called_once()


@pytest.mark.parametrize(
    "use_ascendc,triton_sorts,expected_sorted",
    [(True, False, True), (True, True, True), (False, True, True), (False, False, False)],
    ids=["cann-a3", "cann-a5", "triton-a5", "triton-legacy-a3"],
)
@patch("vllm_ascend.models.minimax_m3.msa_m3.minimax_m3_sparse_attn")
@patch("vllm_ascend.models.minimax_m3.msa_m3.minimax_m3_sparse_attn_decode")
@patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context")
def test_sparse_impl_forward_dispatches_decode_and_prefill_paths(
    mock_get_forward_context: MagicMock,
    mock_sparse_attn_decode: MagicMock,
    mock_sparse_attn_prefill: MagicMock,
    use_ascendc: bool,
    triton_sorts: bool,
    expected_sorted: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", use_ascendc)
    monkeypatch.setattr(msa_m3_module, "_TRITON_DECODE_SUPPORTS_SORTED_INDICES", triton_sorts)
    impl = AscendMiniMaxM3SparseImpl(
        num_heads=2,
        head_size=4,
        scale=0.5,
        num_kv_heads=2,
        topk_blocks=8,
        sparse_block_size=128,
    )
    metadata = AscendMiniMaxM3SparseMetadata(
        seq_lens=torch.tensor([5, 7], dtype=torch.int32),
        max_seq_len=7,
        slot_mapping=torch.arange(3, dtype=torch.int64),
        num_actual_tokens=3,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
        num_prefill_tokens=2,
        decode=AscendMiniMaxM3SparseDecodeMetadata(
            seq_lens=torch.tensor([5], dtype=torch.int32),
            block_table=torch.tensor([[0, 1]], dtype=torch.int32),
            max_seq_len=5,
            decode_query_len=1,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int64),
        ),
        prefill=AscendMiniMaxM3SparsePrefillMetadata(
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([7], dtype=torch.int32),
            context_lens=torch.tensor([5], dtype=torch.int32),
            block_table=torch.tensor([[2, 3]], dtype=torch.int32),
            max_query_len=2,
            max_seq_len=7,
            max_kv_blocks=1,
        ),
    )
    mock_get_forward_context.return_value = SimpleNamespace(attn_metadata={"layer.attn": metadata})
    layer = SimpleNamespace(layer_name="layer.attn")
    query = torch.arange(24, dtype=torch.float32).view(3, 8)
    kv_cache = torch.zeros(2, 4, 128, 2, 4)
    output = torch.zeros_like(query)
    decode_topk = torch.tensor([[0, 1]], dtype=torch.int32)
    prefill_topk = torch.tensor([[2, 3]], dtype=torch.int32)
    decode_select_num_idx = torch.tensor([[2]], dtype=torch.int32)

    result = impl.forward(
        layer,
        query,
        kv_cache,
        (decode_topk, prefill_topk, decode_select_num_idx),
        output,
    )

    assert result is output
    mock_sparse_attn_decode.assert_called_once()
    mock_sparse_attn_prefill.assert_called_once()
    assert mock_sparse_attn_decode.call_args.args[0].shape == (1, 2, 4)
    assert mock_sparse_attn_decode.call_args.kwargs["block_size"] == 128
    assert mock_sparse_attn_decode.call_args.kwargs["select_num_idx"] is decode_select_num_idx
    assert mock_sparse_attn_decode.call_args.kwargs["cu_seqlens_q"] is metadata.decode.cu_seqlens_q
    assert mock_sparse_attn_decode.call_args.kwargs["indices_are_sorted"] is expected_sorted
    assert "query_lens" not in mock_sparse_attn_decode.call_args.kwargs
    assert mock_sparse_attn_prefill.call_args.args[0].shape == (2, 2, 4)


@pytest.mark.parametrize("reuse_prefix", [False, True])
@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_sparse_attn_decode_npu_forwards_runtime_metadata(
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    reuse_prefix: bool,
    device_type: AscendDeviceType,
) -> None:
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    q = torch.zeros(4, 2, 4, dtype=torch.bfloat16)
    kv_cache = torch.zeros(2, 6, 128, 2, 4, dtype=torch.bfloat16)
    topk_idx = torch.tensor(
        [
            [[1, 0], [0, -1], [3, 2], [-1, -1]],
            [[1, 0], [1, -1], [3, 2], [3, -1]],
        ],
        dtype=torch.int32,
    )
    original_topk = topk_idx.clone()
    expected_topk = torch.tensor(
        [
            [[0, 1], [0, -1], [2, 3], [-1, -1]],
            [[0, 1], [1, -1], [2, 3], [3, -1]],
        ],
        dtype=torch.int32,
    )
    block_table = torch.arange(8, dtype=torch.int32).view(2, 4)
    seq_lens = torch.tensor([129, 385], dtype=torch.int32)
    output = torch.empty_like(q)
    metadata = torch.empty(1024, dtype=torch.int32)
    gbsa_metadata_op, gbsa_attention_op = mock_gbsa_ops
    gbsa_metadata_op.return_value = metadata
    gbsa_attention_op.return_value = (torch.ones_like(output), torch.empty(0))

    prefix = torch.tensor([0, 2, 4], dtype=torch.int64) if reuse_prefix else None
    if reuse_prefix:
        monkeypatch.setattr(
            msa_m3_npu_module,
            "_build_cu_seqlens_q",
            MagicMock(side_effect=AssertionError("The per-layer prefix must not be rebuilt")),
        )

    minimax_m3_sparse_attn_decode_npu(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        num_kv_heads=2,
        sm_scale=0.5,
        output=output,
        decode_query_len=2,
        block_size=128,
        cu_seqlens_q=prefix,
    )

    gbsa_metadata_op.assert_called_once()
    if reuse_prefix:
        assert gbsa_metadata_op.call_args.kwargs["cu_seqlens_q"] is prefix
    metadata_args = gbsa_metadata_op.call_args.args
    metadata_kwargs = gbsa_metadata_op.call_args.kwargs
    assert torch.equal(metadata_args[0], expected_topk)
    assert torch.equal(topk_idx, original_topk)
    assert torch.equal(
        metadata_args[1],
        torch.tensor([[2, 1, 2, 0], [2, 1, 2, 1]], dtype=torch.int32),
    )
    assert metadata_args[2:6] == (2, 2, 4, [1, 128])
    assert torch.equal(
        metadata_kwargs["cu_seqlens_q"],
        torch.tensor([0, 2, 4], dtype=torch.int64),
    )
    assert torch.equal(metadata_kwargs["seqused_kv"], seq_lens)
    assert metadata_kwargs["max_seqlen_q"] == 2
    assert metadata_kwargs["layout_q"] == "TND"
    assert metadata_kwargs["layout_kv"] == "PA_BBND"
    assert metadata_kwargs["mask_mode"] == 1
    assert metadata_kwargs["quant_mode"] == 0
    assert metadata_kwargs["softmax_precision"] == (1 if device_type == AscendDeviceType.A5 else 0)
    assert "is_packed_gqa" not in metadata_kwargs

    gbsa_attention_op.assert_called_once()
    args = gbsa_attention_op.call_args.args
    kwargs = gbsa_attention_op.call_args.kwargs
    assert args[0] is q
    assert torch.equal(args[3], expected_topk)
    assert torch.equal(args[4], metadata_args[1])
    assert args[5] == [1, 128]
    assert kwargs["metadata"] is metadata
    assert torch.equal(kwargs["cu_seqlens_q"], metadata_kwargs["cu_seqlens_q"])
    assert torch.equal(kwargs["seqused_kv"], seq_lens)
    assert torch.equal(kwargs["block_table"], block_table)
    assert kwargs["softmax_scale"] == 0.5
    assert kwargs["mask_mode"] == 1
    assert kwargs["quant_mode"] == 0
    assert kwargs["softmax_precision"] == metadata_kwargs["softmax_precision"]
    assert kwargs["return_softmax_lse"] is False
    assert "is_packed_gqa" not in kwargs
    assert torch.equal(output, torch.ones_like(output))


@pytest.mark.parametrize("shape,dtype", [((2,), torch.int64), ((2, 1), torch.int64), ((3,), torch.int32)])
def test_sparse_attn_decode_rejects_invalid_reused_prefix(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    q = torch.zeros(4, 2, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="GBSA cu_seqlens_q"):
        minimax_m3_sparse_attn_decode_npu(
            q,
            torch.zeros(2, 6, 128, 2, 4, dtype=torch.bfloat16),
            torch.zeros((2, 4, 2), dtype=torch.int32),
            torch.zeros((2, 4), dtype=torch.int32),
            torch.tensor([129, 385], dtype=torch.int32),
            num_kv_heads=2,
            sm_scale=0.5,
            output=torch.empty_like(q),
            decode_query_len=2,
            cu_seqlens_q=torch.zeros(shape, dtype=dtype),
        )


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
def test_sparse_decode_reuses_schedule_but_keeps_layer_inputs(
    mock_gbsa_ops: tuple[MagicMock, MagicMock], query_len: int
) -> None:
    metadata_op, attention_op = mock_gbsa_ops
    schedule = torch.zeros(1024, dtype=torch.int32)
    metadata_op.return_value = schedule
    cache: dict = {}
    counts = torch.ones((2, query_len), dtype=torch.int32)
    prefix = torch.tensor([0, query_len], dtype=torch.int64)
    seq_lens = torch.tensor([512], dtype=torch.int32)
    table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    for layer in range(3):
        q = torch.full((query_len, 2, 4), layer, dtype=torch.bfloat16)
        kv = torch.full((2, 4, 128, 2, 4), layer, dtype=torch.bfloat16)
        indices = torch.full((2, query_len, 1), layer, dtype=torch.int32)
        attention_op.return_value = (torch.full_like(q, layer + 1), torch.empty(0))
        output = torch.empty_like(q)
        minimax_m3_sparse_attn_decode_npu(
            q,
            kv,
            indices,
            table,
            seq_lens,
            2,
            0.5,
            output,
            query_len,
            select_num_idx=counts,
            cu_seqlens_q=prefix,
            gbsa_metadata_cache=cache,
        )
        args, kwargs = attention_op.call_args
        assert args[0] is q
        assert torch.equal(args[1], kv[0])
        assert torch.equal(args[2], kv[1])
        torch.testing.assert_close(args[3], indices, rtol=0, atol=0)
        assert args[4] is counts
        assert kwargs["metadata"] is schedule
        assert torch.equal(output, torch.full_like(q, layer + 1))
    assert metadata_op.call_count == 1
    assert attention_op.call_count == 3


def test_sparse_decode_new_forward_rebuilds_schedule_for_changed_counts(
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
) -> None:
    metadata_op, attention_op = mock_gbsa_ops
    q = torch.zeros((4, 2, 4), dtype=torch.bfloat16)
    kv = torch.zeros((2, 4, 128, 2, 4), dtype=torch.bfloat16)
    attention_op.return_value = (q, torch.empty(0))
    schedules = [torch.full((1024,), i, dtype=torch.int32) for i in range(2)]
    metadata_op.side_effect = schedules
    for count in (1, 2):
        cache: dict = {}
        for _ in range(2):
            minimax_m3_sparse_attn_decode_npu(
                q,
                kv,
                torch.zeros((2, 4, 2), dtype=torch.int32),
                torch.zeros((1, 4), dtype=torch.int32),
                torch.tensor([128 * count], dtype=torch.int32),
                2,
                0.5,
                torch.empty_like(q),
                4,
                select_num_idx=torch.full((2, 4), count, dtype=torch.int32),
                cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int64),
                gbsa_metadata_cache=cache,
            )
            assert attention_op.call_args.kwargs["metadata"] is schedules[count - 1]
    assert metadata_op.call_count == 2


def test_sparse_decode_cache_separates_bf16_and_fp8_schedules(mock_gbsa_ops, monkeypatch):
    monkeypatch.setattr(
        msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    metadata_op, attention_op = mock_gbsa_ops
    q = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    attention_op.return_value = (q, torch.empty(0))
    metadata_op.side_effect = [torch.full((1024,), i, dtype=torch.int32) for i in range(2)]
    cache: dict = {}
    schedules = []
    for dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16):
        minimax_m3_sparse_attn_decode_npu(
            q,
            torch.zeros((2, 1, 128, 1, 128), dtype=dtype),
            torch.zeros((1, 1, 16), dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.tensor([128], dtype=torch.int32),
            1,
            0.5,
            torch.empty_like(q),
            1,
            select_num_idx=torch.ones((1, 1), dtype=torch.int32),
            gbsa_metadata_cache=cache,
        )
        schedules.append(attention_op.call_args.kwargs["metadata"])
        assert attention_op.call_args.kwargs["softmax_precision"] == 1
    assert metadata_op.call_count == 2 and len(cache) == 2
    assert schedules[0] is schedules[2] and schedules[0] is not schedules[1]


@pytest.mark.parametrize("changed", ["heads", "topk", "query_len", "head_dim"])
def test_sparse_decode_cache_separates_scheduling_configurations(
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
    changed: str,
) -> None:
    metadata_op, attention_op = mock_gbsa_ops
    cache: dict = {}
    metadata_op.side_effect = [torch.zeros(1024, dtype=torch.int32) for _ in range(2)]
    for second in (False, True):
        qlen = 1 if second and changed == "query_len" else 4
        heads = 4 if second and changed == "heads" else 2
        width = 2 if second and changed == "topk" else 1
        dim = 8 if second and changed == "head_dim" else 4
        q = torch.zeros((qlen, heads, dim), dtype=torch.bfloat16)
        attention_op.return_value = (q, torch.empty(0))
        minimax_m3_sparse_attn_decode_npu(
            q,
            torch.zeros((2, 4, 128, 2, dim), dtype=torch.bfloat16),
            torch.zeros((2, qlen, width), dtype=torch.int32),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.tensor([512], dtype=torch.int32),
            2,
            0.5,
            torch.empty_like(q),
            qlen,
            cu_seqlens_q=torch.tensor([0, qlen], dtype=torch.int64),
            gbsa_metadata_cache=cache,
        )
    assert metadata_op.call_count == 2


@pytest.mark.parametrize(
    "query_len,block_size,dtype",
    [(4, 64, torch.bfloat16), (4, 128, torch.float16), (4, 128, torch.float8_e4m3fn)],
)
def test_sparse_decode_unverified_paths_do_not_reuse_metadata(
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
    query_len: int,
    block_size: int,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    metadata_op, attention_op = mock_gbsa_ops
    q = torch.zeros((query_len, 2, 4), dtype=torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype)
    attention_op.return_value = (q, torch.empty(0))
    cache: dict = {}
    for _ in range(2):
        minimax_m3_sparse_attn_decode_npu(
            q,
            torch.zeros((2, 4, block_size, 2, 4), dtype=dtype),
            torch.zeros((2, query_len, 1), dtype=torch.int32),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.tensor([128], dtype=torch.int32),
            2,
            0.5,
            torch.empty_like(q),
            query_len,
            block_size=block_size,
            cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int64),
            gbsa_metadata_cache=cache,
        )
    assert not cache
    assert metadata_op.call_count == 2


@pytest.mark.parametrize(
    "device_type,enabled", [(AscendDeviceType.A3, True), (AscendDeviceType.A2, True), (AscendDeviceType.A5, True)]
)
def test_sparse_builder_metadata_cache_is_forward_local(
    device_type: AscendDeviceType, enabled: bool, mock_gbsa_ops
) -> None:
    with patch.object(msa_m3_module, "get_current_hardware_profile", return_value=get_hardware_profile(device_type)):
        builder = _make_sparse_builder(torch.device("cpu"))
        common = _create_common_attn_metadata(BatchSpec([512], [1]), 128, torch.device("cpu"))
        first = builder.build(0, common).decode
        second = builder.build(0, common).decode
    assert first is not None and second is not None
    if enabled:
        assert len(first.gbsa_metadata_cache) == len(second.gbsa_metadata_cache) == 1
        assert first.gbsa_metadata_cache is not second.gbsa_metadata_cache
        assert first.gbsa_metadata_prepared and second.gbsa_metadata_prepared
    else:
        assert first.gbsa_metadata_cache is None and second.gbsa_metadata_cache is None


@pytest.mark.parametrize(
    "device_type,kv_cache_dtype",
    [
        (AscendDeviceType.A3, torch.bfloat16),
        (AscendDeviceType.A5, torch.bfloat16),
        (AscendDeviceType.A5, torch.float8_e4m3fn),
    ],
)
def test_builder_refresh_device_and_dtype_sweep(device_type, kv_cache_dtype, mock_gbsa_ops, monkeypatch):
    _run_builder_refresh(
        query_len=2,
        actual_reqs=3,
        padded_reqs=4,
        set_graph_pad_size=True,
        device_type=device_type,
        kv_cache_dtype=kv_cache_dtype,
        mock_gbsa_ops=mock_gbsa_ops,
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
def test_builder_refresh_query_len_sweep(query_len, mock_gbsa_ops, monkeypatch):
    _run_builder_refresh(
        query_len=query_len,
        actual_reqs=3,
        padded_reqs=4,
        set_graph_pad_size=True,
        device_type=AscendDeviceType.A3,
        kv_cache_dtype=torch.bfloat16,
        mock_gbsa_ops=mock_gbsa_ops,
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("actual_reqs,padded_reqs", [(1, 2), (3, 4), (15, 16)])
def test_builder_refresh_request_count_sweep(actual_reqs, padded_reqs, mock_gbsa_ops, monkeypatch):
    _run_builder_refresh(
        query_len=2,
        actual_reqs=actual_reqs,
        padded_reqs=padded_reqs,
        set_graph_pad_size=True,
        device_type=AscendDeviceType.A3,
        kv_cache_dtype=torch.bfloat16,
        mock_gbsa_ops=mock_gbsa_ops,
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("set_graph_pad_size", [True, False])
def test_builder_refresh_graph_pad_size_flag(set_graph_pad_size, mock_gbsa_ops, monkeypatch):
    _run_builder_refresh(
        query_len=2,
        actual_reqs=3,
        padded_reqs=4,
        set_graph_pad_size=set_graph_pad_size,
        device_type=AscendDeviceType.A3,
        kv_cache_dtype=torch.bfloat16,
        mock_gbsa_ops=mock_gbsa_ops,
        monkeypatch=monkeypatch,
    )


# Original suite cross-multiplied query_len (6) x topk/logical_blocks (4) x
# init/local blocks (2) into 48 identical-body cases; orthogonal sweeps below.
_GBSA_COUNTS_BASELINE = dict(query_len=2, topk=16, logical_blocks=8, init_blocks=1, local_blocks=2)


def _run_prepared_gbsa_counts(query_len, topk, logical_blocks, init_blocks, local_blocks):
    seq_lens = torch.tensor([0, 1, 3, 4, 127, 128, 129, 131, 255, 256, 257, 2048], dtype=torch.int32)
    heads = 2
    width = max(logical_blocks, topk)
    scores = torch.randn(heads, seq_lens.numel() * query_len, width)
    # Reference the existing score-prepare / TopK / postprocess sequence.
    visible = torch.tensor(
        [max((int(length) - query_len + offset + 128) // 128, 0) for length in seq_lens for offset in range(query_len)]
    )
    columns = torch.arange(width)
    valid = (columns < logical_blocks) & (columns < visible[:, None])
    scores.masked_fill_(~valid, -torch.inf)
    scores = torch.where(valid & (columns < init_blocks), 1.0e30, scores)
    scores = torch.where(valid & (columns >= (visible - local_blocks).clamp_min(0)[:, None]), 1.0e29, scores)
    indices = scores.topk(topk, dim=-1).indices
    expected = ((indices < visible[:, None]) & (indices < logical_blocks)).sum(-1).to(torch.int32)
    actual = _decode_gbsa_block_counts(seq_lens, query_len, heads, topk, logical_blocks)
    assert actual.is_contiguous() and actual.dtype == torch.int32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 2)])
@pytest.mark.parametrize("topk,logical_blocks", [(1, 8), (4, 8), (16, 8), (16, 0)])
def test_prepared_gbsa_counts_block_matrix(topk, logical_blocks, init_blocks, local_blocks):
    _run_prepared_gbsa_counts(_GBSA_COUNTS_BASELINE["query_len"], topk, logical_blocks, init_blocks, local_blocks)


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
def test_prepared_gbsa_counts_query_len_sweep(query_len):
    _run_prepared_gbsa_counts(query_len, 16, 8, 1, 2)


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
@pytest.mark.parametrize(
    "device_type,kv_cache_dtype,expected_precision",
    [
        (AscendDeviceType.A3, torch.bfloat16, 0),
        (AscendDeviceType.A5, torch.bfloat16, 1),
        (AscendDeviceType.A5, torch.float8_e4m3fn, 1),
    ],
)
def test_sparse_builder_prepares_gbsa_before_layers_and_refreshes_in_place(
    query_len, device_type, kv_cache_dtype, expected_precision, mock_gbsa_ops, monkeypatch
):
    metadata_op, attention_op = mock_gbsa_ops
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    builder = _make_sparse_builder(torch.device("cpu"), kv_cache_dtype)
    buffers = builder.decode_gbsa_metadata_buffers
    assert set(buffers) == {(4, 2, 128, 16, width) for width in builder.decode_gbsa_query_lengths}
    assert all(buffer.shape == (1024,) and buffer.dtype == torch.int32 for buffer in buffers.values())
    preallocated = buffers[(4, 2, 128, 16, query_len)]
    mock_gbsa_ops[0].assert_not_called()
    monkeypatch.setattr(msa_m3_module, "split_decodes_and_prefills", lambda *args, **kwargs: (2, 0, 2 * query_len, 0))
    common = _create_common_attn_metadata(BatchSpec([128, 257], [query_len] * 2), 128, torch.device("cpu"))
    events = []

    def make_schedule(*args, **kwargs):
        events.append("metadata")
        return torch.full((1024,), metadata_op.call_count, dtype=torch.int32)

    metadata_op.side_effect = make_schedule
    md = builder.build(0, common)
    assert events == ["metadata"]  # No IndexScore / sparse layer has run yet.
    assert md.decode.gbsa_metadata_prepared
    buffer = next(iter(md.decode.gbsa_metadata_cache.values()))
    assert buffer is preallocated
    q = torch.zeros((2 * query_len, 4, 128), dtype=torch.bfloat16)

    def run_gbsa(*args, **kwargs):
        events.append("gbsa")
        return q, torch.empty(0)

    attention_op.side_effect = run_gbsa
    impl = AscendMiniMaxM3SparseImpl(4, 128, 0.5, 2, topk_blocks=16, sparse_block_size=128)
    kv = torch.zeros((2, 6, 128, 2, 128), dtype=kv_cache_dtype)
    with patch.object(
        msa_m3_module, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer0.attn": md})
    ):
        # Re-entering the same layer models capture warmup; prepared entries
        # must not be cleared and regenerated inside the model graph.
        for _ in range(3):
            impl.forward(
                SimpleNamespace(layer_name="layer0.attn"),
                q,
                kv,
                (
                    torch.zeros((2, 2 * query_len, 16), dtype=torch.int32),
                    None,
                    torch.ones((2, 2 * query_len), dtype=torch.int32),
                ),
                torch.empty_like(q),
            )
            assert attention_op.call_args.kwargs["metadata"] is buffer
            assert attention_op.call_args.kwargs["quant_mode"] == (5 if kv_cache_dtype == torch.float8_e4m3fn else 0)
            assert attention_op.call_args.kwargs["softmax_precision"] == expected_precision
    assert events == ["metadata", "gbsa", "gbsa", "gbsa"]
    assert metadata_op.call_args.kwargs["quant_mode"] == attention_op.call_args.kwargs["quant_mode"]
    assert metadata_op.call_args.kwargs["softmax_precision"] == attention_op.call_args.kwargs["softmax_precision"]
    common.seq_lens.add_(1)
    rebuilt = builder.build(0, common)
    refreshed = next(iter(rebuilt.decode.gbsa_metadata_cache.values()))
    assert refreshed.data_ptr() == buffer.data_ptr()
    assert torch.all(refreshed == 2) and metadata_op.call_count == 2
    expected_counts = _decode_gbsa_block_counts(common.seq_lens, query_len, 2, 16, common.block_table_tensor.shape[-1])
    torch.testing.assert_close(metadata_op.call_args.args[1], expected_counts, rtol=0, atol=0)
    monkeypatch.setattr(msa_m3_module, "split_decodes_and_prefills", lambda *args, **kwargs: (1, 0, query_len, 0))
    smaller = _create_common_attn_metadata(BatchSpec([512], [query_len]), 128, torch.device("cpu"))
    with patch.object(torch, "empty_like", side_effect=AssertionError("Persistent buffers must already exist")):
        changed_size = builder.build(0, smaller).decode
    assert next(iter(changed_size.gbsa_metadata_cache.values())) is preallocated
    assert len(buffers) == len(builder.decode_gbsa_query_lengths) and torch.all(preallocated == 3)


# Original suite cross-multiplied set_graph_pad_size (2) x query_len (6) x
# request-count pairs (3) x device/dtype (3) into 108 identical-body cases;
# each axis now gets its own sweep over a fixed baseline.
_BUILDER_REFRESH_BASELINE = dict(query_len=2, actual_reqs=3, padded_reqs=4, set_graph_pad_size=True)


def _run_builder_refresh(
    query_len,
    actual_reqs,
    padded_reqs,
    set_graph_pad_size,
    device_type,
    kv_cache_dtype,
    mock_gbsa_ops,
    monkeypatch,
):
    metadata_op, _ = mock_gbsa_ops
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(
        msa_m3_module,
        "split_decodes_and_prefills",
        lambda common, **kwargs: (common.num_reqs, 0, common.num_actual_tokens, 0),
    )
    builder = _make_sparse_builder(torch.device("cpu"), kv_cache_dtype)

    def make_schedule(*args, **kwargs):
        return torch.full((1024,), metadata_op.call_count, dtype=torch.int32)

    metadata_op.side_effect = make_schedule
    captured_common = _create_common_attn_metadata(
        BatchSpec([128] * padded_reqs, [query_len] * padded_reqs), 128, torch.device("cpu")
    )
    captured_common.graph_pad_size = padded_reqs * query_len if set_graph_pad_size else -1
    captured = builder.build(0, captured_common).decode
    buffer = next(iter(captured.gbsa_metadata_cache.values()))
    runtime_common = _create_common_attn_metadata(
        BatchSpec(
            [257] * actual_reqs + [0] * (padded_reqs - actual_reqs),
            [query_len] * actual_reqs + [0] * (padded_reqs - actual_reqs),
        ),
        128,
        torch.device("cpu"),
    )
    runtime_common.graph_pad_size = padded_reqs * query_len if set_graph_pad_size else -1
    runtime_common.num_input_tokens = padded_reqs * query_len
    runtime = builder.build(0, runtime_common).decode
    assert runtime.seq_lens.numel() == actual_reqs
    assert runtime.gbsa_metadata_prepared
    assert next(iter(runtime.gbsa_metadata_cache.values())).data_ptr() == buffer.data_ptr()
    assert torch.all(buffer == 2) and metadata_op.call_count == 2
    assert metadata_op.call_args.args[0].shape == (2, padded_reqs * query_len, 16)
    expected_counts = _decode_gbsa_block_counts(
        runtime_common.seq_lens, query_len, 2, 16, runtime_common.block_table_tensor.shape[-1]
    )
    torch.testing.assert_close(metadata_op.call_args.args[1], expected_counts, rtol=0, atol=0)
    assert metadata_op.call_args.kwargs["cu_seqlens_q"].shape == (padded_reqs + 1,)


@pytest.mark.parametrize("dtype,block_size,query_len", [(torch.float16, 128, 1), (torch.bfloat16, 64, 1)])
def test_sparse_builder_keeps_unverified_gbsa_paths_in_layers(dtype, block_size, query_len, mock_gbsa_ops):
    config = _make_vllm_config()
    config.model_config.dtype = dtype
    spec = AttentionSpec(block_size=block_size, num_kv_heads=2, head_size=128, dtype=dtype)
    config.speculative_config = SimpleNamespace(
        num_speculative_tokens=3, max_num_new_slots_for_drafting=0, parallel_drafting=False
    )
    with patch.object(
        msa_m3_module, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A3)
    ):
        builder = AscendMiniMaxM3SparseMetadataBuilder(spec, ["layer0.attn"], config, torch.device("cpu"))
        common = _create_common_attn_metadata(BatchSpec([512], [query_len]), block_size, torch.device("cpu"))
        with patch.object(msa_m3_module, "split_decodes_and_prefills", return_value=(1, 0, query_len, 0)):
            decode = builder.build(0, common).decode
    assert not decode.gbsa_metadata_prepared and not decode.gbsa_metadata_cache
    mock_gbsa_ops[0].assert_not_called()


def test_sparse_impl_resets_reused_metadata_before_warmup_or_capture() -> None:
    decode = AscendMiniMaxM3SparseDecodeMetadata(
        seq_lens=torch.tensor([512], dtype=torch.int32),
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        max_seq_len=512,
        decode_query_len=4,
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int64),
        gbsa_metadata_cache={},
    )
    md = AscendMiniMaxM3SparseMetadata(
        seq_lens=decode.seq_lens,
        max_seq_len=512,
        slot_mapping=torch.arange(4),
        num_actual_tokens=4,
        num_decodes=1,
        num_decode_tokens=4,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    impl = AscendMiniMaxM3SparseImpl(2, 4, 0.5, 2, topk_blocks=16, sparse_block_size=128)
    cache_sizes = []

    def fake_decode(*args, **kwargs):
        cache = kwargs["gbsa_metadata_cache"]
        cache_sizes.append(len(cache))
        cache[("schedule",)] = torch.zeros(1024, dtype=torch.int32)

    with (
        patch.object(
            msa_m3_module,
            "get_forward_context",
            return_value=SimpleNamespace(
                attn_metadata={"layer3": md, "layer4": md},
            ),
        ),
        patch.object(msa_m3_module, "minimax_m3_sparse_attn_decode", side_effect=fake_decode),
    ):
        for name in ["layer3", "layer4", "layer3", "layer4"]:
            impl.forward(
                SimpleNamespace(layer_name=name),
                torch.zeros((4, 8), dtype=torch.bfloat16),
                torch.empty(0),
                (torch.zeros((2, 4, 16), dtype=torch.int32), None, None),
                torch.empty((4, 8), dtype=torch.bfloat16),
            )
    assert cache_sizes == [0, 1, 0, 1]


@pytest.mark.parametrize("prequantized", [False, True])
def test_sparse_attn_decode_npu_uses_fp8_inputs_without_unsupported_scales(
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    prequantized: bool,
) -> None:
    monkeypatch.setattr(
        msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    q = torch.tensor([[[500.0, -500.0, 1.0, -1.0]]], dtype=torch.bfloat16)
    if prequantized:
        q = q.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    kv_cache = torch.zeros(2, 1, 128, 1, 4, dtype=torch.float8_e4m3fn)
    topk_idx = torch.tensor([[[0]]], dtype=torch.int32)
    select_num_idx = torch.ones(1, 1, dtype=torch.int32)
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    seq_lens = torch.ones(1, dtype=torch.int32)
    dequant_scale = torch.ones((1, 1, 1, 1), dtype=torch.float32)
    output = torch.empty(q.shape, dtype=torch.bfloat16)
    metadata = torch.empty(1024, dtype=torch.int32)
    gbsa_metadata_op, gbsa_attention_op = mock_gbsa_ops
    gbsa_metadata_op.return_value = metadata
    gbsa_attention_op.return_value = (torch.ones_like(output), torch.empty(0))

    minimax_m3_sparse_attn_decode_npu(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        num_kv_heads=1,
        sm_scale=0.5,
        output=output,
        decode_query_len=1,
        select_num_idx=select_num_idx,
        dequant_scale=dequant_scale,
    )

    metadata_kwargs = gbsa_metadata_op.call_args.kwargs
    assert metadata_kwargs["quant_mode"] == 5
    assert metadata_kwargs["softmax_precision"] == 1
    assert metadata_kwargs["max_seqlen_q"] == 1
    assert torch.equal(
        metadata_kwargs["cu_seqlens_q"],
        torch.tensor([0, 1], dtype=torch.int64),
    )

    args = gbsa_attention_op.call_args.args
    kwargs = gbsa_attention_op.call_args.kwargs
    assert args[0].dtype == torch.float8_e4m3fn
    assert args[1].dtype == torch.float8_e4m3fn
    assert args[2].dtype == torch.float8_e4m3fn
    if prequantized:
        assert args[0] is q
    assert torch.equal(args[4], select_num_idx)
    assert kwargs["quant_mode"] == 5
    assert kwargs["softmax_precision"] == 1
    assert "q_dequant_scale" not in kwargs
    assert "k_dequant_scale" not in kwargs
    assert "v_dequant_scale" not in kwargs
    assert kwargs["attention_out_dtype"] == torch.bfloat16
    assert torch.equal(output, torch.ones_like(output))


def test_prequantized_fp8_query_bypasses_clamp_and_preserves_storage():
    query = torch.tensor([-448.0, -1.0, 0.0, 1.0, 448.0]).to(torch.float8_e4m3fn)
    with patch.object(torch.Tensor, "clamp", side_effect=AssertionError("FP8 clamp must not run")):
        actual = msa_m3_npu_module._to_fp8_e4m3(query)
    assert actual is query
    assert actual.data_ptr() == query.data_ptr()


@pytest.mark.parametrize(
    ("device_type", "dtype", "expected_precision"),
    [
        (AscendDeviceType.A2, torch.bfloat16, 0),
        (AscendDeviceType.A3, torch.bfloat16, 0),
        (AscendDeviceType.A5, torch.bfloat16, 1),
        (AscendDeviceType.A5, torch.float8_e4m3fn, 1),
        (AscendDeviceType.A3, torch.int8, 0),
    ],
)
@pytest.mark.parametrize("cache_layout", ["tensor", "tuple", "list"])
@pytest.mark.parametrize("split_kv_available", [False, True])
def test_sparse_attn_prefill_uses_cann_gbsa(
    device_type: AscendDeviceType,
    dtype,
    expected_precision,
    cache_layout,
    split_kv_available: bool,
    mock_gbsa_ops: tuple[MagicMock, MagicMock],
) -> None:
    """Retain GBSA dtype and quantization behavior without the retired operators."""
    q = torch.tensor([[[500.0, -500.0, 1.0, -1.0]]] * 5, dtype=torch.bfloat16)
    cache = torch.zeros(2, 3, 128, 1, 4, dtype=dtype)
    kv_cache = cache if cache_layout == "tensor" else (cache[0], cache[1])
    if cache_layout == "list":
        kv_cache = list(kv_cache)
    topk_idx = torch.tensor([[[0, -1]]] * 5, dtype=torch.int32)
    output = torch.empty_like(q)
    metadata = torch.empty(1024, dtype=torch.int32)
    gbsa_metadata_op, gbsa_attention_op = mock_gbsa_ops
    gbsa_metadata_op.return_value = metadata
    gbsa_attention_op.return_value = (torch.ones_like(q), torch.empty(0))
    int8_scales = (
        {
            "int8_k_scale": torch.tensor([2.0]),
            "int8_v_scale": torch.tensor([3.0]),
            "int8_p_scale": torch.tensor([4.0]),
        }
        if dtype == torch.int8
        else {}
    )
    quantized_q = torch.full_like(q, 7, dtype=torch.int8)
    q_scale = torch.full(q.shape[:-1], 0.25)
    with (
        patch.object(msa_m3_npu_module, "get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
        patch.dict(sys.modules, {"vllm_ascend.vllm_ascend_C": None}),
        patch.object(
            torch.ops._C_ascend,
            "is_minimax_sparse_attention_split_kv_available",
            return_value=split_kv_available,
            create=True,
        ) as is_available,
        patch.object(torch.ops._C_ascend, "npu_k2q_csr", create=True) as k2q,
        patch("torch.ops._C_ascend.npu_sparse_attention_score_prefill", create=True) as split_kv,
        patch.object(
            msa_m3_npu_module.torch_npu,
            "npu_dynamic_quant",
            return_value=(quantized_q.flatten(0, 1), q_scale.flatten()),
        ) as dynamic_quant,
    ):
        msa_m3_npu_module.minimax_m3_sparse_attn(
            q,
            kv_cache,
            topk_idx,
            torch.tensor([[0, 1], [2, 0]], dtype=torch.int32),
            torch.tensor([0, 2, 5], dtype=torch.int32),
            torch.tensor([130, 3], dtype=torch.int32),
            torch.tensor([128, 0], dtype=torch.int32),
            3,
            1,
            0.5,
            output,
            **int8_scales,
        )
    is_available.assert_not_called()
    k2q.assert_not_called()
    split_kv.assert_not_called()
    gbsa_metadata_op.assert_called_once()
    metadata_kwargs = gbsa_metadata_op.call_args.kwargs
    assert metadata_kwargs["max_seqlen_q"] == 3
    assert metadata_kwargs["softmax_precision"] == expected_precision
    assert torch.equal(metadata_kwargs["cu_seqlens_q"], torch.tensor([0, 2, 5], dtype=torch.int64))
    assert torch.equal(metadata_kwargs["seqused_kv"], torch.tensor([130, 3], dtype=torch.int32))

    gbsa_attention_op.assert_called_once()
    args, kwargs = gbsa_attention_op.call_args
    assert args[0].dtype == dtype
    assert args[1].dtype == dtype
    assert args[2].dtype == dtype
    assert torch.equal(args[3], topk_idx)
    torch.testing.assert_close(args[4], torch.ones(5, 1, dtype=torch.int32))
    assert kwargs["metadata"] is metadata
    assert kwargs["softmax_precision"] == metadata_kwargs["softmax_precision"]
    if dtype == torch.float8_e4m3fn:
        torch.testing.assert_close(args[0].float(), q.float().clamp(-448, 448))
        assert kwargs["attention_out_dtype"] == torch.bfloat16
        assert kwargs["quant_mode"] == 5
    elif dtype == torch.int8:
        dynamic_quant.assert_called_once()
        torch.testing.assert_close(args[0], quantized_q)
        torch.testing.assert_close(kwargs["q_dequant_scale"], q_scale)
        assert kwargs["k_dequant_scale"] is int8_scales["int8_k_scale"]
        assert kwargs["v_dequant_scale"] is int8_scales["int8_v_scale"]
        assert kwargs["p_quant_scale"] is int8_scales["int8_p_scale"]
        assert kwargs["attention_out_dtype"] == torch.bfloat16
        assert kwargs["quant_mode"] == 7
    else:
        assert args[0] is q
        assert kwargs["quant_mode"] == 0
        assert "attention_out_dtype" not in kwargs
    if dtype != torch.int8:
        dynamic_quant.assert_not_called()
        assert not {"q_dequant_scale", "k_dequant_scale", "v_dequant_scale"} & kwargs.keys()
    torch.testing.assert_close(output, torch.ones_like(q))


def test_sparse_attn_prefill_rejects_mismatched_fp8_cache() -> None:
    q = torch.zeros(1, 1, 4, dtype=torch.bfloat16)
    kv_cache = (
        torch.zeros(1, 128, 1, 4, dtype=torch.float8_e4m3fn),
        torch.zeros(1, 128, 1, 4, dtype=torch.bfloat16),
    )
    with pytest.raises(TypeError, match="FP8 sparse attention"):
        msa_m3_npu_module._minimax_m3_sparse_attn_gbsa(
            q,
            kv_cache,
            torch.zeros(1, 1, 1, dtype=torch.int32),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            1,
            0.5,
            torch.empty_like(q),
            128,
        )


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5, AscendDeviceType.A2])
@pytest.mark.parametrize(
    "union_available,load_error", [(True, None), (False, None), (True, OSError), (True, RuntimeError)]
)
@pytest.mark.parametrize("split_kv_available", [True, False])
def test_sparse_model_prefill_dispatches_by_operator_availability(
    monkeypatch,
    mock_union_ops,
    device_type: AscendDeviceType,
    union_available: bool,
    load_error: type[Exception] | None,
    split_kv_available: bool,
) -> None:
    profile = get_hardware_profile(device_type)
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: profile)
    if not union_available:
        monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
        monkeypatch.setitem(sys.modules, "cann_ops_nn.ops.index.union_sparse_gen.union_sparse_gen", None)
    if load_error is not None:
        mock_union_ops[3][1].load.side_effect = load_error("Union extension failed to load")
    mock_is_available = MagicMock(return_value=split_kv_available)
    monkeypatch.setattr(
        torch.ops._C_ascend, "is_minimax_sparse_attention_split_kv_available", mock_is_available, raising=False
    )
    mock_union, mock_gbsa = MagicMock(), MagicMock()
    mock_k2q, mock_split_kv = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.ops._C_ascend, "npu_k2q_csr", mock_k2q, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_attention_score_prefill", mock_split_kv, raising=False)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_sparse_attn_union", mock_union)
    monkeypatch.setattr(msa_m3_npu_module, "_minimax_m3_sparse_attn_gbsa", mock_gbsa)
    impl = AscendMiniMaxM3SparseImpl(16, 128, 0.5, 1, "auto", topk_blocks=16, sparse_block_size=128)
    builder = _make_sparse_builder(torch.device("cpu"), impl=impl)
    common = _create_common_attn_metadata(BatchSpec(seq_lens=[257, 513], query_lens=[9, 17]), 128, torch.device("cpu"))
    md = builder.build(0, common)
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"attn": md}))
    q = torch.zeros((26, 16 * 128), dtype=torch.bfloat16)
    output = torch.empty_like(q)
    kv = (torch.zeros((8, 128, 1, 128), dtype=q.dtype), torch.zeros((8, 128, 1, 128), dtype=q.dtype))
    selections = (None, torch.zeros((1, 26, 16), dtype=torch.int32), None)
    metadata_op = mock_union_ops[1]
    metadata_calls_before_forward = metadata_op.call_count
    assert impl.forward(SimpleNamespace(layer_name="attn"), q, kv, selections, output) is output

    expect_union = union_available and load_error is None
    assert metadata_op.call_count == metadata_calls_before_forward
    assert sum(call.kwargs.get("mask_mode") == 3 for call in metadata_op.call_args_list) == int(expect_union)
    assert mock_union.call_count == int(expect_union)
    mock_is_available.assert_not_called()
    mock_k2q.assert_not_called()
    mock_split_kv.assert_not_called()
    assert md.prefill.max_kv_blocks == 5
    if expect_union:
        mock_gbsa.assert_not_called()
        assert mock_union.call_args.args[7] == 5
    else:
        mock_gbsa.assert_called_once()
        assert mock_gbsa.call_args.kwargs == {"max_query_len": 17}


# Original suite cross-multiplied tp_size (3) x query_len (6) x num_prefills
# (2) x idle_dp (2) x device_type (2) into 144 identical-body cases; each axis
# now gets its own sweep over a fixed baseline.
_INDEX_DECODE_BASELINE = dict(tp_size=4, query_len=2, num_prefills=0, idle_dp=False, device_type=AscendDeviceType.A2)


def _run_index_decode_full_cache(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    query_len: int,
    num_prefills: int,
    idle_dp: bool,
    device_type: AscendDeviceType,
) -> None:
    # Exercise metadata and forward together: an unguarded metadata, dummy,
    # or forward TP branch must fail even when the other branches are correct.
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", True)
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_PREFILL", True)
    group = SimpleNamespace(world_size=tp_size, rank_in_group=0, all_gather=MagicMock())
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    device = torch.device("cpu")
    common = _create_common_attn_metadata(
        BatchSpec(
            seq_lens=[16384 + query_len] * 2 + [128] * num_prefills,
            query_lens=[query_len] * 2 + [128] * num_prefills,
        ),
        block_size=128,
        device=device,
    )
    monkeypatch.setattr(
        msa_m3_module,
        "split_decodes_and_prefills",
        lambda *a, **kw: (2, num_prefills, 2 * query_len, 128 * num_prefills),
    )
    builder = _make_indexer_builder(device, tp_size=tp_size)
    forbidden = MagicMock(side_effect=AssertionError("AscendC decode must use the full cache"))
    metadata = builder.build(0, common)
    assert metadata.decode is not None
    assert metadata.decode.block_table.shape == (2, 129)

    impl = object.__new__(AscendMiniMaxM3IndexerImpl)
    torch.nn.Module.__init__(impl)
    impl.num_index_heads = 1
    impl.index_head_dim = 4
    impl.block_size = 128
    impl.topk_blocks = 2
    impl.init_blocks = 1
    impl.local_blocks = 1
    impl.index_cache = cast(
        AscendMiniMaxM3IndexerCache, SimpleNamespace(prefix="index", kv_cache=torch.zeros(258, 128, 4))
    )
    context = _make_mrv2_padding_context() if idle_dp else SimpleNamespace(additional_kwargs={})
    context.attn_metadata = {"index": metadata}
    monkeypatch.setattr(msa_m3_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_index_decode", forbidden, raising=False)
    expected = torch.zeros(1, 2 * query_len, 2, dtype=torch.int32)
    expected_select_num_idx = torch.full((1, 2 * query_len), 2, dtype=torch.int32)
    decode_op = MagicMock(return_value=(expected, expected_select_num_idx))
    prefill_op = MagicMock(return_value=torch.zeros(1, 128, 2, dtype=torch.int32))
    monkeypatch.setattr(msa_m3_module, "minimax_m3_index_decode_ascendc", decode_op)
    monkeypatch.setattr(msa_m3_module, "minimax_m3_index_prefill_ascendc", prefill_op)
    for _ in range(2):
        actual, prefill, select_num_idx = impl.forward(torch.zeros(common.num_actual_tokens, 4))
        assert actual is expected
        assert prefill is (prefill_op.return_value if num_prefills else None)
        assert select_num_idx is expected_select_num_idx
    assert decode_op.call_count == 2
    assert decode_op.call_args.args[0].shape == (2 * query_len, 1, 4)
    assert decode_op.call_args.args[1] is impl.index_cache.kv_cache
    assert decode_op.call_args.args[2] is metadata.decode.block_table
    assert torch.equal(decode_op.call_args.args[6], torch.tensor([128, 128], dtype=torch.int32))
    assert all(call.args[6] is metadata.decode.start_loc for call in decode_op.call_args_list)
    assert decode_op.call_args.kwargs["decode_query_len"] == query_len
    assert prefill_op.call_count == 2 * num_prefills
    forbidden.assert_not_called()
    group.all_gather.assert_not_called()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
@pytest.mark.parametrize("idle_dp", [False, True])
@pytest.mark.parametrize("num_prefills", [0, 1])
def test_index_decode_prefill_idle_and_device_matrix(monkeypatch, num_prefills, idle_dp, device_type):
    _run_index_decode_full_cache(
        monkeypatch, tp_size=4, query_len=2, num_prefills=num_prefills, idle_dp=idle_dp, device_type=device_type
    )


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
def test_index_decode_query_len_sweep(monkeypatch, query_len):
    _run_index_decode_full_cache(
        monkeypatch, tp_size=4, query_len=query_len, num_prefills=0, idle_dp=False, device_type=AscendDeviceType.A2
    )


@pytest.mark.parametrize("tp_size", [1, 4, 8])
def test_index_decode_tp_size_sweep(monkeypatch, tp_size):
    _run_index_decode_full_cache(
        monkeypatch, tp_size=tp_size, query_len=2, num_prefills=1, idle_dp=True, device_type=AscendDeviceType.A3
    )


# Original suite cross-multiplied query_len (6) x mode (3) x device/dtype (3)
# into 54 identical-body cases; orthogonal sweeps below.
_SCHEDULE_BASELINE = dict(query_len=2, mode="mixed", device_type=AscendDeviceType.A3, kv_cache_dtype=torch.bfloat16)


def _run_sparse_schedule_ignores_prefill(query_len, mode, device_type, kv_cache_dtype, mock_gbsa_ops, monkeypatch):
    metadata_op, _ = mock_gbsa_ops
    monkeypatch.setattr(msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    mixed = mode == "mixed"
    monkeypatch.setattr(
        msa_m3_module, "split_decodes_and_prefills", lambda *a, **k: (2, int(mixed), 2 * query_len, 8 if mixed else 0)
    )
    common = _create_common_attn_metadata(
        BatchSpec([128, 257] + ([512] if mixed else []), [query_len, query_len] + ([8] if mixed else [])),
        128,
        torch.device("cpu"),
    )
    common.graph_pad_size = -1
    common.num_input_tokens = 64
    builder = _make_sparse_builder(torch.device("cpu"), kv_cache_dtype)
    md = builder.build(0, common)
    assert md.num_prefills == int(mixed)
    assert md.num_decodes == 2
    assert md.decode.seq_lens.numel() == 2
    assert metadata_op.call_args.args[0].shape == (2, 2 * query_len, 16)
    assert metadata_op.call_args.kwargs["cu_seqlens_q"].shape == (3,)
    expected = _decode_gbsa_block_counts(common.seq_lens[:2], query_len, 2, 16, common.block_table_tensor.shape[-1])
    torch.testing.assert_close(metadata_op.call_args.args[1], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device_type,kv_cache_dtype",
    [
        (AscendDeviceType.A3, torch.bfloat16),
        (AscendDeviceType.A5, torch.bfloat16),
        (AscendDeviceType.A5, torch.float8_e4m3fn),
    ],
)
def test_sparse_schedule_device_and_dtype_sweep(device_type, kv_cache_dtype, mock_gbsa_ops, monkeypatch):
    _run_sparse_schedule_ignores_prefill(2, "mixed", device_type, kv_cache_dtype, mock_gbsa_ops, monkeypatch)


@pytest.mark.parametrize("mode", ["mixed", "piecewise", "eager"])
def test_sparse_schedule_mode_sweep(mode, mock_gbsa_ops, monkeypatch):
    _run_sparse_schedule_ignores_prefill(2, mode, AscendDeviceType.A3, torch.bfloat16, mock_gbsa_ops, monkeypatch)


@pytest.mark.parametrize("query_len", [1, 2, 3, 4, 7, 8])
def test_sparse_schedule_query_len_sweep(query_len, mock_gbsa_ops, monkeypatch):
    _run_sparse_schedule_ignores_prefill(
        query_len, "piecewise", AscendDeviceType.A3, torch.bfloat16, mock_gbsa_ops, monkeypatch
    )


def test_sparse_decode_presorted_indices_bypass_normalization(mock_gbsa_ops, monkeypatch) -> None:
    _, attention_op = mock_gbsa_ops
    indices = torch.tensor([[[0, 1, -1]] * 4] * 2, dtype=torch.int32)
    counts = torch.full((2, 4), 2, dtype=torch.int32)
    q = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    attention_op.return_value = (torch.empty_like(q), torch.empty(0))
    kv = torch.zeros((2, 2, 128, 2, 128), dtype=torch.bfloat16)
    normalize = MagicMock(side_effect=AssertionError("Sorted producer output must not be sorted twice"))
    monkeypatch.setattr(msa_m3_npu_module, "_sort_valid_gbsa_prefix", normalize)
    minimax_m3_sparse_attn_decode_npu(
        q,
        kv,
        indices,
        torch.zeros((4, 2), dtype=torch.int32),
        torch.full((4,), 256, dtype=torch.int32),
        2,
        0.1,
        torch.empty_like(q),
        1,
        select_num_idx=counts,
        indices_are_sorted=True,
    )
    normalize.assert_not_called()
    assert attention_op.call_args.args[3] is indices


@pytest.mark.parametrize(
    "use_ascendc,triton_sorts",
    [(True, False), (True, True), (False, True), (False, False)],
    ids=["cann-a3", "cann-a5", "triton-a5", "triton-legacy-a3"],
)
def test_sparse_impl_normalizes_only_legacy_producer_output(
    use_ascendc: bool, triton_sorts: bool, mock_gbsa_ops, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, attention_op = mock_gbsa_ops
    monkeypatch.setattr(msa_m3_module, "_USE_ASCENDC_INDEX_SCORE_DECODE", use_ascendc)
    monkeypatch.setattr(msa_m3_module, "_TRITON_DECODE_SUPPORTS_SORTED_INDICES", triton_sorts)
    producer_sorts = use_ascendc or triton_sorts
    indices = torch.tensor([[[0, 1, -1] if producer_sorts else [1, 0, -1]]] * 2, dtype=torch.int32)
    counts = torch.full((2, 1), 2, dtype=torch.int32) if producer_sorts else None
    query = torch.zeros((1, 2 * 128), dtype=torch.bfloat16)
    attention_op.return_value = (torch.zeros((1, 2, 128), dtype=query.dtype), torch.empty(0))
    decode = AscendMiniMaxM3SparseDecodeMetadata(
        seq_lens=torch.tensor([256], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        max_seq_len=256,
        decode_query_len=1,
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int64),
    )
    metadata = AscendMiniMaxM3SparseMetadata(
        seq_lens=decode.seq_lens,
        max_seq_len=decode.max_seq_len,
        slot_mapping=torch.zeros(1, dtype=torch.int64),
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    monkeypatch.setattr(
        msa_m3_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"layer.attn": metadata})
    )
    normalize = MagicMock(wraps=msa_m3_npu_module._sort_valid_gbsa_prefix)
    monkeypatch.setattr(msa_m3_npu_module, "_sort_valid_gbsa_prefix", normalize)
    impl = AscendMiniMaxM3SparseImpl(2, 128, 0.5, 2, topk_blocks=3, sparse_block_size=128)
    output = torch.empty_like(query)
    result = impl.forward(
        SimpleNamespace(layer_name="layer.attn"),
        query,
        torch.zeros((2, 2, 128, 2, 128), dtype=query.dtype),
        (indices, None, counts),
        output,
    )
    assert result is output
    if producer_sorts:
        normalize.assert_not_called()
    else:
        normalize.assert_called_once()
        assert normalize.call_args.args[0] is indices
        torch.testing.assert_close(normalize.call_args.args[1], torch.full((2, 1), 2, dtype=torch.int32))
    torch.testing.assert_close(
        attention_op.call_args.args[3], torch.tensor([[[0, 1, -1]]] * 2, dtype=torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize("spec_tokens", [0, 2, 7, 8, 15])
def test_gbsa_schedule_lengths_follow_speculative_config(spec_tokens, mock_gbsa_ops, monkeypatch):
    monkeypatch.setattr(
        msa_m3_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(
        msa_m3_npu_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    config = _make_vllm_config(max_num_batched_tokens=1024)
    config.speculative_config = (
        SimpleNamespace(num_speculative_tokens=spec_tokens, max_num_new_slots_for_drafting=0, parallel_drafting=False)
        if spec_tokens
        else None
    )
    spec = AttentionSpec(block_size=128, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    builder = AscendMiniMaxM3SparseMetadataBuilder(spec, ["layer0.attn"], config, torch.device("cpu"))
    widths = range(1, spec_tokens + 2)
    assert list(builder.decode_gbsa_query_lengths) == list(widths)
    assert set(builder.decode_cu_seqlens_q_buffers) == set(widths)
    assert len(builder.decode_gbsa_metadata_buffers) == len(widths)
    # Query prefixes cover at most the configured token budget, rounded by
    # fewer than q_len tokens. They do not allocate max_tokens for every q_len.
    for width, prefix in builder.decode_cu_seqlens_q_buffers.items():
        assert prefix.numel() == (1024 + width - 1) // width + 1
        assert prefix.is_contiguous() and prefix.dtype == torch.int64
        torch.testing.assert_close(prefix[:3], torch.arange(3, dtype=torch.int64) * width, rtol=0, atol=0)
    schedule_addresses = {key: value.data_ptr() for key, value in builder.decode_gbsa_metadata_buffers.items()}
    prefix_addresses = {key: value.data_ptr() for key, value in builder.decode_cu_seqlens_q_buffers.items()}
    metadata_op, attention_op = mock_gbsa_ops
    for width in [spec_tokens + 1, 1, spec_tokens + 1]:
        common = _create_common_attn_metadata(BatchSpec([257, 513], [width, width]), 128, torch.device("cpu"))
        monkeypatch.setattr(
            msa_m3_module, "split_decodes_and_prefills", lambda *a, width=width, **k: (2, 0, 2 * width, 0)
        )
        md = builder.build(0, common)
        assert md.decode is not None and md.decode.gbsa_metadata_prepared
        assert md.decode.gbsa_metadata_cache is not None
        query = torch.zeros((2 * width, 4, 128), dtype=torch.bfloat16)
        attention_op.return_value = (query, torch.empty(0))
        for _ in range(3):
            minimax_m3_sparse_attn_decode_npu(
                query,
                torch.zeros((2, 6, 128, 2, 128), dtype=torch.bfloat16),
                torch.zeros((2, 2 * width, 16), dtype=torch.int32),
                common.block_table_tensor,
                common.seq_lens,
                2,
                0.5,
                torch.empty_like(query),
                width,
                select_num_idx=torch.ones((2, 2 * width), dtype=torch.int32),
                cu_seqlens_q=md.decode.cu_seqlens_q,
                gbsa_metadata_cache=md.decode.gbsa_metadata_cache,
                indices_are_sorted=True,
            )
    assert metadata_op.call_count == 3
    assert attention_op.call_count == 9
    assert schedule_addresses == {key: value.data_ptr() for key, value in builder.decode_gbsa_metadata_buffers.items()}
    assert prefix_addresses == {key: value.data_ptr() for key, value in builder.decode_cu_seqlens_q_buffers.items()}


def test_gbsa_reuse_rejects_nonuniform_shape_contract(mock_gbsa_ops):
    metadata_op, attention_op = mock_gbsa_ops
    q = torch.zeros((7, 2, 128), dtype=torch.bfloat16)
    attention_op.return_value = (q, torch.empty(0))
    cache: dict = {}
    for _ in range(2):
        msa_m3_npu_module._run_generic_block_sparse_attention(
            q,
            torch.zeros((4, 128, 1, 128), dtype=torch.bfloat16),
            torch.zeros((4, 128, 1, 128), dtype=torch.bfloat16),
            torch.zeros((1, 7, 2), dtype=torch.int32),
            torch.zeros((2, 4), dtype=torch.int32),
            torch.ones((1, 7), dtype=torch.int32),
            torch.tensor([0, 3, 7], dtype=torch.int64),
            torch.tensor([257, 513], dtype=torch.int32),
            num_kv_heads=1,
            sm_scale=0.5,
            block_size=128,
            max_query_len=4,
            gbsa_metadata_cache=cache,
        )
    assert not cache and metadata_op.call_count == 2


def test_index_cache_helpers_unpack_lists_and_reject_bare_int8_tensor() -> None:
    """List-typed index caches unpack like tuples; bare int8 tensors cannot
    yield a scale and must fail loudly instead of slicing a cache block.

    Guards both v2 call sites, which read the scale via _index_key_scale.
    """
    cache = torch.zeros(4, 128, 64, dtype=torch.int8)
    scale = torch.ones(4, 128, 1, dtype=torch.float32)
    for pair in ((cache, scale), [cache, scale]):
        out = _as_ascendc_index_kv_cache(pair)
        assert out.shape == (4, 128, 1, 64)
        assert _index_key_scale(pair) is scale
    # A bare tensor passes the BBND reshape but has no scale companion.
    assert _as_ascendc_index_kv_cache(cache).shape == (4, 128, 1, 64)
    with pytest.raises(ValueError, match="bare tensor"):
        _index_key_scale(cache)


def test_sparse_backend_preserves_hnd_transfer_views_for_mooncake() -> None:
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import clear_layer_kv_caches

    from vllm_ascend.attention.kv_cache_binding import bind_ascend_kv_caches, resolve_connector_kv_caches
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker

    spec = AttentionSpec(block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    page = torch.zeros((2, 4, 128, 64), dtype=torch.bfloat16)
    layer = MiniMaxM3SparseAttention.__new__(MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(layer)
    layer.attn_backend = AscendMiniMaxM3SparseBackend
    layer.layer_name = "layer.0"
    layer.kv_cache = page
    cfg = SimpleNamespace(
        num_blocks=2,
        kv_cache_layout=KVCacheLayout.LBHNC,
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"], kv_cache_specs={"layer.0": spec})],
    )
    raw = {"layer.0": page}
    context = {"layer.0": layer}
    bind_ascend_kv_caches(context, cfg)
    transfer = resolve_connector_kv_caches(raw, context)["layer.0"]

    # Compute view is transposed BNHD; transfer view preserves physical HND (zero copy).
    assert tuple(layer.kv_cache[0].shape) == (2, 128, 2, 64)
    assert tuple(transfer[0].shape) == (2, 2, 128, 64)
    assert transfer[0].data_ptr() == layer.kv_cache[0].data_ptr()
    assert transfer[0].is_contiguous()
    assert transfer is layer._ascend_transfer_kv_cache

    for plane in transfer:
        assert MooncakeBaseConnectorWorker._get_transfer_block_shape(spec, plane, "LBHNC", tp_size=1) == (2, 128, 64)
    clear_layer_kv_caches([layer])
    assert layer._ascend_transfer_kv_cache is None
    assert resolve_connector_kv_caches(raw, context)["layer.0"] is page

    # Rebind a new token-major allocation without reusing the old HND planes.
    cfg.kv_cache_layout = KVCacheLayout.LBNHC
    replacement = torch.empty_like(page)
    layer.kv_cache = replacement
    bind_ascend_kv_caches(context, cfg)
    rebound = resolve_connector_kv_caches({"layer.0": replacement}, context)["layer.0"]
    assert rebound is layer.kv_cache
    assert rebound[0].data_ptr() == replacement.data_ptr()


def test_compact_a8c4_accepts_single_head_transposed_hnd_view() -> None:
    from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import compact_a8c4_cache_views

    # Simulate single-head HND [2, 1, 128, 80] transposed to BNHD [2, 128, 1, 80].
    k_hnd = torch.zeros((2, 1, 128, 80), dtype=torch.float8_e4m3fn)
    v_hnd = torch.zeros((2, 1, 128, 80), dtype=torch.float8_e4m3fn)
    k_nhd = k_hnd.transpose(1, 2)
    v_nhd = v_hnd.transpose(1, 2)
    assert k_nhd.stride() == (10240, 80, 10240, 1)

    views = compact_a8c4_cache_views((k_nhd, v_nhd))
    assert len(views) == 2
    assert tuple(views[0][0].shape) == (2, 128, 1, 64)
    assert tuple(views[0][1].shape) == (2, 128, 1, 8)


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
def test_fp8_wire_connector_resolves_raw_4d_pages_before_prepare(layout, monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.attention.kv_cache_binding import bind_ascend_kv_caches
    from vllm_ascend.models.minimax_m3 import fp8_wire, fp8_wire_connector

    spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn)
    page = torch.zeros((2, 1, 128, 256), dtype=spec.dtype)
    capacity = 4
    storage = torch.empty(fp8_wire.wire_shape(capacity), dtype=torch.uint8)
    buffer = MagicMock(shape=storage.shape, dtype=storage.dtype)
    buffer.device.type = "npu"
    buffer.device.__ne__.return_value = False  # Simulate the wire pool and CPU pages sharing a device.
    buffer.__getitem__.side_effect = storage.__getitem__
    layer: SimpleNamespace = SimpleNamespace(
        layer_name="layer.0",
        kv_cache=page,
        c4_wire=buffer,
        get_attn_backend=lambda: AscendMiniMaxM3SparseBackend,
        bind_kv_cache=lambda views: setattr(layer, "kv_cache", views),
    )
    cfg = SimpleNamespace(
        num_blocks=2,
        kv_cache_layout=layout,
        kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"], kv_cache_specs={"layer.0": spec})],
    )
    raw = {"layer.0": page}
    context = {"layer.0": layer}
    bind_ascend_kv_caches(context, cfg)
    captured = {}
    metadata = SimpleNamespace(
        layer_names=["layer.0"],
        group_indices=[0],
        block_size_scales=[[0, 0]],
        block_lens=[[fp8_wire.WIRE_PAGE_BYTES] * 2],
        block_strides=[[fp8_wire.WIRE_PAGE_BYTES] * 2],
    )
    monkeypatch.setattr(
        fp8_wire_connector.MooncakePullConnector,
        "register_kv_caches",
        lambda _self, kv_caches: captured.update(kv_caches),
    )
    monkeypatch.setattr(fp8_wire_connector.MooncakePullConnector, "get_handshake_metadata", lambda _self: metadata)

    conn = object.__new__(fp8_wire_connector.MooncakeConnectorV2)
    conn.capacity = capacity
    conn.connector_worker = SimpleNamespace(
        block_size=128,
        kv_cache_config=cfg,
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context)),
    )
    with patch.object(torch.npu, "Stream"):
        conn.register_kv_caches(raw)
    assert raw["layer.0"] is page
    assert layer.kv_cache[0].data_ptr() == page.data_ptr()
    assert [t.data_ptr() for t in captured["layer.0"]] == [storage[0].data_ptr(), storage[1].data_ptr()]
    assert metadata.group_indices == [1]
    assert metadata.block_size_scales == [[1, 1]]
