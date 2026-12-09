# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache owners publish the formats used by their execution implementations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, KVQuantMode, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import (
    AscendFlashMLABackend,
    AscendFlashMLAImpl,
    AscendMLAAttention,
    AscendMLABackend,
    AscendMLAImpl,
)
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, LegacyMLAAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.attn_utils import create_kv_cache_runtime_views


def _mock_parent_cache_spec(monkeypatch, source):
    if vllm_version_is("0.34.0"):
        monkeypatch.setattr(MLAAttention, "get_kv_cache_spec", lambda *_: source)
    else:
        config = make_layer_cache_configs({"layer": source})["layer"]
        monkeypatch.setattr(MLAAttention, "get_kv_cache_config", lambda *_: config)


@pytest.mark.parametrize(
    "model_type,num_head_slots,query_heads",
    [
        ("glm_moe_dsa", None, 12),
        ("glm_moe_dsa", 2, 12),
        ("glm4_moe_lite", None, 12),
        ("glm5_next", None, 12),
        ("glm5_next_text", None, 12),
        ("kimi_linear", None, 1),
        ("deepseek_v3", None, 12),
    ],
)
def test_mla_owner_preserves_upstream_spec_metadata(monkeypatch, model_type, num_head_slots, query_heads):
    source = LegacyMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        num_head_slots=num_head_slots,
        head_size=576,
        dtype=torch.bfloat16,
        kv_quant_mode=KVQuantMode.NONE,
        page_size_padded=128 * 1152 + 256,
        tokens_per_state=2,
        topk_buffer_width=2048,
        is_draft=True,
        dcp_sharded=True,
        state_content_bytes=1152,
        block_stride_alignment=256,
        non_causal_multi_token_decode=True,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    _mock_parent_cache_spec(monkeypatch, source)
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.attn_backend = AscendMLABackend
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    layer.num_heads = 12
    layer.model_version = None
    layer.non_causal_multi_token_decode = True
    layer.indexes_kv_by_block_stride = True
    layer.impl = AscendMLAImpl.__new__(AscendMLAImpl)
    layer.impl.fa_quant_layer = False
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
    )
    actual = layer.get_kv_cache_spec(config)
    assert isinstance(actual, AscendMLAAttentionSpec)
    assert actual.num_heads == source.num_heads == (num_head_slots or 1)
    assert actual.num_query_heads == query_heads
    assert actual.kv_lora_rank == 512
    assert actual.qk_rope_head_dim == 64
    assert actual.mla_cache_layout == "component_major"
    assert layer.num_heads == 12
    for field in (
        "kv_quant_mode",
        "page_size_padded",
        "tokens_per_state",
        "topk_buffer_width",
        "head_size",
        "dtype",
        "is_draft",
        "dcp_sharded",
        "state_content_bytes",
        "block_stride_alignment",
        "non_causal_multi_token_decode",
        "cache_role",
        "is_index_group_leader",
    ):
        assert getattr(actual, field) == getattr(source, field)


def _make_owner(impl, backend, rope_dim=64):
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl
    layer.non_causal_multi_token_decode = False
    layer.attn_backend = backend
    layer.num_heads = 12
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = rope_dim
    return layer


def _get_owner_spec(monkeypatch, layer, *, is_draft=False, **config_kwargs):
    source = LegacyMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=layer.kv_lora_rank + layer.qk_rope_head_dim,
        dtype=torch.bfloat16,
        is_draft=is_draft,
    )
    _mock_parent_cache_spec(monkeypatch, source)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type="glm_moe_dsa")),
        **config_kwargs,
    )
    return layer.get_kv_cache_spec(config)


@pytest.mark.parametrize(
    "format_name,width", [("bf16", 576), ("c8", 656), ("c8_nope", 528), ("tq", 386), ("tq_both", 386)]
)
@pytest.mark.parametrize("offload", [False, True])
def test_sfa_spec_uses_owner_decisions_and_backend_packing(monkeypatch, format_name, width, offload):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.enable_sparse_sfa_c8 = format_name in ("c8", "c8_nope", "tq_both")
    impl.enable_sparse_sfa_turboquant = format_name in ("tq", "tq_both")
    impl.sfa_qsfa_packed_kv_head_dim = 0 if format_name == "bf16" else width
    impl.c8_cache_dtype = torch.int8
    impl.kv_cache_dtype = "turboquant" if impl.enable_sparse_sfa_turboquant else "int8"
    impl.store_kv_cache_on_host = offload
    layer = _make_owner(impl, AscendSFABackend, rope_dim=0 if format_name == "c8_nope" else 64)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.head_size == width
    assert spec.dtype == (torch.bfloat16 if format_name == "bf16" else torch.int8)
    assert spec.store_on_host is offload
    assert spec.cache_sparse_sfa_c8 is (format_name in ("c8", "c8_nope"))
    assert spec.cache_sparse_sfa_turboquant is (format_name in ("tq", "tq_both"))
    assert spec.page_size_bytes == 128 * (1152 if format_name == "bf16" else width)


@pytest.mark.parametrize("quantized", [False, True])
def test_fa_quant_decision_stays_with_each_owner(monkeypatch, quantized):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.fa_quant_layer = quantized
    impl.head_size = 576
    impl.dtype = torch.int8
    layer = _make_owner(impl, AscendMLABackend)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.head_size == 576
    assert spec.dtype == (torch.int8 if quantized else torch.bfloat16)
    assert spec.state_content_bytes == (640 if quantized else None)
    assert spec.page_size_bytes == 128 * (640 if quantized else 1152)
    if quantized:
        assert spec.cache_dtype_str is None
    assert spec.rope_dtype == (torch.bfloat16 if quantized else None)


def test_quantized_draft_spec_uses_its_own_rope_dtype(monkeypatch):
    def unexpected_quant_query(*_args):
        raise AssertionError("Draft spec must use the layer's existing FA quantization decision")

    monkeypatch.setattr(mla_v1, "enable_fa_quant", unexpected_quant_query)
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.fa_quant_layer = True
    impl.use_flashmla = False
    impl.dtype = torch.float8_e4m3fn
    impl.head_size = 576
    layer = _make_owner(impl, AscendMLABackend)
    spec = _get_owner_spec(
        monkeypatch,
        layer,
        is_draft=True,
        speculative_config=SimpleNamespace(method="dspark", draft_model_config=SimpleNamespace(dtype=torch.float16)),
        quant_config=SimpleNamespace(enable_fa_quant=False, get_kv_quant_dtype=unexpected_quant_query),
    )

    assert spec.dtype == torch.float8_e4m3fn
    assert spec.rope_dtype == torch.float16
    assert spec.head_size == 576
    assert spec.state_content_bytes == 640
    assert spec.page_size_bytes == 128 * 640


def test_quant_flashmla_keeps_one_storage_dtype(monkeypatch):
    impl = AscendFlashMLAImpl.__new__(AscendFlashMLAImpl)
    impl.fa_quant_layer = True
    impl.head_size = 576
    impl.dtype = torch.float8_e4m3fn
    layer = _make_owner(impl, AscendFlashMLABackend)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.rope_dtype is None
    shapes, dtypes = AscendFlashMLABackend.get_runtime_shapes_and_dtypes(spec, 2)
    assert shapes == ((2, 1, 128, 576),)
    assert dtypes == (torch.float8_e4m3fn,)
    assert spec.page_size_bytes == 128 * 576

    name = "layer.mla"
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(size=raw.nbytes, layers=[name], layer_stride=raw.nbytes, block_stride=spec.page_size_bytes)
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    group = AttentionGroup(AscendFlashMLABackend, [name], spec, 0)
    cache = create_kv_cache_runtime_views(config, raw, [group], [128], {})[name]
    cache_bytes = cache.view(torch.uint8)
    cache_bytes[0, -1].fill_(1)
    cache_bytes[1, 0].fill_(2)
    boundary = 128 * 576
    assert raw[: boundary - 576].count_nonzero() == 0
    assert raw[boundary - 576 : boundary].eq(1).all()
    assert raw[boundary : boundary + 576].eq(2).all()
    assert raw[boundary + 576 :].count_nonzero() == 0
    raw[boundary + 512] = 3
    assert cache_bytes[1, 0, 0, 512].item() == 3


@pytest.mark.parametrize("cache_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("kernel_blocks_per_manager", [1, 2])
@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
def test_mla_runtime_uses_rope_dtype(monkeypatch, cache_dtype, fused, kernel_blocks_per_manager, is_draft, layout):
    def unexpected_config_lookup():
        raise AssertionError("Runtime component dtypes must come from the spec")

    monkeypatch.setattr(mla_v1, "get_current_vllm_config", unexpected_config_lookup)
    backend = AscendFlashMLABackend if fused else AscendMLABackend
    widths = (576,) if fused else (512, 64)
    dtypes = (cache_dtype,) if fused else (cache_dtype, torch.float16 if is_draft else torch.bfloat16)
    row_bytes = sum(width * dtype.itemsize for width, dtype in zip(widths, dtypes, strict=True))
    spec = AscendMLAAttentionSpec(
        block_size=128 * kernel_blocks_per_manager,
        num_kv_heads=1,
        head_size=576,
        state_content_bytes=None if fused else row_bytes,
        dtype=cache_dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        mla_cache_layout="token_interleaved" if fused else "component_major",
        rope_dtype=None if fused else dtypes[1],
        is_draft=is_draft,
    )
    merged = AscendMLAAttentionSpec.merge([spec, spec])
    assert merged.rope_dtype == spec.rope_dtype
    shapes, actual_dtypes = backend.get_runtime_shapes_and_dtypes(merged, 2, kernel_block_size=128)
    assert actual_dtypes == dtypes
    assert shapes == tuple((2 * kernel_blocks_per_manager, 1, 128, width) for width in widths)
    slot_bytes = spec.page_size_bytes // kernel_blocks_per_manager
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    name = "layer.mla"
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(size=raw.nbytes, layers=[name], layer_stride=raw.nbytes, block_stride=spec.page_size_bytes)
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=merged)],
    )
    group = AttentionGroup(backend, [name], merged, 0)
    if layout == KVCacheLayout.BLNHC:
        with pytest.raises(ValueError, match="does not support KV cache layout BLNHC"):
            create_kv_cache_runtime_views(config, raw, [group], [128], {}, layout)
        return
    cache = create_kv_cache_runtime_views(config, raw, [group], [128], {}, layout)[name]
    assert isinstance(cache, torch.Tensor if fused else tuple)
    views = (cache,) if fused else cache
    assert tuple(view.shape for view in views) == tuple((2 * kernel_blocks_per_manager, 128, 1, w) for w in widths)
    assert all(view.stride(0) * view.element_size() == slot_bytes for view in views)
    assert tuple(view.dtype for view in views) == dtypes
    if not fused:
        assert views[1].data_ptr() - views[0].data_ptr() == 128 * 512
        # The last RoPE of page zero ends where the next page's NoPE starts.
        boundary = spec.page_size_bytes
        views[1][kernel_blocks_per_manager - 1, -1].view(torch.uint8).fill_(1)
        views[0][kernel_blocks_per_manager, 0].view(torch.uint8).fill_(2)
        assert raw[boundary - 128 : boundary].eq(1).all()
        assert raw[boundary : boundary + 512].eq(2).all()
        raw[boundary] = 3
        assert views[0][kernel_blocks_per_manager, 0].view(torch.uint8).flatten()[0].item() == 3
        with pytest.raises(ValueError, match="smaller than its cache components"):
            backend.get_runtime_shapes_and_dtypes(replace(spec, state_content_bytes=576), 2, kernel_block_size=128)
    with pytest.raises(AssertionError, match="same Ascend KV cache layout"):
        AscendMLAAttentionSpec.merge([spec, replace(spec, rope_dtype=torch.float32)])
    if not fused:
        floating_spec = replace(spec, dtype=torch.bfloat16, head_size=576, rope_dtype=None)
        _, floating_dtypes = backend.get_runtime_shapes_and_dtypes(floating_spec, 2, kernel_block_size=128)
        assert floating_dtypes == (torch.bfloat16, torch.bfloat16)


def test_split_fia_rejects_unaligned_fa_quant_cache_row():
    with pytest.raises(ValueError, match="aligned to the NoPE dtype"):
        AscendMLABackend.get_fa_quant_cache_row_bytes(512, 1, torch.bfloat16, torch.int8)


def test_sfa_owner_reuses_execution_width_without_customizing(monkeypatch):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    # A backend-selected padded width must survive without being recomputed
    # from the owner's logical dimensions (which would produce 656).
    impl.sfa_qsfa_packed_kv_head_dim = 672
    impl.c8_cache_dtype = torch.int8
    impl.kv_cache_dtype = "int8"

    def unexpected_customization(*_args):
        raise AssertionError("The collector owns backend customization")

    monkeypatch.setattr(AscendSFABackend, "customize_spec", unexpected_customization)
    layer = _make_owner(impl, AscendSFABackend)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.head_size == impl.sfa_qsfa_packed_kv_head_dim
    assert spec.page_size_bytes == 128 * impl.sfa_qsfa_packed_kv_head_dim


@pytest.mark.parametrize(
    "backend", [AscendMLABackend, AscendSFABackend, AscendSFAIndexerBackend, AscendFlashAttentionBackend]
)
@pytest.mark.parametrize("alignment", [None, 256])
def test_worker_customizes_spec_once_without_reading_impl(monkeypatch, backend, alignment):
    from vllm_ascend.worker.v2 import attn_utils

    source = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=386,
        dtype=torch.int8,
        cache_sparse_sfa_turboquant=True,
        block_stride_alignment=alignment,
    )

    class Owner(MLAAttention):
        def get_kv_cache_spec(self, _config):
            return source

        def get_kv_cache_config(self, _config):
            return make_layer_cache_configs({"main": source})["main"]

        @property
        def impl(self):
            raise AssertionError("Spec collection must not inspect the execution implementation")

    layer = Owner.__new__(Owner)
    torch.nn.Module.__init__(layer)
    layer.attn_backend = backend
    calls = []

    def customize(spec):
        calls.append(spec)
        return replace(spec, head_size=spec.head_size + 1)

    monkeypatch.setattr(backend, "customize_spec", customize)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: {"main": layer})
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None),
    )
    actual = attn_utils.get_kv_cache_spec(config)["main"]
    assert calls == [source]
    assert actual.head_size == source.head_size + 1
    expected_alignment = alignment if alignment is not None else MultipleOf(128)
    assert actual.block_stride_alignment == expected_alignment
