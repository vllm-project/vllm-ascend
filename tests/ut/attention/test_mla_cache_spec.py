# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache owners publish the formats used by their execution implementations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVQuantMode, MLAAttentionSpec, SparseCacheRole

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.core.kv_cache_compat import LegacyMLAAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.utils import vllm_version_is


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


def _get_owner_spec(monkeypatch, layer):
    source = LegacyMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=layer.kv_lora_rank + layer.qk_rope_head_dim,
        dtype=torch.bfloat16,
    )
    _mock_parent_cache_spec(monkeypatch, source)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_moe_dsa")),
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
    impl.use_flashmla = False
    impl.head_size = 576
    impl.dtype = torch.int8
    layer = _make_owner(impl, AscendMLABackend)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.head_size == 576
    assert spec.dtype == (torch.int8 if quantized else torch.bfloat16)
    assert spec.rope_dtype == (torch.bfloat16 if quantized else None)
    assert spec.page_size_bytes == 128 * (640 if quantized else 1152)
    if quantized:
        assert spec.cache_dtype_str is None
    customized = AscendMLABackend.customize_spec(spec)
    assert customized.state_content_bytes == (640 if quantized else None)
    assert customized.page_size_bytes == 128 * (640 if quantized else 1152)


def test_quant_flashmla_spec_uses_576_fp8_bytes_after_customize_spec(monkeypatch):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.fa_quant_layer = True
    impl.use_flashmla = True
    impl.use_quant_flashmla = True
    impl.head_size = 576
    impl.dtype = torch.float8_e4m3fn
    layer = _make_owner(impl, AscendMLABackend)
    spec = _get_owner_spec(monkeypatch, layer)
    assert spec.head_size == 576
    assert spec.dtype == torch.float8_e4m3fn
    assert spec.mla_cache_layout == "token_interleaved"
    assert spec.rope_dtype is None
    assert spec.state_content_bytes is None
    assert spec.page_size_bytes == 128 * 576
    customized = AscendMLABackend.customize_spec(spec)
    assert customized.state_content_bytes is None
    assert customized.page_size_bytes == 128 * 576
    shapes, dtypes = AscendMLABackend.get_runtime_shapes_and_dtypes(customized, num_blocks=2)
    assert shapes == ((2, 1, 128, 576),)
    assert dtypes == (torch.float8_e4m3fn,)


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


@pytest.mark.parametrize("use_c8", [False, True])
@pytest.mark.parametrize("is_leader", [False, True])
def test_mla_owner_and_backend_customize_hisparse_source_spec(monkeypatch, use_c8, is_leader):
    from vllm.v1.worker.utils import customize_attention_spec

    from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

    source = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.SPARSE,
    )
    _mock_parent_cache_spec(monkeypatch, source)
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.enable_sparse_sfa_c8 = use_c8
    impl.c8_cache_dtype = torch.int8
    layer = _make_owner(impl, AscendSFABackend)
    layer.hisparse_cache = SimpleNamespace(runtime=SimpleNamespace(is_group_leader=is_leader))
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace()),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v3")),
    )

    owner_spec = layer.get_kv_cache_spec(config)
    assert type(owner_spec) is MLAAttentionSpec
    assert owner_spec.is_index_group_leader is is_leader
    assert owner_spec.block_stride_alignment is None
    assert owner_spec.head_size == (C8_ROW_BYTES if use_c8 else 576)
    assert owner_spec.dtype == (torch.int8 if use_c8 else torch.bfloat16)

    if vllm_version_is("0.34.0"):
        customized = customize_attention_spec(AscendSFABackend, owner_spec)
    else:
        customized = customize_attention_spec(AscendSFABackend, owner_spec, "layer_0")
    assert type(customized) is MLAAttentionSpec
    assert customized.block_stride_alignment == (MultipleOf(PA_BLOCK_ALIGNMENT) if use_c8 else 1)

    if use_c8:
        from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs, customize_hisparse_source_spec

        unaligned = customize_hisparse_source_spec(replace(owner_spec, block_size=8))
        assert unaligned.block_stride_alignment == 1
        realigned = align_hisparse_indexer_specs(
            {"main": replace(unaligned, block_size=128)},
            packed_row_bytes=C8_ROW_BYTES,
        )["main"]
        assert realigned.block_stride_alignment == MultipleOf(PA_BLOCK_ALIGNMENT)

    # Non-HiSparse MLA layers (hisparse_cache=None) keep AscendMLAAttentionSpec even when hisparse_config is set.
    dense_impl = AscendMLAImpl.__new__(AscendMLAImpl)
    dense_impl.fa_quant_layer = False
    dense_layer = _make_owner(dense_impl, AscendMLABackend)
    dense_layer.hisparse_cache = None
    assert isinstance(dense_layer.get_kv_cache_spec(config), AscendMLAAttentionSpec)


def test_mla_cache_layout_and_rope_dtype_in_spec_and_runtime_shapes():
    comp_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.int8,
        rope_dtype=torch.bfloat16,
        mla_cache_layout="component_major",
    )
    assert comp_spec.real_page_size_bytes == 128 * (512 * 1 + 64 * 2)
    shapes, dtypes = AscendMLABackend.get_runtime_shapes_and_dtypes(comp_spec, num_blocks=2, kernel_block_size=64)
    assert shapes == ((4, 1, 64, 512), (4, 1, 64, 64))
    assert dtypes == (torch.int8, torch.bfloat16)

    interleaved_spec = replace(comp_spec, rope_dtype=None, mla_cache_layout="token_interleaved")
    shapes_i, dtypes_i = AscendMLABackend.get_runtime_shapes_and_dtypes(
        interleaved_spec, num_blocks=2, kernel_block_size=64
    )
    assert shapes_i == ((4, 1, 64, 576),)
    assert dtypes_i == (torch.int8,)

    with pytest.raises(AssertionError):
        AscendMLAAttentionSpec.merge([comp_spec, replace(comp_spec, rope_dtype=torch.float16)])
    with pytest.raises(AssertionError):
        AscendMLAAttentionSpec.merge([comp_spec, interleaved_spec])
