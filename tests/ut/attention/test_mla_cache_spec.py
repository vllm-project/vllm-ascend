# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache owners publish the formats used by their execution implementations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, KVQuantMode, MLAAttentionSpec, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests import kv_cache_utils as cache_storage
from tests.kv_cache_utils import allocate_cache, get_kv_cache_spec
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.kv_cache_compat import KVCacheGroupSpec, LegacyMLAAttentionSpec
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend, AscendMLAImpl
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers


def _mock_parent_cache_spec(monkeypatch, source):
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
    layer.impl.use_flashmla = False
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
    )
    actual = layer.get_kv_cache_spec(config)
    assert isinstance(actual, AscendMLAAttentionSpec)
    assert actual.num_heads == source.num_heads == (num_head_slots or 1)
    assert actual.num_query_heads == query_heads
    assert actual.kv_lora_rank == 512
    assert actual.qk_rope_head_dim == 64
    scaled = replace(actual, scale_dim=1, scale_dtype=torch.float32)
    assert scaled.state_content_size_bytes == 1152 + torch.float32.itemsize
    assert scaled.real_page_size_bytes == 64 * source.num_kv_heads * scaled.state_content_size_bytes
    assert actual.real_page_size_bytes == 64 * source.num_kv_heads * 1152
    assert actual.mla_cache_layout == "component_major"
    assert actual.contiguous_cache_components is (model_type != "kimi_linear")
    assert AscendMLABackend.uses_contiguous_cache_components(actual) is (model_type != "kimi_linear")
    if model_type == "kimi_linear":
        raw = torch.empty(3 * actual.page_size_bytes, dtype=torch.int8)
        views = actual.split(raw, kernel_block_size=64)
        # Each 128-token page splits into two kernel blocks of 32 stored states.
        assert tuple(v.shape for v in views) == ((6, 32, source.num_heads, 512), (6, 32, source.num_heads, 64))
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


def test_windowed_mla_owner_preserves_window_and_non_causal_flag(monkeypatch):
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    layer = _make_owner(AscendMLAImpl.__new__(AscendMLAImpl), AscendMLABackend)
    layer.non_causal_multi_token_decode = True
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="mistral_large4")),
    )
    source_config = SlidingWindowManager.layer_config(
        MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16),
        sliding_window=2051,
    )
    monkeypatch.setattr(MLAAttention, "get_kv_cache_config", lambda *_: source_config)

    cache_config = layer.get_kv_cache_config(config)
    assert cache_config.manager_config == source_config.manager_config
    assert isinstance(cache_config.spec, AscendMLAAttentionSpec)
    assert cache_config.spec.non_causal_multi_token_decode


def _get_owner_spec(monkeypatch, layer, *, model_type="glm_moe_dsa", is_draft=False):
    source = LegacyMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=layer.kv_lora_rank + layer.qk_rope_head_dim,
        dtype=torch.bfloat16,
        is_draft=is_draft,
    )
    _mock_parent_cache_spec(monkeypatch, source)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type=model_type)),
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
    assert spec.mla_cache_layout is None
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
    assert spec.head_size == (640 if quantized else 576)
    assert spec.dtype == (torch.int8 if quantized else torch.bfloat16)
    assert spec.page_size_bytes == 128 * (640 if quantized else 1152)
    if quantized:
        assert spec.cache_dtype_str is None
    assert spec.has_dense_component_planes
    assert spec.component_bytes == (512 if quantized else 1024, 128)
    assert spec.rope_dtype == (torch.bfloat16 if quantized else None)


@pytest.mark.parametrize("contiguous", [True, False])
def test_mla_mixed_dtype_split_preserves_page_and_plane_offsets(contiguous):
    spec = AscendMLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=640,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.int8,
        rope_dtype=torch.bfloat16,
        mla_cache_layout="component_major",
        contiguous_cache_components=contiguous,
    )
    backing = torch.full((16 + 2 * spec.page_size_bytes + 16,), -1, dtype=torch.int8)
    raw = backing[16:-16]
    latent, rope = spec.split(raw, 128)
    assert latent.shape == (4, 128, 1, 512) and latent.dtype == torch.int8
    assert rope.shape == (4, 128, 1, 64) and rope.dtype == torch.bfloat16
    assert latent.data_ptr() == raw.data_ptr()
    assert rope.data_ptr() - raw.data_ptr() == (4 if contiguous else 1) * 128 * 512
    assert latent.stride(0) == 128 * (512 if contiguous else 640)
    assert rope.stride(0) * rope.element_size() == 128 * (128 if contiguous else 640)
    latent.fill_(1)
    rope.zero_()
    assert torch.all(backing[:16] == -1) and torch.all(backing[-16:] == -1)
    assert torch.count_nonzero(raw) == latent.numel()
    separate = spec.split((torch.empty_like(latent), torch.empty(rope.nbytes, dtype=torch.int8)), 128)
    assert [(x.shape, x.dtype) for x in separate] == [(latent.shape, latent.dtype), (rope.shape, rope.dtype)]


@pytest.mark.parametrize(
    "cache_dtype,fused",
    [
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float8_e4m3fn, True),
    ],
    ids=["strided-fia", "flashmla", "dspark-quant-flashmla"],
)
@pytest.mark.parametrize("kernel_blocks_per_manager", [1, 2])
def test_kimi_mla_runtime_views_and_binding(monkeypatch, cache_dtype, fused, kernel_blocks_per_manager):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.fa_quant_layer = cache_dtype != torch.bfloat16
    impl.use_flashmla = fused
    impl.dtype = cache_dtype
    impl.head_size = 576
    layer = _make_owner(impl, AscendMLABackend)
    layer.kv_sharing_target_layer_name = None
    spec = _get_owner_spec(monkeypatch, layer, model_type="kimi_linear", is_draft=impl.fa_quant_layer)
    spec = replace(spec, block_size=128 * kernel_blocks_per_manager)
    spec = AscendMLAAttentionSpec.merge([spec, spec])
    assert not spec.contiguous_cache_components
    widths = (576,) if fused else (512, 64)
    # QuantFlashMLA exposes 576 FP8 lanes and retains the existing 640-byte reservation.
    reserved_bytes = 640 if impl.fa_quant_layer else 1152
    assert spec.head_size == (640 if impl.fa_quant_layer else 576)
    assert spec.page_size_bytes == spec.block_size * reserved_bytes

    name = "model.layers.0.attn"
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(size=raw.nbytes, layers=[name], layer_stride=raw.nbytes, block_stride=spec.page_size_bytes)
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    runtime = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(use_mla=True, hf_text_config=SimpleNamespace(model_type="kimi_linear")),
    )
    monkeypatch.setattr(cache_storage, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: {name: layer})
    monkeypatch.setattr("vllm.v1.worker.utils._allocate_kv_cache_buffer", lambda *_: raw)
    caches = allocate_cache(config, torch.device("cpu"), KVCacheLayout.LBNHC, [128])
    views = caches[name]
    assert isinstance(views, tuple)
    assert tuple(view.shape for view in views) == tuple((2 * kernel_blocks_per_manager, 128, 1, w) for w in widths)
    assert all(view.dtype == cache_dtype for view in views)
    stride = 128 * reserved_bytes
    assert all(view.stride(0) * view.element_size() == stride for view in views)
    if not fused:
        assert views[1].data_ptr() == views[0].data_ptr() + views[0][0].nbytes
    bind_kv_cache_to_layers(caches, {name: layer})
    assert layer.kv_cache is (views[0] if fused else views)

    # Write the last and first tokens on either side of a manager-page boundary.
    offset = 0
    expected = torch.zeros_like(raw)
    for view in views:
        token_bytes = view[0, 0].nbytes
        start = offset + kernel_blocks_per_manager * stride
        view_bytes = view.view(torch.int8)
        view_bytes[kernel_blocks_per_manager - 1, -1].fill_(1)
        view_bytes[kernel_blocks_per_manager, 0].fill_(2)
        prev_end = start - stride + view[0].nbytes
        expected[prev_end - token_bytes : prev_end].fill_(1)
        expected[start : start + token_bytes].fill_(2)
        raw[start] = 3
        expected[start] = 3
        assert view_bytes[kernel_blocks_per_manager, 0, 0, 0] == 3
        offset += view[0].nbytes
    torch.testing.assert_close(raw, expected)


@pytest.mark.parametrize("layout", ["component_major", "token_interleaved"])
def test_mla_rejects_undersized_cache_head(layout):
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=575,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        mla_cache_layout=layout,
        contiguous_cache_components=layout == "component_major",
    )
    raw = torch.empty(2 * spec.page_size_bytes, dtype=torch.int8)
    with pytest.raises(ValueError, match="component widths"):
        spec.split(raw)


@pytest.mark.parametrize("model_type,is_draft", [("kimi_linear", False), ("glm_moe_dsa", True)])
def test_mla_nz_tiles_core_components(monkeypatch, model_type, is_draft):
    impl = SimpleNamespace(enable_kv_nz=True, use_flashmla=False, fa_quant_layer=False)
    layer = _make_owner(impl, AscendMLABackend)
    spec = _get_owner_spec(monkeypatch, layer, model_type=model_type, is_draft=is_draft)
    assert spec.mla_cache_layout == "component_major"
    assert spec.contiguous_cache_components
    raw = torch.empty(2 * spec.page_size_bytes, dtype=torch.int8)
    views = spec.split(raw)
    assert [v.shape[-1] for v in views] == [512, 64]
    assert tuple(v.dtype for v in views) == (spec.dtype, spec.dtype)


def test_mla_binding_keeps_packed_sfa_tuple_and_legacy_flashmla_tensor():
    packed = (torch.empty(2, 128, 1, 656, dtype=torch.int8),)
    fused = torch.empty(2, 128, 1, 576)
    sfa = _make_owner(AscendSFAImpl.__new__(AscendSFAImpl), AscendSFABackend)
    mla = _make_owner(SimpleNamespace(use_flashmla=True), AscendMLABackend)
    bind_kv_cache_to_layers({"sfa": packed, "mla": fused}, {"sfa": sfa, "mla": mla})
    assert sfa.kv_cache is packed
    assert mla.kv_cache is fused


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
    from tests import kv_cache_utils as cache_storage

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
    monkeypatch.setattr(cache_storage, "get_layers_from_vllm_config", lambda *_: {"main": layer})
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(indexer_kv_dtype="auto", hisparse_config=None),
    )
    actual = get_kv_cache_spec(config)["main"]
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
