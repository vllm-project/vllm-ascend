# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import ctypes
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheTensor,
    MambaSpec,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.dsa_v1 import AscendDSABackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend
from vllm_ascend.attention.mla_v1 import AscendMLAAttention, AscendMLABackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.worker.v2 import attn_utils


@pytest.fixture(autouse=True)
def register_specs_and_small_blocks(monkeypatch):
    for backend in (AscendSFABackend, AscendSFAIndexerBackend, AscendAttentionBackend):
        sizes = backend.get_supported_kernel_block_sizes()
        monkeypatch.setattr(backend, "get_supported_kernel_block_sizes", lambda spec=None, sizes=sizes: [2, 4, *sizes])


def _make_glm_runtime(
    *,
    model_type: str = "glm_moe_dsa",
    cache_dtype: str = "auto",
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    connector: str | None = None,
    enable_kvpp: bool = False,
):
    text_config = SimpleNamespace(model_type=model_type, num_hidden_layers=4, index_topk=2048)
    return SimpleNamespace(
        additional_config={"enable_kvpp": enable_kvpp},
        model_config=SimpleNamespace(
            hf_config=text_config,
            hf_text_config=text_config,
            use_mla=True,
            supports_kv_cache_grouping=False,
            get_total_num_hidden_layers=lambda: text_config.num_hidden_layers,
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
            enable_extensible_kv_cache=False,
            kv_cache_layout=None,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=2 if enable_kvpp else 1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=(
            SimpleNamespace(
                kv_connector=connector,
                kv_connector_extra_config={},
                is_kv_transfer_instance=True,
            )
            if connector
            else None
        ),
        speculative_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )


def _build_glm_plan(
    runtime,
    specs: dict[str, AscendMLAAttentionSpec | AscendSFAIndexerCacheSpec | FullAttentionSpec | SlidingWindowSpec],
    *,
    num_blocks: int = 3,
) -> KVCacheConfig:
    builder = AscendKVCacheConfigBuilder()
    builder_inputs = make_layer_cache_configs(specs)
    groups = builder.get_kv_cache_groups(runtime, builder_inputs)
    return builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=num_blocks)


def _make_cache_group(layer_names, spec):
    return KVCacheGroup.from_layers(make_layer_cache_configs(dict.fromkeys(layer_names, spec)))


def _allocate_unified(
    config: KVCacheConfig,
    runtime,
    *,
    extra_layers: dict[str, object] | None = None,
    kernel_block_sizes: list[int] | None = None,
):
    layers: dict[str, object] = {}
    for group in config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if isinstance(spec, AscendSFAIndexerCacheSpec):
                backend = AscendSFAIndexerBackend
            elif isinstance(spec, AscendIndexerKPoolTailSpec):
                backend = AscendIndexerKPoolTailBackend
            elif isinstance(spec, MambaSpec):
                backend = GDNAttentionBackend
            elif isinstance(spec, AscendMLAAttentionSpec) and spec.tokens_per_state > 1:
                backend = AscendIndexerKPoolBackend
            elif isinstance(spec, AscendMLAAttentionSpec):
                backend = AscendSFABackend
            elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                backend = AscendAttentionBackend
            else:
                backend = AscendSFABackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend, num_heads=1)
    if extra_layers:
        layers.update(extra_layers)
    runtime.compilation_config.static_forward_context = layers

    size = config.kv_cache_tensors[0].size
    raw = torch.full((size,), 33, dtype=torch.int8)
    sizes = kernel_block_sizes or [get_group_layout(group).block_size for group in config.kv_cache_groups]
    with (
        patch.object(attn_utils, "get_current_vllm_config", return_value=runtime),
        patch.object(attn_utils, "get_layers_from_vllm_config", return_value=layers),
        patch.object(attn_utils, "_allocate_int8_cache_tensor", return_value=raw) as allocator,
        patch.object(attn_utils, "_allocate_kv_cache", side_effect=AssertionError("Must not use legacy allocator")),
        patch.object(attn_utils, "_reshape_kv_cache_v2", side_effect=AssertionError("Must not use legacy reshape")),
    ):
        caches = attn_utils.allocate_kv_cache_main(
            config,
            torch.device("cpu"),
            runtime.cache_config.get_resolved_kv_cache_layout(),
            sizes,
        )
        allocator.assert_called_once_with(size, 2 * 1024 * 1024, torch.device("cpu"))
    return raw, caches


def _assert_write_isolation(
    raw: torch.Tensor,
    caches: dict[str, tuple[torch.Tensor, ...]],
    *,
    sentinel: int = 33,
    probe: int = 77,
) -> None:
    snapshot = raw.clone()
    for name, parts in caches.items():
        for comp_idx, part in enumerate(parts):
            if part.numel() == 0:
                continue
            part.view(torch.uint8).fill_(probe)
            for other_name, other_parts in caches.items():
                for other_idx, other_part in enumerate(other_parts):
                    if (other_name, other_idx) == (name, comp_idx) or other_part.numel() == 0:
                        continue
                    assert bool((other_part.view(torch.uint8) == sentinel).all()), (
                        f"Write into {name}[{comp_idx}] bled into {other_name}[{other_idx}]"
                    )
            raw.copy_(snapshot)


@pytest.mark.parametrize(
    "main_dtype,packed_flag,main_width,nope_dim,rope_dim,idx_dtype,idx_width,scale_dim,scale_dtype,li_c4",
    [
        (torch.bfloat16, None, 16, 12, 4, torch.bfloat16, 8, 0, torch.int8, False),
        (torch.float16, None, 16, 12, 4, torch.int8, 8, 1, torch.float16, False),
        (torch.uint8, "cache_sparse_sfa_hif8", 12, 12, 0, torch.float8_e4m3fn, 8, 1, torch.float32, False),
        (torch.int8, "cache_sparse_sfa_c8", 20, None, 4, torch.int8, 8, 1, torch.float16, False),
        (torch.int8, "cache_sparse_sfa_c8", 20, None, 4, torch.uint8, 8, 4, torch.float8_e8m0fnu, True),
        (torch.uint8, "cache_sparse_sfa_turboquant", 18, None, 4, torch.uint8, 8, 4, torch.float8_e8m0fnu, True),
    ],
    ids=[
        "bf16_split__idx_bf16",
        "fp16_split__idx_int8",
        "hif8__idx_fp8",
        "sfa_c8__idx_int8",
        "sfa_c8__idx_c4",
        "turboquant__idx_c4",
    ],
)
def test_glm52_53_unified_pool_supports_all_sfa_and_indexer_formats(
    main_dtype,
    packed_flag,
    main_width,
    nope_dim,
    rope_dim,
    idx_dtype,
    idx_width,
    scale_dim,
    scale_dtype,
    li_c4,
):
    runtime = _make_glm_runtime()
    main_kwargs = {packed_flag: True} if packed_flag else {}
    main_spec = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=main_width,
        num_query_heads=16,
        dtype=main_dtype,
        kv_lora_rank=nope_dim,
        qk_rope_head_dim=rope_dim,
        **main_kwargs,
    )
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=idx_width,
        dtype=idx_dtype,
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=scale_dim > 0 and not li_c4,
        cache_sparse_li_c4=li_c4,
    )
    specs = {
        "model.layers.0.self_attn.attn": main_spec,
        "model.layers.0.self_attn.indexer.k_cache": indexer_spec,
        "model.layers.1.self_attn.attn": main_spec,
        "model.layers.1.self_attn.indexer.k_cache": indexer_spec,
        "model.mtp.layers.0.self_attn.attn": replace(main_spec, is_draft=True, non_causal_multi_token_decode=True),
    }
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    raw, caches = _allocate_unified(config, runtime)

    # Every component across main, indexer, and MTP draft aliases the single backing buffer.
    assert {part.untyped_storage().data_ptr() for components in caches.values() for part in components} == {
        raw.untyped_storage().data_ptr()
    }

    main_names = (
        "model.layers.0.self_attn.attn",
        "model.layers.1.self_attn.attn",
        "model.mtp.layers.0.self_attn.attn",
    )
    for main_name in main_names:
        parts = caches[main_name]
        assert isinstance(parts, tuple)
        assert all(part.is_contiguous() and part.dtype == main_dtype for part in parts)
        if main_spec.uses_packed_sfa_main_cache or rope_dim == 0:
            (packed_view,) = parts
            assert packed_view.shape == (3, 4, 1, main_width)
        else:
            nope_view, rope_view = parts
            assert nope_view.shape == (3, 4, 1, nope_dim)
            assert rope_view.shape == (3, 4, 1, rope_dim)
            assert rope_view.data_ptr() == nope_view.data_ptr() + nope_view.nbytes

    for idx_name in ("model.layers.0.self_attn.indexer.k_cache", "model.layers.1.self_attn.indexer.k_cache"):
        idx_parts = caches[idx_name]
        assert isinstance(idx_parts, tuple)
        assert all(part.is_contiguous() for part in idx_parts)
        if scale_dim == 0:
            (key_view,) = idx_parts
            assert key_view.shape == (3, 4, 1, idx_width)
        else:
            key_view, scale_view = idx_parts
            assert key_view.shape == (3, 4, 1, idx_width)
            expected_scale_shape = (3, 4, 1, scale_dim // 2, 2) if li_c4 else (3, 4, 1, scale_dim)
            assert scale_view.shape == expected_scale_shape
            assert scale_view.dtype == scale_dtype
            assert scale_view.data_ptr() == key_view.data_ptr() + key_view.nbytes

    # Byte-oracle write isolation across every layer and component.
    _assert_write_isolation(raw, caches, probe=91)


def test_split_main_and_contiguous_indexer_exact_byte_oracle():
    runtime = _make_glm_runtime()
    main = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=12,
        num_query_heads=16,
        dtype=torch.float16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(size=1024, layers=["main.0"], offset=32, layer_stride=288, block_stride=96),
            KVCacheTensor(size=1024, layers=["indexer.0"], offset=352, layer_stride=120, block_stride=40),
        ],
        kv_cache_groups=[
            _make_cache_group(["main.0"], main),
            _make_cache_group(["indexer.0"], indexer),
        ],
    )
    raw, caches = _allocate_unified(config, runtime)
    nope, rope = caches["main.0"]
    key, scale = caches["indexer.0"]

    # Main layer slice [32 : 320]: NoPE [32 : 224] (3*4*8*2 = 192B), RoPE [224 : 320] (3*4*4*2 = 96B).
    nope[2, 1].fill_(2.0)
    rope[1, 3].fill_(-1.0)
    # Indexer slice [352 : 472]: K plane [352 : 448] (3*4*8*1 = 96B), scale plane [448 : 472] (3*4*1*2 = 24B).
    key[1, 2].fill_(7)
    scale[1, 2].fill_(0.5)

    expected = torch.full_like(raw, 33)
    nope_start = 32 + (2 * 4 + 1) * 8 * 2
    expected[nope_start : nope_start + 16] = torch.full((8,), 2.0, dtype=torch.float16).view(torch.int8)
    rope_start = 224 + (1 * 4 + 3) * 4 * 2
    expected[rope_start : rope_start + 8] = torch.full((4,), -1.0, dtype=torch.float16).view(torch.int8)
    key_start = 352 + (1 * 4 + 2) * 8
    expected[key_start : key_start + 8] = 7
    scale_start = 448 + (1 * 4 + 2) * 2
    expected[scale_start : scale_start + 2] = torch.tensor([0.5], dtype=torch.float16).view(torch.int8)
    assert torch.equal(raw, expected)


@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("flashmla", [False, True], ids=["fia", "flashmla"])
def test_glm_mla_draft_with_split_blocks_and_replicated_indexer(replicas, flashmla):
    runtime = _make_glm_runtime()
    main = AscendMLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=576,
        num_query_heads=16,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
        sfa_dcp_replicated_indexer_size=replicas,
    )
    draft = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(draft)
    draft.impl = SimpleNamespace(use_flashmla=flashmla)
    draft.attn_backend = AscendMLABackend
    draft.kv_sharing_target_layer_name = None
    draft.num_heads = 12
    draft.kv_lora_rank = 512
    draft.qk_rope_head_dim = 64
    draft_spec = draft._get_ascend_cache_layout(runtime, replace(main, is_draft=True), is_draft=True)
    specs = {"main.0": main, "indexer.0": indexer, "draft.0": draft_spec}
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    raw, caches = _allocate_unified(config, runtime, extra_layers={"draft.0": draft})

    nope, rope = caches["main.0"]
    assert nope.shape == (6, 128, 1, 512)
    assert rope.shape == (6, 128, 1, 64)
    assert nope.is_contiguous() and rope.is_contiguous()

    key, scale = caches["indexer.0"]
    expected_pages = 3 * 2 * replicas
    assert key.shape == (expected_pages, 128, 1, 128)
    assert scale.shape == (expected_pages, 128, 1, 1)
    assert key.is_contiguous() and scale.is_contiguous()
    assert scale.data_ptr() == key.data_ptr() + key.nbytes

    parts = caches["draft.0"]
    draft.bind_kv_cache(parts)
    if flashmla:
        (fused,) = parts
        assert draft.kv_cache is fused
        assert fused.shape == (6, 128, 1, 576)
        assert fused.stride() == (128 * 576, 576, 576, 1)
    else:
        draft_nope, draft_rope = parts
        assert draft.kv_cache is parts
        assert draft_nope.shape == nope.shape and draft_rope.shape == rope.shape
        assert draft_nope[0].is_contiguous() and draft_rope[0].is_contiguous()
        assert not draft_nope.is_contiguous() and not draft_rope.is_contiguous()
        assert draft_rope.data_ptr() == draft_nope.data_ptr() + draft_nope[0].nbytes
        assert draft_nope.stride(0) * draft_nope.element_size() == draft_nope[0].nbytes + draft_rope[0].nbytes
    assert all(part.untyped_storage().data_ptr() == raw.data_ptr() for part in parts)
    _assert_write_isolation(raw, caches)


@pytest.mark.parametrize("head_size_v", [8, 12], ids=["symmetric_kv", "asymmetric_kv"])
@pytest.mark.parametrize("kernel_block_size", [4, 2], ids=["unsplit", "split_kernel_blocks"])
def test_glm_with_full_attention_draft_uses_unified_pool(head_size_v, kernel_block_size):
    runtime = _make_glm_runtime()
    main = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=12,
        num_query_heads=16,
        dtype=torch.float16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    draft = FullAttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=8,
        head_size_v=head_size_v,
        dtype=torch.float16,
        is_draft=True,
    )
    specs = {
        "model.layers.0.self_attn.attn": main,
        "model.layers.0.self_attn.indexer.k_cache": indexer,
        "draft.layers.0.self_attn.attn": draft,
    }
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    raw, caches = _allocate_unified(config, runtime, kernel_block_sizes=[kernel_block_size])

    assert {part.untyped_storage().data_ptr() for components in caches.values() for part in components} == {
        raw.untyped_storage().data_ptr()
    }

    draft_k, draft_v = caches["draft.layers.0.self_attn.attn"]
    expected_blocks = 3 * (4 // kernel_block_size)
    assert draft_k.shape == (expected_blocks, kernel_block_size, 2, 8)
    assert draft_v.shape == (expected_blocks, kernel_block_size, 2, head_size_v)
    assert draft_k[0].is_contiguous() and draft_v[0].is_contiguous()
    assert draft_v.data_ptr() == draft_k.data_ptr() + draft_k[0].nbytes
    assert draft_k.stride(0) * draft_k.element_size() == draft_k[0].nbytes + draft_v[0].nbytes

    _assert_write_isolation(raw, caches)


@pytest.mark.parametrize(
    "backend_kind,logical_head_size,expected_head_size",
    [
        ("fa_v1", 128, 128),
        ("fa_v1", 192, 256),
        ("fa3", 128, 128),
    ],
)
def test_glm_with_flash_attention_draft_uses_unified_pool(
    monkeypatch,
    backend_kind,
    logical_head_size,
    expected_head_size,
):
    import sys

    if backend_kind == "fa_v1":
        from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend as DraftBackend
    else:
        monkeypatch.setitem(
            sys.modules,
            "flash_attn_npu_3",
            SimpleNamespace(flash_attn_with_kvcache=None, get_scheduler_metadata=None),
        )
        from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionBackend as DraftBackend

    runtime = _make_glm_runtime()
    main = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        num_query_heads=16,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
    )
    draft = FullAttentionSpec(
        block_size=128,
        num_kv_heads=2,
        head_size=logical_head_size,
        dtype=torch.bfloat16,
        is_draft=True,
    )
    if hasattr(DraftBackend, "customize_spec"):
        draft = DraftBackend.customize_spec(draft)
    specs = {
        "model.layers.0.self_attn.attn": main,
        "model.layers.0.self_attn.indexer.k_cache": indexer,
        "draft.layers.0.self_attn.attn": draft,
    }
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    raw, caches = _allocate_unified(
        config,
        runtime,
        extra_layers={
            "draft.layers.0.self_attn.attn": SimpleNamespace(get_attn_backend=lambda: DraftBackend, num_heads=1)
        },
        kernel_block_sizes=[128, 128, 128],
    )

    assert {part.untyped_storage().data_ptr() for components in caches.values() for part in components} == {
        raw.untyped_storage().data_ptr()
    }
    draft_k, draft_v = caches["draft.layers.0.self_attn.attn"]
    assert draft_k.shape == (3, 128, 2, expected_head_size)
    assert draft_v.shape == (3, 128, 2, expected_head_size)
    assert draft_k[0].is_contiguous() and draft_v[0].is_contiguous()
    assert draft_v.data_ptr() == draft_k.data_ptr() + draft_k[0].nbytes
    assert draft_k.stride(0) * draft_k.element_size() == draft_k[0].nbytes + draft_v[0].nbytes

    _assert_write_isolation(raw, caches)

    if backend_kind == "fa3":
        non_divisible = FullAttentionSpec(block_size=192, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="must divide the manager block size"):
            DraftBackend.get_runtime_shapes_and_dtypes(non_divisible, 3, kernel_block_size=128)


@pytest.mark.parametrize(
    "scenario",
    [
        "blhnc_non_dense_main",
        "blnhc_full_attn_draft",
        "multi_group_layerwise",
    ],
)
def test_incompatible_mla_layouts_fail_fast_instead_of_legacy_fallback(monkeypatch, scenario):
    layout = (
        KVCacheLayout.BLHNC
        if scenario == "blhnc_non_dense_main"
        else KVCacheLayout.BLNHC
        if scenario == "blnhc_full_attn_draft"
        else KVCacheLayout.LBNHC
    )
    runtime = _make_glm_runtime(layout=layout)
    main = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=12,
        num_query_heads=16,
        dtype=torch.float16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
    )
    specs: dict[str, AscendMLAAttentionSpec | AscendSFAIndexerCacheSpec | FullAttentionSpec] = {
        "main.0": main,
        "main.1": main,
    }
    if scenario == "blnhc_full_attn_draft":
        specs["draft.0"] = FullAttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=16,
            dtype=torch.float16,
            is_draft=True,
        )
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    if scenario == "multi_group_layerwise":
        # Equal page sizes can still place the RoPE plane at different offsets.
        specs["draft.0"] = replace(main, is_draft=True, kv_lora_rank=4, qk_rope_head_dim=8)
        config.kv_cache_groups = [
            _make_cache_group(["main.0", "main.1"], main),
            _make_cache_group(["draft.0"], specs["draft.0"]),
        ]
        slot_bytes = 3 * main.page_size_bytes
        config.kv_cache_tensors = [
            KVCacheTensor(
                size=2 * slot_bytes,
                layers=["main.0", "main.1"],
                offset=0,
                layer_stride=slot_bytes,
                block_stride=main.page_size_bytes,
            ),
            KVCacheTensor(
                size=2 * slot_bytes,
                layers=["draft.0"],
                offset=0,
                layer_stride=slot_bytes,
                block_stride=main.page_size_bytes,
            ),
        ]

    layers = {
        name: SimpleNamespace(
            get_attn_backend=lambda spec=spec: (
                AscendSFABackend if isinstance(spec, AscendMLAAttentionSpec) else AscendAttentionBackend
            ),
            num_heads=1,
        )
        for name, spec in specs.items()
    }
    runtime.compilation_config.static_forward_context = layers
    legacy = MagicMock(side_effect=AssertionError("MLA/SFA must never fall back to legacy allocator"))
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", legacy)

    sizes = [get_group_layout(group).block_size for group in config.kv_cache_groups]
    with pytest.raises(ValueError, match="MLA/SFA KV caches require unified KV cache allocation"):
        attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), layout, sizes)


@pytest.mark.parametrize(
    ("model_type", "indexer_cp_size"),
    [("deepseek_v2", None), ("deepseek_v32", 1), ("deepseek_v32", 2)],
)
def test_non_whitelisted_mla_and_sfa_models_use_unified_pool_with_indexer_cp(model_type, indexer_cp_size):
    """All MLA/SFA models route via unified without model_type whitelisting, honoring indexer_cp_size."""
    runtime = _make_glm_runtime(model_type=model_type)
    main = AscendMLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=12,
        num_query_heads=16,
        dtype=torch.bfloat16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        mla_cache_layout="component_major",
        contiguous_cache_components=False,
    )
    specs: dict[str, AscendMLAAttentionSpec | AscendSFAIndexerCacheSpec | FullAttentionSpec] = {
        "model.layers.0.self_attn.attn": main,
        "draft.layers.0.self_attn.attn": FullAttentionSpec(
            block_size=8, num_kv_heads=2, head_size=8, dtype=torch.bfloat16, is_draft=True
        ),
    }
    extra_layers: dict[str, object] = {}
    if indexer_cp_size is not None:
        specs["model.layers.0.self_attn.indexer.k_cache"] = AscendSFAIndexerCacheSpec(
            block_size=8,
            tokens_per_state=indexer_cp_size,
            indexer_cp_size=indexer_cp_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        )
    else:
        extra_layers["model.layers.0.self_attn.attn"] = SimpleNamespace(
            get_attn_backend=lambda: AscendMLABackend, num_heads=1
        )
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    kernel_sizes = [
        4 if isinstance(get_group_layout(g), AscendSFAIndexerCacheSpec) else 8 for g in config.kv_cache_groups
    ]
    raw, caches = _allocate_unified(config, runtime, extra_layers=extra_layers, kernel_block_sizes=kernel_sizes)

    assert {part.untyped_storage().data_ptr() for parts in caches.values() for part in parts} == {
        raw.untyped_storage().data_ptr()
    }
    if indexer_cp_size is not None:
        key, scale = caches["model.layers.0.self_attn.indexer.k_cache"]
        expected_blocks = 3 * ((8 // indexer_cp_size) // 4)
        assert key.shape == (expected_blocks, 4, 1, 8)
        assert scale.shape == (expected_blocks, 4, 1, 1)
    _assert_write_isolation(raw, caches)


@pytest.mark.parametrize("model_type", ["deepseek_v41", "glm_moe_dsa", "glm5_next_text"])
def test_unified_models_fail_fast_on_mismatched_descriptor_sizes(monkeypatch, model_type):
    """Unified models must never silently fall back to legacy allocation on invalid descriptors."""
    runtime = _make_glm_runtime(model_type=model_type)
    spec = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
        kv_lora_rank=4,
        qk_rope_head_dim=4,
    )
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendSFABackend, num_heads=1) for name in ("l0", "l1")}
    runtime.compilation_config.static_forward_context = layers
    bad_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(size=128, layers=["l0"], offset=0, layer_stride=128, block_stride=64),
            KVCacheTensor(size=256, layers=["l1"], offset=0, layer_stride=256, block_stride=64),
        ],
        kv_cache_groups=[_make_cache_group(["l0", "l1"], spec)],
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", MagicMock(side_effect=AssertionError("unexpected fallback")))
    with pytest.raises(ValueError, match="share one backing allocation"):
        attn_utils.allocate_kv_cache_main(bad_config, torch.device("cpu"), KVCacheLayout.LBNHC, [4])


@pytest.mark.parametrize("offset,message", [(1, "aligned"), (900, "exceeds")])
def test_contiguous_component_alignment_and_bounds(offset, message):
    raw = torch.empty(1024, dtype=torch.int8)
    with pytest.raises(ValueError, match=message):
        attn_utils.create_contiguous_cache_component_views(raw[offset:], [(3, 4, 1, 16)], [torch.float16])


@pytest.mark.parametrize("layout,expected_pages", [(KVCacheLayout.LBHNC, (3, 1)), (KVCacheLayout.BLHNC, (1, 2))])
def test_main_cache_upstream_placement_uses_physical_heads(layout, expected_pages):
    spec = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=12,
        num_query_heads=16,
        dtype=torch.float16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
    )
    layer_stride, block_stride, *_ = compute_layout_strides(spec, 3, 2, layout)
    assert spec.num_heads == 1
    assert spec.num_query_heads == 16
    page_bytes = spec.block_size * spec.head_size * 2
    assert spec.page_size_bytes == page_bytes
    assert (layer_stride, block_stride) == tuple(pages * page_bytes for pages in expected_pages)


def _register_mooncake_worker(config, caches, monkeypatch, kvpp_size=1, *, vllm_config=None, pcp_rank=0):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker

    worker = base_worker.MooncakeBaseConnectorWorker.__new__(base_worker.MooncakeBaseConnectorWorker)
    worker.vllm_config = (
        vllm_config
        if vllm_config is not None
        else SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1))
    )
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=kvpp_size))
    worker.pcp_rank, worker.tp_rank, worker.tp_size = pcp_rank, 0, 1
    worker.dcp_size = 1
    worker.kv_cache_config = config
    worker.engine_id, worker.te_rpc_port = "test", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 4, "127.0.0.1", 5000
    monkeypatch.setattr(base_worker, "global_te", MagicMock())
    worker.register_kv_caches(caches)
    return worker.xfer_handshake_metadata


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
def test_mooncake_exports_per_component_addresses_for_glm(connector, monkeypatch):
    runtime = _make_glm_runtime(connector=connector)
    specs = {
        "main.0": AscendMLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=12,
            num_query_heads=16,
            dtype=torch.float16,
            kv_lora_rank=8,
            qk_rope_head_dim=4,
        ),
        "indexer.0": AscendSFAIndexerCacheSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        ),
    }
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    _, caches = _allocate_unified(config, runtime)
    metadata = _register_mooncake_worker(config, caches, monkeypatch)
    assert set(metadata.layer_names) == set(caches)
    for index, name in enumerate(metadata.layer_names):
        components = caches[name]
        assert metadata.kv_caches_base_addr[index] == [part.data_ptr() for part in components]
        assert metadata.block_strides[index] == [part.stride(0) * part.element_size() for part in components]
        assert metadata.block_lens[index] == [part[0].numel() * part.element_size() for part in components]


@pytest.mark.parametrize("li_c4", [False, True], ids=["li_c8", "li_c4"])
@pytest.mark.parametrize("decode_blocks", [1, 3], ids=["single_block_decode", "multi_block_decode"])
def test_mooncake_asymmetric_kvpp_prefill_to_unified_decode(monkeypatch, li_c4, decode_blocks):
    from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import make_pp_metadata
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread

    runtime = _make_glm_runtime(connector="MooncakePullConnector")
    spec = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.uint8 if li_c4 else torch.int8,
        scale_dim=4 if li_c4 else 1,
        scale_dtype=torch.float8_e8m0fnu if li_c4 else torch.float16,
        cache_sparse_li_c8=not li_c4,
        cache_sparse_li_c4=li_c4,
    )
    decode_config = _build_glm_plan(runtime, {"indexer.0": spec}, num_blocks=decode_blocks)
    raw, caches = _allocate_unified(decode_config, runtime)
    decode = _register_mooncake_worker(decode_config, caches, monkeypatch)
    key, scale = caches["indexer.0"]

    prefill_config = _build_glm_plan(runtime, {"indexer.0": spec}, num_blocks=3)
    prefill_key = torch.full((3, *key.shape[1:]), 7, dtype=key.dtype)
    prefill_scale = (
        torch.arange(3 * scale[0].numel() * scale.element_size(), dtype=torch.uint8)
        .view(scale.dtype)
        .reshape(3, *scale.shape[1:])
    )
    monkeypatch.setattr(base_worker, "map_kvpp_layers_to_owners", lambda *_: {"indexer.0": 0})
    prefill = _register_mooncake_worker(
        prefill_config, {"indexer.0": (prefill_key, prefill_scale)}, monkeypatch, kvpp_size=2
    )

    dst_block = decode_blocks - 1
    thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    thread.kv_cache_specs = [spec]
    thread.kv_cache_config = decode_config
    thread.group_indices = decode.group_indices
    thread.layer_names = decode.layer_names
    thread.kv_caches_base_addr = decode.kv_caches_base_addr
    thread.block_lens = decode.block_lens
    thread.block_strides = decode.block_strides
    remote = make_pp_metadata(
        tp_base_addrs={0: prefill.kv_caches_base_addr},
        block_lens=prefill.block_lens,
        block_strides=prefill.block_strides,
    )
    import numpy as np
    import numpy.typing as npt

    local_chunks: list[npt.NDArray[np.uint64]] = []
    remote_chunks: list[npt.NDArray[np.uint64]] = []
    length_chunks: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("request", [dst_block], [1])]}, remote, local_chunks, remote_chunks, length_chunks
    )
    local_addrs = [int(v) for chunk in local_chunks for v in chunk]
    remote_addrs = [int(v) for chunk in remote_chunks for v in chunk]
    lengths = [int(v) for chunk in length_chunks for v in chunk]
    assert local_addrs == [key[dst_block].data_ptr(), scale[dst_block].data_ptr()]
    assert remote_addrs == [prefill_key[1].data_ptr(), prefill_scale[1].data_ptr()]
    assert lengths == [key[dst_block].nbytes, scale[dst_block].nbytes]
    for local, source, length in zip(local_addrs, remote_addrs, lengths, strict=True):
        ctypes.memmove(local, source, length)
    assert torch.equal(key[dst_block], prefill_key[1])
    assert torch.equal(scale[dst_block].view(torch.uint8), prefill_scale[1].view(torch.uint8))
    if dst_block > 0:
        assert torch.all(key[:dst_block] == 33)
        assert torch.all(scale[:dst_block].view(torch.uint8) == 33)


def test_sfa_indexer_dsa_backends_accept_explicit_hnd_layout(monkeypatch):
    import sys

    import vllm.envs as vllm_envs
    import vllm.v1.attention.backends.utils as attn_backend_utils
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )

    monkeypatch.setitem(
        sys.modules,
        "flash_attn_npu_3",
        SimpleNamespace(flash_attn_with_kvcache=None, get_scheduler_metadata=None),
    )

    from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend
    from vllm_ascend.attention.flash_attention_v3 import AscendFlashAttentionBackend
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend

    for backend in (
        AscendSFABackend,
        AscendSFAIndexerBackend,
        AscendHiSparseIndexerBackend,
        AscendAttentionBackend,
        AscendFlashAttentionBackend,
    ):
        assert backend.supported_kv_cache_layouts() is None

    for backend in (
        AscendDSABackend,
        DeepseekV41CacheBackend,
    ):
        assert backend.supported_kv_cache_layouts() == (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)

    for backend in (
        AscendIndexerKPoolBackend,
        AscendIndexerKPoolTailBackend,
    ):
        assert backend.supported_kv_cache_layouts() == (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLHNC,
        )

    main_spec = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=16,
        num_query_heads=16,
        dtype=torch.bfloat16,
        kv_lora_rank=12,
        qk_rope_head_dim=4,
    )
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    specs = {
        "model.layers.0.self_attn.attn": main_spec,
        "model.layers.0.self_attn.indexer.k_cache": indexer_spec,
    }
    worker_layouts = [
        [layout.name for layout in get_supported_kv_cache_layouts([AscendSFABackend, AscendSFAIndexerBackend])]
    ]

    # Default (unset env, no connector) keeps LBNHC first.
    layout_inputs = tuple(make_layer_cache_configs(specs).values())
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", None)
    default_runtime = _make_glm_runtime()
    assert resolve_kv_cache_layout(default_runtime, worker_layouts, layout_inputs) is KVCacheLayout.LBNHC
    assert default_runtime.cache_config.kv_cache_layout == "LBNHC"

    # HiSparse connector preference (BLHNC) must remain in candidates rather than
    # being stripped and downgraded to LBNHC.
    hisparse_worker_layouts = [
        [layout.name for layout in get_supported_kv_cache_layouts([AscendSFABackend, AscendHiSparseIndexerBackend])]
    ]
    with patch.object(attn_backend_utils, "get_kv_connector_cache_layout", return_value="BLHNC"):
        hisparse_runtime = _make_glm_runtime(layout=KVCacheLayout.BLHNC)
        assert resolve_kv_cache_layout(hisparse_runtime, hisparse_worker_layouts, layout_inputs) is KVCacheLayout.BLHNC
        assert hisparse_runtime.cache_config.kv_cache_layout == "BLHNC"

    # Heterogeneous DCP (sharded target + replicated draft with different page
    # sizes) narrows candidates to block-outermost layouts and must not fail.
    dcp_specs = {
        "model.layers.0.self_attn.attn": replace(main_spec, dcp_sharded=True),
        "draft.layers.0.self_attn.attn": FullAttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=16,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        ),
    }
    dcp_layout_inputs = tuple(make_layer_cache_configs(dcp_specs).values())
    dcp_worker_layouts = [
        [
            layout.name
            for layout in get_supported_kv_cache_layouts(
                [AscendSFABackend, AscendSFAIndexerBackend, AscendAttentionBackend, AscendFlashAttentionBackend]
            )
        ]
    ]
    dcp_runtime = _make_glm_runtime(layout=KVCacheLayout.BLNHC)
    assert resolve_kv_cache_layout(dcp_runtime, dcp_worker_layouts, dcp_layout_inputs) is KVCacheLayout.BLNHC
    assert dcp_runtime.cache_config.kv_cache_layout == "BLNHC"

    # Explicit VLLM_KV_CACHE_LAYOUT=HND (used by GLM5.2/GLM5.3 configs) resolves
    # to LBHNC and materializes the same contiguous [B, N, 1, D] views.
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", "HND")
    hnd_runtime = _make_glm_runtime(layout=KVCacheLayout.LBHNC)
    resolved = resolve_kv_cache_layout(hnd_runtime, worker_layouts, layout_inputs)
    assert resolved is KVCacheLayout.LBHNC
    assert hnd_runtime.cache_config.kv_cache_layout == "LBHNC"

    config = _build_glm_plan(hnd_runtime, specs, num_blocks=3)
    _, caches = _allocate_unified(config, hnd_runtime)
    nope_view, rope_view = caches["model.layers.0.self_attn.attn"]
    key_view, scale_view = caches["model.layers.0.self_attn.indexer.k_cache"]
    assert nope_view.shape == (3, 4, 1, 12)
    assert rope_view.shape == (3, 4, 1, 4)
    assert key_view.shape == (3, 4, 1, 8)
    assert scale_view.shape == (3, 4, 1, 1)

    kpool_worker_layouts = [
        [
            layout.name
            for layout in get_supported_kv_cache_layouts(
                [AscendSFABackend, AscendIndexerKPoolBackend, AscendIndexerKPoolTailBackend, AscendAttentionBackend]
            )
        ]
    ]
    assert kpool_worker_layouts == [["LBNHC", "LBHNC", "BLHNC"]]
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", "BLNHC")
    with pytest.raises(ValueError, match="does not satisfy every supported set"):
        resolve_kv_cache_layout(_make_glm_runtime(model_type="glm5_next_text"), kpool_worker_layouts, ())


def test_ascend_store_asymmetric_kvpp_prefill_matches_unified_decode_segments():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

    runtime = _make_glm_runtime(connector="AscendStoreConnector")
    indexer = AscendSFAIndexerCacheSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
        sfa_dcp_replicated_indexer_size=4,
    )
    config = _build_glm_plan(runtime, {"indexer.0": indexer}, num_blocks=3)
    _, decode_caches = _allocate_unified(config, runtime, kernel_block_sizes=[4])
    decode_key, decode_scale = decode_caches["indexer.0"]

    # KVPP prefill allocates separate contiguous component buffers.
    prefill_key = torch.empty_like(decode_key)
    prefill_scale = torch.empty_like(decode_scale)

    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.num_blocks = 3
    for prefill_part, decode_part in ((prefill_key, decode_key), (prefill_scale, decode_scale)):
        prefill_segments = worker._get_cache_transfer_segments(prefill_part)
        decode_segments = worker._get_cache_transfer_segments(decode_part)
        assert len(prefill_segments) == len(decode_segments) == 1
        assert prefill_segments[0][1:] == decode_segments[0][1:]


def _glm5_next_specs(
    *,
    main_dtype=torch.bfloat16,
    main_head_size=16,
    main_lora_rank=16,
    c8=False,
    block_size=8,
    kpool_dtype=torch.int8,
    kpool_scale_dtype=torch.float16,
    pool=2,
    ring_capacity=2,
    mamba_shapes=((2, 4), (2, 4, 4)),
):
    return {
        "model.layers.0.linear_attn": MambaSpec(
            block_size=block_size, shapes=mamba_shapes, dtypes=(torch.bfloat16, torch.float32)
        ),
        "model.layers.1.self_attn.attn": AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=main_head_size,
            kv_lora_rank=main_lora_rank,
            qk_rope_head_dim=0,
            dtype=main_dtype,
            cache_sparse_sfa_c8=c8,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
        "model.layers.1.self_attn.indexer.k_cache": AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=8 if block_size == 8 else 128,
            dtype=kpool_dtype,
            scale_dim=1,
            scale_dtype=kpool_scale_dtype,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
            tokens_per_state=pool,
        ),
        "model.layers.1.self_attn.indexer.tail_cache": AscendIndexerKPoolTailSpec(
            block_size=pool,
            ring_capacity=ring_capacity,
            sliding_window=pool,
            compress_ratio=pool,
            num_kv_heads=1,
            head_size=8 if block_size == 8 else 128,
            dtype=torch.float32,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
        ),
    }


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
def test_mooncake_v2_registers_single_backing_for_glm5_next_pd(connector, monkeypatch):
    """MooncakeConnectorV2 PD registration merges GLM-5.3-Flash shared slots into one registered buffer."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker

    runtime = _make_glm_runtime(model_type="glm5_next_text", connector=connector)
    specs = _glm5_next_specs(kpool_dtype=torch.float8_e4m3fn, kpool_scale_dtype=torch.float32)
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    _, caches = _allocate_unified(config, runtime, kernel_block_sizes=[4, 2, 8])

    metadata = _register_mooncake_worker(config, caches, monkeypatch)
    regions = base_worker.collect_configured_register_regions(config, caches)
    assert len(regions.ptrs) == 1
    assert set(metadata.layer_names) == set(specs)
    idx_idx = metadata.layer_names.index("model.layers.1.self_attn.indexer.k_cache")
    tail_idx = metadata.layer_names.index("model.layers.1.self_attn.indexer.tail_cache")
    assert len(metadata.kv_caches_base_addr[idx_idx]) == 1
    assert metadata.block_size_scales[idx_idx] == [2]
    assert metadata.block_lens[tail_idx] == [2 * 16 * 4]


def test_glm5_next_layerwise_buffer_reuse_routes_to_unified_allocator():
    from vllm.config import KVTransferConfig

    from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        plan_layerwise_cache_reuse,
    )
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
        apply_layerwise_kv_cache_plan,
    )

    runtime = _make_glm_runtime(model_type="glm5_next_text", connector="AscendStoreConnector")
    runtime.model_config.hf_text_config.num_hidden_layers = 5
    runtime.model_config.hf_config.num_hidden_layers = 5
    runtime.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "backend": "memcache",
            "use_layerwise": True,
            "layerwise_num_shared_buffers": 1,
            "layerwise_independent_layers": [0],
        },
    )
    base = _glm5_next_specs()
    mamba = LegacyMambaSpec(
        block_size=8, shapes=((2, 4), (2, 4, 4)), dtypes=(torch.bfloat16, torch.float32), mamba_cache_mode="align"
    )
    specs: dict[str, object] = {f"model.layers.{i}.linear_attn": mamba for i in (0, 2, 4)}
    for layer_id in (1, 3, 5):
        for suffix, key in (
            ("attn", "model.layers.1.self_attn.attn"),
            ("indexer.k_cache", "model.layers.1.self_attn.indexer.k_cache"),
            ("indexer.tail_cache", "model.layers.1.self_attn.indexer.tail_cache"),
        ):
            specs[f"model.layers.{layer_id}.self_attn.{suffix}"] = replace(base[key], is_draft=(layer_id == 5))

    config = _build_glm_plan(runtime, specs, num_blocks=3)  # type: ignore[arg-type]
    reuse_layout = plan_layerwise_cache_reuse(config, runtime)
    assert reuse_layout is not None
    assert reuse_layout.prefetch_layer_map == {3: (1,), 4: (2,)}
    assert all(
        len(t.layers) == 1 and t.layer_stride == config.num_blocks * t.block_stride > 0
        for t in reuse_layout.kv_cache_tensors
    )
    slot_counts: dict[tuple[int, int], int] = {}
    for t in reuse_layout.kv_cache_tensors:
        slot_counts[(t.offset, t.block_stride)] = slot_counts.get((t.offset, t.block_stride), 0) + 1
    assert 4 in slot_counts.values()

    worker_config = apply_layerwise_kv_cache_plan(config, runtime.kv_transfer_config, reuse_layout)
    raw, caches = _allocate_unified(worker_config, runtime, kernel_block_sizes=[4, 2, 8])
    assert raw.numel() == worker_config.kv_cache_tensors[0].size
    rotated_ptrs = {caches[name][0].data_ptr() for name in reuse_layout.reused_cache_names}
    assert len(rotated_ptrs) == 1
    resident_names = set(specs) - reuse_layout.reused_cache_names
    assert next(iter(rotated_ptrs)) not in {caches[name][0].data_ptr() for name in resident_names}


@pytest.mark.parametrize("c8_dtype", [torch.int8, torch.float8_e4m3fn])
def test_glm5_next_strided_c8_main_cache_scatters_without_clobbering_mamba_padding(monkeypatch, c8_dtype):
    from vllm_ascend.attention import dsa_attn_kv_plan
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    with pytest.raises(ValueError, match="Invalid KPool kernel block size 0"):
        AscendIndexerKPoolBackend.get_runtime_shapes_and_dtypes(
            AscendMLAAttentionSpec(block_size=8, num_kv_heads=1, head_size=8, dtype=torch.int8, tokens_per_state=2),
            num_blocks=2,
            kernel_block_size=0,
        )

    runtime = _make_glm_runtime(model_type="glm5_next_text")
    specs = _glm5_next_specs(
        main_dtype=c8_dtype,
        main_head_size=528,
        main_lora_rank=512,
        c8=True,
        block_size=128,
        pool=4,
        ring_capacity=4,
        mamba_shapes=((128, 140), (128, 140)),
    )
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    _, caches = _allocate_unified(config, runtime, kernel_block_sizes=[128, 4, 128])
    (c8_cache,) = caches["model.layers.1.self_attn.attn"]
    main_stride = config.kv_cache_tensors[0].block_stride
    assert main_stride == 107712
    assert not c8_cache.is_contiguous()
    assert c8_cache.stride() == (main_stride, 528, 528, 1)

    writer = MagicMock()
    monkeypatch.setattr(dsa_attn_kv_plan, "write_dsa_cache", writer)
    impl = SimpleNamespace(is_pcp_decode_sharded=False, sfa_qsfa_packed_kv_head_dim=528)
    metadata = SimpleNamespace(pcp_partitioned=False)
    slots = torch.tensor([0, 127, -1, 2 * 128 + 3, 999], dtype=torch.int32)
    k_nope = torch.arange(4 * 512, dtype=torch.int8).remainder(100).view(4, 512)
    k_pe = torch.empty((4, 0), dtype=torch.int8)
    scales = torch.linspace(0.5, 4.25, 16, dtype=torch.float32).view(4, 4).view(torch.int8)
    AscendSFAImpl._store_packed_kv_cache(impl, k_pe, k_nope, scales, (c8_cache,), slots, metadata)

    writer.assert_called_once()
    written_cache, written_updates, written_slots = writer.call_args.args
    assert written_cache.data_ptr() == c8_cache.data_ptr()
    assert written_cache.dtype == torch.int8
    assert written_updates.dtype == torch.int8
    assert torch.equal(written_updates, torch.cat([k_nope, scales], dim=-1))
    assert torch.equal(written_slots, slots[:4])


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_glm5_next_with_sliding_window_gqa_draft_allocates_unified_views(layout):
    """Supported layer-major layouts allocate unified views across GLM-Next and GQA draft groups."""
    runtime = _make_glm_runtime(model_type="glm5_next_text", layout=layout)
    specs = _glm5_next_specs(ring_capacity=3)
    specs["draft.layers.0.self_attn.attn"] = SlidingWindowSpec(
        block_size=8, num_kv_heads=2, head_size=16, dtype=torch.bfloat16, sliding_window=16, is_draft=True
    )
    config = _build_glm_plan(runtime, specs, num_blocks=3)
    _, caches = _allocate_unified(config, runtime, kernel_block_sizes=[4, 2, 4, 8])
    assert caches["model.layers.1.self_attn.attn"][0].shape == (6, 4, 1, 16)
    key_view, scale_view = caches["model.layers.1.self_attn.indexer.k_cache"]
    assert key_view.shape == (6, 2, 1, 8) and scale_view.shape == (6, 2, 1, 1)
    assert key_view.data_ptr() == caches["model.layers.1.self_attn.indexer.tail_cache"][0].data_ptr()
    draft_k, draft_v = caches["draft.layers.0.self_attn.attn"]
    expected = (6, 4, 2, 16) if layout is KVCacheLayout.LBNHC else (6, 2, 4, 16)
    assert draft_k.shape == expected and draft_v.shape == expected


@pytest.mark.parametrize("kvpp_rank", [0, 1])
@pytest.mark.parametrize("packed_sfa_c8", [False, True])
def test_glm_kvpp_unified_allocation_binds_runtime_mooncake_and_ascend_store(monkeypatch, kvpp_rank, packed_sfa_c8):
    from vllm.model_executor.layers.attention import MLAAttention

    from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import make_pp_metadata
    from vllm_ascend.core.kv_cache_placement import (
        KVPP_SCRATCH_BUFFER_COUNT,
        apply_kvpp_kv_cache_plan,
        create_kvpp_cache_allocation_plan,
    )
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import collect_configured_register_regions
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
    from vllm_ascend.worker.v2 import kvpp as kvpp_mod

    runtime = _make_glm_runtime(connector="MooncakePullConnector", enable_kvpp=True)
    spec_cfg = SimpleNamespace(method="mtp", use_eagle=lambda: True, uses_target_hidden_states=True)
    runtime.speculative_config = spec_cfg
    runtime.model_config.hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        index_topk=2048,
    )
    runtime.model_config.hf_text_config = runtime.model_config.hf_config
    runtime.model_config.get_total_num_hidden_layers = lambda: 2

    main_spec = AscendMLAAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=16 if packed_sfa_c8 else 12,
        num_query_heads=16,
        dtype=torch.int8 if packed_sfa_c8 else torch.float16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        cache_sparse_sfa_c8=packed_sfa_c8,
    )
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.int8,
        scale_dim=1,
        scale_dtype=torch.float16,
        cache_sparse_li_c8=True,
    )
    specs = {
        "model.layers.0.self_attn.attn": main_spec,
        "model.layers.0.self_attn.indexer.k_cache": indexer_spec,
        "model.layers.1.self_attn.attn": main_spec,
        "model.layers.1.self_attn.indexer.k_cache": indexer_spec,
        "model.layers.2.self_attn.attn": main_spec,
    }
    layers: dict[str, Any] = {}
    for name, spec in specs.items():
        is_draft = name == "model.layers.2.self_attn.attn"
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            layer: Any = SimpleNamespace(
                get_attn_backend=lambda: AscendSFAIndexerBackend,
                num_heads=1,
                impl=SimpleNamespace(),
                _kvpp_is_draft=is_draft,
            )
        else:
            layer = MLAAttention.__new__(MLAAttention)
            torch.nn.Module.__init__(layer)
            layer.kv_lora_rank = 8
            layer.qk_rope_head_dim = 4
            layer.num_heads = 1
            layer.attn_backend = AscendSFABackend
            layer.get_attn_backend = lambda: AscendSFABackend
            layer.impl = SimpleNamespace()
            layer._kvpp_is_draft = is_draft
        layers[name] = layer
    runtime.compilation_config = SimpleNamespace(static_forward_context=layers)

    num_blocks = 3
    logical_config = _build_glm_plan(runtime, specs, num_blocks=num_blocks)
    plan = create_kvpp_cache_allocation_plan(runtime, make_layer_cache_configs(specs), kvpp_rank=kvpp_rank)
    worker_config = apply_kvpp_kv_cache_plan(logical_config, plan)
    backing_size = worker_config.kv_cache_tensors[0].size
    expected_bundle_bytes = num_blocks * (main_spec.page_size_bytes + indexer_spec.page_size_bytes)
    assert backing_size == (
        (1 + KVPP_SCRATCH_BUFFER_COUNT) * expected_bundle_bytes + num_blocks * main_spec.page_size_bytes
    )

    allocations = []
    real_alloc = attn_utils._allocate_int8_cache_tensor

    def _capture_alloc(numel, alignment, device):
        tensor = real_alloc(numel, alignment, device)
        allocations.append(tensor)
        return tensor

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", _capture_alloc)
    monkeypatch.setattr(
        attn_utils,
        "_allocate_kv_cache",
        MagicMock(side_effect=AssertionError("KVPP must use unified allocator")),
    )
    monkeypatch.setattr(
        attn_utils,
        "_reshape_kv_cache_v2",
        MagicMock(side_effect=AssertionError("KVPP must not use legacy reshape")),
    )
    sizes = [get_group_layout(group).block_size for group in worker_config.kv_cache_groups]
    caches = attn_utils.allocate_kv_cache_main(worker_config, torch.device("cpu"), KVCacheLayout.LBNHC, sizes)
    assert len(allocations) == 1
    assert allocations[0].numel() == backing_size
    assert len(caches[f"model.layers.{kvpp_rank}.self_attn.attn"]) == (1 if packed_sfa_c8 else 2)
    assert caches[f"model.layers.{kvpp_rank}.self_attn.attn"][0].data_ptr() == allocations[0].data_ptr()
    assert allocations[0].data_ptr() % attn_utils.KV_CACHE_BUFFER_ALIGNMENT == 0

    # KVPPRuntime reuses the attached plan and sees one contiguous byte span per bundle.
    recorded: dict[str, Any] = {}

    class _FakeTransport:
        def __init__(self, group, layer_owner_ranks, layer_buffers):
            recorded["owners"] = layer_owner_ranks
            recorded["buffers"] = layer_buffers

    monkeypatch.setattr(
        kvpp_mod,
        "get_kvpp_group",
        lambda: SimpleNamespace(rank_in_group=kvpp_rank, ranks=[0, 1], device_group=object()),
    )
    monkeypatch.setattr(kvpp_mod, "BroadcastKVPPTransport", _FakeTransport)
    monkeypatch.setattr(kvpp_mod, "ThreadPoolExecutor", lambda **_kwargs: SimpleNamespace(shutdown=lambda **_kw: None))
    monkeypatch.setattr(kvpp_mod.torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(kvpp_mod.torch.npu, "Stream", lambda: object())

    kvpp_runtime = kvpp_mod.KVPPRuntime.create_from_kv_cache(
        vllm_config=runtime,
        kv_cache_config=worker_config,
        static_forward_context=layers,
        kv_caches=caches,
    )
    assert kvpp_runtime.scheduler is not None
    owned_main = f"model.layers.{kvpp_rank}.self_attn.attn"
    owned_indexer = f"model.layers.{kvpp_rank}.self_attn.indexer.k_cache"
    foreign_main = f"model.layers.{1 - kvpp_rank}.self_attn.attn"
    assert set(recorded["buffers"]) == {owned_main, foreign_main}
    assert recorded["buffers"][owned_main].numel() == expected_bundle_bytes
    assert recorded["buffers"][owned_main].data_ptr() == caches[owned_main][0].data_ptr()

    # Mooncake registers a single aligned RDMA region and exports only owned + draft layers.
    regions = collect_configured_register_regions(worker_config, caches)
    assert len(regions.ptrs) == 1
    assert regions.lengths == [backing_size]

    prefill_meta = _register_mooncake_worker(
        worker_config, caches, monkeypatch, kvpp_size=2, vllm_config=runtime, pcp_rank=kvpp_rank
    )
    assert set(prefill_meta.layer_names) == {owned_main, owned_indexer, "model.layers.2.self_attn.attn"}

    # Fill owned main and indexer block 1 and verify byte-exact PD transfer to a unified decode peer.
    decode_runtime = _make_glm_runtime(connector="MooncakePullConnector", enable_kvpp=False)
    decode_config = _build_glm_plan(decode_runtime, {owned_main: main_spec, owned_indexer: indexer_spec}, num_blocks=2)
    _, decode_caches = _allocate_unified(decode_config, decode_runtime)
    decode_meta = _register_mooncake_worker(decode_config, decode_caches, monkeypatch)
    for part_idx, part in enumerate(caches[owned_main]):
        part[1].view(torch.int8).fill_(17 + part_idx)
    dec_key, dec_scale = decode_caches[owned_indexer]
    pref_key, pref_scale = caches[owned_indexer]
    pref_key[1].fill_(9)
    pref_scale[1].view(torch.int16).fill_(42)

    decode_specs_by_name = {owned_main: main_spec, owned_indexer: indexer_spec}
    thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    thread.kv_cache_specs = [decode_specs_by_name[name] for name in decode_meta.layer_names]
    thread.kv_cache_config = decode_config
    thread.group_indices = decode_meta.group_indices
    thread.layer_names = decode_meta.layer_names
    thread.kv_caches_base_addr = decode_meta.kv_caches_base_addr
    thread.block_lens = decode_meta.block_lens
    thread.block_strides = decode_meta.block_strides
    import numpy as np
    import numpy.typing as npt

    for spec_idx, layer_name_checked in enumerate(decode_meta.layer_names):
        owned_idx_in_meta = prefill_meta.layer_names.index(layer_name_checked)
        remote = make_pp_metadata(
            tp_base_addrs={0: [prefill_meta.kv_caches_base_addr[owned_idx_in_meta]]},
            block_lens=[prefill_meta.block_lens[owned_idx_in_meta]],
            block_strides=[prefill_meta.block_strides[owned_idx_in_meta]],
        )
        local_chunks: list[npt.NDArray[np.uint64]] = []
        remote_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        thread._append_spec_transfer_addresses(
            spec_idx,
            0,
            0,
            1,
            1,
            1,
            {(spec_idx, 0): [("request", [0], [1])]},
            remote,
            local_chunks,
            remote_chunks,
            length_chunks,
        )
        for local, source, length in zip(
            (int(v) for c in local_chunks for v in c),
            (int(v) for c in remote_chunks for v in c),
            (int(v) for c in length_chunks for v in c),
            strict=True,
        ):
            ctypes.memmove(local, source, length)
    for dec_part, pref_part in zip(decode_caches[owned_main], caches[owned_main], strict=True):
        assert torch.equal(dec_part[0], pref_part[1])
    assert torch.equal(dec_key[0], pref_key[1])
    assert torch.equal(dec_scale[0], pref_scale[1])

    # AscendStore segment metadata matches between KVPP unified prefill and non-KVPP unified decode,
    # and register_kv_caches merges owned + draft persistent views into one 2 MiB-aligned region (excluding scratch).
    pool_worker = KVPoolWorker.__new__(KVPoolWorker)
    pool_worker.num_blocks = 2
    decode_pool_segments = [pool_worker._get_cache_transfer_segments(p) for p in decode_caches[owned_indexer]]
    pool_worker.num_blocks = num_blocks
    prefill_pool_segments = [pool_worker._get_cache_transfer_segments(p) for p in caches[owned_indexer]]
    assert [seg[1:] for seg in prefill_pool_segments[0]] == [seg[1:] for seg in decode_pool_segments[0]]
    assert [seg[1:] for seg in prefill_pool_segments[1]] == [seg[1:] for seg in decode_pool_segments[1]]

    pool_worker.shared_pool = None
    pool_worker.use_recoverssm = False
    pool_worker.kv_cache_config = worker_config
    pool_worker.vllm_config = runtime
    pool_worker.hf_config = runtime.model_config.hf_config
    pool_worker.use_kvpp = True
    pool_worker.kvpp_rank = kvpp_rank
    pool_worker.use_layerwise = True
    pool_worker.physical_layer_to_group_layers = {}
    pool_worker._global_to_local_layer = {}
    pool_worker.num_kv_cache_groups = len(worker_config.kv_cache_groups)
    pool_worker.kv_cache_group_families = {}
    pool_worker.use_mla = True
    pool_worker.use_sparse = True
    pool_worker.use_hybrid = True
    pool_worker.num_layers = 2
    pool_worker.tp_mismatch = False
    pool_worker.block_size = 4
    pool_worker.token_database = MagicMock()
    pool_worker.m_store = MagicMock()
    pool_worker._transfer_threads_started = True
    pool_worker.register_kv_caches(caches)
    assert set(pool_worker.kv_caches) == {owned_main, owned_indexer, "model.layers.2.self_attn.attn"}
    registered = pool_worker.m_store.register_buffer.call_args.args[0]
    assert len(registered) == 1
    assert registered[0].address == allocations[0].data_ptr()
    assert registered[0].address % attn_utils.KV_CACHE_BUFFER_ALIGNMENT == 0
    assert registered[0].size_bytes == expected_bundle_bytes + num_blocks * main_spec.page_size_bytes
