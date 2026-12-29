# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_ascend.models.qwen4_exp import gbsa, gbsa_union
from vllm_ascend.ops.triton.qwen4_exp import qsa as triton_qsa


@pytest.mark.parametrize(
    ("layout_name", "expected_shape"),
    [
        ("LBNHC", (6, 128, 2, 256)),
        ("LBHNC", (6, 2, 128, 256)),
    ],
)
def test_unified_qsa_runtime_views_respect_kv_layout(layout_name: str, expected_shape: tuple[int, ...]) -> None:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend
    from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2

    dtype = torch.bfloat16
    dtype_size = 2
    kernel_size, heads, head_size, num_blocks, manager_block_size = 128, 2, 256, 3, 256
    page_bytes = kernel_size * heads * head_size * dtype_size
    block_stride = (manager_block_size // kernel_size) * 2 * page_bytes
    backing = torch.zeros(num_blocks * block_stride, dtype=torch.int8)
    layer_name = "language_model.model.layers.3.self_attn.attn"
    main_spec = FullAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=heads,
        head_size=head_size,
        head_size_v=head_size,
        dtype=dtype,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=backing.numel(),
                layers=[layer_name],
                layer_stride=backing.numel(),
                block_stride=block_stride,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec([layer_name], main_spec)],
    )
    attn_groups = [
        SimpleNamespace(
            kernel_block_size=kernel_size,
            kv_cache_group_id=0,
            kv_cache_spec=main_spec,
            layer_names=[layer_name],
            backend=AscendQSABackend,
        )
    ]

    caches = attn_utils_v2.create_kv_cache_runtime_views(
        kv_cache_config,
        backing,
        attn_groups,
        [kernel_size],
        {},
        getattr(KVCacheLayout, layout_name),
    )
    key, value = caches[layer_name]

    assert tuple(key.shape) == expected_shape
    assert tuple(value.shape) == expected_shape
    # Interleaved K/V page stride is always 2 * page_elems regardless of HND vs NHD.
    expected_page_stride = 2 * kernel_size * heads * head_size
    assert key.stride(0) == expected_page_stride
    assert value.stride(0) == expected_page_stride
    assert value.data_ptr() - key.data_ptr() == page_bytes
    assert AscendQSABackend.supported_kv_cache_layouts() == (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)
    assert AscendQSABackend.get_runtime_shapes_and_dtypes(main_spec, num_blocks, layout=KVCacheLayout.BLNHC)[0] == (
        (6, 128, 2, 256),
        (6, 128, 2, 256),
    )
    assert AscendQSABackend.get_runtime_shapes_and_dtypes(main_spec, num_blocks, layout=KVCacheLayout.BLHNC)[0] == (
        (6, 2, 128, 256),
        (6, 2, 128, 256),
    )
    for unsupported in (KVCacheLayout.LHBNC, KVCacheLayout.BHLNC):
        with pytest.raises(ValueError, match="does not support KV cache layout"):
            AscendQSABackend.get_runtime_shapes_and_dtypes(main_spec, num_blocks, layout=unsupported)


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((4, 128, 2, 256), (2, "PA_BBND")),
        ((4, 128, 1, 256), (1, "PA_BBND")),
        ((4, 2, 128, 256), (2, "PA_BNBD")),
        ((4, 1, 128, 256), (1, "PA_BNBD")),
    ],
)
def test_resolve_qsa_kv_layout(shape: tuple[int, ...], expected: tuple[int, str]) -> None:
    cache = torch.empty(shape, dtype=torch.bfloat16)
    assert gbsa.resolve_qsa_kv_layout(cache) == expected


def test_resolve_qsa_kv_layout_rejects_invalid_page_size() -> None:
    with pytest.raises(ValueError, match="128-token paged KV cache"):
        gbsa.resolve_qsa_kv_layout(torch.empty((4, 64, 2, 256), dtype=torch.bfloat16))


@pytest.mark.parametrize("is_hnd", [False, True])
def test_run_union_gbsa_selects_layout_kv(is_hnd: bool) -> None:
    captured: dict[str, Any] = {}

    def fake_union_metadata(*args, **kwargs):
        captured["meta_kv_heads"] = args[3]
        captured["meta_layout_kv"] = kwargs["layout_kv"]
        return torch.empty(0)

    def fake_union_attention(*args, **kwargs):
        captured["attn_layout_kv"] = kwargs["layout_kv"]
        return torch.zeros_like(args[0]), None

    union_ops = SimpleNamespace(
        generic_block_sparse_attention_metadata=fake_union_metadata,
        generic_block_sparse_attention=fake_union_attention,
    )
    cache_shape = (2, 2, 128, 64) if is_hnd else (2, 128, 2, 64)
    key_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    value_cache = torch.zeros(cache_shape, dtype=torch.bfloat16)
    query = torch.zeros((4, 4, 64), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    union_inputs = (
        torch.zeros((1, 1, 8), dtype=torch.int32),
        torch.ones((1, 1), dtype=torch.int32),
        torch.zeros((1, 1, 32), dtype=torch.int32),
    )

    gbsa_union._run_union_gbsa(
        union_ops,
        query,
        key_cache,
        value_cache,
        union_inputs,
        torch.tensor([0, 4], dtype=torch.int64),
        torch.tensor([4], dtype=torch.int32),
        torch.zeros((1, 1), dtype=torch.int32),
        output,
        max_query_length=4,
    )

    expected_layout = "PA_BNBD" if is_hnd else "PA_BBND"
    assert captured["meta_kv_heads"] == 2
    assert captured["meta_layout_kv"] == expected_layout
    assert captured["attn_layout_kv"] == expected_layout


@pytest.mark.parametrize("is_hnd", [False, True])
def test_qsa_store_cache_rows_passes_1d_grid_and_strides(monkeypatch, is_hnd: bool) -> None:
    launched: dict[str, Any] = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            launched["grid"] = grid

            def _call(*args, **kwargs):
                launched["args"] = args
                launched["kwargs"] = kwargs

            return _call

    class _FakeTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    monkeypatch.setattr(triton_qsa, "HAS_TRITON", True)
    monkeypatch.setattr(triton_qsa, "_store_qsa_rows_kernel", _FakeKernel())
    monkeypatch.setattr(triton_qsa, "triton", SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length()))

    cache_shape = (3, 2, 128, 64) if is_hnd else (3, 128, 2, 64)
    cache = torch.zeros(cache_shape, dtype=torch.bfloat16).as_subclass(_FakeTensor)
    slots = torch.tensor([0, 1, 129], dtype=torch.int64)
    rows = torch.zeros((3, 2, 64), dtype=torch.bfloat16)

    triton_qsa.qsa_store_cache_rows(cache, slots, rows, is_hnd=is_hnd)

    assert launched["grid"] == (3,)
    args = launched["args"]
    # args: cache, slots, rows, source_row_map, stride_block, stride_head, stride_token, stride_dim, ...
    if is_hnd:
        assert args[5] == cache.stride(1)
        assert args[6] == cache.stride(2)
    else:
        assert args[5] == cache.stride(2)
        assert args[6] == cache.stride(1)
    assert launched["kwargs"]["PAGE_SIZE"] == 128
    assert launched["kwargs"]["NUM_HEADS"] == 2
    assert launched["kwargs"]["WIDTH"] == 64


def test_unified_allocate_kv_cache_uses_connector_resolved_hnd_without_env_override(monkeypatch) -> None:
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, FullAttentionSpec, KVCacheGroupSpec
    from vllm_ascend.models.qwen4_exp.cache_config import get_qwen4_exp_kv_cache_config
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend
    from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2

    # Ensure no environment override requests HND.
    monkeypatch.setattr("vllm.envs.VLLM_KV_CACHE_LAYOUT", "NHD")

    main_spec = FullAttentionSpec(
        block_size=256,
        num_kv_heads=2,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    raw_spec = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    compressed_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    gdn_spec = MambaSpec(
        block_size=128,
        shapes=((64, 4), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
    )
    qsa_layer = "language_model.model.layers.3.self_attn.attn"
    raw_layer = "language_model.model.layers.3.self_attn.indexer.raw_key_cache"
    compressed_layer = "language_model.model.layers.3.self_attn.indexer.compressed_key_cache"
    gdn_layer = "language_model.model.layers.0.linear_attn"
    kv_cache_groups = [
        KVCacheGroupSpec([qsa_layer], main_spec),
        KVCacheGroupSpec([raw_layer], raw_spec),
        KVCacheGroupSpec([compressed_layer], compressed_spec),
        KVCacheGroupSpec([gdn_layer], gdn_spec),
    ]
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=3,
            prefix_cache_retention_interval=None,
            kv_cache_layout=None,
        ),
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnectorV2"),
    )
    kv_cache_config = get_qwen4_exp_kv_cache_config(vllm_config, kv_cache_groups, available_memory=1 << 30)
    assert kv_cache_config is not None
    # Simulate connector-selected HND resolved onto KVCacheConfig without env override.
    kv_cache_config.kv_cache_layout = KVCacheLayout.LBHNC

    block_sizes = [128, raw_spec.block_size, 128, gdn_spec.block_size]
    layers = {
        qsa_layer: SimpleNamespace(get_attn_backend=lambda: AscendQSABackend),
        raw_layer: SimpleNamespace(get_attn_backend=lambda: AscendQSAIndexerBackend),
        compressed_layer: SimpleNamespace(get_attn_backend=lambda: AscendQSAIndexerBackend),
        gdn_layer: SimpleNamespace(get_attn_backend=lambda: AscendGDNAttentionBackend),
    }
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})

    _, shared_layers, attn_groups = attn_utils_v2._resolve_cache_attention_groups(
        vllm_config, kv_cache_config, block_sizes
    )
    caches = attn_utils_v2.unified_allocate_kv_cache(
        kv_cache_config,
        torch.device("cpu"),
        kv_cache_config.kv_cache_layout,
        block_sizes,
        attn_groups=attn_groups,
        shared_layers=shared_layers,
    )

    key_cache, value_cache = caches[qsa_layer]
    (raw_cache,) = caches[raw_layer]
    (compressed_cache,) = caches[compressed_layer]
    expected_pages = kv_cache_config.num_blocks * (main_spec.block_size // 128)
    assert tuple(key_cache.shape) == (expected_pages, 2, 128, main_spec.head_size)
    assert tuple(value_cache.shape) == (expected_pages, 2, 128, main_spec.head_size_v)
    # Indexer caches remain [B, N, 1, D] even when main QSA uses HND.
    assert tuple(raw_cache.shape) == (kv_cache_config.num_blocks, raw_spec.block_size, 1, raw_spec.head_size)
    assert tuple(compressed_cache.shape) == (expected_pages, 32, 1, compressed_spec.head_size)
