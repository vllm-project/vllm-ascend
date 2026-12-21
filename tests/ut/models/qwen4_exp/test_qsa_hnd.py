# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import CacheConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
from vllm_ascend.models.qwen4_exp import cache_config, gbsa, gbsa_union
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend
from vllm_ascend.ops.triton.qwen4_exp import qsa as triton_qsa


def _make_qsa_pages(layout: str, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = torch.bfloat16
    dtype_size = 2
    kernel_size, head_size, num_blocks, manager_block_size = 128, 256, 3, 256
    page_bytes = kernel_size * heads * head_size * dtype_size
    block_stride = (manager_block_size // kernel_size) * 2 * page_bytes
    backing = torch.zeros(num_blocks * block_stride, dtype=torch.int8)

    return cache_config.make_qsa_kernel_page_cache(
        backing,
        dtype=dtype,
        num_blocks=num_blocks,
        manager_block_size=manager_block_size,
        kernel_block_size=kernel_size,
        num_kv_heads=heads,
        head_size=head_size,
        head_size_v=head_size,
        storage_offset=0,
        block_stride=block_stride,
        kv_cache_layout=layout,
    )


@pytest.mark.parametrize(("tp_size", "expected_layout"), [(1, "BLHNC"), (2, "BLNHC")])
def test_qsa_mooncake_layout_and_transfer_shape_without_env_override(monkeypatch, tp_size, expected_layout) -> None:
    monkeypatch.setattr(cache_config.envs_vllm, "VLLM_KV_CACHE_LAYOUT", None)
    monkeypatch.setattr(KVConnectorFactory, "get_connector_class", lambda _: MooncakeConnectorV2)
    config: Any = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=False,
            architecture="Qwen4ExpForConditionalGeneration",
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
            get_num_kv_heads=lambda parallel: 2 // parallel.tensor_parallel_size,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        cache_config=CacheConfig(),
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnectorV2"),
    )
    supported = [layout.name for layout in AscendQSABackend.supported_kv_cache_layouts()]
    layout = resolve_kv_cache_layout(config, [supported])
    assert layout.name == expected_layout

    heads = 2 // tp_size
    spec = FullAttentionSpec(block_size=256, num_kv_heads=heads, head_size=256, head_size_v=256, dtype=torch.bfloat16)
    for cache in _make_qsa_pages(layout.name, heads):
        shape = MooncakeBaseConnectorWorker._get_transfer_block_shape(spec, cache, layout.name)
        assert shape == (heads, 128, 256)


@pytest.mark.parametrize(
    ("layout", "expected_shape"),
    [
        ("NHD", (6, 128, 2, 256)),
        ("HND", (6, 2, 128, 256)),
        ("LBHNC", (6, 2, 128, 256)),
        ("BLHNC", (6, 2, 128, 256)),
    ],
)
def test_make_qsa_kernel_page_cache_respects_kv_layout(layout: str, expected_shape: tuple[int, ...]) -> None:
    key, value = _make_qsa_pages(layout, heads=2)
    assert tuple(key.shape) == expected_shape
    assert tuple(value.shape) == expected_shape
    # Interleaved K/V page stride is always 2 * page_elems regardless of HND vs NHD.
    expected_page_stride = 2 * 128 * 2 * 256
    assert key.stride(0) == expected_page_stride
    assert value.stride(0) == expected_page_stride
    assert value.data_ptr() - key.data_ptr() == expected_page_stride * key.element_size() // 2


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


def test_reshape_kv_cache_v2_uses_connector_resolved_hnd_without_env_override(monkeypatch) -> None:
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, KVCacheGroupSpec
    from vllm_ascend.models.qwen4_exp.cache_config import get_qwen4_exp_kv_cache_config
    from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2

    # Ensure no environment override requests HND.
    monkeypatch.setattr(cache_config.envs_vllm, "VLLM_KV_CACHE_LAYOUT", "NHD")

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
    kv_cache_groups = [
        KVCacheGroupSpec(["language_model.model.layers.3.self_attn.attn"], main_spec),
        KVCacheGroupSpec(["language_model.model.layers.3.self_attn.indexer.raw_key_cache"], raw_spec),
        KVCacheGroupSpec(["language_model.model.layers.3.self_attn.indexer.compressed_key_cache"], compressed_spec),
        KVCacheGroupSpec(["language_model.model.layers.0.linear_attn"], gdn_spec),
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
    kv_cache_config.kv_cache_layout = KVCacheLayout.BLHNC

    block_sizes = [
        128 if any(name.endswith(".self_attn.attn") for name in group.layer_names) else group.kv_cache_spec.block_size
        for group in kv_cache_config.kv_cache_groups
    ]
    backend = SimpleNamespace(
        get_kv_cache_shape=lambda blocks, block, heads, size: (2, blocks, block, heads, size),
    )
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(attn_utils_v2, "is_c8_mxfp_kv_quant", lambda *_: False)
    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: None)

    raw = attn_utils_v2._allocate_kv_cache(kv_cache_config, {}, torch.device("cpu"))
    groups = [
        SimpleNamespace(
            kernel_block_size=None,
            kv_cache_group_id=i,
            kv_cache_spec=group.kv_cache_spec,
            layer_names=group.layer_names,
            backend=backend,
        )
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
    ]
    caches = attn_utils_v2._reshape_kv_cache_v2(groups, raw, "auto", block_sizes, {}, kv_cache_config)

    qsa_layer = "language_model.model.layers.3.self_attn.attn"
    key_cache, value_cache = caches[qsa_layer]
    expected_pages = kv_cache_config.num_blocks * (main_spec.block_size // 128)
    assert tuple(key_cache.shape) == (expected_pages, 2, 128, main_spec.head_size)
    assert tuple(value_cache.shape) == (expected_pages, 2, 128, main_spec.head_size_v)


def test_use_hnd_kv_cache_layout_reads_resolved_vllm_config_without_env(monkeypatch) -> None:
    from vllm.v1.kv_cache_layout import KVCacheLayout

    monkeypatch.setattr(cache_config.envs_vllm, "VLLM_KV_CACHE_LAYOUT", "NHD")
    resolved_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        )
    )
    monkeypatch.setattr(cache_config, "get_current_vllm_config_or_none", lambda: resolved_cfg)
    assert cache_config.use_hnd_kv_cache_layout() is True
