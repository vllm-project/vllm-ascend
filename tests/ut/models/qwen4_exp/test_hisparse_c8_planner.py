# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.config.kv_transfer import KVTransferConfig

from vllm_ascend.models.qwen4_exp.cache_config import qsa_cold_range, validate_qsa_c8_hisparse_transfer


def test_resident_c8_is_local_and_bounded():
    transfer = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"qsa_resident_max_len": 18432},
    )
    config = SimpleNamespace(
        kv_transfer_config=transfer,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(max_model_len=18432),
    )
    validate_qsa_c8_hisparse_transfer(config)
    assert qsa_cold_range(config) == (0, 0)
    transfer.kv_connector_extra_config.update(qsa_cold_pages=72)
    assert qsa_cold_range(config) == (64, 136)
    config.model_config.max_model_len += 1
    with pytest.raises(ValueError, match="max_model_len"):
        validate_qsa_c8_hisparse_transfer(config)
    config.model_config.max_model_len -= 1
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix"):
        validate_qsa_c8_hisparse_transfer(config)
    config.cache_config.enable_prefix_caching = False
    transfer.kv_connector = "MultiConnector"
    with pytest.raises(ValueError, match="standalone"):
        validate_qsa_c8_hisparse_transfer(config)


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"qsa_cold_pages": 6}, "qsa_resident_max_len"),
        ({"qsa_resident_max_len": 18432, "qsa_cold_pages": 7}, "multiple of 6"),
        ({"qsa_resident_max_len": 18432, "qsa_cold_start": -1, "qsa_cold_pages": 6}, "nonnegative"),
        ({"qsa_resident_max_len": 18432, "qsa_cold_start": 72, "qsa_cold_pages": 72}, "tail page"),
    ],
)
def test_qsa_cold_range_rejects_invalid_config(extra, reason):
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector", kv_role="kv_consumer", kv_connector_extra_config=extra
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(max_model_len=18432),
    )
    with pytest.raises(ValueError, match=reason):
        validate_qsa_c8_hisparse_transfer(config)


@pytest.mark.parametrize("cache_format", ["int8_c8", "mxfp8_c8"])
def test_c8_hisparse_plans_bf16_carrier_for_host_resident_and_hot(monkeypatch, cache_format):
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.hisparse.layout import create_hisparse_layout, get_hisparse_page_layer_configs
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVQuantMode,
        MLAAttentionSpec,
        SparseCacheRole,
        compute_layout_strides,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.core.kv_cache_compat import bridge_attention_layout
    from vllm_ascend.hisparse.layout import HISPARSE_DEVICE_SUFFIX
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAInt8C8Spec, QSAKVCacheFormat, QSAMXFP8Spec

    kv_format = QSAKVCacheFormat(cache_format)
    local_heads, total_heads, head_dim, block_size, record_bytes = 2, 4, 256, 128, 544
    physical_row_bytes = local_heads * record_bytes
    local_page_bytes = block_size * physical_row_bytes
    template = AttentionSpec(
        block_size=block_size,
        num_kv_heads=local_heads,
        head_size=head_dim,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    layer_config = FullAttentionManager.layer_config(template)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "get_kv_cache_config", lambda *_: layer_config)
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads = local_heads
    layer.head_dim = head_dim
    layer.qsa_kv_format = kv_format
    layer.index_group = SimpleNamespace(logical_topk_indices=torch.empty(1, 2051, dtype=torch.int32))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: total_heads, max_model_len=block_size),
        speculative_config=None,
        num_speculative_tokens=0,
    )
    ordinary = layer.get_kv_cache_config(config)
    ordinary_type = QSAInt8C8Spec if kv_format is QSAKVCacheFormat.INT8_C8 else QSAMXFP8Spec
    assert isinstance(ordinary.spec, ordinary_type) and bridge_attention_layout(ordinary) is ordinary.spec

    layer.hisparse_cache = object()
    carrier = torch.empty(1, local_heads, block_size, record_bytes // 2, dtype=torch.bfloat16)
    layer.bind_kv_cache(carrier)
    assert layer.kv_cache is carrier and getattr(layer, "mxfp_v_scale", None) is None

    source = layer.get_kv_cache_config(config)
    spec = source.spec
    assert spec.cache_role is SparseCacheRole.SPARSE
    assert spec.is_index_group_leader and spec.topk_buffer_width == 2051
    assert spec.dtype is torch.bfloat16 and spec.kv_quant_mode is KVQuantMode.NONE
    assert spec.num_heads == local_heads and spec.state_content_size_bytes == record_bytes
    assert spec.page_size_bytes == local_page_bytes
    assert compute_layout_strides(spec, 3, 1, KVCacheLayout.BLNHC)[2:] == (record_bytes, physical_row_bytes, 1)

    indexer = FullAttentionManager.layer_config(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=132,
            dtype=torch.int8,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        )
    )
    page_configs = get_hisparse_page_layer_configs(config, {"qsa": source, "indexer": indexer})
    assert page_configs[f"qsa{HISPARSE_DEVICE_SUFFIX}"].spec.page_size_bytes == local_page_bytes
    hot = page_configs["qsa.hisparse_hot"].spec
    assert hot.page_size_bytes == local_page_bytes and hot.get_block_stride_alignment() == physical_row_bytes

    source_group = KVCacheGroup.from_layers({"qsa": source}, host_resident=True)
    layout = create_hisparse_layout(config, [source_group], host_budget=3 * block_size * total_heads * record_bytes)
    assert not layout.shared_host_pool
    assert layout.host_num_blocks == 3 and layout.host_block_stride == local_page_bytes


@pytest.mark.parametrize(
    ("role", "backend", "layerwise", "allowed"),
    [
        ("kv_consumer", "memfabric", False, True),
        ("kv_producer", "memfabric", False, False),
        ("kv_both", "memfabric", False, False),
        ("kv_consumer", "mooncake", False, False),
        ("kv_consumer", "memfabric", True, False),
    ],
)
def test_c8_hisparse_requires_decode_memfabric_pull(role, backend, layerwise, allowed):
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_role": role},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_connector_extra_config": {"transfer_backend": backend, "use_layerwise": layerwise},
                },
            ]
        },
    )
    config = SimpleNamespace(kv_transfer_config=transfer)
    if allowed:
        validate_qsa_c8_hisparse_transfer(config)
    else:
        with pytest.raises(NotImplementedError, match="Decode-side Mooncake MemFabric Pull"):
            validate_qsa_c8_hisparse_transfer(config)


@pytest.mark.parametrize(("pages", "expected_stride"), [(1, 852992), (6, 887808)])
def test_hisparse_mtp_dense_draft_manager_and_kernel_pages(monkeypatch, pages, expected_stride):
    from vllm.config.cache import CacheConfig
    from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block, get_kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.hisparse.layout import _build_hisparse_kv_cache_tensors
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
    from vllm.v1.worker.utils import (
        AttentionGroup,
        allocate_kv_cache,
        map_kv_caches_to_kernel_blocks,
        prepare_kernel_block_sizes,
    )

    from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQwen4ExpQSAAttention
    from vllm_ascend.worker.v2 import attn_utils

    cache_config = CacheConfig()
    cache_config.block_size = 1664  # Hybrid GDN/QSA manager block on A5 TP2.
    cache_config.kv_cache_layout = "BLNHC"
    cfg = SimpleNamespace(
        cache_config=cache_config,
        attention_config=SimpleNamespace(hisparse_config={}),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    )
    if pages == 6:
        cache_config.enable_prefix_caching = False
        cfg.model_config = SimpleNamespace(max_model_len=132096)
        cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"qsa_resident_max_len": 132096},
        )
    draft = AscendQwen4ExpQSAAttention.__new__(AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(draft)
    draft.is_draft_layer = True
    draft.hisparse_cache = None
    draft.attn_backend = AscendQSABackend
    draft.kv_cache_torch_dtype = torch.bfloat16
    draft.kv_cache_dtype = "auto"
    draft.num_kv_heads = 1
    draft.head_dim = 256
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: {"draft": draft})
    configs = attn_utils.get_kv_cache_layer_configs(cfg)
    assert configs["draft"].is_draft
    # Reproduce the A5 shared pool's 544-byte C8 row alignment on a larger
    # companion page. This alone gives an 852448-byte stride, which cannot
    # address the draft K/V planes in whole 512-byte rows.
    configs["other"] = FullAttentionManager.layer_config(
        AttentionSpec(block_size=1664, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, block_stride_alignment=544)
    )
    groups = get_kv_cache_groups(cfg, configs)
    gid, group = next((i, g) for i, g in enumerate(groups) if "draft" in g.layer_names)
    spec = group.kv_cache_specs["draft"]
    assert group.block_size == spec.block_size == 128 * pages
    assert spec.num_head_slots == 2
    assert spec.get_block_stride_alignment() == 512 * pages

    layout = cache_config.get_resolved_kv_cache_layout()
    stride = _get_kv_cache_bytes_per_block(groups, layout)
    assert stride == expected_stride
    tensors = _build_hisparse_kv_cache_tensors(groups, 3, 3 * stride, layout, stride)
    config = KVCacheConfig(3, tensors, groups)
    attention = AttentionGroup(AscendQSABackend, ["draft"], spec, gid, kernel_block_size=128)
    kernel_sizes = prepare_kernel_block_sizes(config, [[attention] if i == gid else [] for i in range(len(groups))])
    caches = allocate_kv_cache(config, torch.device("cpu"), layout, kernel_sizes)
    backing = caches["draft"]
    prepare_hisparse_cache_views(config, caches, {"draft": draft})
    cache = map_kv_caches_to_kernel_blocks(caches, [attention])["draft"]
    draft.bind_kv_cache(cache)
    key, value = draft.kv_cache
    assert key.shape == value.shape == (3 * pages, 128, 1, 256)
    assert key.stride(0) == value.stride(0) == stride // (key.element_size() * pages)
    assert key.stride(0) % (draft.num_kv_heads * draft.head_dim) == 0
    assert key[pages].data_ptr() - key[0].data_ptr() == stride
    assert value[2].data_ptr() - key[2].data_ptr() == 128 * 256 * key.element_size()
    key[0, 127].fill_(3)
    value[0, 127].fill_(5)
    key[1, 0].fill_(7)
    assert (key[0, 127] == 3).all() and (value[0, 127] == 5).all() and (key[1, 0] == 7).all()
    if pages == 6:
        # The scheduler permutes physical blocks. An MTP2 verification may
        # cross both the last page of a block and the start of the next one.
        attention.kernel_block_table = torch.empty((1, 1, 12), dtype=torch.int32)
        attention.kernel_block_offsets = torch.arange(6, dtype=torch.int32)
        table = attention.map_to_kernel_block_table(torch.tensor([[2, 1]], dtype=torch.int32))
        assert table.tolist() == [list(range(12, 18)) + list(range(6, 12))]
        for page, row, code in [(17, 127, 13), (6, 0, 14), (6, 1, 15), (6, 0, 16)]:
            key[page, row].fill_(code)
            value[page, row].fill_(-code)
        assert key[12].data_ptr() == backing[2].data_ptr()
        assert value[17, -1].data_ptr() + 512 <= backing[2].data_ptr() + stride
        assert key[17, 127, 0, 0] == 13 and value[6, 0, 0, 0] == -16 and key[6, 1, 0, 0] == 15

    # The ordinary P/dense model keeps its original manager block.
    cfg.attention_config.hisparse_config = None
    assert attn_utils.get_kv_cache_layer_configs(cfg)["draft"].spec.block_size == 1664


def test_mixed_indexer_stride_fits_bf16_draft():
    from vllm.config.attention import HiSparseConfig
    from vllm.config.cache import CacheConfig
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroupRole, MLAAttentionSpec, SparseCacheRole

    from vllm_ascend.models.qwen4_exp.cache_config import align_qsa_indexer_pages

    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "BLNHC"
    config = SimpleNamespace(
        cache_config=cache_config,
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        model_config=SimpleNamespace(max_model_len=32, hf_text_config=SimpleNamespace(index_topk=4)),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
        max_in_flight_tokens=4,
    )
    base = dict(block_size=4, num_kv_heads=1, dtype=torch.bfloat16)
    indexer = dict(**base, cache_role=SparseCacheRole.INDEXER, block_stride_alignment=MultipleOf(4))
    specs = {
        "source": MLAAttentionSpec(**base, head_size=15, cache_role=SparseCacheRole.SPARSE, is_index_group_leader=True),
        "target": MLAAttentionSpec(**indexer, head_size=8),
        "draft": MLAAttentionSpec(**indexer, head_size=16),
        "companion": AttentionSpec(**base, head_size=28, block_stride_alignment=16),
    }
    # A 480-byte pool block divides into five 96-byte slots at the average
    # page width. Only three slots fit when the draft needs 128 bytes.
    layers = {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    planned = align_qsa_indexer_pages(layers)
    assert layers["target"].spec.page_size_bytes == 64
    assert planned["target"].spec.page_size_bytes == planned["draft"].spec.page_size_bytes == 128
    assert planned["source"] is layers["source"]
    assert align_qsa_indexer_pages(planned) is planned
    groups = get_hisparse_kv_cache_groups(config, planned)
    assert groups is not None
    (group,) = (g for g in groups if g.role == KVCacheGroupRole.HISPARSE_INDEXER)
    assert _pool_bytes_per_block(config, groups) == 480
    assert all(spec.page_size_bytes >= spec.unpadded_page_size_bytes for spec in group.kv_cache_specs.values())


@pytest.mark.parametrize("capacity", [0, 896, 1824, 2048, -32, 31, True, 4096, None])
def test_qsa_lru_capacity(capacity):
    extra = {"qsa_resident_max_len": 134144, "qsa_cold_start": 256, "qsa_cold_pages": 426, "qsa_lru_groups": capacity}
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="HiSparseConnector", kv_role="kv_consumer", kv_connector_extra_config=extra
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(max_model_len=134144),
    )
    if capacity in (0, 896, 1824, 2048):
        validate_qsa_c8_hisparse_transfer(config)
        if not capacity:
            return
        extra["qsa_cold_pages"] = 60
    with pytest.raises(ValueError, match="qsa_lru_groups"):
        validate_qsa_c8_hisparse_transfer(config)
