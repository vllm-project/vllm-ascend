# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _max_memory_usage_bytes_from_groups,
    _pool_bytes_per_block,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import validate_hisparse_pd_config
from vllm_ascend.hisparse.binding import _bind_dspark_views, _quantized_indexer_views
from vllm_ascend.hisparse.dspark import plan_hisparse_draft_groups
from vllm_ascend.hisparse.layout import get_group_layer_layouts, get_hybrid_sfa_hisparse_groups


def runtime():
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32768, hf_config=SimpleNamespace(index_topk=2048)),
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=8192, eager_host_mirror=True)
        ),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            mamba_cache_mode="align",
        ),
        max_in_flight_tokens=4096,
    )


@pytest.mark.parametrize("with_draft", [False, True])
def test_hybrid_hisparse_preserves_native_indexer_and_target_groups(with_draft):
    config = runtime()
    if not with_draft:
        config.speculative_config = None
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        cache_role=SparseCacheRole.INDEXER,
        cache_sparse_li_c8=True,
        scale_dim=1,
        scale_dtype=torch.float16,
    )
    source = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        cache_role=SparseCacheRole.SPARSE,
        state_content_bytes=656,
        block_stride_alignment=128 * 656,
        is_index_group_leader=True,
    )
    state = MambaSpec(
        block_size=128,
        shapes=((32, 64), (16, 64, 64)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    specs = {"target.main": source, "target.indexer": indexer, "target.kda": state}
    drafts = (
        {
            f"draft.{i}": FullAttentionSpec(
                block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, is_draft=True
            )
            for i in range(3)
        }
        if with_draft
        else {}
    )
    groups = get_hybrid_sfa_hisparse_groups(config, {**specs, **drafts})
    assert groups is not None
    assert [group.layer_names for group in groups if group.host_resident] == [["target.main"]]
    placed = {
        name: spec
        for group in groups
        if not group.host_resident
        for name, spec in get_group_layer_layouts(group).items()
    }
    assert placed["target.indexer"].block_size == 128
    assert placed["target.kda"] == state
    assert isinstance(groups[-1].kv_cache_spec, MambaSpec)
    assert all(placed[name].is_draft for name in drafts)
    fixed = [group for group in groups if all(name not in drafts for name in group.layer_names)]
    baseline = plan_hisparse_draft_groups(config, fixed, drafts, optimize=False)
    builder = DefaultKVCacheConfigBuilder()
    assert _max_memory_usage_bytes_from_groups(builder, config, groups) <= _max_memory_usage_bytes_from_groups(
        builder, config, baseline
    )
    consumer = SimpleNamespace(is_kv_consumer=True)
    cache = KVCacheConfig(2, [], groups, hisparse_host_num_blocks=16)
    validate_hisparse_pd_config(consumer, cache)
    extra_target = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    cache.kv_cache_groups.append(KVCacheGroupSpec(["unclassified"], extra_target))
    with pytest.raises(ValueError, match="Only recurrent states and BF16 draft"):
        validate_hisparse_pd_config(consumer, cache)


def test_hisparse_draft_views_share_strided_storage_with_offsets():
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=16, dtype=torch.bfloat16, is_draft=True)
    config = KVCacheConfig(2, [], [KVCacheGroupSpec(["draft"], spec)])
    storage = torch.zeros(2 * 10000, dtype=torch.bfloat16)
    cache = storage.as_strided((2, 1, 128, 32), (10000, 4096, 32, 1), storage_offset=256)
    backend = SimpleNamespace(
        uses_contiguous_cache_components=True,
        get_kv_cache_shape=lambda blocks, tokens, heads, width: (2, blocks, heads, tokens, width),
    )
    caches = {"draft": cache}
    _bind_dspark_views(config, caches, {"draft": SimpleNamespace(get_attn_backend=lambda: backend)})
    key, value = caches["draft"]
    assert key.stride(0) == value.stride(0) == 10000
    assert key.storage_offset() == 256
    assert value.storage_offset() == 256 + 128 * 16
    value[1].fill_(5)
    assert storage[10000 + value.storage_offset()].item() == 5
    assert key.count_nonzero().item() == 0


@pytest.mark.parametrize("fallback", [None, "local", "prefix", "dcp", "tp", "remote", "unverified_loader", "plugin"])
def test_kimi_hisparse_indexer_manager_geometry(fallback):
    config = runtime()
    config.model_config.hf_config.model_type = "kimi_k31"
    config.model_config.max_model_len = 140000
    config.cache_config.enable_prefix_caching = fallback == "prefix"
    config.cache_config.mamba_cache_mode = "none"
    config.parallel_config.decode_context_parallel_size = 2 if fallback == "dcp" else 1
    children = [
        {"kv_connector": "HiSparseConnector"},
        {"kv_connector": "DecodeBenchConnector", "kv_connector_module_path": "pure_d_synthetic_connector"},
        {"kv_connector": "PreemptOffloadConnector"},
    ]
    if fallback == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif fallback == "unverified_loader":
        children[1].pop("kv_connector_module_path")
    elif fallback == "plugin":
        children[0]["kv_connector_module_path"] = "third_party"
    elif fallback == "remote":
        children.append({"kv_connector": "MooncakeConnectorV1"})
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MultiConnector", kv_connector_extra_config={"connectors": children}
    )
    if fallback == "local":
        config.kv_transfer_config = SimpleNamespace(kv_connector="HiSparseConnector")
        fallback = None
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        cache_role=SparseCacheRole.INDEXER,
        cache_sparse_li_c8=True,
        scale_dim=1,
        scale_dtype=torch.float16,
        block_stride_alignment=128,
        page_size_padded=16640,
    )
    source = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.int8,
        cache_role=SparseCacheRole.SPARSE,
        state_content_bytes=656,
        block_stride_alignment=128 * 656,
        is_index_group_leader=True,
    )
    state = MambaSpec(block_size=140000, shapes=((6, 36864), (96, 128, 128)), dtypes=(torch.bfloat16, torch.float32))
    specs = {
        **{f"main.{i}": source for i in range(24)},
        **{f"index.{i}": indexer for i in range(24)},
        **{f"kda.{i}": state for i in range(69)},
    }
    groups = get_hybrid_sfa_hisparse_groups(config, specs)
    layers = {name: spec for group in groups for name, spec in get_group_layer_layouts(group).items()}
    assert layers["main.0"].block_size == 128
    assert layers["kda.0"].block_size == 140000
    packed = layers["index.0"]
    assert packed.hisparse_pages_per_block == (1 if fallback else 16)
    assert packed.block_size == 128 * packed.hisparse_pages_per_block
    assert indexer.block_size == 128
    if fallback:
        return
    assert packed.max_num_blocks_per_req(config, 132096) == 65
    stride = _pool_bytes_per_block(config, groups)
    assert stride == 6801408
    raw = torch.zeros(2 * stride, dtype=torch.int8)
    descriptor = KVCacheTensor(
        size=raw.numel(),
        layers=[f"index.{i}" for i in range(24)],
        layer_stride=packed.page_size_bytes,
        block_stride=stride,
        offset=0,
    )
    views = create_kv_cache_views(raw, packed, 2, KVCacheLayout.BLHNC, descriptor, packed.block_size)
    # Exercise the first and last layers of both adjacent manager blocks.
    k0, s0 = _quantized_indexer_views(views[0], packed)
    k23, s23 = _quantized_indexer_views(views[23], packed)
    assert k0.shape == (32, 128, 1, 128)
    assert k0.stride(0) == stride // 16
    assert k0[16].data_ptr() - raw.data_ptr() == stride
    assert s23[15].data_ptr() - raw.data_ptr() == 15 * (stride // 16) + 23 * 16640 + 16384
    k23[15].fill_(5)
    s23[15].fill_(2)
    k0[16].fill_(7)
    s0[16].fill_(3)
    assert torch.all(k23[15] == 5) and torch.all(s23[15] == 2)
    assert torch.all(k0[16] == 7) and torch.all(s0[16] == 3)
    assert not k0[15].any() and not s23[16].any()


def test_hisparse_decode_bench_respects_noncontiguous_manager_blocks(monkeypatch):
    from pathlib import Path

    from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnectorMetadata
    from vllm.v1.kv_cache_interface import KVCacheGroupRole

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks" / "kimi_k3"))
    from pure_d_synthetic_connector import DecodeBenchConnector

    storage = torch.ones((64, 5), dtype=torch.int8)
    key, scale = storage[:, :2], storage[:, 3:]
    group = SimpleNamespace(role=KVCacheGroupRole.HISPARSE_INDEXER, layer_names=["indexer"], host_resident=False)
    config = SimpleNamespace(kv_cache_groups=[group], num_blocks=4)
    worker = SimpleNamespace(kv_caches={"indexer": (key, scale)})
    metadata = DecodeBenchConnectorMetadata(reqs_to_fill={"r": (([3, 1],), 4096)})
    connector = SimpleNamespace(
        _connector_metadata=metadata,
        connector_worker=worker,
        _kv_cache_config=config,
        _forward_context={"indexer": SimpleNamespace(hisparse_block_stride=1)},
        _completed_imports=set(),
    )
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: None)), raising=False
    )
    DecodeBenchConnector.start_load_kv(connector, None)
    assert DecodeBenchConnector.get_finished(connector, set()) == (None, {"r"})
    assert DecodeBenchConnector.get_finished(connector, set()) == (None, None)
    assert storage[:, 2].all()
    for view in (key, scale):
        assert view[:16].all() and view[32:48].all()
        assert not view[16:32].any() and not view[48:].any()
    metadata.reqs_to_fill["r"] = (([4],), 2048)
    with pytest.raises(ValueError, match="exceeds"):
        DecodeBenchConnector.start_load_kv(connector, None)
