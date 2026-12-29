# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 indexer pages must follow the kernel block table."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm import envs as vllm_envs
from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block_from_builder
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.core import kv_cache_config_builder as builder_module
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.minimax_m3 import MiniMaxM3SparseAttention
from vllm_ascend.models.minimax_m3.msa_m3 import (
    AscendMiniMaxM3IndexerBackend,
    AscendMiniMaxM3IndexerCache,
    AscendMiniMaxM3SparseBackend,
    get_indexer_cp_size,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import get_kv_cache_coordinator
from vllm_ascend.worker.v2 import attn_utils


@pytest.mark.parametrize(
    ("scheduler_block_size", "indexer_cp_size", "expected_pages"),
    [(128, 1, 2), (256, 1, 4), (512, 1, 8), (256, 2, 2), (512, 4, 2), (512, 2, 4), (1024, 4, 4)],
)
@pytest.mark.parametrize("scale_dim", [0, 1])
def test_indexer_views_split_scheduler_blocks_into_kernel_pages(
    scheduler_block_size, indexer_cp_size, expected_pages, scale_dim
):
    name = "model.layers.3.self_attn.indexer.k_cache"
    spec = AscendSFAIndexerCacheSpec(
        block_size=scheduler_block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8 if scale_dim else torch.bfloat16,
        tokens_per_state=indexer_cp_size,
        scale_dim=scale_dim,
        scale_dtype=torch.float32,
        indexer_cp_size=indexer_cp_size,
    )
    expected_page_bytes = expected_pages // 2 * 128 * (128 * spec.dtype.itemsize + scale_dim * 4)
    assert spec.block_size == scheduler_block_size
    assert spec.page_size_bytes == expected_page_bytes
    total_bytes = 2 * expected_page_bytes
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=total_bytes,
                layers=[name],
                layer_stride=total_bytes,
                block_stride=expected_page_bytes,
                offset=0,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        layer_names=[name],
        backend=AscendMiniMaxM3IndexerBackend,
    )
    from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

    backing = torch.zeros(total_bytes, dtype=torch.int8)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", lambda: SimpleNamespace(kv_transfer_config=None))
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendMiniMaxM3IndexerBackend)}
    _, bound = allocate_and_bind_kv_caches(
        config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [128],
        layers,
        allocate=lambda _size: backing,
    )
    cache = bound[name]

    key = cache[0]
    assert key.shape == (expected_pages, 128, 128)
    assert key.dtype == spec.dtype
    assert key.data_ptr() == backing.data_ptr()
    if scale_dim:
        scale = cache[1]
        assert scale.shape == (expected_pages, 128, 1)
        assert scale.dtype == torch.float32
        assert scale.data_ptr() == key.data_ptr() + key[0].nbytes
        assert key.stride(0) * key.element_size() == scale.stride(0) * scale.element_size() == (
            key[0].nbytes + scale[0].nbytes
        )
        key.fill_(5)
        assert torch.count_nonzero(scale) == 0
        scale.fill_(3.0)
        assert torch.all(key == 5)
    else:
        assert len(cache) == 1
        assert key.is_contiguous()


def _minimax_groups(config, tp):
    args = dict(num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    attention = SimpleNamespace(
        num_kv_heads=1, head_dim=128, kv_cache_torch_dtype=torch.bfloat16, kv_cache_dtype="auto"
    )
    shards = tp if config.attention_config.indexer_decode_cp else 1
    specs = {
        "main": MiniMaxM3SparseAttention.get_kv_cache_spec(attention, config),
        "draft": SlidingWindowSpec(block_size=128, sliding_window=128, **args),
        "main.index_cache": AscendSFAIndexerCacheSpec(
            block_size=128 * shards, indexer_cp_size=shards, tokens_per_state=shards, max_tp_shards=shards, **args
        ),
    }
    assert specs["main"].block_size == (
        128 * shards if config.scheduler_config.disable_hybrid_kv_cache_manager else 128
    )
    draft = specs["draft"]
    specs = {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    specs["draft"] = SlidingWindowManager.layer_config(draft, sliding_window=128)
    return AscendKVCacheConfigBuilder().get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)


def _config(tp, max_len):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_len,
            use_mla=False,
            supports_kv_cache_grouping=False,
            hf_config=SimpleNamespace(model_type="minimax_m3", architectures=["MiniMaxM3SparseForCausalLM"]),
            hf_text_config=SimpleNamespace(
                model_type="minimax_m3_vl_text", num_hidden_layers=1, index_n_heads=4, layer_types=["minimax_m3_sparse"]
            ),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            max_dcp_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=tp,
            cp_kv_cache_interleave_size=128,
        ),
        max_in_flight_tokens=512,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            prefix_match_unit=None,
            enable_prefix_caching=True,
            block_size=128,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            prefix_cache_retention_interval=None,
            num_gpu_blocks_override=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None, indexer_decode_cp=True),
        kv_transfer_config=None,
        additional_config={},
        quant_config=None,
    )


@pytest.mark.parametrize(
    "cache_dtype,dtype,cache_format",
    [
        ("auto", torch.bfloat16, "native"),
        ("fp8", torch.float8_e4m3fn, "native"),
        ("fp8", torch.float8_e4m3fn, "a8c4"),
        ("int8", torch.int8, "native"),
    ],
)
def test_minimax_msa_component_layout(monkeypatch, cache_dtype, dtype, cache_format):
    layer = SimpleNamespace(
        num_kv_heads=1,
        head_dim=128,
        kv_cache_torch_dtype=dtype,
        kv_cache_dtype=cache_dtype,
        main_kv_cache_format=cache_format,
    )
    runtime = _config(1, 8192)
    runtime.speculative_config = None
    runtime.parallel_config.pipeline_parallel_size = 1
    layout = KVCacheLayout.LBHNC
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

    layer.get_attn_backend = lambda: AscendMiniMaxM3SparseBackend
    with set_current_vllm_config(runtime):
        spec = MiniMaxM3SparseAttention.get_kv_cache_spec(layer, runtime)
        builder = AscendKVCacheConfigBuilder()
        layers = {"msa": FullAttentionManager.layer_config(spec)}
        groups = builder.get_kv_cache_groups(runtime, layers, resolve_dcp_interleave=False)
        config = builder.get_kv_cache_config_from_groups(runtime, groups, 3)
        _, bound = allocate_and_bind_kv_caches(config, torch.device("cpu"), layout, [128], {"msa": layer}, runtime)
        k, v, *scales = bound["msa"]
    assert k.shape == v.shape == (3, 128, 1, 80 if cache_format == "a8c4" else 128)
    assert v.data_ptr() - k.data_ptr() == k[0].nbytes
    assert k.stride(0) == v.stride(0) == spec.page_size_bytes // dtype.itemsize
    if dtype == torch.int8:
        (scale,) = scales
        assert scale.data_ptr() == v.data_ptr() + v[0].nbytes
    else:
        assert not scales


@pytest.mark.parametrize(
    "cache_dtype,dtype,head_size,page_bytes",
    [
        ("int8", torch.int8, 128, 16896),
        ("mxfp4", torch.uint8, 64, 8704),
    ],
)
def test_unpaired_indexer_cp_unified_pages(monkeypatch, cache_dtype, dtype, head_size, page_bytes):
    runtime = _config(4, 8192)
    runtime.speculative_config = None
    runtime.parallel_config.pipeline_parallel_size = 1
    layout = KVCacheLayout.LBHNC
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.compilation_config = SimpleNamespace(static_forward_context={})
    with set_current_vllm_config(runtime):
        indexer = AscendMiniMaxM3IndexerCache(
            head_dim=128, prefix="indexer", kv_cache_dtype=cache_dtype, kv_cache_torch_dtype=dtype
        )
        builder = AscendKVCacheConfigBuilder()
        layers = {"indexer": indexer.get_kv_cache_config(runtime)}
        spec = layers["indexer"].spec
        assert spec.contiguous_cache_components
        assert AscendMiniMaxM3IndexerBackend.uses_contiguous_cache_components(spec)
        assert not AscendMiniMaxM3IndexerBackend.uses_contiguous_cache_components(
            replace(spec, contiguous_cache_components=False)
        )
        groups = builder.get_kv_cache_groups(runtime, layers, resolve_dcp_interleave=False)
        config = builder.get_kv_cache_config_from_groups(runtime, groups, 3)
        assert config.kv_cache_tensors[0].block_stride == page_bytes
        from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

        _, bound = allocate_and_bind_kv_caches(
            config, torch.device("cpu"), layout, [128], {"indexer": indexer}, runtime
        )
        key, scale = bound["indexer"]
    assert key.shape == (3, 128, head_size)
    assert key.is_contiguous() and scale.is_contiguous()
    assert scale.data_ptr() == key.data_ptr() + key.nbytes
    assert key.nbytes + scale.nbytes == 3 * page_bytes


@pytest.mark.parametrize("layout", [KVCacheLayout.BLNHC, KVCacheLayout.BLHNC])
def test_minimax_rejects_block_outer_layouts(monkeypatch, layout):
    runtime = _config(4, 8192)
    runtime.cache_config.kv_cache_layout = None
    runtime.cache_config.enable_extensible_kv_cache = False
    backends = [AscendMiniMaxM3SparseBackend, AscendMiniMaxM3IndexerBackend, AscendAttentionBackend]
    supported = get_supported_kv_cache_layouts(backends)
    assert supported == [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC]
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", layout.name)
    with pytest.raises(ValueError, match=layout.name):
        resolve_kv_cache_layout(runtime, [[item.name for item in supported]])


@pytest.mark.parametrize("direct_pull", [False, True])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
def test_minimax_m3_dspark_shares_bf16_pages(monkeypatch, direct_pull, layout):
    monkeypatch.setattr(
        builder_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    runtime = _config(4, 8192)
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.parallel_config.pipeline_parallel_size = 1
    runtime.scheduler_config.disable_hybrid_kv_cache_manager = direct_pull
    runtime.speculative_config = SimpleNamespace(method="dspark")
    if direct_pull:
        runtime.kv_transfer_config = KVTransferConfig(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            kv_connector_extra_config={"use_ascend_direct": True},
        )
    args = dict(block_size=128, num_kv_heads=1, head_size=128)
    msa = SimpleNamespace(num_kv_heads=1, head_dim=128, kv_cache_torch_dtype=torch.bfloat16, kv_cache_dtype="auto")
    owner_spec = MiniMaxM3SparseAttention.get_kv_cache_spec(msa, runtime)
    window = SlidingWindowManager.layer_config(AttentionSpec(**args, dtype=torch.bfloat16), sliding_window=4096)
    draft_layer = SimpleNamespace(
        is_draft_layer=True,
        sliding_window=4096,
        get_attn_backend=lambda: AscendAttentionBackend,
        get_kv_cache_config=lambda _: window,
    )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: {"draft": draft_layer})
    with set_current_vllm_config(runtime):
        draft_config = attn_utils.get_kv_cache_layer_configs(runtime)["draft"]
    assert draft_config.is_draft
    specs = {
        "indexer": AscendSFAIndexerCacheSpec(
            block_size=1024, indexer_cp_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8
        ),
        "c8": AscendMiniMaxM3Int8CacheSpec(**args, dtype=torch.int8),
        **{f"bf16.{i}": owner_spec for i in range(6)},
    }
    layers = {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    layers.update({f"draft.{i}": draft_config for i in range(5)})
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, layers, resolve_dcp_interleave=False)
    config = builder.get_kv_cache_config_from_groups(runtime, groups, 3)
    assert groups[0].block_size == groups[1].block_size == 1024
    assert groups[1].manager_config == layers["draft.0"].manager_config
    assert config.dspark_draft_only_group_ids == (1,)
    pairs = {f"draft.{i}": f"bf16.{i}" for i in range(5)}
    assert groups[1].backing_layers == pairs
    owner, indexer, _, draft = config.kv_cache_tensors
    assert draft == replace(owner, layers=list(pairs))
    assert indexer.block_stride == specs["indexer"].page_size_bytes
    assert owner.size == 3 * builder._get_pool_bytes_per_block(runtime, groups) == 3 * groups[0].page_size_bytes

    from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

    assert config.kv_transfer_config is runtime.kv_transfer_config
    monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", lambda: runtime)
    layers_by_name = {name: SimpleNamespace(get_attn_backend=lambda: AscendMiniMaxM3SparseBackend) for name in layers}
    layers_by_name["indexer"] = SimpleNamespace(get_attn_backend=lambda: AscendMiniMaxM3IndexerBackend)
    layers_by_name.update(
        {name: SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend) for name in pairs}
    )
    with set_current_vllm_config(runtime):
        _, caches = allocate_and_bind_kv_caches(
            config, torch.device("cpu"), layout, [128, 128], layers_by_name, runtime
        )

    index_key = caches["indexer"][0]
    c8_key, c8_value, c8_scale = caches["c8"]
    assert index_key.shape == (6, 128, 64)
    assert index_key.untyped_storage().data_ptr() == c8_key.untyped_storage().data_ptr()
    assert c8_value.data_ptr() - c8_key.data_ptr() == c8_key[0].nbytes
    assert c8_scale.dtype == torch.float32
    assert c8_scale.data_ptr() == c8_value.data_ptr() + c8_value[0].nbytes
    draft_head_axis = 1 if layout == KVCacheLayout.LBHNC else 2
    for name, target in pairs.items():
        k, v = caches[name]
        assert k.data_ptr() == caches[target][0].data_ptr()
        assert v.data_ptr() == caches[target][1].data_ptr() == k.data_ptr() + k[0].nbytes
        assert k.squeeze(draft_head_axis).stride() == caches[target][0].squeeze(2).stride()
        assert v.squeeze(draft_head_axis).stride() == caches[target][1].squeeze(2).stride()
        assert k.stride(0) == v.stride(0) == 2 * k[0].numel()
        caches[target][0][1].fill_(1)
        v[0].fill_(2)
        assert torch.all(k[1] == 1)

    scheduler_cache = replace(config, kv_cache_tensors=[])
    coordinator = get_kv_cache_coordinator(
        scheduler_cache,
        max_model_len=8192,
        max_in_flight_tokens=512,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=1024,
        scheduler_block_size=1024,
    )
    target_blocks, window_blocks = coordinator.allocate_new_blocks("request", 1024, 1024)
    assert target_blocks[0].block_id != window_blocks[0].block_id

    incompatible = replace(draft_config, spec=replace(draft_config.spec, num_kv_heads=2))
    assert builder_module._get_shared_backing_groups(runtime, layers | {"draft.0": incompatible}) is None
    if direct_pull:
        extras = runtime.kv_transfer_config.kv_connector_extra_config
        extras["use_ascend_direct"] = False
        assert builder_module._get_shared_backing_groups(runtime, layers) is None
        extras.update(use_ascend_direct=True, use_layerwise=True)
        assert builder_module._get_shared_backing_groups(runtime, layers) is None
        extras["use_layerwise"] = False
        runtime.kv_transfer_config.kv_role = "kv_producer"
    else:
        runtime.scheduler_config.disable_hybrid_kv_cache_manager = True
    assert builder_module._get_shared_backing_groups(runtime, layers) is None


@pytest.mark.parametrize(
    "model_type,layout",
    [("minimax_m3_text", KVCacheLayout.LBNHC), ("minimax_m3_vl_text", KVCacheLayout.LBHNC)],
)
def test_minimax_multi_group_pool_budget(model_type, layout):
    config = _config(2, 8192)
    config.model_config.hf_text_config.model_type = model_type
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    groups = _minimax_groups(config, tp=2)
    assert len(groups) > 1 and not builder_module.get_shared_backing_layers(groups)

    builder = AscendKVCacheConfigBuilder()
    budget = _pool_bytes_per_block_from_builder(builder, config, groups)
    built = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=5)
    assert budget == max(group.page_size_bytes for group in groups)
    assert {tensor.size for tensor in built.kv_cache_tensors} == {built.num_blocks * budget}


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC, KVCacheLayout.LBNHC])
def test_minimax_dcp_physical_page_budget(tp, enabled, layout, monkeypatch):
    config = _config(tp, 131073)
    config.attention_config.indexer_decode_cp = enabled
    hybrid = layout != KVCacheLayout.BLHNC
    config.scheduler_config.disable_hybrid_kv_cache_manager = not hybrid
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    shards = tp if enabled else 1
    groups = _minimax_groups(config, tp)
    layouts = {name: spec for group in groups for name, spec in get_group_layer_layouts(group).items()}
    by_name = {name: group for group in groups for name in group.layer_names}
    page_bytes = 128 * 128 * torch.bfloat16.itemsize
    if not hybrid:
        assert len(groups) == 1 and all(s.block_size == 128 * shards for s in layouts.values())
        assert {name: spec.page_size_bytes for name, spec in layouts.items()} == {
            "main": 2 * shards * page_bytes,
            "draft": 2 * shards * page_bytes,
            "main.index_cache": page_bytes,
        }
    else:
        assert by_name["draft"] is not by_name["main"]
        assert layouts["main"].block_size == layouts["draft"].block_size == layouts["draft"].sliding_window == 128
        assert issubclass(by_name["main"].manager_cls, FullAttentionManager)
        assert issubclass(by_name["draft"].manager_cls, SlidingWindowManager)
        if layout == KVCacheLayout.LBNHC:
            assert by_name["main"] is not by_name["main.index_cache"]
            assert layouts["main.index_cache"].block_size == 256 * shards
            assert layouts["main"].page_size_bytes == layouts["main.index_cache"].page_size_bytes == 2 * page_bytes
    built = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, groups, 5)
    scheduler_cache = replace(built, kv_cache_tensors=[])
    assert scheduler_cache.num_blocks == built.num_blocks == 5
    config.cache_config.block_size = min(spec.block_size for spec in layouts.values())
    assert get_indexer_cp_size(config) == shards  # Final scheduling spans may exceed the initial 128-token page.
    if not hybrid:
        assert resolve_kv_cache_block_sizes(scheduler_cache, config) == (128 * shards, 128 * shards)
    assert all(
        tensor.block_stride >= layouts[name].page_size_bytes
        for tensor in built.kv_cache_tensors
        for name in tensor.layers
    )
    if layout == KVCacheLayout.LBNHC:
        from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

        layers_by_name = {
            "main": SimpleNamespace(get_attn_backend=lambda: AscendMiniMaxM3SparseBackend),
            "draft": SimpleNamespace(get_attn_backend=lambda: AscendAttentionBackend),
            "main.index_cache": SimpleNamespace(get_attn_backend=lambda: AscendMiniMaxM3IndexerBackend),
        }
        monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", lambda: config)
        _, caches = allocate_and_bind_kv_caches(
            built, torch.device("cpu"), layout, [128] * len(built.kv_cache_groups), layers_by_name, config
        )
        assert {v.untyped_storage().data_ptr() for views in caches.values() for v in views} == {
            caches["main"][0].untyped_storage().data_ptr()
        }
        for name, views in caches.items():
            assert sum(v.nbytes for v in views) == 5 * layouts[name].page_size_bytes
    assert config.parallel_config.decode_context_parallel_size == 1


@pytest.mark.parametrize("tp", [2, 4])
def test_minimax_group_admission_prefix_reuse_and_recycling(tp):
    config = _config(tp, 512)
    plan = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, _minimax_groups(config, tp), 8)
    plan = replace(plan, kv_cache_tensors=[])
    block_size = 128 * tp
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=plan,
        max_model_len=512,
        max_in_flight_tokens=512,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
    )
    pool = coordinator.block_pool
    (manager,) = coordinator.single_type_managers
    assert manager.block_pool is pool and manager._null_block is pool.null_block
    capacity = pool.get_num_free_blocks()
    block_count = 512 // block_size
    assert coordinator.get_num_blocks_to_allocate("cold", 512, ([],), 0, 0, 0, 512) == block_count
    (blocks,) = coordinator.allocate_new_blocks("cold", 512, 512)
    assert pool.get_num_free_blocks() == capacity - block_count
    hashes = [n.to_bytes(4, "big") for n in range(block_count)]
    request = SimpleNamespace(request_id="cold", block_hashes=hashes)
    pool.cache_full_blocks(request, blocks, 0, block_count, block_size, 0)
    coordinator.free(request)
    hits, length, *_ = coordinator.find_longest_cache_hit(hashes, 512)
    assert length == 512 and hits == (blocks,)
    coordinator.allocate_new_computed_blocks("reuse", hits, 512, 0, num_tokens_main_model=512)
    assert all(b.ref_cnt == 1 for group in hits for b in group)
    request.request_id = "reuse"
    coordinator.free(request)
    assert pool.get_num_free_blocks() == capacity and coordinator.reset_prefix_cache()
    assert coordinator.find_longest_cache_hit(hashes, 512)[1] == 0
