# mypy: disable-error-code="operator, union-attr"
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


def _groups(manager_block_size: int = 256) -> list[KVCacheGroupSpec]:
    sources = [
        "model.layers.11.self_attn",
        "model.layers.47.self_attn",
        "model.mtp.layers.48.self_attn",
    ]
    main = FullAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=1,
        head_size=64,
        head_size_v=64,
        dtype=torch.bfloat16,
    )
    gdn = MambaSpec(
        block_size=128,
        shapes=((64, 4), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
    )
    page_bytes = max(main.page_size_bytes, gdn.page_size_bytes)
    if main.page_size_bytes < page_bytes:
        main = replace(main, page_size_padded=page_bytes)
    if gdn.page_size_bytes < page_bytes:
        gdn = replace(gdn, page_size_padded=page_bytes)
    raw = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=32,
        head_size_v=0,
        dtype=torch.bfloat16,
        page_size_padded=page_bytes,
    )
    compressed = MLAAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=1,
        head_size=32,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        page_size_padded=page_bytes,
    )
    ple = MambaSpec(
        block_size=128,
        shapes=((128, 5),),
        dtypes=(torch.bfloat16,),
        tp_replicated=True,
        page_size_padded=page_bytes,
    )
    hidden = HiddenStateCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=page_bytes,
    )
    raw_sources = [sources[2], sources[0], sources[1]]
    compressed_sources = [sources[1], sources[2], sources[0]]
    return [
        KVCacheGroupSpec([f"{source}.attn" for source in sources], main),
        KVCacheGroupSpec([f"{source}.indexer.raw_key_cache" for source in raw_sources], raw),
        KVCacheGroupSpec([f"{source}.indexer.compressed_key_cache" for source in compressed_sources], compressed),
        KVCacheGroupSpec(["model.layers.0.linear_attn", "model.layers.1.linear_attn"], gdn),
        KVCacheGroupSpec(["model.ple"], ple),
        KVCacheGroupSpec(["model.cache_only_layers.0"], hidden),
    ]


def _make_runtime(
    text_model_type: str = "qwen4_exp_text",
    outer_model_type: str = "qwen4_exp",
    layout: KVCacheLayout = KVCacheLayout.BLNHC,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=outer_model_type),
            hf_text_config=SimpleNamespace(model_type=text_model_type),
            supports_kv_cache_grouping=False,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("text_model_type", "outer_model_type"),
    [
        ("qwen4_exp_text", "qwen4_exp"),
        ("qwen4_exp", "qwen4_exp"),
        ("qwen4_exp_mtp", "qwen4_exp"),
    ],
)
def test_qwen4_exp_builder_delegates_to_upstream_vllm_planning(text_model_type, outer_model_type) -> None:
    runtime = _make_runtime(text_model_type, outer_model_type)
    specs = {name: group.kv_cache_spec for group in _groups() for name in group.layer_names}

    builder = AscendKVCacheConfigBuilder()
    default_builder = planning.DefaultKVCacheConfigBuilder()

    groups = builder.get_kv_cache_groups(runtime, specs)
    expected_groups = default_builder.get_kv_cache_groups(runtime, specs)
    assert groups == expected_groups

    pool_bytes = builder._get_pool_bytes_per_block(runtime, groups)
    expected_pool_bytes = default_builder._get_pool_bytes_per_block(runtime, groups)
    assert pool_bytes == expected_pool_bytes

    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    expected_config = default_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert config.num_blocks == expected_config.num_blocks == 3
    assert config.kv_cache_groups == expected_config.kv_cache_groups
    assert config.kv_cache_tensors == expected_config.kv_cache_tensors


def test_qwen4_exp_worker_without_qsa_uses_unified_allocation(monkeypatch) -> None:
    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend

    runtime = _make_runtime()
    gdn_group = next(
        group
        for group in _groups()
        if isinstance(group.kv_cache_spec, MambaSpec) and not group.kv_cache_spec.tp_replicated
    )
    second_gdn_group = KVCacheGroupSpec(
        [f"model.layers.{index + 2}.linear_attn" for index in range(len(gdn_group.layer_names))],
        gdn_group.kv_cache_spec,
    )
    groups = [gdn_group, second_gdn_group]

    builder = AscendKVCacheConfigBuilder()
    default_builder = planning.DefaultKVCacheConfigBuilder()
    pool_bytes = builder._get_pool_bytes_per_block(runtime, groups)
    expected_pool_bytes = default_builder._get_pool_bytes_per_block(runtime, groups)
    assert pool_bytes == expected_pool_bytes == len(gdn_group.layer_names) * gdn_group.kv_cache_spec.page_size_bytes

    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    expected_config = default_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    assert config.num_blocks == expected_config.num_blocks == 3
    assert config.kv_cache_tensors == expected_config.kv_cache_tensors
    assert {tensor.size for tensor in config.kv_cache_tensors} == {3 * pool_bytes}

    all_names = [name for group in groups for name in group.layer_names]
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendGDNAttentionBackend) for name in all_names}
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})

    caches = attn_utils_v2.allocate_kv_cache_main(config, torch.device("cpu"), None, [128, 128])

    assert set(caches) == set(all_names)
    first, second = (caches[name][0] for name in gdn_group.layer_names)
    other_first, other_second = (caches[name][0] for name in second_gdn_group.layer_names)
    assert first.shape == second.shape == other_first.shape == other_second.shape == (3, 64, 4)
    assert len({tensor.untyped_storage().data_ptr() for tensor in (first, second, other_first, other_second)}) == 1
    assert first.data_ptr() != second.data_ptr()
    assert other_first.data_ptr() != other_second.data_ptr()
    assert first.data_ptr() == other_first.data_ptr()
    assert second.data_ptr() == other_second.data_ptr()


def _plan_qsa_runtime_cache(monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend, AscendQSAIndexerBackend
    from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

    runtime = _make_runtime(text_model_type, outer_model_type)
    specs = {}
    layers = {}
    base_groups = _groups(manager_block_size)
    page_bytes = max(group.kv_cache_spec.page_size_bytes for group in base_groups)
    for group in base_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, HiddenStateCacheSpec):
            backend = CacheOnlyAttentionBackend
        elif isinstance(spec, MambaSpec):
            backend = AscendPLEBackend if spec.tp_replicated else AscendGDNAttentionBackend
            if spec.tp_replicated:
                spec = replace(spec, shapes=((3, 5),), page_size_padded=page_bytes)
        elif isinstance(spec, CircularBufferSpec):
            backend = AscendQSAIndexerBackend
            spec = replace(spec, head_size=44, page_size_padded=page_bytes)
        elif isinstance(spec, MLAAttentionSpec):
            backend = AscendQSAIndexerBackend
            spec = replace(spec, block_size=manager_block_size, dtype=indexer_dtype, page_size_padded=page_bytes)
        else:
            backend = AscendQSABackend
            spec = AscendQSABackend.customize_spec(spec)
        for name in group.layer_names:
            specs[name] = spec
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)

    builder = AscendKVCacheConfigBuilder()
    default_builder = planning.DefaultKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, specs)
    assert groups == default_builder.get_kv_cache_groups(runtime, specs)
    num_blocks = 3
    config = builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks)
    expected_config = default_builder.get_kv_cache_config_from_groups(runtime, groups, num_blocks)
    assert config.kv_cache_tensors == expected_config.kv_cache_tensors

    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})
    attn_groups = [[] for _ in groups]
    for group in attn_utils_v2._get_cache_attention_groups(config, layers, {}):
        attn_groups[group.kv_cache_group_id].append(group)
    kernel_sizes = prepare_ascend_kernel_block_sizes(config, attn_groups)
    return runtime, config, kernel_sizes


@pytest.mark.parametrize(
    ("text_model_type", "outer_model_type", "manager_block_size", "indexer_dtype"),
    [
        ("qwen4_exp_text", "qwen4_exp", 384, torch.float8_e4m3fn),
        ("qwen4_exp", "qwen4_exp", 128, torch.bfloat16),
        ("qwen4_exp_mtp", "qwen4_exp", 256, torch.bfloat16),
    ],
)
def test_qsa_unified_allocation_preserves_runtime_views(
    monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype
) -> None:
    _, config, kernel_sizes = _plan_qsa_runtime_cache(
        monkeypatch, text_model_type, outer_model_type, manager_block_size, indexer_dtype
    )
    num_blocks = config.num_blocks
    allocator_calls = []
    allocate = attn_utils_v2.unified_allocate_kv_cache

    def record_unified_allocation(config, device, layout, block_sizes):
        allocator_calls.append(config)
        return allocate(config, device, layout, block_sizes)

    monkeypatch.setattr(attn_utils_v2, "unified_allocate_kv_cache", record_unified_allocation)
    caches = attn_utils_v2.allocate_kv_cache_main(config, torch.device("cpu"), None, kernel_sizes)
    assert allocator_calls == [config]
    source = "model.layers.11.self_attn"
    keys, values = caches[f"{source}.attn"]
    raw = caches[f"{source}.indexer.raw_key_cache"]
    compressed = caches[f"{source}.indexer.compressed_key_cache"]
    conv, ssm = caches["model.layers.0.linear_attn"]
    (ple,) = caches["model.ple"]
    hidden = caches["model.cache_only_layers.0"]
    kernel_pages = num_blocks * (manager_block_size // 128)
    assert keys.shape == values.shape == (kernel_pages, 128, 1, 64)
    assert values.data_ptr() - keys.data_ptr() == keys[0].nbytes
    if manager_block_size > 128:
        assert keys.stride(0) * keys.element_size() == 2 * keys[0].nbytes
    assert raw.shape == (num_blocks, 8, 1, 44)
    assert compressed.shape == (kernel_pages, 32, 1, 32)
    assert compressed.dtype == indexer_dtype
    assert conv.shape == (num_blocks, 64, 4) and ssm.shape == (num_blocks, 128, 128)
    assert ple.shape == (num_blocks, 3, 5)
    assert hidden.shape == (num_blocks, 1, 128, 64)
    components = (keys, values, raw, compressed, conv, ssm, ple, hidden)
    assert len({component.untyped_storage().data_ptr() for component in components}) == 1


def _qsa_page_test_config(manager_block_size):
    groups = _groups(manager_block_size)
    runtime_config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            block_size=manager_block_size,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
            max_model_len=4096,
            get_num_attention_heads=lambda _: 1,
            is_mm_prefix_lm=False,
            rswa_window=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            cudagraph_mode=CUDAGraphMode.NONE,
            max_cudagraph_capture_size=None,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, cp_kv_cache_interleave_size=1),
        speculative_config=None,
        num_speculative_tokens=0,
        use_v2_model_runner=True,
    )
    return groups, runtime_config


def _qsa_page_test_layers(specs, runtime_config):
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend

    layers = {}
    for name, spec in specs.items():
        if isinstance(spec, HiddenStateCacheSpec):
            backend = CacheOnlyAttentionBackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
        elif isinstance(spec, MambaSpec):
            backend = AscendPLEBackend if spec.tp_replicated else AscendGDNAttentionBackend
            layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
        elif isinstance(spec, CircularBufferSpec):
            layers[name] = SimpleNamespace(get_attn_backend=lambda: qsa.AscendQSAIndexerBackend)
        elif isinstance(spec, MLAAttentionSpec):
            layers[name] = qsa.AscendQSACompressedKeyCache(
                head_size=spec.head_size,
                dtype=spec.dtype,
                prefix=name,
                cache_config=runtime_config.cache_config,
                compress_ratio=4,
                vllm_config=runtime_config,
            )
        else:
            layers[name] = SimpleNamespace(get_attn_backend=lambda: qsa.AscendQSABackend)
    return layers


def _qsa_page_boundary_metadata(manager_block_size, block_table):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    locs = torch.tensor([0, 8], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=locs,
        query_start_loc_cpu=locs,
        seq_lens=torch.tensor([manager_block_size + 4], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=8,
        max_query_len=8,
        max_seq_len=manager_block_size + 4,
        block_table_tensor=block_table,
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        is_prefilling=torch.zeros(1, dtype=torch.bool),
    )
    common._token_to_req_indices_cache = torch.zeros(8, dtype=torch.int32)
    return common


def _assert_qsa_compressed_page_boundary(cache, metadata, manager_table, manager_block_size):
    keys_per_page = cache.shape[1]
    for token_row, manager_id in zip((3, 7), manager_table[0].tolist(), strict=True):
        position = manager_block_size - 4 + token_row
        page_column, row = divmod(position // 4, keys_per_page)
        block = int(metadata.block_table[0, page_column])
        expected_slot = manager_id * (manager_block_size // 4) + (position % manager_block_size) // 4
        slot = int(metadata.slot_mapping[token_row])
        assert slot == expected_slot
        block_idx, row_in_block = divmod(slot, keys_per_page)
        written = cache[block_idx, row_in_block]
        written.fill_(token_row + 1)
        selected = cache[block, row]
        assert selected.data_ptr() == written.data_ptr()
        torch.testing.assert_close(selected, torch.full_like(selected, token_row + 1))


def test_qsa_raw_cache_binds_keys_and_rope_positions(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    runtime_config, config, kernel_sizes = _plan_qsa_runtime_cache(
        monkeypatch, "qwen4_exp_text", "qwen4_exp", 256, torch.bfloat16
    )
    runtime_config.cache_config.cache_dtype = "auto"
    runtime_config.cache_config.block_size = 256
    runtime_config.__dict__.update(compilation_config=SimpleNamespace(static_forward_context={}))
    caches = attn_utils_v2.allocate_kv_cache_main(config, torch.device("cpu"), None, kernel_sizes)
    raw_name = next(
        name
        for group in config.kv_cache_groups
        for name in group.layer_names
        if name.endswith(".raw_key_cache")
    )
    raw_layer = qsa.QSARawKeyCache(
        head_size=32,
        dtype=caches[raw_name].dtype,
        prefix=raw_name,
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        cache_rope_positions=True,
        vllm_config=runtime_config,
    )
    bind_kv_cache_to_layers({raw_name: caches[raw_name]}, {raw_name: raw_layer})
    assert raw_layer.key_cache.shape == (3, 8, 1, 32)
    assert raw_layer.rope_position_cache.shape == (3, 8, 1, 3)
    assert raw_layer.key_cache.untyped_storage().data_ptr() == caches[raw_name].untyped_storage().data_ptr()
    positions = torch.tensor([2**40, 2**40 + 1, 2**40 + 2], dtype=torch.int64)
    raw_layer.rope_position_cache[2, 7, 0] = positions
    torch.testing.assert_close(raw_layer.rope_position_cache[2, 7, 0], positions)


@pytest.mark.parametrize(
    ("manager_block_size", "kernel_block_size"),
    [(256, 128), (384, 128), (768, 128), (512, 512)],
)
def test_compressed_qsa_builder_and_cache_use_matching_pages(monkeypatch, manager_block_size, kernel_block_size):
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.models.qwen4_exp import qsa
    from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

    groups, runtime_config = _qsa_page_test_config(manager_block_size)
    config = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(runtime_config, groups, num_blocks=3)
    specs = {name: group.kv_cache_spec for group in groups for name in group.layer_names}
    layers = _qsa_page_test_layers(specs, runtime_config)
    compressed_group = groups[2]
    spec = compressed_group.kv_cache_spec
    monkeypatch.setattr(attn_utils_v2, "get_current_vllm_config", lambda: runtime_config)
    monkeypatch.setattr(attn_utils_v2, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils_v2, "get_shared_kv_cache_layers", lambda _: {})
    monkeypatch.setattr(attn_utils_v2, "enable_sfa", lambda _: False)
    name = compressed_group.layer_names[0]
    layer = layers[name]
    pcp_layer = qsa.AscendPCPQSACompressedKeyCache(
        head_size=spec.head_size,
        dtype=spec.dtype,
        prefix=f"{name}.pcp",
        cache_config=runtime_config.cache_config,
        compress_ratio=4,
        vllm_config=runtime_config,
    )
    attn_groups = attn_utils_v2._get_cache_attention_groups(config, layers, {})
    grouped: list[list[AttentionGroup]] = [[] for _ in config.kv_cache_groups]
    for attn_group in attn_groups:
        grouped[attn_group.kv_cache_group_id].append(attn_group)
    group = grouped[2][0]
    block_sizes = prepare_ascend_kernel_block_sizes(config, grouped)
    if kernel_block_size == 512:
        assert group.backend is qsa.AscendQSACompressedKeyBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSACompressedKeyBackend
        assert block_sizes[2] == manager_block_size
    else:
        assert group.backend is qsa.AscendQSAIndexerBackend
        assert pcp_layer.get_attn_backend() is qsa.AscendPCPQSAIndexerBackend
    group.create_metadata_builders(runtime_config, torch.device("cpu"), kernel_block_size=block_sizes[2])
    builder = group.get_metadata_builder(0)
    caches = attn_utils_v2.allocate_kv_cache_main(config, torch.device("cpu"), None, block_sizes)
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    bind_kv_cache_to_layers({name: caches[name]}, {name: layer})
    assert layer.kv_cache is caches[name]
    keys_per_page = kernel_block_size // 4
    factor = manager_block_size // kernel_block_size
    assert layer.kv_cache.shape == (3 * factor, keys_per_page, 1, spec.head_size)
    assert builder.storage_block_size == keys_per_page
    assert layer.kv_cache.untyped_storage().data_ptr() == caches[name].untyped_storage().data_ptr()
    manager = torch.tensor([[2, 0]], dtype=torch.int32)
    virtual = (manager.unsqueeze(-1) * factor + torch.arange(factor)).flatten(1).to(torch.int32)
    common = _qsa_page_boundary_metadata(manager_block_size, manager)
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata", qsa.qsa_indexer._build_qsa_metadata_torch)
    metadata = group.build_metadata(common)
    torch.testing.assert_close(metadata.block_table, virtual)
    _assert_qsa_compressed_page_boundary(layer.kv_cache, metadata, manager, manager_block_size)


def test_hidden_state_cache_views_support_zero_layer_stride() -> None:
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    names = ["model.cache_only_layers.0", "model.cache_only_layers.1"]
    num_blocks = 3
    spec = HiddenStateCacheSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    offset = 64
    block_stride = spec.page_size_bytes
    backing_size = offset + num_blocks * block_stride
    descriptor = KVCacheTensor(
        size=backing_size,
        layers=names,
        layer_stride=0,
        block_stride=block_stride,
        offset=offset,
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[descriptor],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec)],
    )
    layers = {name: SimpleNamespace(get_attn_backend=lambda: CacheOnlyAttentionBackend) for name in names}
    backing = torch.zeros(backing_size, dtype=torch.int8)
    attn_groups = attn_utils_v2._get_cache_attention_groups(config, layers, {}, [spec.block_size])

    caches = attn_utils_v2.create_kv_cache_runtime_views(
        config,
        backing,
        attn_groups,
        [spec.block_size],
        {},
    )

    first, second = caches[names[0]], caches[names[1]]
    assert first.shape == second.shape == (num_blocks, 2, 16, 8)
    assert first.dtype == second.dtype == torch.bfloat16
    assert first.stride() == second.stride() == (block_stride // first.element_size(), 16 * 8, 8, 1)
    assert first.data_ptr() == second.data_ptr() == backing.data_ptr() + offset
    first[1, 1, 3].fill_(5)
    assert torch.all(second[1, 1, 3] == 5)
