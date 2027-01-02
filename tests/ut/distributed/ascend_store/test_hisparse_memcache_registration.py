# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayout,
    KVCacheTensor,
    SparseCacheRole,
)
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    MemcacheBackend,
    MmcDirect,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    aligned_hisparse_allocation_config,
    build_pool_key_namespace,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import get_bulk_by_memory_location
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views

SLAB_ALIGNMENT = 2 * 1024 * 1024


def _reserved_slab_size(logical_size: int) -> int:
    """Production reservation: registration envelope plus the worst-case base offset."""
    envelope = -(-logical_size // SLAB_ALIGNMENT) * SLAB_ALIGNMENT
    return envelope + SLAB_ALIGNMENT - 1


def _checkpoint(model, revision=None, *, model_weights=""):
    return SimpleNamespace(
        model=model,
        model_weights=model_weights,
        revision=revision,
        code_revision=None,
        dtype=torch.bfloat16,
        quantization=None,
    )


def _key_config(target, draft=None):
    return SimpleNamespace(
        model_config=target,
        cache_config=SimpleNamespace(block_size=128),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=1),
        speculative_config=SimpleNamespace(draft_model_config=draft, draft_load_config=None)
        if draft is not None
        else None,
        load_config=SimpleNamespace(load_format="auto"),
    )


def test_hisparse_pool_keys_track_checkpoint_identity():
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    config = _key_config(_checkpoint("team-a/glm", "v1"))

    def key():
        return build_pool_key_namespace(config, cache, 1, 128)

    original = key()
    assert original.startswith("hisparse-ascendstore-v1:")
    plain_cache = KVCacheConfig(2, [], [])
    for model, revision in [("team-b/glm", "v1"), ("team-a/glm", "v2")]:
        config.model_config = _checkpoint(model, revision)
        assert key() != original
        assert build_pool_key_namespace(config, plain_cache, 1, 128) == "glm"

    # Object-store staging directories and public serving aliases can change on each rank or restart.
    config.model_config = _checkpoint("/tmp/worker-1", "v1", model_weights="s3://weights/glm")
    staged = key()
    config.model_config.model = "/tmp/worker-2"
    config.model_config.served_model_name = "new-endpoint"
    assert key() == staged
    config.speculative_config = SimpleNamespace(
        draft_model_config=_checkpoint("draft/glm", "v1"), draft_load_config=None
    )
    with_draft = key()
    assert with_draft != staged
    config.speculative_config.draft_model_config.revision = "v2"
    assert key() != with_draft


@pytest.mark.parametrize("model_role", ["target", "draft"])
def test_pool_keys_use_resolved_hub_commit(model_role):
    from huggingface_hub import ResolvedRevision

    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    target, draft = _checkpoint("target"), _checkpoint("draft")
    config = _key_config(target, draft)
    checkpoint = target if model_role == "target" else draft
    checkpoint.revision = ResolvedRevision("a" * 40, initial="main")
    first = build_pool_key_namespace(config, cache, 1, 128)
    checkpoint.revision = "a" * 40
    assert build_pool_key_namespace(config, cache, 1, 128) == first
    checkpoint.revision = ResolvedRevision("b" * 40, initial="main")
    assert build_pool_key_namespace(config, cache, 1, 128) != first


@pytest.mark.parametrize("model_role", ["target", "draft"])
def test_dummy_weights_cannot_reuse_checkpoint_pool(model_role):
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    config = _key_config(_checkpoint("team/glm"), _checkpoint("team/draft"))
    loader = config.load_config
    if model_role == "draft":
        config.speculative_config.draft_load_config = loader = SimpleNamespace(load_format="auto")
    original = build_pool_key_namespace(config, cache, 1, 128)
    loader.load_format = "safetensors"
    assert build_pool_key_namespace(config, cache, 1, 128) == original
    loader.load_format = "dummy"
    assert build_pool_key_namespace(config, cache, 1, 128) != original


@pytest.mark.parametrize("model_role", ["target", "draft"])
@pytest.mark.parametrize("load_format", ["sharded_state", "runai_streamer_sharded"])
def test_hisparse_pool_keys_distinguish_shard_patterns(model_role, load_format, tmp_path):
    from safetensors.torch import load_file, save_file
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader

    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    target = _checkpoint(str(tmp_path) if model_role == "target" else "team/glm")
    draft = _checkpoint(str(tmp_path) if model_role == "draft" else "team/draft")
    config = _key_config(target, draft)
    keys = []
    for prefix, weight in [("a", 1.0), ("b", 2.0)]:
        save_file({"weight": torch.tensor([weight])}, tmp_path / f"{prefix}-rank-0-part-0.safetensors")
        pattern = f"{prefix}-rank-{{rank}}-part-{{part}}.safetensors"
        loader_config = LoadConfig(load_format=load_format, model_loader_extra_config={"pattern": pattern})
        loader = get_model_loader(loader_config)
        assert isinstance(loader, ShardedStateLoader)
        (shard,) = tmp_path.glob(loader.pattern.format(rank=0, part="*"))
        assert load_file(shard)["weight"].item() == weight
        if model_role == "target":
            config.load_config = loader_config
        else:
            config.speculative_config.draft_load_config = loader_config
        key = build_pool_key_namespace(config, cache, 1, 128)
        assert build_pool_key_namespace(config, cache, 1, 128) == key
        keys.append(key)
    assert keys[0] != keys[1]


@pytest.mark.parametrize("model_role", ["target", "draft"])
@pytest.mark.parametrize(
    ("config_attr", "field", "original", "override"),
    [
        ("hf_config", "rope_theta", 10000.0, 20000.0),
        (
            "hf_text_config",
            "rope_scaling",
            {"rope_type": "linear", "factor": 2.0},
            {"rope_type": "linear", "factor": 4.0},
        ),
        (
            "hf_text_config",
            "rope_parameters",
            {"full_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
            {"full_attention": {"rope_theta": 20000.0, "rope_type": "default"}},
        ),
        ("hf_text_config", "rms_norm_eps", 1e-6, 1e-5),
    ],
)
def test_hisparse_pool_keys_track_effective_model_config(model_role, config_attr, field, original, override):
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    target = _checkpoint("team/glm")
    draft = _checkpoint("draft/glm")
    config = _key_config(target, draft)
    model = target if model_role == "target" else draft
    config_values = {field: original}
    setattr(model, config_attr, SimpleNamespace(to_dict=lambda: config_values))
    before = build_pool_key_namespace(config, cache, 1, 128)

    config_values[field] = override

    assert build_pool_key_namespace(config, cache, 1, 128) != before
    assert build_pool_key_namespace(config, KVCacheConfig(2, [], []), 1, 128) == "glm"


def test_hisparse_pool_keys_ignore_hf_config_metadata_and_field_order():
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    model = _checkpoint("team/glm")
    config = _key_config(model)
    first_config = {
        "_name_or_path": "/tmp/worker-1",
        "text_config": {
            "_name_or_path": "/tmp/worker-1",
            "transformers_version": "5.1.0",
            "rope_parameters": {"rope_type": "linear", "factor": 2.0},
        },
    }
    second_config = {
        "text_config": {
            "rope_parameters": {"factor": 2.0, "rope_type": "linear"},
            "transformers_version": "5.2.0",
            "_name_or_path": "/tmp/worker-2",
        },
        "_name_or_path": "/tmp/worker-2",
    }
    model.hf_config = SimpleNamespace(to_dict=lambda: first_config)
    before = build_pool_key_namespace(config, cache, 1, 128)

    model.hf_config = SimpleNamespace(to_dict=lambda: second_config)

    assert build_pool_key_namespace(config, cache, 1, 128) == before
    assert first_config["_name_or_path"] == "/tmp/worker-1"
    assert second_config["_name_or_path"] == "/tmp/worker-2"


def test_relative_checkpoint_keys_follow_the_local_directory(tmp_path, monkeypatch):
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    keys = []
    for parent in (tmp_path / "team-a", tmp_path / "team-b"):
        model = parent / "weights"
        model.mkdir(parents=True)
        monkeypatch.chdir(parent)
        config = _key_config(_checkpoint("./weights"))
        relative = build_pool_key_namespace(config, cache, 1, 128)
        config.model_config.model = str(model)
        assert build_pool_key_namespace(config, cache, 1, 128) == relative
        keys.append(relative)
    assert keys[0] != keys[1]


def aligned_tensor(size: int) -> torch.Tensor:
    backing = torch.empty(size + SLAB_ALIGNMENT, dtype=torch.int8)
    offset = -backing.data_ptr() % SLAB_ALIGNMENT
    return backing[offset : offset + size]


class _DirectStore:
    direct_registration_alignment = SLAB_ALIGNMENT


@pytest.mark.parametrize("direct,hisparse", [(True, True), (True, False), (False, True)])
def test_registration_merges_offset_aliases_within_one_storage(direct, hisparse):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.m_store = _DirectStore() if direct else Mock()
    worker.use_hybrid = True
    worker._transfer_layout = SimpleNamespace(host_storage_base_ptrs=set()) if hisparse else None
    slab = aligned_tensor(2 * SLAB_ALIGNMENT)
    first, second = slab[13:30], slab[SLAB_ALIGNMENT + 29 : SLAB_ALIGNMENT + 63]
    regions: dict[int, tuple[int, int]] = {}
    for view in (first, second):
        worker._include_registration_range(regions, view, view.data_ptr(), view.numel())
    if direct and hisparse:
        start, end = slab.data_ptr(), slab.data_ptr() + slab.numel()
    else:
        start, end = first.data_ptr(), second.data_ptr() + second.numel()
    assert regions == {slab.untyped_storage().data_ptr(): (start, end)}
    if direct and hisparse:
        tracked = MagicMock(spec=dict, wraps=regions)
        worker._align_kv_ptrs(tracked)
        tracked.__iter__.assert_not_called()
    else:
        worker._align_kv_ptrs(regions)
        assert regions == {slab.untyped_storage().data_ptr(): (slab.data_ptr(), end)}


@pytest.mark.parametrize("trim_start,trim_end", [(1, 0), (0, 1)])
def test_direct_registration_rejects_padding_outside_storage(trim_start, trim_end):
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.m_store = _DirectStore()
    worker._transfer_layout = object()
    slab = aligned_tensor(SLAB_ALIGNMENT)
    start = slab.storage_offset()
    # set_ retains precisely the sliced owner, as in the Runner's device layout.
    owner = slab.untyped_storage()[start + trim_start : start + SLAB_ALIGNMENT - trim_end]
    view = torch.empty(0, dtype=torch.int8).set_(owner, 17, (32,), (1,))
    regions: dict[int, tuple[int, int]] = {}
    with pytest.raises(ValueError, match="owning cache storage"):
        worker._include_registration_range(regions, view, view.data_ptr(), view.numel())
    assert regions == {}


@pytest.fixture
def memcache_backend() -> MemcacheBackend:
    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend.store = Mock()
    backend._store_initialized = True
    backend._lazy_init = False
    backend._pending_buffers = None
    backend._checked_buffer_sizes = {}
    return backend


@pytest.mark.parametrize(
    ("misalignment", "storage_tail", "view_tail"),
    [(0, 0, 0), (1, 0, 0), (SLAB_ALIGNMENT - 1, 0, 0), (1, 4096, 0), (1, 4096, 4096)],
)
@pytest.mark.parametrize("indexer_c8", [False, True])
def test_hisparse_groups_register_with_independent_host_blocks(
    indexer_c8: bool, misalignment: int, storage_tail: int, view_tail: int
) -> None:
    pytest.importorskip("vllm.v1.hisparse.backend", reason="requires the HiSparse backend extension")
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    block_size = 128
    num_device_blocks = 4
    num_host_blocks = 5
    source_name = "model.layers.0.self_attn"
    indexer_name = "model.layers.0.indexer.k_cache"
    source_spec = AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.SPARSE,
    )
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn if indexer_c8 else torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
        cache_sparse_li_c8=indexer_c8,
        scale_dim=1 if indexer_c8 else 0,
        scale_dtype=torch.float32 if indexer_c8 else torch.int8,
    )
    hf_text_config = SimpleNamespace(index_topk=128)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=1),
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=256, eager_host_mirror=True),
        ),
        model_config=SimpleNamespace(hf_config=hf_text_config, hf_text_config=hf_text_config),
        load_config=SimpleNamespace(load_format="auto"),
        speculative_config=None,
    )
    specs = {source_name: replace(source_spec, cache_role=SparseCacheRole.SPARSE), indexer_name: indexer_spec}
    groups = get_hisparse_kv_cache_groups(
        config, {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    )
    assert groups is not None
    resident_name = groups[2].layer_names[0]
    hot_name = groups[3].layer_names[0]
    indexer_stride = 17408 if indexer_c8 else 98304
    indexer_offset = 128 if indexer_c8 else 32768
    size = num_device_blocks * indexer_stride
    host_tensor = KVCacheTensor(
        size=num_host_blocks * 32768, layers=[source_name], layer_stride=0, block_stride=32768, host_resident=True
    )
    device_tensors = [
        KVCacheTensor(size, [indexer_name], indexer_spec.page_size_bytes, indexer_stride, offset=indexer_offset),
        KVCacheTensor(size, [resident_name], 0, indexer_stride),
        KVCacheTensor(size, [hot_name], 0, indexer_stride),
    ]
    cache_config = KVCacheConfig(
        num_device_blocks, [host_tensor, *device_tensors], groups, hisparse_host_num_blocks=num_host_blocks
    )
    source = aligned_tensor(num_host_blocks * 32768).view(torch.bfloat16).view(num_host_blocks, 128, 1, 128)
    padded_size = _reserved_slab_size(size)
    backing = aligned_tensor(padded_size + misalignment + storage_tail)
    storage = backing.untyped_storage()
    begin = backing.storage_offset() + misalignment
    owner = torch.empty(0, dtype=torch.int8).set_(
        storage[begin : begin + padded_size + storage_tail], 0, (padded_size + view_tail,), (1,)
    )
    assert owner.data_ptr() % SLAB_ALIGNMENT == misalignment
    context = {source_name: SimpleNamespace(), indexer_name: SimpleNamespace()}
    allocation_config = aligned_hisparse_allocation_config(cache_config)
    with patch("vllm.v1.worker.utils.torch.zeros", return_value=owner) as allocate:
        assert [tensor.size for tensor in allocation_config.kv_cache_tensors] == [
            host_tensor.size,
            *([padded_size] * 3),
        ]
        device_config = replace(allocation_config, kv_cache_tensors=allocation_config.kv_cache_tensors[1:])
        caches = allocate_kv_cache(device_config, torch.device("cpu"), KVCacheLayout.BLHNC)
        caches[source_name] = source
        AscendHiSparseBackend().prepare_kv_cache_views(allocation_config, caches, context)
        allocate.assert_called_once_with(padded_size, dtype=torch.int8, device=torch.device("cpu"))
    raw = caches[resident_name]
    assert raw.data_ptr() == owner.data_ptr() + (-owner.data_ptr() % SLAB_ALIGNMENT)
    assert raw.storage_offset() == 0
    # The aligned storage keeps the registration tail that the allocation owns.
    assert raw.untyped_storage().nbytes() >= raw.numel() == size
    assert caches[source_name] is source
    for view in (caches[hot_name], *caches[indexer_name]):
        assert view.untyped_storage().data_ptr() == raw.data_ptr()
    assert caches[indexer_name][0].data_ptr() == raw.data_ptr() + indexer_offset
    assert [tensor.size for tensor in cache_config.kv_cache_tensors] == [host_tensor.size, *([size] * 3)]
    # The storage is an alias of the Core allocation, with no copy.
    raw[0] = 37
    assert owner[-owner.data_ptr() % SLAB_ALIGNMENT].item() == 37
    del caches[hot_name]

    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.use_recoverssm = False
    worker.kv_cache_config = cache_config
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    worker.use_kvpp = False
    worker.use_hybrid = True
    worker.use_layerwise = False
    worker.use_mla = True
    worker.use_sparse = True
    worker.tp_mismatch = False
    worker.num_kv_cache_groups = len(groups)
    worker.num_layers = 1
    worker.hf_config = SimpleNamespace(num_hidden_layers=1)
    worker.kv_cache_group_families = ["default"] * len(groups)
    worker._global_to_local_layer = {}
    worker._extra_config = {}
    worker.grouped_block_size = [128] * len(groups)
    worker.cache_transfer_granularity = 128
    worker.group_uses_align_state = [False] * len(groups)
    worker.dcp_size = 1
    worker.token_database = Mock()
    worker.m_store = Mock()
    with patch.object(worker, "_start_kv_transfer_threads"):
        worker.register_kv_caches(caches)
    assert worker.group_block_len[0] == [32768]
    assert worker.group_block_stride[0] == [32768]
    assert worker.group_block_len[1] == ([16384, 512] if indexer_c8 else [32768])
    assert worker.group_block_stride[1] == ([17408, 17408] if indexer_c8 else [98304])
    assert all(worker.group_block_len[index] == [] for index in range(2, len(groups)))
    worker.m_store.register_buffer.assert_called_once()
    (buffers,) = worker.m_store.register_buffer.call_args.args
    ptrs = [buffer.address for buffer in buffers]
    lengths = [buffer.size_bytes for buffer in buffers]
    assert worker.m_store.register_buffer.call_args.kwargs == {}
    assert [buffer for buffer in buffers if buffer.memory_location is MemoryLocation.HOST] == [
        BufferDescriptor(
            address=source.data_ptr(), size_bytes=num_host_blocks * 32768, memory_location=MemoryLocation.HOST
        )
    ]
    assert all(
        buffer.alignment_bytes == SLAB_ALIGNMENT
        for buffer in buffers
        if buffer.memory_location is MemoryLocation.DEVICE
    )
    assert lengths[ptrs.index(source.data_ptr())] == num_host_blocks * 32768
    assert worker._transfer_layout is not None
    assert worker._transfer_layout.host_memory_group_ids == frozenset({0})
    if indexer_c8:
        assert lengths[ptrs.index(raw.data_ptr())] == indexer_offset + (num_device_blocks - 1) * 17408 + 16896
    worker.kv_cache_config.kv_cache_tensors = [
        KVCacheTensor(size=5 * 32768, layers=[source_name], layer_stride=0, block_stride=32768, host_resident=True),
        KVCacheTensor(
            size=raw.numel(),
            layers=[indexer_name],
            layer_stride=0,
            block_stride=17408 if indexer_c8 else 98304,
        ),
    ]
    config.model_config = _checkpoint("team/glm")

    def pool_key():
        return build_pool_key_namespace(
            config, worker.kv_cache_config, worker.dcp_size, worker.cache_transfer_granularity
        )

    original_key = pool_key()
    worker.kv_cache_config.num_blocks += 1
    worker.kv_cache_config.hisparse_host_num_blocks += 1
    assert pool_key() == original_key
    worker.kv_cache_config.kv_cache_tensors[1].block_stride += 512
    assert pool_key() != original_key
    worker.kv_cache_config.kv_cache_tensors[1].block_stride -= 512
    replacement = replace(indexer_spec, block_size=64)
    groups[1] = replace(groups[1], block_size=64, kv_cache_specs={indexer_name: replacement})
    assert pool_key() != original_key


def test_hisparse_alignment_is_scoped_to_the_padded_allocation():
    tensor = KVCacheTensor(128, ["cache"], 0, 128)
    config = KVCacheConfig(1, [tensor], [])
    original = torch.zeros(128, dtype=torch.int8)
    caches = {"cache": original}
    prepare_hisparse_cache_views(config, caches, {})
    assert caches["cache"] is original
    with pytest.raises(ValueError, match="reserved alignment padding"):
        prepare_hisparse_cache_views(aligned_hisparse_allocation_config(config), caches, {})
    prepare_hisparse_cache_views(config, caches, {})
    assert caches["cache"] is original


@pytest.mark.parametrize("raw_view", [lambda buf: buf[1:], lambda buf: buf[::2], lambda buf: buf[:128]])
def test_hisparse_rejects_incomplete_raw_view_with_larger_storage(raw_view):
    tensor = KVCacheTensor(128, ["resident"], 0, 128)
    config = aligned_hisparse_allocation_config(KVCacheConfig(1, [tensor], []))
    reserved_bytes = config.kv_cache_tensors[0].size
    raw = raw_view(torch.empty(2 * reserved_bytes, dtype=torch.int8))
    caches = {"resident": raw}
    with pytest.raises(ValueError, match="cover the reserved slab from its base"):
        prepare_hisparse_cache_views(config, caches, {})
    assert caches["resident"] is raw
    assert config.kv_cache_tensors[0].size == reserved_bytes


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"address": 0}, "address and size"),
        ({"size_bytes": 0}, "address and size"),
        ({"alignment_bytes": 0}, "power of two"),
        ({"alignment_bytes": 3}, "power of two"),
        ({"address": 129, "alignment_bytes": 128}, "aligned to 128"),
    ],
)
def test_buffer_descriptor_rejects_invalid_geometry(overrides, message):
    with pytest.raises(ValueError, match=message):
        BufferDescriptor(**{"address": 128, "size_bytes": 32, **overrides})


def test_register_hisparse_views_requires_sized_host_pool():
    spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseHostManager

    source = KVCacheGroup.from_layers({"source": HiSparseHostManager.layer_config(spec)}, host_resident=True)
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.use_recoverssm = False
    worker.kv_cache_config = KVCacheConfig(1, [], [source])
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    worker.m_store = Mock()
    with pytest.raises(ValueError, match="Host pool must be sized"):
        worker.register_kv_caches({})
    worker.m_store.register_buffer.assert_not_called()


@pytest.mark.parametrize("failure", ["bad-indexer-shape", "bad-slab-owner", "missing-context"])
def test_hisparse_late_view_failure_leaves_all_bindings_untouched(failure):
    names = ["indexer.0", "indexer.1", "indexer.2"]
    size = 3 * 128 * 128 * torch.bfloat16.itemsize
    padded_size = _reserved_slab_size(size)
    spec = AscendSFAIndexerCacheSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
    )
    tensors = [KVCacheTensor(size, names[:2], 32768, size), KVCacheTensor(size, names[2:], 32768, size)]
    config = KVCacheConfig(
        1, tensors, [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in names})]
    )
    slab = torch.zeros(padded_size, dtype=torch.int8)
    typed = slab[:size].view(torch.bfloat16).view(3, 1, 1, 128, 128)
    original = dict(zip(names, typed.unbind(), strict=True))
    context = {name: SimpleNamespace(hisparse_block_stride=99) for name in names}
    error: type[Exception] = ValueError
    if failure == "bad-slab-owner":
        # One descriptor owns one slab, so its layers cannot move to a second
        # storage. A whole separate descriptor is still allowed.
        original[names[1]] = original[names[1]].clone()
        message = "share one backing allocation"
    elif failure == "bad-indexer-shape":
        original[names[-1]] = original[names[-1]].flatten()
        message = "Unexpected HiSparse indexer cache shape"
    else:
        del context[names[-1]]
        error = KeyError
        message = names[-1]

    caches = original.copy()
    allocation_config = aligned_hisparse_allocation_config(config)
    with pytest.raises(error, match=message):
        prepare_hisparse_cache_views(allocation_config, caches, context)
    assert all(caches[name] is original[name] for name in names)
    assert [tensor.size for tensor in allocation_config.kv_cache_tensors] == [padded_size, padded_size]
    assert all(layer.hisparse_block_stride == 99 for layer in context.values())
    assert config.kv_cache_tensors is tensors
    assert [tensor.size for tensor in tensors] == [size, size]


def test_hisparse_direct_registration_supports_separate_device_slabs() -> None:
    """GLM-5.3-Flash's request-private KPool tail may own its own device slab."""
    logical_size = 4 * 17408
    names = ["model.layers.0.indexer.k_cache", "model.layers.0.indexer.tail_cache"]
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[KVCacheTensor(logical_size, [name], 0, 17408) for name in names],
        kv_cache_groups=[],
    )
    allocation_config = aligned_hisparse_allocation_config(config)
    padded_size = _reserved_slab_size(logical_size)
    assert [tensor.size for tensor in allocation_config.kv_cache_tensors] == [padded_size] * len(names)

    caches: dict[str, torch.Tensor] = {}
    for tensor in allocation_config.kv_cache_tensors:
        (name,) = tensor.layers
        # Give each slab the alignment slack a device allocator reserves. The
        # aligned base and registration tail must both survive view rebasing.
        owner = torch.empty(tensor.size + 2 * SLAB_ALIGNMENT, dtype=torch.int8)
        storage = owner.untyped_storage()
        start = (-owner.data_ptr()) % SLAB_ALIGNMENT
        backing = storage[start : start + tensor.size + SLAB_ALIGNMENT]
        caches[name] = torch.empty(0, dtype=torch.int8).set_(backing, 0, (logical_size, 1), (1, 1))

    prepare_hisparse_cache_views(allocation_config, caches, {})

    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.m_store = _DirectStore()
    worker._transfer_layout = object()
    regions: dict[int, tuple[int, int]] = {}
    for name in names:
        cache = caches[name]
        worker._include_registration_range(regions, cache, cache.data_ptr(), cache.numel())
    assert len(regions) == len(names)
    for start, end in regions.values():
        assert start % SLAB_ALIGNMENT == 0
        assert (end - start) % SLAB_ALIGNMENT == 0
    for cache in caches.values():
        assert cache.untyped_storage().data_ptr() % SLAB_ALIGNMENT == 0
        assert cache.untyped_storage().nbytes() >= cache.numel()


def test_direct_registration_survives_misaligned_device_slab() -> None:
    """Core hands back exactly the reserved bytes, and the base may be misaligned.

    Nothing keeps a device slab on the 2 MiB registration boundary, so the
    reservation has to cover the rounding pad of the logical size *and* the
    worst-case base offset.
    """
    logical_size = 4 * 17408
    name = "model.layers.0.indexer.k_cache"
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[KVCacheTensor(logical_size, [name], 0, 17408)],
        kv_cache_groups=[],
    )
    allocation_config = aligned_hisparse_allocation_config(config)
    (tensor,) = allocation_config.kv_cache_tensors
    owner = torch.empty(tensor.size + SLAB_ALIGNMENT, dtype=torch.int8)
    storage = owner.untyped_storage()
    offset = SLAB_ALIGNMENT // 4
    backing = storage[offset : offset + tensor.size]
    caches = {name: torch.empty(0, dtype=torch.int8).set_(backing, 0, (logical_size, 1), (1, 1))}

    prepare_hisparse_cache_views(allocation_config, caches, {})

    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.m_store = _DirectStore()
    worker._transfer_layout = object()
    regions: dict[int, tuple[int, int]] = {}
    cache = caches[name]
    worker._include_registration_range(regions, cache, cache.data_ptr(), cache.numel())
    ((start, end),) = regions.values()
    assert start % SLAB_ALIGNMENT == 0
    assert (end - start) % SLAB_ALIGNMENT == 0
    assert end - start >= logical_size


def test_memcache_splits_host_and_device_batches_without_reordering(memcache_backend, caplog) -> None:
    backend = memcache_backend
    backend.store.batch_get_into_layers.side_effect = [[0, -7], [0]]

    keys = ["host", "device1", "device2"]
    addresses = [[1100], [1100], [4000]]
    sizes = [[100], [100], [100]]
    backend.store.batch_put_from_layers.return_value = [0]
    assert backend.put(keys[:1], addresses[:1], sizes[:1], memory_location=MemoryLocation.HOST) == [True]
    backend.store.batch_put_from_layers.assert_called_once_with(["host"], [[1100]], [[100]], MmcDirect.COPY_H2G.value)
    assert get_bulk_by_memory_location(
        backend,
        keys,
        addresses,
        sizes,
        memory_locations=[MemoryLocation.HOST, MemoryLocation.DEVICE, MemoryLocation.DEVICE],
    ) == [0, 0, -7]
    assert backend.store.batch_get_into_layers.call_args_list == [
        call(["device1", "device2"], [[1100], [4000]], [[100], [100]], MmcDirect.COPY_G2L.value),
        call(["host"], [[1100]], [[100]], MmcDirect.COPY_G2H.value),
    ]
    with pytest.raises(ValueError, match="memory location per key"):
        get_bulk_by_memory_location(backend, keys, addresses, sizes, memory_locations=[MemoryLocation.HOST])
    assert backend.put(keys, addresses[:1], sizes, memory_location=MemoryLocation.HOST) is False
    assert "Invalid HiSparse MemCache PUT metadata" in caplog.text


@pytest.mark.parametrize(
    ("memory_location", "direction"),
    [(MemoryLocation.HOST, MmcDirect.COPY_G2H), (MemoryLocation.DEVICE, MmcDirect.COPY_G2L)],
)
def test_memcache_bounds_each_hisparse_get_lease(memcache_backend, memory_location, direction) -> None:
    backend = memcache_backend
    backend.store.batch_get_into_layers.side_effect = [[0, 0], [-3106], [0]]
    mib = 1024 * 1024
    keys = ["one", "two", "three", "four"]
    addresses = [[1, 2], [3], [4], [5]]
    sizes = [[127 * mib, mib], [128 * mib], [130 * mib], [130 * mib]]

    assert get_bulk_by_memory_location(
        backend, keys, addresses, sizes, memory_locations=[memory_location] * len(keys)
    ) == [
        0,
        0,
        -3106,
        0,
    ]
    assert backend.store.batch_get_into_layers.call_args_list == [
        call(keys[:2], addresses[:2], sizes[:2], direction.value),
        call(keys[2:3], addresses[2:3], sizes[2:3], direction.value),
        call(keys[3:], addresses[3:], sizes[3:], direction.value),
    ]


def test_memcache_hisparse_get_sends_an_oversized_key_alone(memcache_backend) -> None:
    backend = memcache_backend
    mib = 1024 * 1024
    device_size = 130 * mib
    host_size = 257 * mib
    backend.store.batch_get_into_layers.return_value = [0]

    results = get_bulk_by_memory_location(
        backend,
        ["device1", "host1", "host-large", "device2", "host2"],
        [[1], [2], [3, 4], [5], [6]],
        [[device_size], [mib], [host_size - mib, mib], [device_size], [mib]],
        memory_locations=[
            MemoryLocation.DEVICE,
            MemoryLocation.HOST,
            MemoryLocation.HOST,
            MemoryLocation.DEVICE,
            MemoryLocation.HOST,
        ],
    )
    assert results == [0] * 5
    assert backend.store.batch_get_into_layers.call_args_list == [
        call(["device1"], [[1]], [[device_size]], MmcDirect.COPY_G2L.value),
        call(["device2"], [[5]], [[device_size]], MmcDirect.COPY_G2L.value),
        call(["host1"], [[2]], [[mib]], MmcDirect.COPY_G2H.value),
        call(["host-large"], [[3, 4]], [[host_size - mib, mib]], MmcDirect.COPY_G2H.value),
        call(["host2"], [[6]], [[mib]], MmcDirect.COPY_G2H.value),
    ]


@pytest.mark.parametrize("results", [[0], [0, 0, 0]])
def test_memcache_hisparse_get_fails_when_sdk_result_count_differs(memcache_backend, caplog, results) -> None:
    backend = memcache_backend
    backend.store.batch_get_into_layers.side_effect = [[0], results]

    result = get_bulk_by_memory_location(
        backend,
        ["host1", "device", "host2"],
        [[1], [2], [3]],
        [[100]] * 3,
        memory_locations=[MemoryLocation.HOST, MemoryLocation.DEVICE, MemoryLocation.HOST],
    )
    assert result is None
    assert "BatchResultShapeError" in caplog.text
    assert f"HiSparse Memcache GET returned {len(results)} results for 2 keys" in caplog.text


@pytest.mark.parametrize(
    ("extra_config", "kv_role"),
    [
        ({"backend": "memcache", "use_layerwise": True}, "kv_both"),
        ({"backend": "memcache"}, "kv_consumer"),
    ],
)
def test_hisparse_rejects_unsupported_store_mode(extra_config, kv_role):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector", kv_role=kv_role, kv_connector_extra_config=extra_config
        ),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    with pytest.raises(ValueError, match="requires whole-block transfers"):
        AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)


@pytest.mark.parametrize("extra_config", [{"backend": "memcache"}, {"backend": "memcache", "load_async": False}])
def test_hisparse_requires_async_store_load(extra_config):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(kv_role="kv_both", kv_connector_extra_config=extra_config),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    with pytest.raises(ValueError, match="requires load_async=true"):
        AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)


def test_hisparse_rejects_partial_chunk_saves():
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector_extra_config={"backend": "memcache", "load_async": True, "discard_partial_chunks": False},
        ),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    with pytest.raises(ValueError, match="requires discard_partial_chunks=true"):
        AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)


@pytest.fixture
def hisparse_pool(request):
    extra_config = request.param
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(rank=1),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"load_async": True, **extra_config},
        ),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    module = AscendStoreConnector.__module__
    with (
        patch(f"{module}.create_kv_pool_scheduler") as scheduler,
        patch(f"{module}.create_kv_pool_worker") as worker,
    ):
        yield config, cache, scheduler, worker


@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
@pytest.mark.parametrize("hisparse_pool", [{}, {"backend": "mooncake"}], indirect=True, ids=["default", "explicit"])
@pytest.mark.parametrize(
    "resources",
    [
        '{"comm_resource_config.link_priority":"PEER2PEER","comm_resource_config.protocol_desc":"ub_ctp"}',
        '{"comm_resource_config.protocol_desc":"ub_ctp"}',
        '{"store":{"comm_resource_config.protocol_desc":"ub_ctp"}}',
        '{"comm_resource_config.protocol_desc":"ub","store":{"comm_resource_config.protocol_desc":"ub_ctp"}}',
        '{"comm_resource_config.protocol_desc":["ub_ctp:device","ub_ctp:host"]}',
        '{"store":{"comm_resource_config.protocol_desc":["ub_ctp:host","ub_ctp:device"]}}',
    ],
)
def test_hisparse_accepts_mooncake_ub_ctp(role, hisparse_pool, resources, monkeypatch):
    monkeypatch.setenv("ASCEND_GLOBAL_RESOURCE_CONFIG", resources)
    config, cache, scheduler, worker = hisparse_pool
    with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.logger") as log:
        connector = AscendStoreConnector(config, role, cache)
    log.warning.assert_not_called()
    assert connector.backend_name == "mooncake"
    if role == KVConnectorRole.SCHEDULER:
        assert connector.connector_scheduler is scheduler.return_value
        worker.assert_not_called()
    else:
        assert connector.connector_worker is worker.return_value
        scheduler.assert_not_called()


@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
@pytest.mark.parametrize("hisparse_pool", [{}], indirect=True)
@pytest.mark.parametrize(
    "resources",
    [
        None,
        "[]",
        '{"store":null}',
        '{"store":{"comm_resource_config.protocol_desc":["ub_ctp:device"]}}',
        '{"comm_resource_config.link_priority":"PEER2PEER"}',
        '{"comm_resource_config.protocol_desc":["ub_ctp:device"]}',
        '{"comm_resource_config.protocol_desc":["ub_ctp:host"]}',
        '{"comm_resource_config.protocol_desc":"ub_ctp","store":{"comm_resource_config.qos":4}}',
        '{"comm_resource_config.link_priority":"PEER2PEER","comm_resource_config.protocol_desc":"ub"}',
    ],
)
def test_hisparse_warns_on_other_mooncake_transports(role, hisparse_pool, resources, monkeypatch):
    if resources is None:
        monkeypatch.delenv("ASCEND_GLOBAL_RESOURCE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("ASCEND_GLOBAL_RESOURCE_CONFIG", resources)
    config, cache, scheduler, worker = hisparse_pool
    with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend.logger") as log:
        AscendStoreConnector(config, role, cache)
    log.warning.assert_called_once()
    assert "ub_ctp:host and ub_ctp:device" in log.warning.call_args.args[0]
    (scheduler if role == KVConnectorRole.SCHEDULER else worker).assert_called_once()


@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
@pytest.mark.parametrize(
    ("hisparse_pool", "error"),
    [
        pytest.param({"backend": "mooncake_memfabric"}, "timed-out PUT", id="direct-memfabric"),
        pytest.param({"backend": "yuanrong"}, "does not support mixed Host/Device bulk transfers", id="yuanrong"),
    ],
    indirect=["hisparse_pool"],
)
def test_hisparse_rejects_incompatible_backend_before_creating_pool(role, hisparse_pool, error):
    config, cache, scheduler, worker = hisparse_pool
    with pytest.raises(ValueError, match=error):
        AscendStoreConnector(config, role, cache)
    scheduler.assert_not_called()
    worker.assert_not_called()


@pytest.mark.parametrize(("save_decode", "eager"), [(True, False), (False, False), (True, True), (False, True)])
def test_whole_block_put_requires_current_host_rows(monkeypatch, save_decode, eager):
    monkeypatch.delenv("MMC_LOCAL_CONFIG_PATH", raising=False)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=eager)),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"backend": "memcache", "load_async": True, "save_decode_cache": save_decode},
        ),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    with (
        patch("vllm.distributed.parallel_state.get_node_count") as node_count,
        patch(f"{AscendStoreConnector.__module__}.create_kv_pool_scheduler") as scheduler,
    ):
        if not eager:
            with pytest.raises(ValueError, match="requires eager_host_mirror=true"):
                AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)
            scheduler.assert_not_called()
        else:
            assert (
                AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache).connector_scheduler
                is scheduler.return_value
            )
        node_count.assert_not_called()


def test_hisparse_reports_all_incompatible_bulk_store_options(monkeypatch, tmp_path):
    path = tmp_path / "mmc-local.conf"
    path.write_text("ock.mmc.local_service.protocol=device_sdma\n", encoding="utf-8")
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(path))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": True, "load_async": False},
        ),
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source", layer_names=[])])
    with patch("vllm.distributed.parallel_state.get_node_count", return_value=1), pytest.raises(ValueError) as error:
        AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
    message = str(error.value)
    assert "requires whole-block transfers with kv_role=kv_both" in message
    assert "requires load_async=true" in message
    assert "ock.mmc.local_service.protocol=host_tcp" in message
    assert "device_sdma" in message


@pytest.mark.parametrize(
    ("has_hisparse", "nnodes", "protocol", "error"),
    [
        (True, 1, "host_tcp", None),
        (True, 1, "host_shm", "requires .*host_tcp.*host_shm"),
        (True, 1, "host_tcp # inline comment", "requires .*host_tcp.*inline comment"),
        (True, 1, "device_sdma", "requires .*host_tcp.*device_sdma"),
        (True, 1, "device_urma", "requires .*host_tcp.*device_urma"),
        (True, 1, "", "requires .*host_tcp"),
        (True, 1, None, "MMC_LOCAL_CONFIG_PATH.*not set"),
        (True, 1, "host_tcp\nock.mmc.local_service.protocol=device_sdma", "duplicate.*protocol"),
        (True, 2, "device_sdma", None),
        (True, 3, "device_urma", None),
        (True, 2, "host_tcp", None),
        (True, 2, "host_shm", "requires .*host_tcp.*host_shm"),
        (False, 1, None, None),
        (False, 1, "device_sdma", None),
    ],
)
def test_bulk_store_protocol_is_scoped_to_hisparse(monkeypatch, tmp_path, has_hisparse, nnodes, protocol, error):
    monkeypatch.delenv("MMC_LOCAL_CONFIG_PATH", raising=False)
    if protocol is not None:
        path = tmp_path / "mmc-local.conf"
        value = f"  ock.mmc.local_service.protocol = {protocol}\n" if protocol else ""
        path.write_text("# ock.mmc.local_service.protocol = host_shm\n\n" + value, encoding="utf-8")
        monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(path))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(rank=1),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"backend": "memcache", "load_async": True},
        ),
    )
    cache = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(role="hisparse_source" if has_hisparse else None, layer_names=[])]
    )
    module = AscendStoreConnector.__module__
    with (
        patch("vllm.distributed.parallel_state.get_node_count", return_value=nnodes) as node_count,
        patch(
            f"{module}.get_current_hardware_profile", return_value=SimpleNamespace(memcache_requires_standalone=False)
        ),
        patch(f"{module}.create_kv_pool_worker") as worker,
    ):
        if error:
            with pytest.raises(ValueError, match=error):
                AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
            worker.assert_not_called()
        else:
            assert AscendStoreConnector(config, KVConnectorRole.WORKER, cache).connector_worker is worker.return_value
        if not has_hisparse:
            node_count.assert_not_called()


@pytest.mark.parametrize(
    ("first", "second", "expect_lazy"),
    [
        ("device_sdma", "host_tcp", True),
        ("device_sdma:device_rdma", "host_tcp", True),
        ("device_rdma:device_sdma", "host_tcp", True),
        ("host_tcp", "device_sdma", False),
        ("device_rdma:host_tcp", "device_sdma", False),
        ("device_sdma_extra", "host_tcp", False),
    ],
)
def test_memcache_lazy_initialization_uses_first_protocol_for_regular_store(
    monkeypatch, tmp_path, first, second, expect_lazy
):
    path = tmp_path / "mmc-local.conf"
    path.write_text(
        f"ock.mmc.local_service.protocol={first}\nock.mmc.local_service.protocol={second}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", str(path))
    with patch.object(MemcacheBackend, "_setup_store") as setup_store:
        backend = MemcacheBackend(SimpleNamespace(), device_id=0, lazy_init=True)
    if expect_lazy:
        setup_store.assert_not_called()
        assert backend.store is None
    else:
        setup_store.assert_called_once_with()
        assert backend.store is setup_store.return_value


def test_memcache_hisparse_registration_rolls_back_on_sdk_error(memcache_backend):
    backend = memcache_backend
    backend.store.register_buffer.side_effect = [0, -7, 0]
    backend.store.unregister_buffer.return_value = 0

    with pytest.raises(RuntimeError, match="buffer registration failed: size=20, result=-7"):
        backend.register_buffer(
            [
                BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
                BufferDescriptor(address=200, size_bytes=20),
                BufferDescriptor(address=300, size_bytes=30),
            ]
        )

    assert backend.store.register_buffer.call_args_list == [call(100, 10), call(200, 20)]
    backend.store.unregister_buffer.assert_called_once_with(100, 10)
    assert backend._pending_buffers is None

    # Preserve the existing behavior for regular AscendStore users.
    backend.store.register_buffer.side_effect = [-7]
    backend.register_buffer([BufferDescriptor(address=200, size_bytes=20)])
    backend.store.unregister_buffer.assert_called_once_with(100, 10)


@pytest.mark.parametrize("rollback_result", [-23, RuntimeError("SDK unregister error")])
def test_memcache_hisparse_registration_keeps_error_if_rollback_fails(memcache_backend, caplog, rollback_result):
    backend = memcache_backend
    registration_error = ValueError("SDK rejected registration")
    backend.store.register_buffer.side_effect = [0, 0, registration_error]
    backend.store.unregister_buffer.side_effect = [rollback_result, 0]

    with pytest.raises(ValueError, match="SDK rejected registration") as raised:
        backend.register_buffer(
            [
                BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
                BufferDescriptor(address=200, size_bytes=20),
                BufferDescriptor(address=300, size_bytes=30),
            ]
        )

    assert raised.value is registration_error
    assert backend.store.unregister_buffer.call_args_list == [call(200, 20), call(100, 10)]
    assert backend._pending_buffers is None
    assert "HiSparse MemCache buffer rollback failed: size=20" in caplog.text


def test_memcache_hisparse_rollback_keeps_earlier_registration_and_allows_retry(memcache_backend):
    backend = memcache_backend
    backend.store.register_buffer.side_effect = [0, 0, -7, 0, 0]
    backend.store.unregister_buffer.return_value = 0
    backend.register_buffer(
        [
            BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
            BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
        ]
    )

    with pytest.raises(RuntimeError, match="result=-7"):
        backend.register_buffer(
            [
                BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
                BufferDescriptor(address=200, size_bytes=20),
                BufferDescriptor(address=300, size_bytes=30),
            ]
        )
    backend.store.unregister_buffer.assert_called_once_with(200, 20)
    backend.register_buffer(
        [
            BufferDescriptor(address=100, size_bytes=10, memory_location=MemoryLocation.HOST),
            BufferDescriptor(address=200, size_bytes=20),
        ]
    )
    with pytest.raises(RuntimeError, match="already registered with size=10, requested size=11"):
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=11, memory_location=MemoryLocation.HOST)])
    backend.unregister_buffer([100], [10])
    backend.register_buffer([BufferDescriptor(address=100, size_bytes=11, memory_location=MemoryLocation.HOST)])
    assert backend.store.register_buffer.call_args_list == [
        call(100, 10),
        call(200, 20),
        call(300, 30),
        call(200, 20),
        call(100, 11),
    ]


def test_pcp_pool_keys_preserve_legacy_and_distinguish_topologies():
    config = _key_config(_checkpoint("org/glm", "r1"))
    cache = KVCacheConfig(2, [], [], hisparse_host_num_blocks=3)
    parallel = config.parallel_config
    parallel.tensor_parallel_size = 4

    def key(sharding=()):
        return build_pool_key_namespace(config, cache, 1, 128, group_sharding=sharding)

    # Frozen from the legacy namespace, before PCP added topology fields.
    legacy = key()
    assert legacy == "hisparse-ascendstore-v1:a0f2221f77f31e551d92afee"

    parallel.prefill_context_parallel_size = 2
    groups = ((0, 1), (1, 2))
    original = key(groups)
    assert original == "hisparse-ascendstore-v1:2d5e5c1271c51b04417fc585"
    assert key(groups[::-1]) == original
    assert key((groups[0], (1, 1))) != original
    parallel.prefill_context_parallel_size = 4
    assert key(groups) != original


def test_pcp_sharding_uses_cacheable_groups():
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.pcp_size, worker.tp_size = 2, 4
    source_role = KVCacheGroupRole.DEFAULT
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(role=source_role, host_resident=True),
            SimpleNamespace(role=KVCacheGroupRole.HISPARSE_INDEXER, host_resident=False),
            SimpleNamespace(role=KVCacheGroupRole.DEFAULT, host_resident=False),
        ],
    )
    worker.cacheable_group_ids = [1, 0]
    with patch.object(worker, "get_group_tp_size", side_effect={0: 1, 1: 2}.__getitem__):
        assert set(worker._hisparse_pcp_group_sharding()) == {(0, 1), (1, 2)}
    worker.cacheable_group_ids = [2]
    with pytest.raises(ValueError, match="Invalid HiSparse PCP group 2"):
        worker._hisparse_pcp_group_sharding()
