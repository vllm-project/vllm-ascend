# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Native KV offloading must register exactly the scheduler's group set.

Hybrid models (e.g. DeepSeek-V4.1 Engram / sparse attention) expose KV cache
groups that are not eligible for offloading. The connector has to select the
same subset as vLLM's scheduler, worker and offloading config, otherwise
``GPULoadStoreSpec.group_sizes`` and the registered per-group data refs
diverge and ``NPUOffloadingWorker.transfer_async`` trips its length assertion
with misaligned block ids.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheGroupRole
from vllm.v1.kv_offload.base import CanonicalKVCaches

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnectorWorker,
)
from vllm_ascend.hisparse.binding import _bind_indexer_views

NUM_BLOCKS = 4
BLOCK_SIZE = 2
HEAD_SIZE = 3
DTYPE = torch.bfloat16


def _attention_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )


def _group(
    layer_name: str,
    *,
    enable_kv_transfer: bool = True,
    spec: Any = None,
    role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT,
    **placement,
) -> KVCacheGroup:
    resolved_spec = _attention_spec() if spec is None else spec
    return KVCacheGroup(
        kv_cache_specs={layer_name: resolved_spec},
        manager_config=FullAttentionManager.config(),
        block_size=BLOCK_SIZE,
        enable_kv_transfer=enable_kv_transfer,
        role=role,
        **placement,
    )


def _config(
    groups: list[KVCacheGroup],
    *,
    hisparse_host_num_blocks: int | None = None,
) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hisparse_host_num_blocks=hisparse_host_num_blocks,
    )


def _split_attention_cache() -> tuple[torch.Tensor, torch.Tensor]:
    """Split K/V caches so the Ascend layout adapter is exercised."""
    shape = (NUM_BLOCKS, BLOCK_SIZE, 1, HEAD_SIZE)
    return (
        torch.empty(shape, dtype=DTYPE),
        torch.empty(shape, dtype=DTYPE),
    )


def _prepare_worker(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_config: KVCacheConfig,
) -> tuple[AscendOffloadingConnectorWorker, list[CanonicalKVCaches]]:
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})
    return worker, captured


def test_only_prefix_cacheable_groups_are_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hybrid model with one cacheable group out of three.

    This mirrors DeepSeek-V4.1-Flash-w4a8 on TP8, which reports 12 KV cache
    groups but a single prefix-cacheable one. Registering all groups made
    ``len(group_sizes) != len(kv_cache_groups_data_refs)``.
    """
    groups = [
        _group("model.layers.0.self_attn"),
        _group("model.layers.0.engram", enable_kv_transfer=False),
        _group("model.layers.1.sparse_attn", enable_kv_transfer=False),
    ]
    kv_cache_config = _config(groups)

    assert get_offloading_group_ids(kv_cache_config) == (0,)

    worker, captured = _prepare_worker(monkeypatch, kv_cache_config)
    # Only the cacheable layer is present in the runner's kv_caches; touching
    # the other groups would raise KeyError.
    worker.register_kv_caches(
        {"model.layers.0.self_attn": _split_attention_cache()},
    )

    assert len(captured) == 1
    canonical = captured[0]
    group_ids = get_offloading_group_ids(kv_cache_config)
    assert len(canonical.group_data_refs) == len(group_ids) < len(kv_cache_config.kv_cache_groups)
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [12, 12]
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [(NUM_BLOCKS, 12)] * 2


def test_hisparse_bf16_offloading_preserves_shared_slab_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ["model.layers.0.indexer.k_cache", "model.layers.1.indexer.k_cache"]
    spec = AscendSFAIndexerCacheSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    group = KVCacheGroup.from_layers(
        {name: FullAttentionManager.layer_config(spec) for name in names},
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )
    worker, captured = _prepare_worker(monkeypatch, _config([group], hisparse_host_num_blocks=8))
    forward_context = {name: SimpleNamespace() for name in names}
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=forward_context))

    # Each logical block contains two layer pages followed by padding.
    page_elements = BLOCK_SIZE * HEAD_SIZE
    slab = torch.arange(NUM_BLOCKS * 3 * page_elements, dtype=DTYPE).reshape(NUM_BLOCKS, 3, page_elements)
    caches = {name: slab[:, layer_id].view(NUM_BLOCKS, 1, BLOCK_SIZE, HEAD_SIZE) for layer_id, name in enumerate(names)}
    _bind_indexer_views(caches, dict.fromkeys(names, spec), forward_context)
    assert [forward_context[name].hisparse_block_stride for name in names] == [3, 3]
    worker.register_kv_caches(caches)

    canonical = captured[0]
    assert len(canonical.group_data_refs[0]) == len(names)
    source, target = 1, 3
    expected = slab.clone()
    for layer_id, ref in enumerate(canonical.group_data_refs[0]):
        offload_view = canonical.tensors[ref.tensor_idx].tensor
        offloaded = offload_view[source].clone()
        assert torch.equal(offloaded, slab[source, layer_id].view(torch.int8))
        offload_view[target].copy_(offloaded)
        expected[target, layer_id].copy_(expected[source, layer_id])
    assert torch.equal(slab, expected)


def test_registered_groups_follow_group_ids_not_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected groups are picked by id, so a gap must not shift the refs."""
    layer_names = ["model.layers.0.self_attn", "model.layers.1.sparse_attn", "model.layers.2.self_attn"]
    groups = [
        _group(layer_names[0]),
        _group(layer_names[1], enable_kv_transfer=False),
        _group(layer_names[2]),
    ]
    kv_cache_config = _config(groups)
    assert get_offloading_group_ids(kv_cache_config) == (0, 2)

    worker, captured = _prepare_worker(monkeypatch, kv_cache_config)
    caches = {
        layer_names[0]: _split_attention_cache(),
        layer_names[2]: _split_attention_cache(),
    }
    worker.register_kv_caches(caches)

    canonical = captured[0]
    assert len(canonical.group_data_refs) == 2
    for refs, layer_name in zip(canonical.group_data_refs, (layer_names[0], layer_names[2])):
        assert [ref.page_size_bytes for ref in refs] == [12, 12]
        first_ref_tensor = canonical.tensors[refs[0].tensor_idx].tensor
        assert first_ref_tensor.data_ptr() == caches[layer_name][0].data_ptr()


def test_non_cacheable_group_spec_is_not_introspected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excluded groups may carry spec types the connector cannot canonicalize."""
    groups = [
        _group("model.layers.0.self_attn"),
        _group(
            "model.layers.0.experimental_state",
            enable_kv_transfer=False,
            spec=SimpleNamespace(),
        ),
    ]
    kv_cache_config = _config(groups)

    worker, captured = _prepare_worker(monkeypatch, kv_cache_config)
    worker.register_kv_caches(
        {"model.layers.0.self_attn": _split_attention_cache()},
    )

    assert len(captured) == 1
    assert len(captured[0].group_data_refs) == len(get_offloading_group_ids(kv_cache_config)) == 1


def test_all_groups_registered_when_all_are_cacheable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense models keep registering every group, i.e. no over-filtering."""
    layer_names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    kv_cache_config = _config([_group(name) for name in layer_names])
    assert get_offloading_group_ids(kv_cache_config) == (0, 1)

    worker, captured = _prepare_worker(monkeypatch, kv_cache_config)
    worker.register_kv_caches({name: _split_attention_cache() for name in layer_names})

    canonical = captured[0]
    assert len(canonical.group_data_refs) == 2
    assert len(canonical.tensors) == 4
    for refs in canonical.group_data_refs:
        assert [ref.page_size_bytes for ref in refs] == [12, 12]


def test_hisparse_host_pool_registers_only_indexer_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a HiSparse host pool the offload set is the indexer groups."""
    source_placement = {"host_resident": True}
    groups = [
        _group("model.layers.0.self_attn"),
        _group(
            "model.layers.0.hisparse_source",
            enable_kv_transfer=False,
            **source_placement,
        ),
        _group(
            "model.layers.0.hisparse_indexer",
            enable_kv_transfer=False,
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
    ]
    kv_cache_config = _config(groups, hisparse_host_num_blocks=8)
    assert get_offloading_group_ids(kv_cache_config) == (2,)

    worker, captured = _prepare_worker(monkeypatch, kv_cache_config)
    worker.register_kv_caches(
        {"model.layers.0.hisparse_indexer": _split_attention_cache()},
    )

    canonical = captured[0]
    assert len(canonical.group_data_refs) == 1
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [12, 12]


def _prefix_connector(*, model_type="glm_loop_text", with_window=True):
    groups = [
        _group("host", host_resident=True),
        _group("indexer", role=KVCacheGroupRole.HISPARSE_INDEXER),
    ]
    if with_window:
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "window": SlidingWindowManager.layer_config(
                        AttentionSpec(block_size=128, num_kv_heads=1, head_size=656, dtype=torch.int8),
                        sliding_window=128,
                    )
                }
            )
        )
    connector = connector_mod.AscendOffloadingConnector.__new__(connector_mod.AscendOffloadingConnector)
    connector._kv_cache_config = _config(groups, hisparse_host_num_blocks=8)
    connector._vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))
    )
    connector._kv_cache_manager = SimpleNamespace(get_num_cached_tokens_per_group=lambda req: (256, 128, 256))
    return connector


@pytest.mark.parametrize("model_type", ["glm_loop_text", "glm_loop"])
def test_hisparse_offload_does_not_skip_unclaimed_window(model_type):
    connector = _prefix_connector(model_type=model_type)
    request = SimpleNamespace(request_id="partial", num_tokens=257, block_hashes=[b"a", b"b"])
    config = connector._kv_cache_config
    assert get_offloading_group_ids(config) == (1,)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=128)
    window = SlidingWindowManager(
        config.kv_cache_groups[2],
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=2,
        scheduler_block_size=128,
        max_admission_blocks_per_request=4,
    )
    cached = pool.get_new_blocks(2)
    pool.cache_full_blocks(request, cached, 0, 2, 128, 2, materialized=True)
    pool.free_blocks(cached)

    def hit(end):
        (blocks,), length = window.find_longest_cache_hit(
            request.block_hashes, end, [2], pool, 128, window.manager_config, 128
        )
        assert length == end
        return blocks

    assert hit(256)[1] is cached[1]
    local = 128
    extra = connector._max_loadable_tokens(request, local)
    window.add_local_computed_blocks(request.request_id, hit(local), local, extra)
    window.allocate_external_computed_blocks(request.request_id, local, extra, num_tokens_main_model=257)
    # The first token after the hit reads the preceding 127 rows. Its window
    # must still reference the cached page, never a fresh allocation.
    blocks = window.req_to_blocks[request.request_id]
    assert blocks[(local + extra - 1) // 128] is cached[(local + extra - 1) // 128]
    assert extra == 0
    assert cached[0].ref_cnt == 1
    assert cached[1].ref_cnt == 0


@pytest.mark.parametrize("model_type,with_window", [("glm_moe_dsa", False), ("glm_loop_text", False), ("other", True)])
def test_native_offload_keeps_other_prefix_bounds(model_type, with_window):
    connector = _prefix_connector(model_type=model_type, with_window=with_window)
    assert connector._max_loadable_tokens(SimpleNamespace(num_tokens=257), 128) == 128
