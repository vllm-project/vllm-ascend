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

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupRole
from vllm.v1.kv_offload.base import CanonicalKVCaches, GPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnectorWorker,
)
from vllm_ascend.hisparse.binding import _bind_indexer_views
from vllm_ascend.utils import vllm_version_is

NUM_BLOCKS = 4
BLOCK_SIZE = 2
HEAD_SIZE = 3
DTYPE = torch.bfloat16


def _attention_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )


def _group(
    layer_name: str,
    *,
    enable_kv_transfer: bool = True,
    spec: object | None = None,
    role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT,
    **placement,
) -> KVCacheGroupSpec:
    return KVCacheGroupSpec(
        layer_names=[layer_name],
        kv_cache_spec=_attention_spec() if spec is None else spec,
        enable_kv_transfer=enable_kv_transfer,
        role=role,
        **placement,
    )


def _config(
    groups: list[KVCacheGroupSpec],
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


@pytest.mark.parametrize(
    "kernel_blocks,padding,mixed",
    [(3, 0, False), (3, 0, True), (3, 4, False), (3, 4, True), (1, 4, True), (1, 4, False)],
)
def test_single_tensor_registers_manager_block_payloads(
    monkeypatch: pytest.MonkeyPatch, kernel_blocks: int, padding: int, mixed: bool
) -> None:
    name = "model.layers.0.self_attn"
    row_bytes = 8
    stride = row_bytes + padding
    spec = FullAttentionSpec(
        block_size=2 * kernel_blocks,
        num_kv_heads=1,
        head_size=1,
        dtype=DTYPE,
        page_size_padded=kernel_blocks * stride,
    )
    groups = [_group(name, spec=spec)]
    prefix = 4
    raw = torch.arange(prefix + NUM_BLOCKS * kernel_blocks * stride).to(torch.int8)
    rows = raw[prefix:].view(-1, stride)
    caches: dict[str, torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]] = {
        name: rows[:, :row_bytes].view(DTYPE).view(-1, 2, 1, 2)
    }
    if mixed:
        groups.append(_group("other"))
        caches["other"] = _split_attention_cache()
    worker, captured = _prepare_worker(monkeypatch, _config(groups))
    mapping = SimpleNamespace(local_page_size_bytes=kernel_blocks * row_bytes)
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {name: mapping})
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker.derive_canonical_mappings",
        lambda *args: {name: mapping},
    )
    worker.register_kv_caches(caches)

    (canonical,) = captured
    refs = canonical.group_data_refs[0]
    fragments = kernel_blocks if padding else 1
    manager_stride = kernel_blocks * stride
    payload = kernel_blocks * row_bytes // fragments
    assert len(refs) == fragments
    # Resolve a nonzero manager block and copy its payload back into block zero.
    source = NUM_BLOCKS - 1
    pointers = resolve_device_pointers(
        GPULoadStoreSpec([source], (1, 0) if mixed else (1,), (0,) * len(groups)), canonical
    )
    expected = raw.clone()
    expected_rows = expected[prefix:].view(NUM_BLOCKS, kernel_blocks, stride)
    expected_rows[0, :, :row_bytes].copy_(expected_rows[source, :, :row_bytes])
    for index, ref in enumerate(refs):
        view = canonical.tensors[ref.tensor_idx].tensor
        assert view.stride() == (manager_stride, 1)
        assert pointers.ptrs[index] == rows.data_ptr() + source * manager_stride + index * stride
        assert pointers.sizes[index] == ref.page_size_bytes == payload
        assert ref.mapping is (mapping if fragments == 1 else None)
        view[0, :payload].copy_(view[source, :payload])
    torch.testing.assert_close(raw, expected)


@pytest.mark.parametrize("representation", ["flat", "padded_rows", "permuted_payload"])
def test_single_tensor_whole_padded_pages(monkeypatch: pytest.MonkeyPatch, representation: str) -> None:
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=DTYPE, page_size_padded=12)
    raw = torch.arange(4 + NUM_BLOCKS * spec.page_size_bytes, dtype=torch.int8)[4:]
    rows = raw.view(NUM_BLOCKS, spec.page_size_bytes)
    if representation == "flat":
        cache = raw
    elif representation == "padded_rows":
        cache = rows
    else:
        cache = rows[:, :8].view(DTYPE).view(NUM_BLOCKS, 2, 2).transpose(1, 2)
    worker, captured = _prepare_worker(monkeypatch, _config([_group("full", spec=spec), _group("split")]))
    worker.register_kv_caches({"full": cache, "split": _split_attention_cache()})
    (canonical,) = captured
    refs = canonical.group_data_refs[0]
    views = [canonical.tensors[ref.tensor_idx].tensor[:, : ref.page_size_bytes] for ref in refs]
    assert all(view.stride(0) == spec.page_size_bytes for view in views)
    assert views[0].data_ptr() == raw.data_ptr()
    assert sum(ref.page_size_bytes for ref in refs) == spec.unpadded_page_size_bytes == 8
    expected = (
        cache.contiguous().view(NUM_BLOCKS, -1).view(torch.int8)
        if representation == "permuted_payload"
        else rows[:, :8]
    )
    torch.testing.assert_close(torch.cat(views, dim=1), expected)


def test_single_strided_payload_registers_only_logical_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _attention_spec()
    width = spec.unpadded_page_size_bytes
    raw = torch.full((NUM_BLOCKS, 2 * width + 4), -1, dtype=torch.int8)
    payload = raw[:, 2 : 2 + 2 * width : 2]
    payload.copy_(torch.arange(payload.numel(), dtype=torch.int8).view_as(payload))
    worker, captured = _prepare_worker(monkeypatch, _config([_group("full", spec=spec)]))
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker.derive_canonical_mappings", lambda *args: {}
    )
    worker.register_kv_caches({"full": payload})
    (canonical,) = captured
    (refs,) = canonical.group_data_refs
    assert sum(ref.page_size_bytes for ref in refs) == width
    pointers = resolve_device_pointers(GPULoadStoreSpec([2], (1,), (0,)), canonical)
    assert pointers.ptrs.tolist() == [payload[2, i].data_ptr() for i in range(width)]
    assert pointers.sizes.tolist() == [1] * width
    expected = raw.clone()
    expected[0, 2 : 2 + 2 * width : 2].copy_(payload[2])
    for ref in refs:
        view = canonical.tensors[ref.tensor_idx].tensor
        view[0].copy_(view[2])
    torch.testing.assert_close(raw, expected)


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
    group = KVCacheGroupSpec(names, spec, role=KVCacheGroupRole.HISPARSE_INDEXER)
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
    source_placement = (
        {"role": KVCacheGroupRole.HISPARSE_SOURCE} if vllm_version_is("0.34.0") else {"host_resident": True}
    )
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
