# SPDX-License-Identifier: Apache-2.0
"""Mooncake layerwise offload tests for sliding-window cache components."""

from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm_ascend.attention.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    cache_planner,
    layerwise_cache_layout,
    pool_worker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload
from vllm_ascend.models.deepseek_v4 import cache_reuse


@dataclass(frozen=True)
class Spec:
    block_size: int = 128
    head_size: int = 8
    dtype: str = "bf16"
    tokens_per_state: int = 4
    model_version: str = "deepseek_v4"
    sliding_window: int | None = None

    @property
    def page_size_bytes(self):
        return self.block_size // self.tokens_per_state * self.head_size * 2


@pytest.fixture
def make_plan(monkeypatch):
    policy = layerwise_cache_layout.CacheReusePolicy(
        spec_reuse_rules={Spec: True, AscendSlidingWindowMLASpec: True}, supported_backends=("mooncake",)
    )
    monkeypatch.setattr(cache_planner, "resolve_obj_by_qualname", lambda _: policy)
    monkeypatch.setattr(layerwise_cache_layout, "get_dtype_size", lambda dtype: 2)
    monkeypatch.setattr(cache_planner, "round_up", lambda size, alignment: -(-size // alignment) * alignment)

    def build(config, groups, num_blocks):
        # Exercise grouped descriptors with nonzero offsets and layer strides.
        buckets = []
        for group in groups:
            by_stride = defaultdict(list)
            for name in group.layer_names:
                by_stride[group.kv_cache_specs[name].page_size_bytes].append(name)
            buckets.extend(sorted(by_stride.items()))
        backing_size = sum(num_blocks * stride * len(names) for stride, names in buckets)
        tensors = []
        offset = 0
        for stride, names in buckets:
            layer_stride = num_blocks * stride
            tensors.append(
                NS(
                    size=backing_size,
                    layers=names,
                    offset=offset,
                    layer_stride=layer_stride,
                    block_stride=stride,
                    host_resident=False,
                )
            )
            offset += layer_stride * len(names)
        native = NS(num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups)
        layout = cache_planner.plan_layerwise_cache_reuse(native, config)
        native.layerwise_reuse_layout = layout
        if layout is not None:
            native.kv_cache_tensors = list(layout.kv_cache_tensors)
        return native

    return build


def configuration():
    return NS(
        kv_transfer_config=NS(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config=dict(
                use_layerwise=True, layerwise_num_shared_buffers=2, layerwise_independent_layers=[0, 1]
            ),
        ),
        model_config=NS(
            hf_text_config=NS(model_type="deepseek_v4"),
            get_num_layers=lambda parallel: 43,
            get_total_num_hidden_layers=lambda: 43,
        ),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=NS(prefix_cache_retention_interval=None, num_gpu_blocks_override=None),
        scheduler_config=NS(async_scheduling=False),
        speculative_config=None,
    )


def groups():
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

    def window_spec(block_size, window):
        return AscendSlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            sliding_window=window,
            model_version="deepseek_v4",
        )

    # Full-history group intentionally mixes shared main and resident indexer.
    full, auxiliary = {}, {}
    for layer in range(43):
        prefix = f"model.layers.{layer}.self_attn"
        auxiliary[prefix + ".swa_cache"] = window_spec(16, 128)
        if layer < 2:
            continue
        ratio = 4 if layer % 2 == 0 else 128
        full[prefix] = Spec(32 * ratio, tokens_per_state=ratio)
        auxiliary[prefix + ".compressor.state_cache"] = window_spec(2, 2)
        if ratio == 4:
            full[prefix + ".indexer.k_cache"] = Spec(128, head_size=4)
            auxiliary[prefix + ".indexer.compressor.state_cache"] = window_spec(2, 2)
    return [
        NS(
            layer_names=list(specs),
            kv_cache_specs=specs,
            prefix_cacheable=True,
            manager_config=NS(params=NS()),
            manager_cls=FullAttentionManager if specs is full else SlidingWindowManager,
        )
        for specs in (full, auxiliary)
    ]


def test_component_slots_and_physical_capacity(make_plan):
    gs = groups()
    plan = make_plan(configuration(), gs, 7)
    layout = plan.layerwise_reuse_layout
    for suffix in (".self_attn", ".swa_cache", ".indexer.k_cache", ".compressor.state_cache"):
        assert any(name.endswith(suffix) for name in layout.reused_cache_names)
    assert all(layout.cache_layer_indices[name] >= 2 for name in layout.reused_cache_names)
    owners = {name: slot for slot, tensor in enumerate(plan.kv_cache_tensors) for name in tensor.layers}
    for group in gs:
        assert len({(owners[name], layout.cache_layer_indices[name]) for name in group.layer_names}) == len(
            group.layer_names
        )
    probe = make_plan(configuration(), gs, 1)
    assert {t.size for t in plan.kv_cache_tensors} == {7 * probe.kv_cache_tensors[0].size}
    resident_config = configuration()
    resident_config.kv_transfer_config.kv_connector_extra_config["layerwise_independent_layers"] = "all"
    resident = make_plan(resident_config, gs, 1)
    assert probe.kv_cache_tensors[0].size < resident.kv_cache_tensors[0].size


def test_dspark_draft_is_excluded_from_rotation(make_plan):
    config = configuration()
    config.speculative_config = NS(method="dspark")
    cache_groups = groups()
    draft = "model.layers.43.self_attn"
    cache_groups[0].layer_names.append(draft)
    cache_groups[0].kv_cache_specs[draft] = Spec()
    plan = make_plan(config, cache_groups, 7)
    assert plan.layerwise_reuse_layout.draft_entry_names == frozenset({draft})
    assert draft not in plan.layerwise_reuse_layout.reused_cache_names
    assert 43 not in plan.layerwise_reuse_layout.prefetch_layer_map


def make_shared_window_worker(page_tokens, *, window, transfer_granularity=None):
    return NS(
        grouped_block_size=[page_tokens],
        group_uses_align_state=[False],
        cache_transfer_granularity=page_tokens if transfer_granularity is None else transfer_granularity,
        group_num_layers={0: 1},
        kv_cache_config=NS(kv_cache_groups=[NS(sliding_window_reach=window - 1)]),
        vllm_config=NS(speculative_config=NS(method="mtp")),
        _reused_layers_by_group={0: {0}},
        _block_key_snapshots={},
        _is_layerwise_save_owner=lambda group: True,
        _layerwise_save_mask=lambda *_: None,
        _make_layerwise_full_key=lambda group, key: key,
    )


def test_window_continuation_restores_live_pages_only():
    worker = make_shared_window_worker(128, window=256)
    request = NS(
        load_spec=NS(
            can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=256, kvpool_store_skip_tokens=None
        ),
        req_id="request",
        layerwise_request_id="incarnation",
        block_ids_by_group=[[0, 7]],
    )
    entries = block_key_offload._load_entries(worker, request, 0, [b"evicted", b"live"], [True, False])
    assert entries == []
    snapshot = block_key_offload.BlockKeySnapshot("committed-private-page", 128)
    worker._block_key_snapshots = {"request": {0: {1: snapshot}}}
    assert block_key_offload._load_entries(worker, request, 0, [], None) == [("committed-private-page", 1)]


def test_window_continuation_derives_public_keys_from_hashes():
    worker = make_shared_window_worker(32, window=64)
    request = NS(
        req_id="request",
        target_token_len=96,
        num_prompt_tokens=96,
        block_ids_by_group=[[10, 11]],
        load_spec=NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=64),
    )

    assert block_key_offload._load_entries(worker, request, 0, [b"first", b"second"], [True, True]) == [
        (b"first".hex(), 0),
        (b"second".hex(), 1),
    ]


def test_window_continuation_reuses_committed_private_key_across_three_chunks(monkeypatch):
    open_puts = MagicMock()
    monkeypatch.setattr(block_key_offload, "_open_puts", open_puts)
    worker = make_shared_window_worker(32, window=64)
    worker.cacheable_group_ids = [0]
    worker.hash_block_size = 32
    worker.group_block_len = [[64]]
    worker.layerwise_offload = True
    worker.layer_save_finished_events = [MagicMock()]
    worker._layer_load_aborted = MagicMock()
    worker._drain_attention_transfers = MagicMock()
    worker._compute_reachable_load_masks = lambda *_: None
    worker._open_layerwise_get_sessions = MagicMock()
    worker._check_hybrid_load_errors = MagicMock()
    request = NS(
        req_id="request",
        target_token_len=64,
        num_prompt_tokens=128,
        is_last_chunk=False,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[10, 11]],
        transfer=NS(store_masks=[[True, False]]),
        load_spec=None,
        block_hashes=[b"first", b"second"],
    )

    block_key_offload.prepare_offload_sessions(worker, [request], "first")
    first_keys = [key for _, key, _, _ in open_puts.call_args.args[1]]
    old_private_key = "offload_v1:first:0:64:1"
    assert first_keys == [b"first".hex(), old_private_key]
    pool_worker.LayerwiseKVPoolWorker._wait_for_final_layer_save(worker, 1)

    request.target_token_len = 96
    request.save_start_token = 64
    request.block_ids_by_group = [[10, 11, 12]]
    request.transfer.store_masks = [[True, False, True]]
    request.block_hashes = [b"first", b"second", b"third"]
    request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=64)
    block_key_offload.prepare_offload_sessions(worker, [request], "second")
    assert [key for _, key, _, _ in open_puts.call_args.args[1]] == [b"third".hex()]
    assert worker._block_key_snapshots["request"][0][1].key == old_private_key
    pool_worker.LayerwiseKVPoolWorker._wait_for_final_layer_save(worker, 1)

    request.target_token_len = 128
    request.is_last_chunk = True
    request.can_save = False
    request.load_spec.kvpool_cached_tokens = 96
    block_key_offload.prepare_offload_sessions(worker, [request], "third")
    slots = worker._open_layerwise_get_sessions.call_args.args[0]
    assert [(key, block_id, index) for _, key, block_id, index in slots] == [
        (old_private_key, 11, 1),
        (b"third".hex(), 12, 2),
    ]


def test_pcp_replica_tracks_same_private_snapshot_without_puts(monkeypatch):
    open_puts = MagicMock()
    monkeypatch.setattr(block_key_offload, "_open_puts", open_puts)

    for owner, block_ids in ((True, [10, 11]), (False, [20, 21])):
        worker = make_shared_window_worker(32, window=64)
        worker._is_layerwise_save_owner = lambda group, owner=owner: owner
        worker.cacheable_group_ids = [0]
        worker.hash_block_size = 32
        worker.group_block_len = [[64]]
        worker._compute_reachable_load_masks = lambda *_: None
        worker._open_layerwise_get_sessions = MagicMock()
        worker._check_hybrid_load_errors = MagicMock()
        worker._layer_load_aborted = MagicMock()
        request = NS(
            req_id="request",
            target_token_len=64,
            num_prompt_tokens=96,
            is_last_chunk=False,
            save_start_token=0,
            can_save=True,
            block_ids_by_group=[block_ids],
            transfer=NS(store_masks=[[False, True]]),
            load_spec=None,
            block_hashes=[b"first", b"second"],
        )
        block_key_offload.prepare_offload_sessions(worker, [request], "batch")
        put_slots = open_puts.call_args.args[1]
        assert len(put_slots) == (2 if owner else 0)
        pages = {0: "offload_v1:batch:0:64:0", 1: b"second".hex()}
        assert worker._block_key_snapshots == {"request": {0: {0: block_key_offload.BlockKeySnapshot(pages[0], 64)}}}
        request.target_token_len = 96
        request.is_last_chunk = True
        request.can_save = False
        request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=64)
        block_key_offload.prepare_offload_sessions(worker, [request], "next-batch")
        slots = worker._open_layerwise_get_sessions.call_args.args[0]
        assert [(key, block_id, index) for _, key, block_id, index in slots] == [
            (pages[index], block_id, index) for index, block_id in enumerate(block_ids)
        ]


@pytest.mark.parametrize("method", [None, "mtp", "dspark"])
def test_prefill_uses_same_window_for_save_and_continuation(method):
    window = block_key_offload._continuation_window
    worker = make_shared_window_worker(2, window=8)
    worker.vllm_config.speculative_config = NS(method=method) if method else None
    saved = NS(target_token_len=114688, num_prompt_tokens=118046)
    resumed = NS(target_token_len=118046, num_prompt_tokens=118046)
    assert window(worker, 0, 114688, 2, saved) == slice(57340, 57344)
    assert window(worker, 0, 114688, 2, resumed) == slice(57340, 57344)
    assert window(worker, 1, 114688, 128, resumed) is None
    resumed.target_token_len += 1
    assert window(worker, 0, 114688, 2, resumed) == (None if method else slice(57340, 57344))


def test_aligned_prefill_saves_live_window_outside_public_store_mask():
    worker = make_shared_window_worker(32, window=128, transfer_granularity=4096)
    request = NS(
        req_id="request",
        layerwise_request_id="incarnation",
        target_token_len=8192,
        num_prompt_tokens=17192,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[[0] * 251 + [320, 321, 322, 323, 324]],
        transfer=NS(store_masks=[[False] * 255 + [True]]),
        load_spec=None,
    )
    hashes = [index.to_bytes(2, "big") for index in range(256)]
    snapshots: dict[int, block_key_offload.BlockKeySnapshot] = {}
    view = NS(transfer=NS())
    saved = block_key_offload._save_entries(worker, request, view, 0, hashes, snapshots, "incarnation")
    assert view.partial_block_index is None
    assert set(snapshots) == {252, 253, 254}
    assert saved == [*((snapshots[index].key, index) for index in range(252, 255)), (hashes[255].hex(), 255)]

    worker._block_key_snapshots = {"request": {0: snapshots}}
    request.target_token_len = 16384
    request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=8192)
    assert block_key_offload._load_entries(worker, request, 0, hashes, [False] * 252 + [True] * 4) == saved


@pytest.mark.parametrize("last_chunk", [False, True])
def test_window_save_bounds_private_suffix_at_clamp_and_final_chunk(last_chunk):
    page_tokens = 2
    worker = make_shared_window_worker(page_tokens, window=8, transfer_granularity=4096)
    endpoint = 6145
    complete_pages = endpoint // page_tokens
    first_live_page = (endpoint - 8 + 1) // page_tokens
    hit_pages = 4096 // page_tokens
    request = NS(
        req_id="request",
        target_token_len=endpoint,
        num_prompt_tokens=endpoint if last_chunk else 8192,
        is_last_chunk=last_chunk,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[list(range(1, complete_pages + 2))],
        transfer=NS(store_masks=[[True] * hit_pages + [False] * (complete_pages + 1 - hit_pages)]),
        load_spec=None
        if last_chunk
        else NS(
            layerwise_previous_step=False,
            clamp_save_start=lambda start, size: max(start, 4096 // size),
        ),
    )
    hashes = [index.to_bytes(2, "big") for index in range(hit_pages + 1)]
    snapshots: dict[int, block_key_offload.BlockKeySnapshot] = {}
    view = NS(transfer=NS())
    saved = block_key_offload._save_entries(worker, request, view, 0, hashes, snapshots, "scope")

    expected_public: list[tuple[str, int | None]] = (
        [(key.hex(), index) for index, key in enumerate(hashes[:hit_pages])] if last_chunk else []
    )
    assert view.transfer.save_key_block_offset == (0 if last_chunk else hit_pages)
    assert view.partial_block_index == complete_pages
    assert set(snapshots) == set(range(first_live_page, complete_pages + 1))
    assert saved == expected_public + [
        (snapshots[index].key, index - view.transfer.save_key_block_offset)
        for index in range(first_live_page, complete_pages)
    ] + [(snapshots[complete_pages].key, None)]

    if not last_chunk:
        worker._block_key_snapshots = {"request": {0: snapshots}}
        request.target_token_len = request.num_prompt_tokens
        request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=endpoint)
        assert block_key_offload._load_entries(worker, request, 0, hashes, request.transfer.store_masks[0]) == [
            (snapshots[index].key, index) for index in range(first_live_page, complete_pages + 1)
        ]


@pytest.mark.parametrize(("has_connector", "shared"), [(False, False), (True, False), (True, True)])
def test_swa_save_callback_uses_registered_name_for_shared_cache(monkeypatch, has_connector, shared):
    swa = "model.layers.0.self_attn.swa_cache"
    attn = "model.layers.0.self_attn.attn"
    layout = NS(reused_cache_names={swa} if shared else set())
    config = NS(kv_transfer_config=NS(kv_connector_extra_config={"_layerwise_reuse_layout": layout}))
    connector = MagicMock(return_value=NS(_kv_cache_config=config))
    monkeypatch.setattr(cache_reuse, "is_v1_kv_transfer_group", lambda: has_connector)
    monkeypatch.setattr(cache_reuse, "get_kv_transfer_group", connector)
    assert cache_reuse.get_swa_save_layer_name(attn, swa) == (swa if shared else attn)
    if not has_connector:
        connector.assert_not_called()
