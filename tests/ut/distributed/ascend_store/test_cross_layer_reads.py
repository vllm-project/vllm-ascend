# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.distributed.ascend_store.test_layerwise_cache_layout import _runtime
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import plan_layerwise_cache_reuse
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    MEMCACHE_LAYERWISE_G2L,
    KVCacheStoreLayerRecvingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    apply_layerwise_kv_cache_plan,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBlockRange,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import RequestTransferState
from vllm_ascend.models.glm54.cache_config import (
    Glm54WindowLayerConfig,
    get_glm54_kv_cache_config,
    get_glm54_kv_cache_groups,
)
from vllm_ascend.models.glm54.config import GlmLoopTextConfig
from vllm_ascend.worker.v2 import attn_utils


def entry(layer):
    return f"model.layers.{layer}.attn"


@pytest.mark.parametrize("fixed,packed", [([0], False), ([0], True), ([0, 26], True)])
def test_loop_packs_and_last_reader(fixed, packed, monkeypatch):
    config = _runtime(106, 2, "glm_loop_text", layerwise_independent_layers=fixed)
    config.parallel_config = SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.attention_config = SimpleNamespace(hisparse_config=None)
    config.cache_config.prefix_cache_retention_interval = None
    args = dict(
        block_size=128, num_kv_heads=1, head_size=656 if packed else 576, dtype=torch.int8 if packed else torch.bfloat16
    )
    specs = {
        entry(i): AscendMLAAttentionSpec(**args, kv_lora_rank=512, qk_rope_head_dim=64, cache_sparse_sfa_c8=packed)
        for i in (*range(54), *range(82, 106))
    }
    for i in (0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)):
        specs[f"model.layers.{i}.indexer.k_cache"] = AscendSFAIndexerCacheSpec(
            **{**args, "head_size": 128, "dtype": torch.int8}, scale_dim=1, scale_dtype=torch.float32
        )
    configs = {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    for i in range(54, 82):
        specs[entry(i)] = specs[entry(i - 28)]
        configs[entry(i)] = Glm54WindowLayerConfig(
            spec=specs[entry(i)],
            manager_config=SlidingWindowManager.config(sliding_window=128),
            source_layer_name=entry(i - 28),
        )
    config.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    groups = get_glm54_kv_cache_groups(config, configs)
    native = get_glm54_kv_cache_config(config, groups, num_blocks=64)
    descriptors = {name: t for t in native.kv_cache_tensors for name in t.layers}
    assert descriptors[entry(0)] is not descriptors[entry(54)]
    assert descriptors[entry(0)].layer_stride == descriptors[entry(54)].layer_stride > 0
    plan = plan_layerwise_cache_reuse(native, config)
    slot = {name: t for t in plan.kv_cache_tensors for name in t.layers}
    assert set(slot) == set(specs)
    # Window slots overlay the full group's prefix. Their logical source
    # is still the named Loop1 entry, independent of this placement.
    for i in range(28):
        assert (slot[entry(i)].offset, slot[entry(i)].block_stride, slot[entry(i)].layer_stride) == (
            slot[entry(i + 54)].offset,
            slot[entry(i + 54)].block_stride,
            slot[entry(i + 54)].layer_stride,
        )
    assert {name for name, t in slot.items() if t.offset == slot[entry(54)].offset} == {entry(0), entry(54)}
    if 26 in fixed:
        assert 54 not in plan.restore_entries
        assert {name for name, t in slot.items() if t.offset == slot[entry(26)].offset} == {entry(26), entry(80)}
    else:
        assert {26, 52} <= set(plan.prefetch_layer_map[54])
        assert plan.prefetch_layer_map[56] == (28, 54)
    expected = {i: (entry(i - 28),) for i in range(54, 82) if i - 28 not in fixed}
    assert plan.restore_entries == expected
    worker_config = apply_layerwise_kv_cache_plan(native, config.kv_transfer_config, plan)
    sfa, indexer = GlmLoopTextConfig.get_ascend_mla_backends()
    layers = {}
    for name, spec in specs.items():
        backend = indexer if isinstance(spec, AscendSFAIndexerCacheSpec) else sfa
        layers[name] = SimpleNamespace(get_attn_backend=lambda backend=backend: backend)
    from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches

    monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", lambda: config)
    allocated = []

    def allocate(size, alignment, device):
        allocated.append(size)
        return torch.empty(size, dtype=torch.int8, device=device)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    _, raw = allocate_and_bind_kv_caches(
        worker_config, torch.device("cpu"), KVCacheLayout.LBNHC, [128] * len(groups), layers, config
    )
    assert len(raw[entry(0)]) == (1 if packed else 2)
    assert [v.data_ptr() for v in raw[entry(0)]] == [v.data_ptr() for v in raw[entry(54)]]
    for layer in (4, 56, 58):
        assert [v.data_ptr() for v in raw[entry(layer)]] == [v.data_ptr() for v in raw[entry(2)]]
    assert len(slot) == 127
    assert sum(allocated) == plan.kv_cache_tensors[0].size


@pytest.mark.parametrize("replica", [False, True])
def test_bind_reuses_prefix_and_local_save_addresses(replica):
    name = entry(26)
    w = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    w._layerwise_reuse_layout = SimpleNamespace(cache_layer_indices={name: 26}, restore_entries={54: (name,)})
    w._global_to_local_layer = {26: 26, 54: 54}
    w.use_layerwise_transfer = True
    w.can_put = True
    w._is_layerwise_save_owner = lambda group: not replica
    w.layerwise_max_transfer_blocks = 0
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[name])])
    w.offsets_by_cache_entry = {name: (0, 2), "model.layers.26.indexer.k_cache": (2, 3)}
    w.group_block_len = {0: [16, 4, 8]}
    w.grouped_block_size = [128]
    w._groups_for_layerwise_transfer = lambda layer: [(0, 0)]
    w._write_lease_deadline = 60
    w._register_entry_reads()
    w.layer_load_tasks = [[] for _ in range(55)]
    w.layer_save_tasks = [[] for _ in range(55)]
    w._data_plane = GvaDataPlane(w)
    w.m_store = Mock()
    w.m_store.batch_alloc.return_value = [2400, 2600]
    req = SimpleNamespace(
        can_save=True,
        save_start_token=128,
        load_spec=LoadSpec(145, 145, True, layerwise_previous_step=True),
        target_token_len=259,
        get_block_ids_array=lambda group: np.array([2, 7, 9]),
    )
    loaded = SharedBlockData(np.array([2, 7]), np.array([1000, 1500]), [], [])
    w.layer_load_tasks[26].append(LayerTransferTask(26, [], loaded))
    saved = {0: SharedBlockData(np.array([7, 9]), np.array([2000, 2200]), [], [])}
    window = LayerTransferTask(54, [], group_id=1)
    w.layer_load_tasks[54].append(window)

    w._bind_entry_reads([req], {} if replica else saved)

    own_load, history_load, current_load = w.layer_load_tasks[54]
    assert own_load is window
    assert history_load.layer_id == current_load.layer_id == 26
    assert history_load.block_ranges == current_load.block_ranges == [LayerBlockRange(req, 0, 3)]
    committed, written = history_load.shared_block_data, current_load.shared_block_data
    assert committed.block_ids_arr.tolist() == [2] and committed.block_gvas_arr.tolist() == [1000]
    assert committed.write_lease_deadline is None
    assert written.block_ids_arr.tolist() == [7, 9]
    assert written.block_gvas_arr.tolist() == ([2400, 2600] if replica else [2000, 2200])
    assert written.write_lease_deadline == w._write_lease_deadline
    assert committed.entry_span == written.entry_span == (0, 2)
    assert loaded.block_gvas_arr.tolist() == [1000, 1500]
    if replica:
        # Each temporary page holds NoPE and RoPE, excluding the indexer.
        assert w.m_store.batch_alloc.call_args.args[1] == [20, 20]
        (task,) = w.layer_save_tasks[26]
        assert task.shared_block_data.block_ids_arr.tolist() == [7, 9]
        builder = LayerBatchBuilder(
            SimpleNamespace(
                group_block_len=w.group_block_len,
                group_block_stride={0: [16, 4, 8]},
                group_kv_caches_base_addr={0: [100, 200, 300]},
                group_layer_cache_entry_offsets={0: [0, 3]},
            ),
            page_size_bytes=28,
            num_layers=1,
            layer_byte_offset=128,
        )
        transfer = builder.build_addrs(task.shared_block_data, task.layer_idx_in_group)
        assert transfer.gvas_array.tolist() == [2400, 2416, 2600, 2616]
        assert transfer.size_array.tolist() == [16, 4, 16, 4]
        assert builder.build_addrs(written, 0).gvas_array.tolist() == transfer.gvas_array.tolist()
        assert builder.build_addrs(committed, 0).gvas_array.tolist() == [1128, 1144]
    else:
        assert not w.layer_save_tasks[26]
        w.m_store.batch_alloc.assert_not_called()
    assert not w.layer_save_tasks[54]
    w.m_store.batch_write_finish.assert_not_called()


@pytest.mark.parametrize(
    "rank,pages,deduplicated,dcp_size",
    [(0, 1, False, 1), (1, 1, False, 1), (0, 2, False, 1), (1, 2, True, 1), (0, 2, True, 2)],
)
def test_pcp_cross_layer_reads_keep_peer_pages_local(rank, pages, deduplicated, dcp_size):
    # Rank 0 owns key0. Pick a second key for the other rank to exercise a
    # public write and a private restore in the same group.
    name = entry(26)
    w = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    w.pcp_size, w.pcp_rank, w.dcp_size = 2, rank, dcp_size
    if dcp_size > 1:
        # A replicated group still shares keys across PCP ranks in a stacked layout.
        w.dcp_rank = rank
        w.dcp_replicated_group_ids = frozenset({0})
        w.layerwise_keys = LayerwiseKeyBuilder(
            make_base_key=lambda group, key, head, stage: key,
            pp_size=1,
            pcp_size=2,
            dcp_size=dcp_size,
            dcp_sharded_group_ids=set(),
        )
    w.tp_rank, w.put_step = 0, 1
    w.use_kvpp = w.save_decode_cache = False
    w.sharded_mamba_group_ids = set()
    w.group_uses_align_state = [False]
    w.kv_role, w.can_put = "kv_producer", True
    # The public page also contains L25 and L26's indexer. L27 starts at
    # byte 36 on public pages and immediately after L26 at byte 20 on private pages.
    w.use_layerwise_transfer = True
    w._layerwise_reuse_layout = SimpleNamespace(
        cache_layer_indices={name: 26, entry(27): 27}, restore_entries={54: (name,), 55: (entry(27),)}
    )
    w._global_to_local_layer = {i: i for i in (26, 27, 54, 55)}
    w.offsets_by_cache_entry = {
        entry(25): (0, 1),
        name: (1, 3),
        "model.layers.26.indexer.k_cache": (3, 4),
        entry(27): (4, 6),
    }
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=list(w.offsets_by_cache_entry))])
    w.group_block_len = {0: [8, 16, 4, 8, 16, 4]}
    w.group_block_stride = w.group_block_len
    w.group_kv_caches_base_addr = {0: [100, 200, 300, 400, 500, 600]}
    w.group_layer_cache_entry_offsets = {0: [0, 1, 4, 6]}
    w._groups_for_layerwise_transfer = lambda layer: [(0, layer - 25)]
    w._register_entry_reads()
    w.grouped_block_size = [128]
    w.layerwise_max_transfer_blocks = 8
    w._write_lease_deadline = 60
    w.layer_load_tasks = [[] for _ in range(56)]
    w.layer_save_tasks = [[] for _ in range(56)]
    w._data_plane = GvaDataPlane(w)
    w.m_store = Mock()
    w.m_store.batch_alloc.return_value = [3000]
    assert w._is_layerwise_save_owner(0)
    mask = np.array(w._layerwise_save_mask(["key0", "key4"][:pages]))
    assert mask.tolist() == [rank == 0, rank == 1][:pages]
    ids = np.array([2, 7, 9])[: pages + 1]
    req = SimpleNamespace(
        can_save=True,
        save_start_token=128,
        load_spec=LoadSpec(128, 128, True),
        target_token_len=128 * pages + 1,
        get_block_ids_array=lambda group: ids,
    )
    prefix = SharedBlockData(ids[:1], np.array([1000]), [], [])
    w.layer_load_tasks[26].append(LayerTransferTask(26, [], prefix))
    w.layer_load_tasks[27].append(LayerTransferTask(27, [], prefix))
    local = SharedBlockData(ids[1:][mask], np.full(mask.sum(), 2000), [], [])
    requests = [req]
    expected_ids = ids[1:].tolist()
    owners = mask.tolist()
    if deduplicated:
        # The second request has the same full-block keys but different HBM
        # destinations. Only the first request saves the public and temporary pages.
        w.hash_block_size = 128
        w._make_layerwise_full_key = lambda group, key: key
        req.target_token_len = 3 * 128
        req.block_hashes = [b"prefix", b"key0", b"key4"]
        requests.append(
            SimpleNamespace(
                can_save=False,
                target_token_len=req.target_token_len,
                block_hashes=req.block_hashes,
                get_block_ids_array=lambda group: np.array([2, 11, 12]),
            )
        )
        expected_ids.extend([11, 12])
        owners *= 2
    w._bind_entry_reads(requests, {0: local} if mask.any() else {})

    leased, written = [task.shared_block_data for task in w.layer_load_tasks[54]]
    assert leased.block_ids_arr.tolist() == [2]
    assert written.block_ids_arr.tolist() == expected_ids
    assert written.block_gvas_arr.tolist() == np.where(owners, 2000, 3000).tolist()
    assert written.write_lease_deadline == 60
    builder = LayerBatchBuilder(w, page_size_bytes=56, num_layers=3)
    read = w.layer_load_tasks[55][-1]
    addrs = builder.build_addrs(read.shared_block_data, read.layer_idx_in_group)
    assert addrs.addr_array.reshape(-1, 2).tolist() == [[500 + 16 * b, 600 + 4 * b] for b in expected_ids]
    assert addrs.gvas_array.tolist() == [addr for owner in owners for addr in ([2036, 2052] if owner else [3020, 3036])]
    if mask.all():
        assert not w.layer_save_tasks[26]
        w.m_store.batch_alloc.assert_not_called()
    else:
        (temporary,) = w.layer_save_tasks[26]
        assert temporary.shared_block_data.block_ids_arr.tolist() == ids[1:][~mask].tolist()
        assert not temporary.write_finish_keys
        assert w.m_store.batch_alloc.call_args.args[1] == [40]
        (save,) = w.layer_save_tasks[27]
        assert builder.build_addrs(save.shared_block_data, save.layer_idx_in_group).gvas_array.tolist() == [3020, 3036]
    w.m_store.batch_add_lease.assert_not_called()


@pytest.mark.parametrize("snapshot_end", [None, 128, 64])
def test_already_committed_address_is_leased_without_allocating(snapshot_end):
    store = Mock()
    snapshot_key = f"snapshot:{snapshot_end}"
    worker = SimpleNamespace(
        m_store=store,
        grouped_block_size=[128],
        hash_block_size=128,
        _make_layerwise_full_key=lambda group, key: key,
        _make_layerwise_partial_key=lambda request, group, block, end: f"snapshot:{end}",
        _layerwise_key_batches=lambda keys: [keys] if keys else [],
        _snapshot_keys={"r": {0: {0: snapshot_key}}},
    )
    plane = GvaDataPlane(worker)
    plane._lease_load_gvas = Mock(return_value=[1000])
    req = SimpleNamespace(
        req_id="r",
        target_token_len=128,
        block_hashes=[b"same"] if snapshot_end is None else [],
        get_block_ids_array=lambda group: np.array([2]),
        load_block_gvas_by_group_np=None,
    )
    load_task = None
    if snapshot_end is not None:
        old_tail = SharedBlockData(np.array([2]), np.array([600]), [], [])
        load_task = LayerTransferTask(26, [LayerBlockRange(req, 0, 0, 0)], old_tail)
    if snapshot_end == 64:
        with pytest.raises(RuntimeError, match="missing from both"):
            plane.build_cross_layer_load_data([req], 0, load_task, None)
        plane._lease_load_gvas.assert_not_called()
    else:
        leased, written = plane.build_cross_layer_load_data([req], 0, load_task, None)
        assert leased.block_gvas_arr.tolist() == [1000] and not written.block_ids_arr.size
        key = "73616d65" if snapshot_end is None else snapshot_key
        plane._lease_load_gvas.assert_called_once_with([key])
    store.batch_alloc.assert_not_called()


def test_temporary_saves_finish_before_removal(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._snapshot_keys = {}
    worker._block_key_snapshots = {}
    worker._step_load_keys = {"published"}
    worker.kv_recv_thread = Mock()
    worker._drain_attention_transfers = Mock()
    worker.use_block_key_layerwise = False
    worker.layerwise_max_transfer_blocks = 0
    worker.m_store = Mock()
    worker.m_store.batch_remove_lease.return_value = 0
    plane = worker._data_plane = GvaDataPlane(worker)
    plane._temporary_save_keys = ["temporary"]
    monkeypatch.setattr(LayerwiseKVPoolWorker.__bases__[0], "get_finished", lambda *_: (set(), set()))

    def finish(*_):
        worker._drain_attention_transfers.assert_called_once_with(full=True)
        return [0]

    worker.m_store.batch_write_finish.side_effect = finish
    worker.m_store.store.remove_batch.return_value = [0]

    worker.get_finished(set(), SimpleNamespace(preempted_req_ids=set(), scheduler_gva_read_lease=None))

    assert worker.m_store.mock_calls == [
        call.batch_write_finish(["temporary"], [0]),
        call.store.remove_batch(["temporary"]),
        call.batch_remove_lease(["published"]),
    ]
    assert not plane.has_temporary_saves


def test_temporary_save_plan_failure_discards_only_owned_pages():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = 55
    worker.pp_size = 1
    worker.use_block_key_layerwise = False
    worker.layerwise_offload = True
    worker.can_put = True
    worker._masked_runs_cache = {}
    name = entry(26)
    worker._layerwise_reuse_layout = SimpleNamespace(cache_layer_indices={name: 26}, restore_entries={54: (name,)})
    worker._restore_sources_by_group = {0: {name: [54]}}
    worker._is_layerwise_save_owner = lambda group: False
    worker._temporary_page_sizes = {0: 128}
    worker.layerwise_max_transfer_blocks = 1
    worker.grouped_block_size = [128]
    worker._compute_reachable_store_masks = Mock(return_value=None)
    worker._groups_for_layerwise_transfer = Mock(return_value=())
    worker._build_shared_save_data = Mock(return_value={})
    worker._build_shared_load_data = Mock()
    worker._check_hybrid_load_errors = Mock()
    worker._data_plane = GvaDataPlane(worker)
    worker._data_plane.prepare_sessions = Mock(return_value={})
    worker.m_store = Mock()
    worker.m_store.batch_alloc.side_effect = [[1000], [0]]
    worker.m_store.batch_write_finish.return_value = [0]
    request = SimpleNamespace(
        can_save=True,
        save_start_token=0,
        load_spec=None,
        transfer=RequestTransferState(),
        target_token_len=257,
        get_block_ids_array=lambda group: np.array([0, 2, 7]),
    )

    with pytest.raises(RuntimeError, match="could not allocate temporary KV pages"):
        worker.process_layer_data([request])
    # Skip padding and roll back only the first batch when the second allocation fails.
    first, second = worker.m_store.batch_alloc.call_args_list
    assert [key.rsplit("/", 1)[-1] for batch in (first, second) for key in batch.args[0]] == ["2", "7"]
    worker.m_store.batch_write_finish.assert_called_once_with(first.args[0], [-1])
    worker.m_store.store.remove_batch.assert_not_called()
    assert not worker._data_plane.has_temporary_saves


@pytest.mark.parametrize("failure", ["disabled", "expired"])
def test_prefetch_is_submitted_at_52_and_copies_both_inputs_after_release(monkeypatch, failure):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._uses_scheduler_lease = False
    worker.current_layer, worker.next_layer_to_submit = 52, 54
    worker.num_prefetch_layers, worker.num_layers = 2, 106
    worker.prefetch_layer_map = {54: (26, 52)}
    worker.kv_recv_thread = Mock()
    worker.layer_load_tasks = [[] for _ in range(106)]
    history = SharedBlockData(np.array([4]), np.array([4000]), [], [])
    written = SharedBlockData(np.array([2]), np.array([2000]), [], [], write_lease_deadline=time.monotonic() + 60)
    worker.layer_load_tasks[54] = [LayerTransferTask(54, [], history, 1, 0), LayerTransferTask(26, [], written, 0, 0)]
    gate = Event()
    monkeypatch.setitem(
        LayerwiseKVPoolWorker._submit_ready_layer_loads.__globals__,
        "get_attention_load_gate",
        lambda: gate,
    )
    worker._submit_ready_layer_loads()
    (load,) = worker.kv_recv_thread.add_request.call_args.args
    assert load.layer_id == 54 and load.wait_for_save_layers == (26, 52)
    gate.set()  # The L52 load boundary opens before the L52 save completes.

    recv = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    recv._stopping, recv.load_disabled, recv.save_disabled = Event(), Event(), Event()
    recv.layer_save_finished_events = {26: Event(), 52: Event()}
    recv.layer_save_finished_events[26].set()
    recv.sync_save_events = {26: Mock(), 52: Mock()}
    recv.save_failure_checker = recv.external_slot_release_waiter = None
    recv.group_builders = {
        group: LayerBatchBuilder(
            SimpleNamespace(
                group_block_len={group: [10]},
                group_block_stride={group: [10]},
                group_kv_caches_base_addr={group: [100]},
                group_layer_cache_entry_offsets={group: [0, 1]},
            ),
            10,
            1,
            group_id=group,
        )
        for group in (0, 1)
    }
    recv.layer_load_finished_events = {54: Event()}
    recv.final_layer_id, recv.h2d_stagger_us = 105, 0
    recv.max_transfer_blocks, recv.max_transfer_bytes = 8, 2048
    recv._batch_copy = Mock(return_value=0)
    # Report a pending event immediately so the test does not need a background thread.
    recv._wait_for_event = lambda event, *_: event.is_set()
    assert not recv._copy_gva_layers(load)
    recv._batch_copy.assert_not_called()

    recv.layer_save_finished_events[52].set()
    assert recv._copy_gva_layers(load)
    recv.sync_save_events[52].synchronize.assert_called_once()
    ordinary, current = recv._batch_copy.call_args_list
    assert ordinary.args[0].tolist() == [4000] and ordinary.args[1].tolist() == [140]
    assert ordinary.args[3] == current.args[3] == 1
    assert ordinary.kwargs == {"copy_flag": 0}
    assert current.args[0].tolist() == [2000] and current.args[1].tolist() == [120]
    assert current.kwargs == {"copy_flag": MEMCACHE_LAYERWISE_G2L}
    recv._batch_copy.reset_mock()
    if failure == "expired":
        written.write_lease_deadline = time.monotonic() - 1
    else:
        recv.save_disabled.set()
    assert not recv._copy_gva_layers(load)
    assert recv._batch_copy.call_count == 1
    assert recv._batch_copy.call_args.kwargs == {"copy_flag": 0}
