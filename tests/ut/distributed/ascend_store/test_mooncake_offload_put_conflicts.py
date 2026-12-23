# SPDX-License-Identifier: Apache-2.0
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload


@pytest.fixture
def put_worker():
    return NS(
        _filter_pool_existing_keys=Mock(side_effect=list),
        _layerwise_key_batches=lambda keys: [keys] if keys else [],
        m_store=NS(batch_put_start=Mock(return_value=[-705])),
        _put_started_keys=set(),
        _put_started_keys_lock=threading.Lock(),
        _queue_layerwise_revoke_keys=Mock(),
    )


def test_offload_skips_groups_without_local_layers():
    worker = NS(cacheable_group_ids=[0, 1], group_num_layers={0: 2, 1: 0})
    assert list(block_key_offload._local_cache_groups(worker)) == [0]

    worker.group_num_layers = {0: 2}
    with pytest.raises(RuntimeError, match="missing group_num_layers"):
        list(block_key_offload._local_cache_groups(worker))


def test_private_put_conflict_leaves_key_unowned(put_worker):
    worker = put_worker
    key = "offload_v1:private"
    request = NS(transfer=NS(save_block_keys=[None]))
    block_key_offload._open_puts(worker, [(request, key, 0, 128)])

    worker.m_store.batch_put_start.assert_called_once_with([key], [128])
    worker._filter_pool_existing_keys.assert_called_once_with([key])
    assert request.transfer.save_block_keys == [None]
    assert not worker._put_started_keys
    worker._queue_layerwise_revoke_keys.assert_not_called()


def test_put_rejection_keeps_only_owned_sessions(put_worker):
    worker = put_worker
    worker.m_store.batch_put_start.return_value = [0, -705, -1]
    request = NS(
        req_id="r", layerwise_request_id="inc", target_token_len=128, transfer=NS(save_block_keys=[None, None, None])
    )
    block_key_offload._open_puts(
        worker, [(request, "owned", 0, 128), (request, "competing", 1, 128), (request, "failed", 2, 128)]
    )
    worker.m_store.batch_put_start.assert_called_once_with(["owned", "competing", "failed"], [128] * 3)
    assert worker._put_started_keys == {"owned"}
    assert request.transfer.save_block_keys == ["owned", None, None]
    worker._queue_layerwise_revoke_keys.assert_not_called()


def test_window_continuation_keeps_public_key_after_conflict(put_worker):
    worker = put_worker
    vars(worker).update(
        _layer_load_aborted=threading.Event(),
        _block_key_snapshots={},
        _reused_layers_by_group={0: [0]},
        _is_layerwise_save_owner=lambda group: True,
        _layerwise_save_mask=lambda *_: None,
        _make_layerwise_full_key=lambda group, key: key,
        _compute_reachable_load_masks=lambda request, aligned: None,
        _open_layerwise_get_sessions=Mock(),
        _check_hybrid_load_errors=Mock(),
        cacheable_group_ids=[0],
        cache_transfer_granularity=128,
        grouped_block_size=[128],
        hash_block_size=128,
        group_uses_align_state=[False],
        group_block_len=[[128]],
        group_num_layers={0: 1},
        kv_cache_config=NS(kv_cache_groups=[NS(kv_cache_spec=NS(num_retained_tokens=127))]),
    )
    request = NS(
        req_id="r",
        layerwise_request_id="inc",
        is_last_chunk=False,
        load_spec=None,
        target_token_len=128,
        num_prompt_tokens=256,
        can_save=True,
        save_start_token=0,
        block_hashes=[b"a"],
        block_ids_by_group=[[1]],
        transfer=NS(store_masks=None),
    )
    groups = block_key_offload.prepare_offload_sessions(worker, [request], "batch")
    worker.m_store.batch_put_start.assert_called_once_with(["61"], [128])
    assert groups[0][0].transfer.save_block_keys == []
    assert worker._block_key_snapshots == {"r": {0: {}}}

    request.target_token_len = 256
    request.load_spec = NS(can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=128)
    assert block_key_offload._load_entries(worker, request, 0, [b"a"], None) == [("61", 0)]
    request.load_spec.layerwise_previous_step = False
    assert block_key_offload._load_entries(worker, request, 0, [b"a"], None) == [("61", 0)]


def test_required_snapshot_probe_failure_aborts_before_publishing_snapshots(put_worker):
    worker = put_worker
    worker._filter_pool_existing_keys = Mock(side_effect=RuntimeError("probe timeout"))
    vars(worker).update(
        _layer_load_aborted=threading.Event(),
        _data_plane=NS(finish_sessions=Mock()),
        _block_key_snapshots={},
        _reused_layers_by_group={0: [0]},
        _is_layerwise_save_owner=lambda group: True,
        _layerwise_save_mask=lambda *_: None,
        _make_layerwise_full_key=lambda group, key: key,
        _compute_reachable_load_masks=lambda request, aligned: None,
        _open_layerwise_get_sessions=Mock(),
        _check_hybrid_load_errors=Mock(),
        cacheable_group_ids=[0],
        cache_transfer_granularity=128,
        grouped_block_size=[128],
        hash_block_size=128,
        group_uses_align_state=[True],
        group_block_len=[[128]],
        group_num_layers={0: 1},
        vllm_config=NS(speculative_config=None),
    )
    request = NS(
        req_id="r-snap",
        layerwise_request_id="inc",
        is_last_chunk=False,
        load_spec=None,
        target_token_len=128,
        num_prompt_tokens=256,
        can_save=True,
        save_start_token=0,
        block_hashes=[b"a"],
        block_ids_by_group=[[1]],
        transfer=NS(store_masks=None),
    )
    with pytest.raises(RuntimeError, match="probe timeout"):
        block_key_offload.prepare_offload_sessions(worker, [request], "batch")

    worker._filter_pool_existing_keys.assert_called_once_with(["offload_v1:batch:0:128:0"], raise_on_error=True)
    worker.m_store.batch_put_start.assert_not_called()
    assert worker._layer_load_aborted.is_set()
    worker._data_plane.finish_sessions.assert_called_once_with()
    assert worker._block_key_snapshots == {}

    worker._layer_load_aborted.clear()
    worker._data_plane.finish_sessions.reset_mock()
    worker._filter_pool_existing_keys = Mock(return_value=[])
    block_key_offload.prepare_offload_sessions(worker, [request], "batch")
    assert "r-snap" in worker._block_key_snapshots
    assert worker._block_key_snapshots["r-snap"][0][0].key == "offload_v1:batch:0:128:0"
