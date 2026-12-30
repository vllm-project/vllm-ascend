# SPDX-License-Identifier: Apache-2.0
"""Unit tests for adaptive small-delta layer coalescing in MooncakePushConnectorWorker."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (
    LayerTransferBatch,
    MooncakePushConnectorWorker,
)


def _make_worker(coalesce_group_size: int = 8) -> MooncakePushConnectorWorker:
    worker = MooncakePushConnectorWorker.__new__(MooncakePushConnectorWorker)
    worker._shared_layer_indices = {}
    worker._pending_sends = []
    worker._coalesce_group_size = coalesce_group_size
    worker._coalesce_active = False
    worker._coalesce_ready = 0
    worker._supports_write_arrays = True
    worker.engine = MagicMock()
    worker.engine.batch_transfer_sync_write_arrays.return_value = 0
    return worker


def test_adaptive_coalescing_enables_only_for_hot_small_delta_steps():
    worker = _make_worker(8)

    # Cold request (remote_num_computed_tokens == 0): keep immediate layer release.
    cold_meta = SimpleNamespace(
        push_send_requests={"r1": SimpleNamespace(remote_num_computed_tokens=0, remote_num_external_tokens=4096)}
    )
    worker._update_adaptive_coalescing(cold_meta)
    assert worker._coalesce_active is False

    # Hot small-delta request (external < computed): enable coalescing.
    hot_meta = SimpleNamespace(
        push_send_requests={"r2": SimpleNamespace(remote_num_computed_tokens=58880, remote_num_external_tokens=6144)}
    )
    worker._update_adaptive_coalescing(hot_meta)
    assert worker._coalesce_active is True

    # Mixed hot + cold batch: fall back to immediate layer release.
    mixed_meta = SimpleNamespace(
        push_send_requests={
            "r2": SimpleNamespace(remote_num_computed_tokens=58880, remote_num_external_tokens=6144),
            "r3": SimpleNamespace(remote_num_computed_tokens=0, remote_num_external_tokens=8192),
        }
    )
    worker._update_adaptive_coalescing(mixed_meta)
    assert worker._coalesce_active is False


def test_adaptive_coalescing_never_switches_with_pending_sends():
    worker = _make_worker(8)
    worker._coalesce_active = True
    worker._pending_sends = [(MagicMock(), MagicMock())]
    cold_meta = SimpleNamespace(
        push_send_requests={"r1": SimpleNamespace(remote_num_computed_tokens=0, remote_num_external_tokens=4096)}
    )
    worker._update_adaptive_coalescing(cold_meta)
    assert worker._coalesce_active is True


def test_grouped_layer_transfer_coalesces_arrays_and_synchronizes_once():
    worker = _make_worker(4)
    peer = (0, 0, 0)
    remote_meta = SimpleNamespace()
    peer_worker = SimpleNamespace(local_ip="10.0.0.2", te_rpc_port=15000)
    shared_event = MagicMock()
    other_event = MagicMock()

    b1 = LayerTransferBatch("layer.0", peer, remote_meta, (), shared_event, (0, 0, 1))
    b2 = LayerTransferBatch("layer.1", peer, remote_meta, (), shared_event, (0, 0, 1))
    b3 = LayerTransferBatch("layer.2", peer, remote_meta, (), other_event, (0, 0, 1))

    arrays = {
        "layer.0": (
            np.array([100], dtype=np.uint64),
            np.array([200], dtype=np.uint64),
            np.array([64], dtype=np.uint64),
            peer_worker,
        ),
        "layer.1": (
            np.array([300, 400], dtype=np.uint64),
            np.array([500, 600], dtype=np.uint64),
            np.array([64, 128], dtype=np.uint64),
            peer_worker,
        ),
        "layer.2": (
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.uint64),
            peer_worker,
        ),
    }
    worker._collect_layer_transfer_arrays = lambda batch: arrays[batch.layer_name]

    err = worker._execute_grouped_layer_transfer((b1, b2, b3))
    assert err is None
    shared_event.synchronize.assert_called_once()
    other_event.synchronize.assert_called_once()
    worker.engine.batch_transfer_sync_write_arrays.assert_called_once()
    session, src, dst, lengths = worker.engine.batch_transfer_sync_write_arrays.call_args.args
    assert session == "10.0.0.2:15000"
    assert src.tolist() == [100, 300, 400]
    assert dst.tolist() == [200, 500, 600]
    assert lengths.tolist() == [64, 64, 128]


def test_grouped_layer_transfer_rejects_mismatched_peers():
    worker = _make_worker(4)
    remote_meta = SimpleNamespace()
    b1 = LayerTransferBatch("layer.0", (0, 0, 0), remote_meta, (), MagicMock(), (0, 0, 1))
    b2 = LayerTransferBatch("layer.1", (0, 0, 1), remote_meta, (), MagicMock(), (0, 0, 1))
    worker._collect_layer_transfer_arrays = MagicMock(
        return_value=(
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.uint64),
            SimpleNamespace(local_ip="10.0.0.2", te_rpc_port=15000),
        )
    )
    err = worker._execute_grouped_layer_transfer((b1, b2))
    assert err is not None and "Inconsistent peer" in err
