# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.eplb.eplb_state import compute_logical_maps

from vllm_ascend.distributed.eplb import online
from vllm_ascend.distributed.eplb.online import OnlineReplicas, ReplicaMove, choose_move


def test_move_requires_an_improvement_after_eviction():
    table = np.array([[[0, 1, 2], [2, 3, 0]], [[0, 1, -1], [2, 3, -1]]])
    hot = [100, 1, 1, 1]
    flat = [1, 1, 1, 1]
    assert choose_move(table, np.array([flat, hot])) == ReplicaMove(1, 0, 1, 0)
    assert choose_move(table, np.array([hot, hot])) is None
    assert choose_move(table, np.array([flat, flat])) is None
    assert choose_move(table, np.zeros((2, 4))) is None


def test_use_free_slots_before_evicting():
    table = np.array([[[0, 1, -1], [2, 3, -1]]])
    data = np.array([[0, 0, 20, 100]])
    assert choose_move(table, data) == ReplicaMove(0, -1, 0, 3)
    with pytest.raises(ValueError, match="loads"):
        choose_move(table, -data)
    table[0, 0, 0] = -1
    with pytest.raises(ValueError, match="layout"):
        choose_move(table, data)


def _pool(monkeypatch, rank=1, ep=2):
    rows = online.initial_online_layout(2, 2 * ep, ep)
    if ep == 2:
        rows[0] = [0, 1, 2, 2, 3, 0]
    layers = []
    for i, row in enumerate(rows):
        local = row[rank * 3 : rank * 3 + 3]
        weights = [torch.tensor([i * 10 + eid]) for eid in local]
        if local[-1] < 0:
            weights[-1] = weights[0]
        layers.append(
            SimpleNamespace(
                weights=weights,
                eplb_state=None,
                quant_method=SimpleNamespace(get_eplb_weight_views=lambda layer: [layer.weights]),
            )
        )
    model = SimpleNamespace(num_logical_experts=2 * ep, moe_layers=layers)
    p2l = torch.tensor(rows)
    l2p, rep = compute_logical_maps(p2l, 2 * ep)
    if ep > 2:
        l2p = torch.nn.functional.pad(l2p, (0, 1), value=-1)
    ms = SimpleNamespace(
        model=model, physical_to_logical_map=p2l, logical_to_physical_map=l2p, logical_replica_count=rep
    )
    group = SimpleNamespace(size=lambda: ep, rank=lambda: rank)
    monkeypatch.setattr(
        online.dist, "all_gather_object", lambda items, obj, group: items.__setitem__(slice(None), [obj] * ep)
    )
    monkeypatch.setattr(online.dist, "barrier", lambda group: None)
    monkeypatch.setattr(online.dist, "all_reduce", lambda *a, **k: None)

    def recv(tensors, peer, eid):
        assert (peer, eid) == (0, 0)
        tensors[0].fill_(10)

    transport = SimpleNamespace(add_recv=recv, execute=lambda: None)
    monkeypatch.setattr(online, "AscendGlooEplbCommunicator", lambda g: transport)
    return OnlineReplicas(ms, rows, group)


@pytest.mark.parametrize("accepted", [True, False])
def test_collective_commit_or_rollback(monkeypatch, accepted):
    pool = _pool(monkeypatch)
    old = pool.state.physical_to_logical_map.clone()
    original = [[t.data_ptr() for t in group[0]] for group in pool.views]
    scratch = pool.spares[-1][0].data_ptr()
    votes = iter([True, accepted])
    monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes))
    assert pool._apply(ReplicaMove(1, 0, 1, 0)) is accepted
    assert pool.generation == int(accepted)
    if accepted:
        old[:, 5] = torch.tensor([-1, 0])
        assert pool.views[0][0][2] is pool.views[0][0][0]
        assert pool.views[1][0][2].data_ptr() == scratch
        assert pool.views[1][0][2].item() == 10
        assert pool.spares[-1][0].data_ptr() == original[0][-1]
    else:
        assert [[t.data_ptr() for t in group[0]] for group in pool.views] == original
        assert pool.spares[-1][0].data_ptr() == scratch
    assert torch.equal(pool.state.physical_to_logical_map, old)
    l2p, rep = compute_logical_maps(old, 4)
    assert torch.equal(pool.state.logical_to_physical_map, l2p)
    assert torch.equal(pool.state.logical_replica_count, rep)
    assert np.array_equal(pool.table.reshape(2, -1), old.numpy())


def test_reject_invalid_move_before_transfer(monkeypatch):
    pool = _pool(monkeypatch)
    assert not pool._apply(ReplicaMove(1, 0, 1, 2))
    assert not pool._apply(ReplicaMove(1, 1, 0, 3))
    assert not pool._apply(ReplicaMove(-1, 0, 1, 0))
    assert not pool._apply(ReplicaMove(1, -2, 1, 0))
    assert pool.generation == 0


def test_reject_detached_operator_lists(monkeypatch):
    pool = _pool(monkeypatch)
    layer = pool.layers[0]
    layer.quant_method.get_eplb_weight_views = lambda layer: [list(layer.weights)]
    rows = pool.table.reshape(2, -1).tolist()
    with pytest.raises(ValueError, match="operator lists"):
        OnlineReplicas(pool.state, rows, pool.group)


def test_reject_parameterized_receive_cast(monkeypatch):
    class PackedWeights(list):
        nz_cast_spec = object()

    pool = _pool(monkeypatch)
    layer = pool.layers[0]
    layer.weights = PackedWeights(layer.weights)
    with pytest.raises(ValueError, match="parameterized NZ"):
        OnlineReplicas(pool.state, pool.table.reshape(2, -1).tolist(), pool.group)


@pytest.mark.parametrize("ep", [8, 16])
def test_cold_online_layout_has_no_active_redundancy(ep):
    slots = np.asarray(online.initial_online_layout(40, 384, ep)).reshape(40, ep, -1)
    assert np.all(slots[:, :, -1] == -1)
    assert np.all(slots[:, :, :-1].reshape(40, 384) == np.arange(384))
    counts = np.ones((40, 384), dtype=np.int64)
    counts[5, 0] = 10000
    move = choose_move(slots, counts)
    assert move is not None and move.layer == 5 and move.donor == -1 and move.expert == 0
    with pytest.raises(ValueError, match="equal primary"):
        online.initial_online_layout(40, 385, ep)


@pytest.mark.parametrize("accept", [True, False])
def test_replace_an_obsolete_replica_in_the_same_layer(monkeypatch, accept):
    # Rank 1 has a cold extra copy of 0. A different expert on rank 0 gets hot.
    pool = _pool(monkeypatch)
    counts = np.array([[0, 100, 1, 1], [1, 1, 1, 1]])
    move = choose_move(pool.table, counts)
    assert move == ReplicaMove(1, 0, 0, 1)
    retired = pool.views[0][0][-1]
    staging = pool.spares[-1][0]

    def recv(tensors, peer, expert):
        assert (peer, expert) == (0, 1)
        tensors[0].fill_(1)

    monkeypatch.setattr(
        online, "AscendGlooEplbCommunicator", lambda g: SimpleNamespace(add_recv=recv, execute=lambda: None)
    )
    votes = iter([True, accept])
    monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes))
    if not accept:
        assert not pool._apply(move)
        assert pool.views[0][0][-1] is retired
        assert pool.spares[-1][0] is staging
        assert pool.table[0, 1, -1] == 0
        assert pool.state.physical_to_logical_map[0, -1].item() == 0
        assert pool.generation == 0
        return
    assert pool._apply(move)
    assert pool.views[0][0][-1] is staging
    assert pool.spares[-1][0] is retired
    assert pool.table[0, 1, -1] == 1
    assert not pool._apply(move)
    assert pool.generation == 1


def test_init_propagates_peer_error(monkeypatch):
    pool = _pool(monkeypatch)
    monkeypatch.setattr(
        online.dist,
        "all_gather_object",
        lambda items, obj, group: items.__setitem__(slice(None), ["invalid view", obj]),
    )
    with pytest.raises(ValueError, match="rank 0: invalid view"):
        OnlineReplicas(pool.state, pool.table.reshape(2, -1).tolist(), pool.group)


def test_invalid_counts_still_broadcast_skip(monkeypatch):
    pool = _pool(monkeypatch, rank=0)
    sent = []
    monkeypatch.setattr(online, "_bcast_rank0", lambda obj, group: sent.append(obj))
    pool.rebalance(torch.full((3, 2, 4), float("nan")))
    pool.rebalance(torch.ones(3, 4))
    pool.rebalance(torch.ones(3, 2, 2))
    pool.table[0, 0, 0] = -2
    pool.rebalance(torch.ones(3, 2, 4))
    pool.table[0, 0, 0] = 4
    pool.rebalance(torch.ones(3, 2, 4))
    assert sent == [None] * 5
    assert pool.generation == 0


def test_peak_shortlist_preserves_tie_order():
    # Prefer rank 1, layer 0, expert 0 even if the primary row is reversed.
    table = np.array([[[1, 0, -1], [2, 3, -1], [4, 5, -1]]] * 2)
    counts = np.array([[30, 30, 1, 1, 1, 1]] * 2)
    assert choose_move(table, counts) == ReplicaMove(1, -1, 0, 0)
    # Splitting a load on just one of two tied ranks cannot reduce the peak.
    assert choose_move(table, np.array([[30, 30, 30, 30, 1, 1]] * 2)) is None


def test_peak_tie_can_be_relieved_by_a_shared_expert():
    table = np.array([[[0, 1, -1], [2, 3, 0], [4, 5, -1]]])
    counts = np.array([[60, 4, 2, 2, 1, 1]])
    assert choose_move(table, counts) == ReplicaMove(2, -1, 0, 0)


def test_eviction_can_change_the_peak_rank():
    # Releasing the copy of 2 on rank 0 allows a replacement with expert 3
    # from rank 1, even though rank 0 currently has the largest load.
    table = np.array([[[0, 1, 2], [2, 3, -1], [4, 5, -1]]])
    counts = np.array([[8, 10, 17, 1, 8, 6]])
    assert choose_move(table, counts) == ReplicaMove(0, 0, 0, 3)


def test_gloo_staging_reuse_and_cancel(monkeypatch):
    pool = _pool(monkeypatch)
    transports = []

    class Queue:
        def __init__(self, group):
            transports.append(self)
            self.pending = []

        def add_recv(self, tensors, source, expert):
            self.pending.append((tensors, expert))

        def execute(self):
            ((tensors, expert),) = self.pending
            tensors[0].fill_(expert)
            self.pending.clear()

    monkeypatch.setattr(online, "AscendGlooEplbCommunicator", Queue)
    assert pool._apply(ReplicaMove(1, 0, 1, 0))
    assert pool._apply(ReplicaMove(1, 1, 1, 1))
    assert len(transports) == 1
    # A peer declines after add_recv. Do not execute this stale receive later.
    votes = iter([False, True, True])
    monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes))
    assert not pool._apply(ReplicaMove(1, 1, 0, 0))
    assert pool.generation == 2
    assert pool._apply(ReplicaMove(1, 1, 0, 1))
    assert len(transports) == 2
    assert pool.generation == 3
    assert pool.table[0, 1, -1] == 1
    assert pool.views[0][0][-1].item() == 1


def test_first_window_fills_disjoint_ranks_and_layers():
    table = np.asarray(online.initial_online_layout(4, 16, 8)).reshape(4, 8, 3)
    counts = np.ones((4, 16), dtype=np.int64)
    for layer in range(4):
        counts[layer, layer * 4] = 100 + layer
    moves = online.initial_moves(table, counts)
    # The first maximum has several possible receivers. Preserve other senders.
    assert moves[0] == ReplicaMove(1, -1, 3, 12)
    assert {m.layer for m in moves} == set(range(4))
    assert {r for m in moves for r in (m.expert // 2, m.rank)} == set(range(8))
    assert all(m.donor == -1 and m.expert == m.layer * 4 for m in moves)
    assert online.initial_moves(table, np.ones_like(counts)) == []
    # All four layers now depend on the same source.
    counts.fill(1)
    counts[:, 0] = 100
    assert len(online.initial_moves(table, counts)) == 1
    table[0, 1, -1] = 0
    with pytest.raises(ValueError, match="unused"):
        online.initial_moves(table, counts)


def test_initial_batch_rejects_conflicts_and_rolls_back_both_layers(monkeypatch):
    pool = _pool(monkeypatch, ep=4)
    first = ReplicaMove(1, -1, 0, 0)
    second = ReplicaMove(3, -1, 1, 4)
    before = pool.state.physical_to_logical_map.clone()
    suffix = pool.views[0][0][-1]
    assert not pool._apply(first, ReplicaMove(3, -1, 1, 1))  # reused source
    assert not pool._apply(first, ReplicaMove(3, -1, 0, 4))  # reused layer
    assert not pool._apply(first, ReplicaMove(3, -1, 1, 2))  # receiver becomes sender
    votes = iter([True, False, True, True])
    monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes))
    assert not pool._apply(first, second)
    assert pool.generation == 0
    assert pool.views[0][0][-1] is suffix
    assert torch.equal(pool.state.physical_to_logical_map, before)
    assert pool._apply(first, second)
    before[0, 5] = 0
    before[1, 11] = 4
    assert torch.equal(pool.state.physical_to_logical_map, before)
    assert pool.generation == 1
    assert len(pool.spares) == 1
