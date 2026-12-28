# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.eplb.eplb_state import compute_logical_maps

from vllm_ascend.distributed.eplb import online
from vllm_ascend.distributed.eplb.online import OnlineReplicas, PrimarySwap, ReplicaMove, choose_move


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


def _pool(monkeypatch, rank=1, ep=2, budget=1, warmup=None, num_layers=2, allow_primary_migration=False):
    rows = online.initial_online_layout(num_layers, 2 * ep, ep)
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
    return OnlineReplicas(
        ms, rows, group, budget=budget, warmup=warmup, allow_primary_migration=allow_primary_migration
    )


def _vote_on_publication(monkeypatch, pool, accepted):
    # Accept preparation and transfer, then vote on the first publication.
    # A subsequent retry succeeds on all ranks.
    votes = iter([True, True, accepted])
    monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes, True))


@pytest.mark.parametrize("failure", ["execute", "sync", "peer"])
def test_install_votes_on_transfer_failure_before_publication(monkeypatch, failure):
    pool = _pool(monkeypatch, ep=4)
    pool._initial_batches = [[(0, 1, 0)]]
    original = pool.state.physical_to_logical_map.clone()
    suffix = pool.views[0][0][-1]
    error = RuntimeError("injected failure")
    votes = []

    def fail():
        raise error

    def agree(ok):
        votes.append(ok)
        return ok and not (len(votes) == 2 and failure == "peer")

    monkeypatch.setattr(pool, "_agree", agree)
    if failure == "execute":
        pool._transport = SimpleNamespace(add_recv=lambda *args: None, execute=fail)
    elif failure == "sync":
        monkeypatch.setattr(pool, "_sync", fail)
    with pytest.raises(RuntimeError, match="weight transfer failed") as exc:
        pool.install()
    assert exc.value.__cause__ is (None if failure == "peer" else error)
    assert votes == [True, failure == "peer"]
    assert pool.generation == 0 and pool._transport is None
    assert pool.views[0][0][-1] is suffix
    assert torch.equal(pool.state.physical_to_logical_map, original)


@pytest.mark.parametrize("accepted", [True, False])
def test_collective_commit_or_rollback(monkeypatch, accepted):
    pool = _pool(monkeypatch)
    old = pool.state.physical_to_logical_map.clone()
    original = [[t.data_ptr() for t in group[0]] for group in pool.views]
    scratch = pool.spares[-1][0].data_ptr()
    _vote_on_publication(monkeypatch, pool, accepted)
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


def test_primary_exchange_when_replicas_are_more_valuable_elsewhere(monkeypatch):
    pool = _pool(monkeypatch, rank=0, allow_primary_migration=True)
    # Both ranks need their layer 0 replicas. Swapping two layer 1
    # primaries changes its rank totals from (20, 2) to (11, 11).
    counts = np.array([[200, 1, 200, 1], [10, 10, 1, 1]])
    assert choose_move(pool.table, counts) is None
    proposed = []
    monkeypatch.setattr(online, "_bcast_rank0", lambda moves, group: proposed.extend(moves))
    pool.rebalance(torch.tensor(counts[None]))
    assert proposed == [PrimarySwap(1, 0, 2)]
    # With free slots a replica saves five units per transfer vs 9/2.
    empty = pool.table[1:]
    assert choose_move(empty, counts[1:], allow_primary_migration=True) == ReplicaMove(1, -1, 0, 0)
    assert choose_move(empty, np.ones((1, 4)), allow_primary_migration=True) is None


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("accepted", [True, False])
def test_primary_exchange_preserves_addresses_and_replica_owners(monkeypatch, graph, accepted):
    warmup = SimpleNamespace(plan=None, graph=True, restore=lambda group, layers: 1) if graph else None
    pool = _pool(monkeypatch, ep=4 if graph else 2, warmup=warmup, allow_primary_migration=True)
    before = pool.table.copy()
    slot = pool.views[1][0][0]
    address = slot.data_ptr()
    sent = []

    def send(tensors, peer, expert):
        sent.append((tensors[0].item(), peer, expert))

    def recv(tensors, peer, expert):
        assert (peer, expert) == (0, 0)
        tensors[0].fill_(10)

    pool._transport = SimpleNamespace(add_send=send, add_recv=recv, execute=lambda: None)
    _vote_on_publication(monkeypatch, pool, accepted)
    assert pool._apply(PrimarySwap(1, 0, 2)) is accepted
    assert sent == [(12, 0, 2)]
    assert pool.generation == int(accepted)
    assert pool.views[1][0][0].data_ptr() == address
    assert slot.item() == (10 if accepted else 12)
    if accepted:
        before[1, :2, 0] = [2, 0]
    assert np.array_equal(pool.table, before)
    assert torch.equal(pool.state.physical_to_logical_map, torch.tensor(before.reshape(2, -1)))
    assert pool.state.logical_to_physical_map[1, 0, 0].item() == (3 if accepted else 0)
    if graph and accepted:
        # A later replica transfer must read from the new owner.
        assert pool._prepare(pool.table.copy(), ReplicaMove(2, -1, 1, 0)) == (1, 0)


def test_reject_invalid_primary_exchange(monkeypatch):
    assert not _pool(monkeypatch)._apply(PrimarySwap(1, 0, 2))
    pool = _pool(monkeypatch, allow_primary_migration=True)
    assert not pool._apply(PrimarySwap(0, 0, 2))  # already present as replicas
    assert not pool._apply(PrimarySwap(1, 0, 1))  # same owner
    assert not pool._apply(PrimarySwap(1, 0, 4))  # missing primary
    assert not pool._apply(PrimarySwap(1, 0, 2), ReplicaMove(1, 0, 1, 0))
    assert pool.generation == 0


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
    counts: np.ndarray = np.ones((40, 384), dtype=np.int64)
    counts[5, 0] = 10000
    move = choose_move(slots, counts)
    assert isinstance(move, ReplicaMove) and move.layer == 5 and move.donor == -1 and move.expert == 0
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
    _vote_on_publication(monkeypatch, pool, accept)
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


def test_init_propagates_base_oom_to_peer(monkeypatch):
    pool = _pool(monkeypatch)
    rows = pool.table.reshape(2, -1).tolist()
    schemas: list[object] = [None, None]

    def oom(sample):
        raise torch.OutOfMemoryError("base allocation failed")

    def gather(items, obj, group):
        schemas[group.rank()] = obj
        items[:] = schemas

    monkeypatch.setattr(online.dist, "all_gather_object", gather)
    with monkeypatch.context() as local:
        local.setattr(online, "_allocate_receive_buffer", oom)
        with pytest.raises(ValueError, match="rank 1: base allocation failed"):
            OnlineReplicas(pool.state, rows, pool.group)
    # Replay the gathered failure on the rank whose own allocation succeeds.
    pool.group.rank = lambda: 0
    with pytest.raises(ValueError, match="rank 1: base allocation failed"):
        OnlineReplicas(pool.state, rows, pool.group)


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
    with monkeypatch.context() as peer:
        peer.setattr(pool, "_agree", lambda ok: False)
        assert not pool._apply(ReplicaMove(1, 1, 0, 0))
    assert pool.generation == 2
    assert pool._apply(ReplicaMove(1, 1, 0, 1))
    assert len(transports) == 2
    assert pool.generation == 3
    assert pool.table[0, 1, -1] == 1
    assert pool.views[0][0][-1].item() == 1


def test_first_window_fills_disjoint_ranks_and_layers():
    table = np.asarray(online.initial_online_layout(4, 16, 8)).reshape(4, 8, 3)
    counts: np.ndarray = np.ones((4, 16), dtype=np.int64)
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
    _vote_on_publication(monkeypatch, pool, False)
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


def test_one_suffix_per_layer_with_multiple_live_copies(monkeypatch):
    pool = _pool(monkeypatch, budget=2)
    first = pool.views[0][0][-1]
    assert len(pool.spares) == 2
    assert pool._apply(ReplicaMove(1, -1, 1, 0))
    assert len(pool.spares) == 1 and pool.views[0][0][-1] is first
    assert pool.table[:, 1, -1].tolist() == [0, 0]
    assert not pool._apply(ReplicaMove(1, -1, 0, 1))
    assert not pool._apply(ReplicaMove(1, 1, 0, 1))
    assert pool.generation == 1 and pool.spares[0][0] is not first


def test_graph_pool_keeps_captured_addresses_across_commit_and_rollback(monkeypatch):
    warmup = SimpleNamespace(plan=None, graph=True, restore=lambda group, layers: 2)
    pool = _pool(monkeypatch, ep=4, warmup=warmup, num_layers=4)
    # Keep the exact references a graph captured before any replica was active.
    suffixes = [layer.weights[-1] for layer in pool.layers]
    addresses = [t.data_ptr() for t in suffixes]
    assert addresses[:2] == addresses[2:] and addresses[0] != addresses[1]
    primary = [w for layer in pool.layers for w in layer.weights[:-1]]
    assert not set(addresses).intersection(w.data_ptr() for w in primary)
    originals = torch.stack(primary)
    values = iter([10, 20, 30, 40])

    def receive(tensors, peer, expert):
        tensors[0].fill_(next(values))

    monkeypatch.setattr(
        online, "AscendGlooEplbCommunicator", lambda group: SimpleNamespace(add_recv=receive, execute=lambda: None)
    )
    assert pool._apply(ReplicaMove(1, -1, 0, 0))
    # Layer 2 aliases layer 0 even when the other bucket is still free.
    assert not pool._apply(ReplicaMove(1, -1, 2, 0))
    assert pool._apply(ReplicaMove(1, -1, 1, 0))
    assert not pool._apply(ReplicaMove(1, 1, 2, 0))
    assert [t.item() for t in suffixes] == [10, 20, 10, 20]
    before = pool.state.physical_to_logical_map.clone()
    _vote_on_publication(monkeypatch, pool, False)
    move = ReplicaMove(1, 0, 2, 0)
    assert not pool._apply(move)
    assert torch.equal(pool.state.physical_to_logical_map, before)
    assert [t.item() for t in suffixes] == [10, 20, 10, 20]
    assert [layer.weights[-1].data_ptr() for layer in pool.layers] == addresses
    assert pool._apply(move)
    assert pool.table[:, 1, -1].tolist() == [-1, 0, 0, -1]
    assert [t.item() for t in suffixes] == [40, 20, 40, 20]
    assert [layer.weights[-1].data_ptr() for layer in pool.layers] == addresses
    assert torch.equal(torch.stack(primary), originals)


def test_cheapest_eviction_or_free_slot():
    table = np.asarray(online.initial_online_layout(3, 4, 2)).reshape(3, 2, 3)
    table[:2, 1, -1] = 0
    counts = np.array([[150, 0, 0, 0], [2, 0, 0, 0], [100, 0, 0, 0]])
    assert choose_move(table, counts, budget=2) == ReplicaMove(1, 1, 2, 0)
    # Only layer 0 can release layer 2's captured slot. Its penalty exceeds the gain.
    assert choose_move(table, counts, budget=2, graph=True) is None
    counts[2, 0] = 200
    assert choose_move(table, counts, budget=2, graph=True) == ReplicaMove(1, 0, 2, 0)
    assert choose_move(table, counts, budget=3) == ReplicaMove(1, -1, 2, 0)
    with pytest.raises(ValueError, match="layout"):
        choose_move(table, counts, budget=1)


def test_real_windows_calibrate_next_start_only(monkeypatch, tmp_path):
    from vllm_ascend.distributed.eplb import replica_budget as rb

    monkeypatch.setattr(rb.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(rb, "_bcast_rank0", lambda v, g: v)
    data = np.array([[100, 0, 0, 0], [0, 0, 100, 0]] * 4)
    rows = np.asarray(online.initial_online_layout(8, 4, 2)).reshape(8, 2, -1)
    profile = rb.WarmupBudget("test")
    assert profile.restore(group, 8) == 1
    profile.observe(rows, np.zeros_like(data))
    profile.observe(rows, data)
    assert not profile.path.exists()
    profile.observe(rows, data)
    assert profile.finished and profile.first is None
    assert rb.WarmupBudget("test").restore(group, 8) == 4
    # Even and odd layers need opposite receivers. Four buckets cause collisions on each rank.
    assert rb.select_budget(rows, data, data, graph=True) == 3
    assert rb.select_budget(rows, data, np.ones_like(data)) == 1
    assert rb.select_budget(rows, np.ones_like(data), np.ones_like(data)) == 1
    profile.observe(rows, np.ones_like(data))
    assert profile.restore(group, 8) == 4
    for text in ("invalid", '{"key":"test","budget":true}', '{"key":"test","budget":5}', '{"key":"other","budget":2}'):
        profile.path.write_text(text)
        assert profile.restore(group, 8) == 1
    assert len(list(profile.path.parent.iterdir())) == 1


def test_cache_isolated_and_non_owner_never_reads(monkeypatch, tmp_path):
    from vllm_ascend.distributed.eplb import replica_budget as rb

    monkeypatch.setattr(rb.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(eplb_config=SimpleNamespace(window_size=8, step_interval=8))
    )
    model = SimpleNamespace(model="org/model", revision="v1")
    prefill = rb.WarmupBudget.for_model(config, model, "prefill", "W4A8", 40, 384, 8)
    for phase, scheme, ep in (("decode", "W4A8", 8), ("prefill", "W8A8", 8), ("prefill", "W4A8", 16)):
        assert rb.WarmupBudget.for_model(config, model, phase, scheme, 40, 384, ep).key != prefill.key
    assert rb.WarmupBudget.for_model(config, model, "prefill", "W4A8", 40, 384, 8, graph=True).key != prefill.key
    mobile = rb.WarmupBudget.for_model(config, model, "prefill", "W4A8", 40, 384, 8, z_score=0.67)
    assert mobile.key != prefill.key
    model.revision = "v2"
    assert rb.WarmupBudget.for_model(config, model, "prefill", "W4A8", 40, 384, 8).key != prefill.key
    monkeypatch.setattr(rb, "_bcast_rank0", lambda v, g: 2)
    monkeypatch.setattr(rb.Path, "open", lambda *args, **kwargs: pytest.fail("non-owner read the cache"))
    assert prefill.restore(SimpleNamespace(size=lambda: 8, rank=lambda: 1), 40) == 2


def test_unwritable_budget_does_not_fail_forward(monkeypatch, tmp_path):
    from vllm_ascend.distributed.eplb import replica_budget as rb

    file = tmp_path / "file"
    file.write_text("preserve")
    monkeypatch.setattr(rb.envs, "VLLM_CACHE_ROOT", str(file))
    profile = rb.WarmupBudget("test")
    table = np.asarray(online.initial_online_layout(4, 4, 2)).reshape(4, 2, -1)
    for _ in range(2):
        profile.observe(table, np.ones((4, 4)))
    assert profile.finished and file.read_text() == "preserve"


@pytest.mark.parametrize("failure", ["none", "local", "peer", "base", "format"])
def test_optional_pool_growth_is_collective(monkeypatch, failure):
    allocate = online._allocate_receive_buffer
    calls = 0

    def reserve(sample):
        nonlocal calls
        calls += 1
        if (calls == 1 and failure == "base") or (calls == 4 and failure == "local"):
            raise torch.OutOfMemoryError("insufficient memory")
        if calls == 3 and failure == "format":
            raise RuntimeError("wrong format")
        return allocate(sample)

    monkeypatch.setattr(online, "_allocate_receive_buffer", reserve)
    monkeypatch.setattr(OnlineReplicas, "_agree", lambda self, ok: ok and failure != "peer")
    warmup = SimpleNamespace(plan=None, restore=lambda group, layers: 3)
    if failure in ("base", "format"):
        with pytest.raises(ValueError, match="setup failed"):
            _pool(monkeypatch, ep=4, warmup=warmup)
    else:
        pool = _pool(monkeypatch, ep=4, warmup=warmup)
        assert pool.budget == (3 if failure == "none" else 1)
        assert len(pool.spares) == pool.budget + 1


@pytest.mark.parametrize("fp32", [True, False])
def test_unmarked_weights_stay_independent(fp32):
    from vllm_ascend.quantization.methods.base import clone_expert_weights

    layer = SimpleNamespace(_static_logical_to_local_slot={0: 0})
    tensor = torch.arange(24, dtype=torch.bfloat16).reshape(4, 2, 3)
    before = tensor.clone()
    weights = clone_expert_weights(layer, tensor, fp32=fp32)
    assert len({weight.data_ptr() for weight in weights}) == 4
    assert torch.equal(torch.stack(weights), tensor)
    assert weights[0].dtype == (torch.float32 if fp32 else torch.bfloat16)
    weights[0].zero_()
    assert torch.equal(tensor, before)


@pytest.mark.parametrize("action", ["commit", "rollback", "fail", "drain"])
@pytest.mark.parametrize("primary", [True, False])
def test_background_does_not_publish_until_all_ready(monkeypatch, action, primary):
    from threading import Event, get_ident

    pool = _pool(monkeypatch, allow_primary_migration=True)
    move = PrimarySwap(1, 0, 2) if primary else ReplicaMove(1, 0, 1, 0)
    addr = pool.views[1][0][0].data_ptr()
    original = pool.table.copy()
    started, resume = Event(), Event()
    foreground = get_ident()
    received: list[torch.Tensor] = []

    def execute():
        assert foreground != get_ident()
        started.set()
        assert resume.wait(5)
        if action == "fail":
            raise RuntimeError("injected failure")
        received[0].fill_(10)

    def vote(tensor, group, async_op=False, **kwargs):
        if async_op:
            tensor.mul_(group.size())
            return SimpleNamespace(wait=lambda **k: None)

    transport = SimpleNamespace(
        add_recv=lambda tensors, *a: received.append(tensors[0]),
        add_send=lambda *a: None,
        execute=execute,
        set_stream=lambda stream: None,
    )
    pool._transport = transport
    monkeypatch.setattr(online, "_bcast_rank0", lambda *args: [move])
    monkeypatch.setattr(online.dist, "all_reduce", vote)
    pool.start_async()
    try:
        pool.rebalance(torch.ones(1, 2, 4))
        assert started.wait(3)
        pending = pool.pending
        assert pending is not None
        pool.rebalance(torch.ones(1, 2, 4))
        assert pending is pool.pending
        assert not pool.poll(pool.group)
        assert pool.views[1][0][0].item() == 12
        assert np.array_equal(pool.table, original)
        resume.set()
        pending.future.exception(timeout=3)
        assert not pool.poll(pool.group)
        assert pool.generation == 0
        if action == "drain":
            pool.drain(3)
            assert pool.pending is None
        elif action == "fail":
            with pytest.raises(RuntimeError, match="weight transfer failed"):
                pool.poll(pool.group)
        else:
            votes = iter([True, action == "commit"])
            monkeypatch.setattr(pool, "_agree", lambda ok: ok and next(votes))
            assert pool.poll(pool.group)
            assert pool.pending is None
        assert pool.generation == int(action == "commit")
        assert np.array_equal(pool.table, original) == (action != "commit")
        assert pool.views[1][0][0].data_ptr() == addr
        assert pool.views[1][0][0].item() == (10 if primary and action == "commit" else 12)
    finally:
        resume.set()
        if action == "fail":
            with pytest.raises(RuntimeError, match="injected failure"):
                pool.drain(3)
            pool.pending = None
        pool.close(3)


def test_match_independent_pairs_without_reusing_storage():
    # Two hot senders, two cold destinations, one suffix per rank and layer.
    t = np.repeat(np.array([[[0, 1, -1], [2, 3, -1], [4, 5, -1], [6, 7, -1]]]), 3, axis=0)
    x = np.array(
        [
            [70.0, 60.0, 0.0, 0.0, 48.0, 48.0, 48.0, 48.0],
            [48.0, 48.0, 48.0, 48.0, 70.0, 60.0, 0.0, 0.0],
            [72.0, 60.0, 0.0, 0.0, 48.0, 48.0, 48.0, 48.0],
        ]
    )
    old = t.copy()
    moves = online.choose_batch(t, x, 1, allow_primary_migration=True)
    assert len(moves) == 2
    assert moves[0] == choose_move(t, x, 1, allow_primary_migration=True)
    (a, left), (b, right) = [online._scope(t, o) for o in moves]
    assert a | b == set(range(4)) and not left & right
    np.testing.assert_array_equal(old, t)
    assert not online.choose_batch(t, np.ones_like(x), 1, allow_primary_migration=True)


@pytest.mark.parametrize("accepted", [False, True])
def test_mixed_batch_keeps_local_swap_and_checks_donor(monkeypatch, accepted):
    pool = _pool(monkeypatch, ep=4, num_layers=3, allow_primary_migration=True)
    transport = SimpleNamespace(
        add_recv=lambda tensors, *args: tensors[0].fill_(0), add_send=lambda *a: None, execute=lambda: None
    )
    monkeypatch.setattr(online, "AscendGlooEplbCommunicator", lambda group: transport)
    swap = PrimarySwap(0, 0, 2)
    # Disjoint endpoints alone are insufficient if a donor or destination is shared.
    assert pool._stage(swap, PrimarySwap(1, 1, 4)) is None
    assert pool._stage(swap, PrimarySwap(0, 4, 6)) is None
    pool.table[0, 3, -1] = 4
    assert pool._stage(swap, ReplicaMove(3, 0, 2, 4)) is None
    pool.table[0, 3, -1] = -1
    _vote_on_publication(monkeypatch, pool, accepted)
    assert pool._apply(swap, PrimarySwap(1, 4, 6)) is accepted
    assert pool.views[0][0][0].item() == (0 if accepted else 2)
    assert pool.table[1, 2, 0] == (6 if accepted else 4)


def test_window_expires_by_route_volume_and_does_not_slide_the_ceiling():
    t = np.array([[[0, 1, -1], [2, 3, -1]]])
    x = np.array([[48, 48, 48, 48]])
    remembered, guard = online._remember_window(None, t, x)
    assert remembered is not None and guard is None and remembered.remaining == 192
    interim, guard = online._remember_window(remembered, t, x // 4)
    assert interim is not None and guard is remembered and interim.ceiling is remembered.ceiling
    assert interim.remaining == 144
    assert online._remember_window(interim, t, x * 0)[0] is interim
    replaced, guard = online._remember_window(interim, t, x * 3 // 4)
    assert replaced is not None and guard is None and replaced.remaining == 144
    with pytest.raises(ValueError, match="reference counts"):
        online._remember_window(replaced, t, -x)


def test_window_rejects_damaging_primary_but_permits_equal_cost_exchange():
    t = np.array([[[0, 1, -1], [2, 3, -1]]])
    old = t.copy()
    ref, _ = online._remember_window(None, t, np.array([[90.0, 10.0, 10.0, 90.0]]))
    assert ref is not None
    assert not online._preserves_reference(t, PrimarySwap(0, 0, 2), ref, {0})
    assert online._preserves_reference(t, PrimarySwap(0, 0, 3), ref, {0})
    current = np.array([[54.0, 52.0, 50.0, 49.0]])
    assert not online.choose_batch(t, current, 1, allow_primary_migration=True, reference=ref)
    np.testing.assert_array_equal(t, old)


def test_window_considers_donor_and_replacement_independently():
    t = np.array([[[0, 1, -1], [2, 3, 0]], [[0, 1, -1], [2, 3, -1]]])
    saved = t.copy()
    ref, _ = online._remember_window(None, t, np.array([[90.0, 10.0, 5.0, 5.0], [90.0, 10.0, 5.0, 5.0]]))
    assert ref is not None
    assert not online._preserves_reference(t, online.ReplicaMove(1, 0, 1, 0), ref, {0, 1})
    assert online._preserves_reference(t, online.ReplicaMove(1, -1, 1, 0), ref, {1})
    assert not online._preserves_reference(t, online.ReplicaMove(1, 0, 0, 1), ref, {0})
    np.testing.assert_array_equal(t, saved)


def test_comparable_prefill_refreshes_reference_before_small_steps():
    t = np.array([[[0, 1, -1], [2, 3, -1]]])
    high = np.array([[12500, 12500, 12500, 12500]])
    latest = high - 1
    anchor, _ = online._remember_window(None, t, high)
    fresh, guard = online._remember_window(anchor, t, latest)
    assert fresh is not None and guard is None and fresh.remaining == latest.sum()
    small, guard = online._remember_window(fresh, t, np.full_like(high, 16))
    assert small is not None and guard is fresh and small.remaining == latest.sum() - 64
    np.testing.assert_array_equal(guard.counts, latest)


def test_joint_cache_loads_only_primaries_before_replica_install(monkeypatch, tmp_path):
    import json

    from vllm_ascend.distributed.eplb import replica_budget as rb

    monkeypatch.setattr(rb.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(rb, "_bcast_rank0", lambda value, group: value)
    group = SimpleNamespace(size=lambda: 4, rank=lambda: 0)
    rows = online.initial_online_layout(8, 8, 4)
    table = np.asarray(rows).reshape(8, 4, -1)
    profile = rb.WarmupBudget("joint", graph=True)
    profile.z_score = 0.67
    assert profile.bind_primaries(rows, group) == rows
    samples = np.ones((2, 8, 8))
    samples[:, :4, 0] = 1000
    profile.observe(table, samples, np.ones(2))
    assert not profile.path.exists()
    profile.observe(table, 2 * samples, np.full(2, 2))
    assert profile.plan is None and profile.restore(group, 8) == 1
    restored = rb.WarmupBudget("joint", graph=True)
    restored.z_score = profile.z_score
    primaries = np.asarray(restored.bind_primaries(rows, group)).reshape(table.shape)
    expected = rb.calibrate(samples, samples, 4, profile.z_score)
    assert restored.plan is not None
    np.testing.assert_array_equal(restored.plan.layout, expected.layout)
    assert restored.restore(group, 8) == expected.budget > 1
    np.testing.assert_array_equal(primaries[:, :, :-1], expected.layout[:, :, :-1])
    assert (primaries[:, :, -1] == -1).all() and restored.finished

    record = json.loads(profile.path.read_text())
    for error in ("fingerprint", "capacity", "primary", "replica"):
        bad = json.loads(json.dumps(record))
        row = bad["layout"][0][0]
        if error == "fingerprint":
            bad["key"] = "other"
        elif error == "capacity":
            bad["budget"] = 1
        elif error == "primary":
            row[1] = row[0]
        else:
            row[-1] = row[0]
        profile.path.write_text(json.dumps(bad))
        cold = rb.WarmupBudget("joint", graph=True)
        cold.z_score = profile.z_score
        assert cold.bind_primaries(rows, group) == rows and cold.plan is None


def test_restored_slots_drive_scoring_and_online_replacement(monkeypatch):
    from vllm_ascend.distributed.eplb.cross_layer_plan import SharedPlan

    layout = np.asarray(online.initial_online_layout(5, 8, 4)).reshape(5, 4, -1)
    layout[0, 1, -1] = layout[2, 1, -1] = 0
    plan = SharedPlan(layout, 2)
    profile = SimpleNamespace(plan=plan, graph=True, restore=lambda group, layers: 2)
    pool = _pool(monkeypatch, ep=4, warmup=profile, num_layers=5, allow_primary_migration=True)
    assert pool.slots[0, 1] != pool.slots[2, 1]
    pool.install()
    np.testing.assert_array_equal(pool.table, layout)
    heat = np.ones((5, 8))
    heat[4, 0] = 1000
    scores = online._score_moves(pool.table, heat, 2, slots=pool.slots)
    assert scores.donors[4, 1] == 0 and scores.gain[4, 1] > 0
    assert not pool._apply(ReplicaMove(1, 2, 4, 0))
    assert pool._apply(ReplicaMove(1, 0, 4, 0))
    assert pool.table[:, 1, -1].tolist() == [-1, -1, 0, -1, 0]
