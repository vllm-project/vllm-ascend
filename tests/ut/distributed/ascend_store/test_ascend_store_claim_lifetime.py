# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Lifetime of an external KV claim around the background GET of AscendStore.

Real components on CPU: the Core ``Scheduler`` (the V1 mode,
``async_scheduling=False``), the AscendStore scheduler and worker roles, the
live ``KVCacheStoreRecvingThread``, ``KVOutputAggregator``, and a scripted
store standing in for the Mooncake transport. The scenarios pin the three
transitions a load failure must keep apart: the request's own disposition,
ownership of the claim's blocks, and the terminal record that releases them.

A GET that failed without its transport being known to be finished (the
Mooncake client reports a timed-out transfer exactly like a missing key)
must publish no ``finished_recving``: it states the fact with a
non-terminal attestation, the scheduler quarantines the claim for the rest
of the engine's life and holds new async loads. A failure that is known to
be terminal keeps today's path.
"""

from __future__ import annotations

import logging
import threading
import time
from types import MethodType
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.outputs import KVConnectorOutput, KVLoadAttestation, ModelRunnerOutput

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (  # noqa: E402
    BLOCK,
    PREFIX_A,
    PREFIX_B,
    Engine,
    Request,
    RequestStatus,
    Scheduler,
    assert_recomputed_locally,
    codes_leaving_unwritten,
    consumer_tokens,
    expected_block_values,
    healthy_get,
    seed_store,
)
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    engine_factory as _engine_factory,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend

# The pytest fixture of the harness module, re-exported for this module.
engine_factory = _engine_factory

pytestmark = [pytest.mark.cpu_test]

BOUND = Scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS
CLAIM_BLOCKS = len(PREFIX_A) // BLOCK


def classify(engine: Engine, uncertain: bool) -> None:
    """Give the scripted store the backend's classifier: every GET reports
    `uncertain` beside its per-key codes."""

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        return self.behaviour(keys), uncertain

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)


def parked(engine: Engine, request: Request):
    return engine.scheduler._parked_async_claims[request.request_id]


def live_blocks(engine: Engine, request: Request) -> int:
    """Blocks the request's current table holds (0 once it is finished).

    A request that failed closed onto a fresh local start owns blocks of its
    own beside the quarantined claim, so the pool must account for both.
    """
    if request.request_id not in engine.scheduler.requests:
        return 0
    return len(engine.block_ids(request))


def settle(engine: Engine, expected_free: int) -> None:
    """Step until the connector's in-flight saves released their references
    to a finished request's blocks, then check the free count."""
    for _ in range(8):
        if engine.free_blocks() == expected_free:
            break
        engine.step()
    assert engine.free_blocks() == expected_free


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_uncertain_receive_publishes_no_record_and_keeps_the_claim(engine_factory, policy, caplog):
    engine = engine_factory(policy)
    seed_store(engine)
    free0 = engine.free_blocks()
    classify(engine, uncertain=True)
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    engine.store.behaviour = codes_leaving_unwritten(request, 1)

    with caplog.at_level(logging.ERROR):
        engine.step(track=[request])  # the load is admitted and its GET fails
    statement_step = engine.last_connector_output
    claim = parked(engine, request)
    engine.step(track=[request])  # nothing left to settle
    assert claim.permanent
    assert len(claim.blocks) == CLAIM_BLOCKS
    # Ownership: the claim is out of the allocator and never reused; the
    # request's own fresh-start table is legitimately held on top of it.
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    assert "unknown transport writer state" in caplog.text
    assert "WITHOUT the external KV cache" in caplog.text
    # No finished record; the failed key's block rides the per-block channel
    # and the statement is the non-terminal attestation of this rank.
    assert not statement_step.finished_recving
    assert statement_step.invalid_block_ids == {claim.blocks[1].block_id}
    statements = [a for a in statement_step.load_attestations if not a.terminal]
    assert len(statements) == 1 and statements[0].request_id == request.request_id
    assert statements[0].failed_objects == 1
    assert statements[0].expected_objects == CLAIM_BLOCKS
    assert not engine.last_connector_output.finished_recving
    assert engine.scheduler.connector.connector_scheduler._async_loading_req_ids.isdisjoint({request.request_id})

    # The request's own disposition.
    if policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
        assert request.request_id not in engine.scheduler.requests
    else:
        assert_recomputed_locally(engine, request)

    # The claim stays quarantined; a later store hit is computed locally on
    # blocks that are not the quarantined ones.
    settle(engine, free0 - CLAIM_BLOCKS)
    engine.store.behaviour = healthy_get
    gets = len(engine.store.get_calls)
    other = engine.request("consumer-b", consumer_tokens(PREFIX_B, 6))
    engine.step(track=[other])
    assert other.status == RequestStatus.RUNNING
    assert set(engine.block_ids(other)).isdisjoint(block.block_id for block in claim.blocks)
    # Its KV is what the model wrote, block by block, while the quarantined
    # claim sits in the same pool.
    tokens = list(other.all_token_ids)
    for block in range(len(PREFIX_B) // BLOCK):
        assert engine.block_values(other, block) == expected_block_values(engine, tokens, block)
    assert_recomputed_locally(engine, other)
    assert len(engine.store.get_calls) == gets
    settle(engine, free0 - CLAIM_BLOCKS)


def test_failure_known_terminal_keeps_todays_path(engine_factory):
    engine = engine_factory("recompute")
    seed_store(engine)
    free0 = engine.free_blocks()
    classify(engine, uncertain=False)
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    engine.store.behaviour = codes_leaving_unwritten(request, 1)

    engine.step(track=[request])
    engine.step(track=[request])

    assert not engine.scheduler._parked_async_claims
    assert not [a for a in engine.last_attestations if not a.terminal]
    assert_recomputed_locally(engine, request)
    assert engine.free_blocks() == free0


class _FakeMooncake:
    def __init__(self, codes, sleep_s=0.0, raises=False):
        self.codes, self.sleep_s, self.raises = codes, sleep_s, raises

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        time.sleep(self.sleep_s)
        if self.raises:
            raise RuntimeError("binding raised")
        return self.codes


def _backend(monkeypatch, fake):
    monkeypatch.setattr(mooncake_backend, "_transfer_timeout_s", lambda: 0.05)
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = fake
    return backend


@pytest.mark.parametrize(
    "fake, expected",
    [
        (_FakeMooncake([-1102, 4096]), ([-1102, 0], False)),
        (_FakeMooncake([-1102], sleep_s=0.12), ([-1102], True)),
        (_FakeMooncake([8192, 8192], sleep_s=0.12), ([0, 0], False)),
        (_FakeMooncake([], raises=True), (None, True)),
    ],
    ids=["quick-failure", "slow-failure", "slow-success", "binding-raised"],
)
def test_backend_classifies_a_failed_get_by_its_duration(monkeypatch, fake, expected):
    assert _backend(monkeypatch, fake).get_with_writer_state(["k"], [[1]], [[8]]) == expected


def test_backend_treats_the_store_wait_limit_as_uncertain(monkeypatch):
    monkeypatch.setattr(mooncake_backend, "_transfer_timeout_s", lambda: 3600.0)
    monkeypatch.setattr(mooncake_backend, "MOONCAKE_STORE_WAIT_TIMEOUT_S", 0.05)
    backend = _backend(monkeypatch, _FakeMooncake([-1102], sleep_s=0.12))
    assert backend.get_with_writer_state(["k"], [[1]], [[8]]) == ([-1102], True)


@pytest.mark.parametrize("codes, uncertain, raises", [([-1102], False, False), (None, True, True)])
def test_sync_load_path_fails_the_worker_on_an_unknown_writer_state(engine_factory, codes, uncertain, raises):
    engine = engine_factory("recompute")
    pool = engine.pool
    pool.m_store.get_with_writer_state = lambda keys, addrs, sizes, **_: (codes, uncertain)
    if raises:
        with pytest.raises(RuntimeError, match="Restart the engine"):
            pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]])
    else:
        assert pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]]) == codes


def test_late_peer_rank_releases_the_bound_expired_claim_through_the_connector(engine_factory):
    """TP=2 shape: rank A (the real worker) reports a failed block and its
    record; rank B (a silent second rank through the real aggregator) returns
    only after the liveness bound. Green on arrival: end-to-end coverage of
    the Core fix with the real connector, thread and aggregator."""
    engine = engine_factory("repair")
    seed_store(engine)
    free0 = engine.free_blocks()
    engine.aggregator = KVOutputAggregator(expected_finished_count=2)
    aggregate = engine.aggregator.aggregate
    silent = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
    late = {"output": None}
    engine.aggregator.aggregate = lambda outputs, **kw: aggregate(outputs + [late["output"] or silent], **kw)
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    engine.store.behaviour = codes_leaving_unwritten(request, 1)

    engine.step(track=[request])  # rank A: failed block, report, record; rank B silent
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS
    for _ in range(BOUND + 1):
        engine.step(track=[request])
    assert request.status == RequestStatus.WAITING
    assert not parked(engine, request).permanent
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - len(engine.block_ids(request))

    late["output"] = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={request.request_id})
    )
    engine.step(track=[request])
    assert not engine.scheduler._parked_async_claims
    assert engine.free_blocks() == free0 - len(engine.block_ids(request))
    assert request.status == RequestStatus.RUNNING


def peer_rank(engine: Engine, output_factory) -> None:
    """Aggregate a synthesized second rank beside the real worker: its output
    is output_factory() (None: the rank has nothing to say this step)."""
    engine.aggregator = KVOutputAggregator(expected_finished_count=2)
    aggregate = engine.aggregator.aggregate
    silent = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
    engine.aggregator.aggregate = lambda outputs, **kw: aggregate(outputs + [output_factory() or silent], **kw)


def healthy_rank_record(engine: Engine, request: Request) -> ModelRunnerOutput:
    """Rank B completed: its record and a terminal, content-certified attestation."""
    attestation = KVLoadAttestation(
        request_id=request.request_id,
        expected_objects=CLAIM_BLOCKS,
        loaded_objects=CLAIM_BLOCKS,
        failed_objects=0,
        certification="sha256",
        certified_objects=CLAIM_BLOCKS,
        certification_failures=0,
        terminal=True,
        transfer_generation=engine.scheduler._req_transfer_generation[request.request_id],
        source_rank=1,
    )
    return ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={request.request_id}, load_attestations=[attestation])
    )


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
@pytest.mark.parametrize("order", ["same_step", "peer_first"])
def test_uncertain_rank_and_healthy_rank_through_the_aggregator(engine_factory, policy, order):
    """TP=2: rank A (the real worker) fails with an unknown writer state, rank
    B (synthesized, through the real aggregator) completed. In one output or
    with rank B first: no finished record is released, exactly one permanent
    park, the policy disposition, no divergence error, no repair plan."""
    engine = engine_factory(policy)
    seed_store(engine)
    free0 = engine.free_blocks()
    classify(engine, uncertain=True)
    gate, entered = threading.Event(), threading.Event()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    failing = codes_leaving_unwritten(request, 1)

    def behaviour(keys):
        entered.set()
        gate.wait(timeout=30)
        return failing(keys)

    engine.store.behaviour = behaviour
    engine.step(track=[request], recv_progress=False)  # admitted; GET in flight
    assert entered.wait(timeout=10)
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS

    # Rank B's record and attestation ride the same step as rank A's statement,
    # or the step before it.
    peer_rank(engine, lambda: healthy_rank_record(engine, request))
    if order == "peer_first":
        engine.step(track=[request], recv_progress=False)
        # One rank's record is not the terminal record.
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        peer_rank(engine, lambda: None)

    gate.set()
    engine.step(track=[request])
    engine.step(track=[request])

    (parked_claim,) = engine.scheduler._parked_async_claims.values()
    assert parked_claim.permanent
    assert len(parked_claim.blocks) == CLAIM_BLOCKS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    assert not engine.scheduler.recovery_plans
    if policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
    else:
        assert_recomputed_locally(engine, request)
    settle(engine, free0 - CLAIM_BLOCKS)


def test_a_store_double_without_the_classifier_takes_the_plain_get_path():
    """A duck-typed store double auto-creates any attribute; the writer-state
    probe must not take that attribute for the real classifier (a MagicMock
    call returns a mock, not a (codes, writer_unknown) tuple). Instance-level
    injection and a class-level declaration must both still be honoured."""
    from unittest.mock import MagicMock

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
        writer_state_getter,
    )

    auto_created = MagicMock()
    assert writer_state_getter(auto_created) is None
    auto_created.get.return_value = [0, 0]

    class Injected:
        get_with_writer_state: Any

        def get(self, keys, addrs, sizes):
            return [0, 0]

    injected = Injected()
    injected.get_with_writer_state = MethodType(lambda self, keys, addrs, sizes: ([0, 0], True), injected)
    assert writer_state_getter(injected) is not None

    class Declared:
        def get(self, keys, addrs, sizes):
            return [0, 0]

        def get_with_writer_state(self, keys, addrs, sizes):
            return [0, 0], False

    assert writer_state_getter(Declared()) is not None


# ---------------------------------------------------------------------------
# AUD-1 (V5): the default-configuration timeout window of the classifier
# ---------------------------------------------------------------------------
# The AscendStore connector never exports ASCEND_TRANSFER_TIMEOUT (only the p2p
# connectors do), so the pinned Mooncake Ascend direct transport keeps its own
# per-attempt default (transfer_executor_base.h:55, 10000 ms) and retries
# kTransferRetryTimes = 2 times: a timeout-class failure returns after about
# 20 s with its native transfer possibly still running. The classifier's bound
# must therefore never exceed that transport default, whatever the HCCL-derived
# fallback of get_transfer_timeout_value() says (33064 ms with default HCCL
# knobs, i.e. above the whole retry budget).
PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS = 10_000.0
PINNED_MOONCAKE_RETRY_ATTEMPTS = 2
DEFAULT_CONFIG_WINDOW_S = (10.0, 20.0, 32.0)


def test_default_configuration_bound_covers_the_transport_timeout_window(monkeypatch):
    """With ASCEND_TRANSFER_TIMEOUT unset the classifier bound must be <= the
    transport's real per-attempt timeout (10 s), and a failed GET that took a
    timeout-window duration must be classified unknown. A definite fast failure
    stays terminal."""
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    bound_s = mooncake_backend._transfer_timeout_s()
    retry_budget_s = PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0 * PINNED_MOONCAKE_RETRY_ATTEMPTS
    assert bound_s <= PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0, (
        f"the default classifier bound {bound_s:.3f} s is above the pinned "
        f"transport's per-attempt timeout {PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0:.3f} s"
    )
    for elapsed_s in DEFAULT_CONFIG_WINDOW_S:
        assert mooncake_backend.writer_state_unknown([-800], elapsed_s) is True, (
            f"a failed GET of {elapsed_s:.1f} s (inside the {retry_budget_s:.1f} s "
            "two-attempt transport budget) was classified terminal"
        )
    assert mooncake_backend.writer_state_unknown([-800], 0.05) is False


def test_backend_classifies_a_default_config_timeout_as_unknown(monkeypatch):
    """The real backend path with the environment unset: a failed GET whose
    measured duration is inside the pinned transport's timeout window reports
    the writer state as unknown."""
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = _FakeMooncake([-800])
    calls = {"n": 0}

    def fake_clock():
        calls["n"] += 1
        return 100.0 if calls["n"] == 1 else 112.0  # the GET took 12 s

    monkeypatch.setattr(mooncake_backend.time, "perf_counter", fake_clock)
    assert backend.get_with_writer_state(["k"], [[1]], [[8]]) == ([-800], True)


def test_default_config_timeout_keeps_the_claim_and_publishes_no_record(engine_factory, monkeypatch, caplog):
    """One rank's GET fails after 12 s with ASCEND_TRANSFER_TIMEOUT unset: inside
    the pinned transport's retry budget. Through the REAL default-configuration
    classifier this is an unknown writer state, so the connector publishes no
    finished record, the scheduler quarantines the claim permanently, no block
    of the claim is freed or reused, and later store hits are served locally."""
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    engine = engine_factory("repair")
    seed_store(engine)
    free0 = engine.free_blocks()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    engine.store.behaviour = codes_leaving_unwritten(request, 1)
    elapsed_s = {"value": 12.0}

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        codes = self.get(keys, addrs, sizes)
        return codes, mooncake_backend.writer_state_unknown(codes, elapsed_s["value"])

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)

    with caplog.at_level(logging.ERROR):
        engine.step(track=[request])  # the load is admitted and its GET fails
    statement_step = engine.last_connector_output
    assert not statement_step.finished_recving, (
        "a failed GET inside the pinned transport's timeout window published a "
        "finished record: its claim may be recycled while the native transfer runs"
    )
    statements = [a for a in statement_step.load_attestations if not a.terminal]
    assert len(statements) == 1 and statements[0].request_id == request.request_id
    assert "unknown transport writer state" in caplog.text
    engine.step(track=[request])  # nothing left to settle
    claim = parked(engine, request)
    assert claim.permanent
    assert len(claim.blocks) == CLAIM_BLOCKS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    # No block of the claim is in the pool or the prefix cache afterwards.
    block_pool = engine.scheduler.kv_cache_manager.block_pool
    assert block_pool.get_num_free_blocks() == engine.free_blocks()
    for block in claim.blocks:
        assert block.ref_cnt == 1
        assert block.prev_free_block is None and block.next_free_block is None
    settle(engine, free0 - CLAIM_BLOCKS)
    # A later store hit is computed locally, never hands out a claim block.
    engine.store.behaviour = healthy_get
    gets = len(engine.store.get_calls)
    other = engine.request("consumer-b", consumer_tokens(PREFIX_B, 6))
    engine.step(track=[other])
    assert other.status == RequestStatus.RUNNING
    assert set(engine.block_ids(other)).isdisjoint(block.block_id for block in claim.blocks)
    assert_recomputed_locally(engine, other)
    assert len(engine.store.get_calls) == gets
    assert parked(engine, request) is claim
