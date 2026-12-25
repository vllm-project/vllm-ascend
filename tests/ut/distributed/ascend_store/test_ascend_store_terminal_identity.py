# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""AscendStore terminal receive attempt identity (G1/G2) on a contract-present Core.

Real components on CPU: the Core `Scheduler`, the AscendStore connector in
both roles, the live receive thread, the real `KVOutputAggregator` and the
Core `MultiConnector`.  The connector opts into
`supports_attempt_terminal_identity` only when the Core declares the
contract, captures the scheduler-assigned generation from the attempt's
`LoadSpec` at dispatch, and emits `finished_recving_generations` only with
the actual finished receive.  The scheduler validates the generation before
releasing or promoting anything.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    BLOCK,
    PREFIX_A,
    PREFIX_B,
    RequestStatus,
    blocked_get,
    consumer_tokens,
    finish,
    healthy_get,
    seed_store,
)
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    engine_factory as _engine_factory,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    evidence_contract_available,
    terminal_identity_contract_available,
)

pytestmark = [
    pytest.mark.cpu_test,
    pytest.mark.skipif(
        not (evidence_contract_available() and terminal_identity_contract_available()),
        reason="requires the vLLM v1 evidence and terminal-identity contracts",
    ),
]

# Re-export the liveness harness fixture (ruff cannot see fixture injection).
engine_factory = _engine_factory

CLAIM_BLOCKS = len(PREFIX_A) // BLOCK


def _with_extra_rank(engine, output_factory):
    """Aggregate a synthesized second rank beside the real worker output."""
    aggregate = engine.aggregator.aggregate

    def wrapped(outputs, **kwargs):
        extra = output_factory()
        if extra is None:
            return aggregate(outputs, **kwargs)
        return aggregate(list(outputs) + [extra], **kwargs)

    engine.aggregator.aggregate = wrapped
    return aggregate


def _terminal(req_id: str, generation: int | None) -> ModelRunnerOutput:
    kwargs: dict[str, Any] = {"finished_recving": {req_id}}
    if generation is not None:
        kwargs["finished_recving_generations"] = {req_id: generation}
    return ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput(**kwargs))


def test_stale_terminal_generation_does_not_promote_the_new_attempt(engine_factory):
    """G1 after G2: a terminal naming the retired attempt cannot promote the
    request's new external load; the real G2 terminal then does."""
    engine = engine_factory("recompute")
    seed_store(engine)

    first = engine.request("X", consumer_tokens(PREFIX_A, 9001))
    engine.step(track=[first])
    g1 = engine.scheduler._req_transfer_generation["X"]
    engine.run_until_gone(first)
    assert first.status == RequestStatus.FINISHED_LENGTH_CAPPED
    engine.step()
    free0 = engine.free_blocks()

    gate, entered = threading.Event(), threading.Event()
    engine.store.behaviour = blocked_get(gate, entered)
    second = engine.request("X", consumer_tokens(PREFIX_B, 9002))
    engine.step(recv_progress=False, track=[second])
    assert entered.wait(timeout=10)
    g2 = engine.scheduler._req_transfer_generation["X"]
    assert g2 != g1
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS

    # A stale G1 terminal for the same request ID arrives while G2 is in flight.
    restore = _with_extra_rank(engine, lambda: _terminal("X", g1))
    engine.step(recv_progress=False, track=[second])
    engine.aggregator.aggregate = restore
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS
    assert second.request_id in engine.scheduler.connector.connector_scheduler._async_loading_req_ids

    # The real G2 terminal carries the current generation and promotes it.
    engine.store.behaviour = healthy_get
    gate.set()
    engine.step(track=[second])
    engine.step(track=[second])
    assert second.status == RequestStatus.RUNNING
    finish(engine, second)
    assert second.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_missing_generation_on_opted_in_connector_fails_closed(engine_factory):
    """An opted-in connector's terminal without the attempt identity is
    ambiguous: the scheduler releases/promotes nothing until the real
    generation arrives."""
    engine = engine_factory("recompute")
    seed_store(engine)
    gate, entered = threading.Event(), threading.Event()
    engine.store.behaviour = blocked_get(gate, entered)
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))
    engine.step(recv_progress=False, track=[request])
    assert entered.wait(timeout=10)
    free0 = engine.free_blocks()

    restore = _with_extra_rank(engine, lambda: _terminal("X", None))
    engine.step(recv_progress=False, track=[request])
    engine.aggregator.aggregate = restore
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0
    assert request.request_id in engine.scheduler.connector.connector_scheduler._async_loading_req_ids

    engine.store.behaviour = healthy_get
    gate.set()
    engine.step(track=[request])
    engine.step(track=[request])
    assert request.status == RequestStatus.RUNNING
    finish(engine, request)
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_aborted_in_flight_load_waits_for_the_matching_generation(engine_factory):
    """Aborting a request with an in-flight load keeps its blocks until the
    attempt's own terminal generation arrives; a stale generation frees
    nothing and the matching one frees exactly once."""
    engine = engine_factory("recompute")
    seed_store(engine)
    gate, entered = threading.Event(), threading.Event()
    engine.store.behaviour = blocked_get(gate, entered)
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))
    engine.step(recv_progress=False, track=[request])
    assert entered.wait(timeout=10)
    generation = engine.scheduler._req_transfer_generation["X"]
    free0 = engine.free_blocks()

    engine.scheduler.finish_requests("X", RequestStatus.FINISHED_ABORTED)
    assert request.request_id in engine.scheduler._aborted_kv_loads
    assert engine.free_blocks() == free0

    restore = _with_extra_rank(engine, lambda: _terminal("X", generation + 1000))
    engine.step(recv_progress=False, track=[request])
    engine.aggregator.aggregate = restore
    assert request.request_id in engine.scheduler._aborted_kv_loads
    assert engine.free_blocks() == free0

    engine.store.behaviour = healthy_get
    gate.set()
    engine.step(track=[request])
    assert request.request_id not in engine.scheduler._aborted_kv_loads
    assert request.request_id not in engine.scheduler.requests
    assert engine.free_blocks() == free0 + CLAIM_BLOCKS
    # A duplicate terminal after the release is inert.
    engine.step(track=[request])
    assert engine.free_blocks() == free0 + CLAIM_BLOCKS


def test_deferred_dispatch_cancelled_before_writer_starts(engine_factory):
    """A deferred async load aborted before the fence never starts a writer:
    its blocks are freed with no terminal, and the request ID is reusable."""
    engine = engine_factory("recompute")
    seed_store(engine)
    engine.scheduler.defer_async_loads = True
    # An in-flight step (sched_step_seq ahead of processed_step_seq) makes the
    # admission defer its update_state_after_alloc to the fence step.
    engine.scheduler.sched_step_seq += 1
    free0 = engine.free_blocks()
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))
    engine.scheduler.schedule()
    assert "X" in engine.scheduler.deferred_loads
    connector_scheduler = engine.scheduler.connector.connector_scheduler
    assert "X" in connector_scheduler._transfer_generations
    gets = len(engine.store.get_calls)

    engine.scheduler.finish_requests("X", RequestStatus.FINISHED_ABORTED)
    engine.step()  # the next schedule drains the cancelled admission
    assert request.request_id not in engine.scheduler.requests
    assert not engine.scheduler.deferred_loads
    assert not engine.scheduler._aborted_kv_loads
    assert len(engine.store.get_calls) == gets
    assert "X" not in connector_scheduler._transfer_generations
    assert engine.free_blocks() == free0

    # The same ID is reusable and gets a fresh generation.
    engine.scheduler.defer_async_loads = False
    reused = engine.request("X", consumer_tokens(PREFIX_A, 9002))
    engine.step(track=[reused])
    engine.step(track=[reused])
    assert reused.status == RequestStatus.RUNNING
    assert "X" in engine.scheduler._req_transfer_generation
    finish(engine, reused)
    assert reused.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_duplicate_rank_vote_does_not_complete_the_exact_quorum():
    """A duplicate report from one rank is one voter, not a second vote; the
    quorum completes only with the expected distinct ranks and unanimous
    generations."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    silent = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
    rank0 = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={"r"}, finished_recving_generations={"r": 7})
    )
    rank1 = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={"r"}, finished_recving_generations={"r": 7})
    )

    first = aggregator.aggregate([rank0, silent]).kv_connector_output
    assert not first.finished_recving
    # The same rank reports again: no new vote, no quorum.
    duplicate = aggregator.aggregate([rank0, silent]).kv_connector_output
    assert not duplicate.finished_recving
    # The second distinct rank completes the exact quorum with unanimous 7.
    done = aggregator.aggregate([rank0, rank1]).kv_connector_output
    assert done.finished_recving == {"r"}
    assert done.finished_recving_generations == {"r": 7}


@pytest.mark.parametrize(
    "second_generation",
    [None, 8],
    ids=["missing-generation", "conflicting-generation"],
)
def test_quorum_with_ambiguous_generation_emits_no_identity(second_generation):
    """A missing or conflicting per-rank generation completes the receive
    count but omits the identity, so an opted-in scheduler fails closed."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(finished_recving={"r"}, finished_recving_generations={"r": 7})
    )
    rank1_output: dict[str, Any] = {"finished_recving": {"r"}}
    if second_generation is not None:
        rank1_output["finished_recving_generations"] = {"r": second_generation}
    rank1 = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput(**rank1_output))
    done = aggregator.aggregate([rank0, rank1]).kv_connector_output
    assert done.finished_recving == {"r"}
    assert not done.finished_recving_generations


def test_multi_connector_requires_every_child_to_opt_in():
    """The real MultiConnector opts in only when every child does: a mixed
    legacy/new topology stays legacy; two opted-in AscendStore children opt in."""
    connector = AscendStoreConnector.__new__(AscendStoreConnector)

    class LegacyChild:
        pass

    multi = MultiConnector.__new__(MultiConnector)
    multi._connectors = [connector, LegacyChild()]
    assert multi.supports_attempt_terminal_identity is False
    multi._connectors = [connector]
    assert multi.supports_attempt_terminal_identity is True
    multi._connectors = [connector, AscendStoreConnector.__new__(AscendStoreConnector)]
    assert multi.supports_attempt_terminal_identity is True
    multi._connectors = []
    assert multi.supports_attempt_terminal_identity is False
    # Range-routed topologies still require every child: the capability is
    # not relaxed by the range load policy.
    multi._range_load = True
    multi._connectors = [connector, LegacyChild()]
    assert multi.supports_attempt_terminal_identity is False
    multi._connectors = [connector, AscendStoreConnector.__new__(AscendStoreConnector)]
    assert multi.supports_attempt_terminal_identity is True
