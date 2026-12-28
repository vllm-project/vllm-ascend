# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Lifetime of an external KV claim around the background GET of AscendStore.

Real components on CPU: the Core ``Scheduler`` (the V1 mode,
``async_scheduling=False``), the AscendStore scheduler and worker roles, the
live ``KVCacheStoreRecvingThread``, ``KVOutputAggregator``, and a scripted
store standing in for the Mooncake transport. The scenarios pin the three
transitions a load failure must keep apart: the request's own disposition,
ownership of the claim's blocks, and the terminal record that releases them.

A GET that failed with a result code which does not prove the native writer
stopped (TRANSFER_FAIL, an unproven error class, or a binding exception)
must publish no ``finished_recving``: it states the fact with a
non-terminal attestation, the scheduler quarantines the claim for the rest
of the engine's life and holds new async loads. A result code the pinned
source proves pre-submission or post-completion keeps today's path.
"""

from __future__ import annotations

import logging
import threading
import time
from types import MethodType
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1 import outputs as _vllm_outputs
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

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
    block_hash_to_str,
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
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    evidence_contract_available,
    terminal_identity_contract_available,
)

# The pytest fixture of the harness module, re-exported for this module.
engine_factory = _engine_factory

KVLoadAttestation: Any = getattr(_vllm_outputs, "KVLoadAttestation", None)

pytestmark = [
    pytest.mark.cpu_test,
    pytest.mark.skipif(
        not (evidence_contract_available() and terminal_identity_contract_available()),
        reason="requires the vLLM v1 evidence and terminal-identity contracts",
    ),
]

BOUND = getattr(Scheduler, "ASYNC_REPORT_MAX_DEFERRAL_STEPS", 0)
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


def test_late_peer_rank_releases_the_bound_expired_claim_through_the_connector(engine_factory):
    """TP=2 shape: rank A (the real worker) reports a failed block and its
    record; rank B (a silent second rank through the real aggregator) returns
    only after the liveness bound. Green on arrival: end-to-end coverage of
    the Core fix with the real connector, thread and aggregator."""
    engine = engine_factory("repair")
    # This test pins the terminal-generation release after the step bound;
    # the 30 s wall-clock floor is covered by the Core liveness tests.
    engine.scheduler.ASYNC_REPORT_MAX_DEFERRAL_SECONDS = 0.0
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
        KVConnectorOutput(
            finished_recving={request.request_id},
            finished_recving_generations={
                request.request_id: engine.scheduler._req_transfer_generation[request.request_id]
            },
        )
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
    generation = engine.scheduler._req_transfer_generation[request.request_id]
    attestation = KVLoadAttestation(
        request_id=request.request_id,
        expected_objects=CLAIM_BLOCKS,
        loaded_objects=CLAIM_BLOCKS,
        failed_objects=0,
        certification="sha256",
        certified_objects=CLAIM_BLOCKS,
        certification_failures=0,
        terminal=True,
        transfer_generation=generation,
        source_rank=1,
    )
    return ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(
            finished_recving={request.request_id},
            finished_recving_generations={request.request_id: generation},
            load_attestations=[attestation],
        )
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


def test_real_classifier_failed_get_keeps_the_claim_and_publishes_no_record(engine_factory, caplog):
    """Through the REAL backend classifier a FILE_READ_FAIL/TRANSFER_FAIL
    result is not proof that the transport writer stopped, so the connector
    publishes no finished record, the scheduler quarantines the claim
    permanently, no block of the claim is freed or reused, and later store
    hits are served locally."""
    engine = engine_factory("repair")
    seed_store(engine)
    free0 = engine.free_blocks()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    engine.store.behaviour = codes_leaving_unwritten(request, 1)

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        codes = self.get(keys, addrs, sizes)
        return codes, mooncake_backend.writer_state_unknown(codes)

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)

    with caplog.at_level(logging.ERROR):
        engine.step(track=[request])  # the load is admitted and its GET fails
    statement_step = engine.last_connector_output
    assert not statement_step.finished_recving, (
        "a failed GET that may still have a native writer published a finished "
        "record: its claim may be recycled while the native transfer runs"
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


@pytest.mark.parametrize(
    "code, terminal, delay, whole",
    [
        (-800, False, 0.0, False),
        (-800, False, 0.05, False),
        (-800, False, 0.0, True),
        (-1102, False, 0.0, False),
        (-704, True, 0.0, False),
        (-600, True, 0.0, False),
        (-801, True, 0.0, False),
        (-707, True, 0.0, False),
    ],
    ids=[
        "quick-partial-transfer-fail",
        "delayed-partial-transfer-fail",
        "whole-transfer-fail",
        "file-read-fail-unproven",
        "never-submitted-object-not-found",
        "never-submitted-invalid-params",
        "terminal-checksum-mismatch",
        "terminal-lease-expired",
    ],
)
def test_real_classifier_releases_only_after_a_proven_terminal(engine_factory, code, terminal, delay, whole):
    """The real MooncakeBackend classifier drives the real connector/thread/
    aggregator. A result code the pinned source proves terminal (success or a
    pre-submission/terminal-failure code) keeps today's recompute path and
    frees the claim; an uncertain transfer failure quarantines the claim and
    never lets a block be reused, regardless of how quickly it returned or
    whether the failure was partial or whole."""
    engine = engine_factory("recompute")
    seed_store(engine)
    free0 = engine.free_blocks()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))
    suffix = block_hash_to_str(request.block_hashes[1])

    def behaviour(keys):
        if delay:
            time.sleep(delay)
        if whole:
            return [code] * len(keys)
        return [code if key.endswith(suffix) else 0 for key in keys]

    engine.store.behaviour = behaviour

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        codes = self.get(keys, addrs, sizes)
        return codes, mooncake_backend.writer_state_unknown(codes)

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)
    engine.step(track=[request])

    if terminal:
        assert not engine.scheduler._parked_async_claims
        assert_recomputed_locally(engine, request)
        assert engine.free_blocks() == free0
        return

    engine.step(track=[request])
    claim = parked(engine, request)
    assert claim.permanent
    assert len(claim.blocks) == CLAIM_BLOCKS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    assert_recomputed_locally(engine, request)
    settle(engine, free0 - CLAIM_BLOCKS)


def test_uncertain_writer_malformed_cardinality_keeps_claim_and_publishes_no_record(engine_factory, caplog):
    """A malformed per-key result array from a writer-uncertain GET must not
    crash the receive thread into publishing a terminal failure record. The
    claim stays permanently quarantined and the request recomputes locally."""
    engine = engine_factory("repair")
    seed_store(engine)
    free0 = engine.free_blocks()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        return [], True

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)
    with caplog.at_level(logging.ERROR):
        engine.step(track=[request])
    statement_step = engine.last_connector_output
    assert not statement_step.finished_recving
    statements = [a for a in statement_step.load_attestations if not a.terminal]
    assert len(statements) == 1 and statements[0].request_id == request.request_id
    assert statements[0].expected_objects == CLAIM_BLOCKS
    assert statements[0].loaded_objects == 0
    assert statements[0].failed_objects == CLAIM_BLOCKS
    assert "unknown transport writer state" in caplog.text
    engine.step(track=[request])
    claim = parked(engine, request)
    assert claim.permanent
    assert len(claim.blocks) == CLAIM_BLOCKS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    assert_recomputed_locally(engine, request)
    settle(engine, free0 - CLAIM_BLOCKS)


def test_malformed_cardinality_rank_and_healthy_peer_through_aggregator(engine_factory):
    """TP=2 shape: rank A's writer-uncertain malformed result cannot be turned
    into a terminal failure by a thread crash; a healthy rank B record in the
    same aggregate still leaves rank A's claim quarantined and unreleased."""
    engine = engine_factory("repair")
    seed_store(engine)
    free0 = engine.free_blocks()
    request = engine.request("consumer-a", consumer_tokens(PREFIX_A, 5))

    def get_with_writer_state(self, keys, addrs, sizes, *, memory_location=None):
        return [0], True

    engine.store.get_with_writer_state = MethodType(get_with_writer_state, engine.store)
    peer_calls = {"n": 0}

    def peer_output():
        peer_calls["n"] += 1
        if peer_calls["n"] == 1:
            return healthy_rank_record(engine, request)
        return None

    peer_rank(engine, peer_output)
    engine.step(track=[request])
    engine.step(track=[request])
    claim = parked(engine, request)
    assert claim.permanent
    assert len(claim.blocks) == CLAIM_BLOCKS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS - live_blocks(engine, request)
    assert not engine.scheduler.recovery_plans
    assert_recomputed_locally(engine, request)
    settle(engine, free0 - CLAIM_BLOCKS)
