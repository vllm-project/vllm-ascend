# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Supported-pin compatibility for the AscendStore load-lifetime layer.

The supported vLLM Core pins predate the selective-recovery evidence contract
(KVLoadAttestation / KVLoadFailureReport and the load_attestations channel)
and the terminal receive attempt-identity contract
(finished_recving_generations / supports_attempt_terminal_identity).  This
module runs on EVERY pin and pins what must hold there:

* the AscendStore modules import and the default fail/recompute paths run;
* an explicit repair policy without the evidence contract fails closed;
* the Mooncake writer-state classifier releases only on result codes the
  pinned source proves pre-submission or post-completion, never on elapsed
  time or on key-not-found alone in a mixed batch;
* a receive that failed with an unknown transport writer state on a Core
  that cannot express permanent quarantine fails closed: no finished or
  failed receive record is published and the worker stops the engine, so
  the possibly-live writer's claim blocks stay out of the allocator.
"""

from __future__ import annotations

import importlib
import time
from types import MethodType
from typing import Any

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    BLOCK,
    PREFIX_A,
    RequestStatus,
    consumer_tokens,
    expected_block_values,
    seed_store,
)
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    engine_factory as _engine_factory,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import writer_state_getter
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    evidence_contract_available,
    quarantine_contract_available,
    terminal_identity_contract_available,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence import evidence_enabled

pytestmark = [pytest.mark.cpu_test]

# Re-export the liveness harness fixture (ruff cannot see fixture injection).
engine_factory = _engine_factory

CLAIM_BLOCKS = len(PREFIX_A) // BLOCK

PRODUCTION_MODULES = (
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend",
)


def test_production_modules_import_on_supported_pins():
    for module in PRODUCTION_MODULES:
        assert importlib.import_module(module) is not None


def test_evidence_gate_on_supported_pins():
    kwargs = dict(
        contract_importable=evidence_contract_available(),
        num_prefix_cacheable_groups=1,
        num_kv_cache_groups=1,
        use_hybrid=False,
        use_layerwise=False,
    )
    # The default fail/recompute policies never activate the evidence path.
    assert evidence_enabled("fail", **kwargs) is False
    assert evidence_enabled("recompute", **kwargs) is False
    if evidence_contract_available():
        assert evidence_enabled("repair", **kwargs) is True
    else:
        with pytest.raises(RuntimeError, match="requires the vLLM v1 structured"):
            evidence_enabled("repair", **kwargs)


def test_terminal_identity_opt_in_matches_the_core_contract():
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    assert connector.supports_attempt_terminal_identity is terminal_identity_contract_available()


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_default_policies_run_an_async_load(engine_factory, policy):
    engine = engine_factory(policy)
    seed_store(engine)
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))

    engine.step(track=[request])  # the external load is admitted and completes
    assert len(engine.store.get_calls) == 1
    for block in range(CLAIM_BLOCKS):
        assert engine.block_values(request, block) == expected_block_values(engine, PREFIX_A, block)

    engine.run_until_gone(request)
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert len(engine.store.get_calls) == 1


def _uncertain_writer_get(keys, addrs, sizes, *, memory_location=None):
    """A GET whose transport writer state is unknown (timeout-class)."""
    return [-1102] + [0] * (len(keys) - 1), True


@pytest.mark.skipif(
    quarantine_contract_available(),
    reason="a contract-present Core quarantines the claim instead of stopping the engine",
)
def test_async_receive_with_unknown_writer_fails_closed_without_quarantine(engine_factory):
    engine = engine_factory("recompute")
    seed_store(engine)
    free0 = engine.free_blocks()
    engine.store.get_with_writer_state = MethodType(
        lambda self, keys, addrs, sizes, *, memory_location=None: _uncertain_writer_get(keys, addrs, sizes),
        engine.store,
    )
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))

    with pytest.raises(RuntimeError, match="unknown transport writer state"):
        engine.step(track=[request])

    # No terminal record may be published for the uncertain receive: neither
    # finished_recving nor failed_recving (the failure arm would release the
    # claim through the scheduler).
    thread = engine.pool.kv_recv_thread
    assert thread.finished_requests == set()
    assert thread.failed_requests == set()
    # The claim still holds its blocks and the request still waits for it.
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS
    assert request.request_id in engine.scheduler.connector.connector_scheduler._async_loading_req_ids

    # The worker keeps failing closed on every later step until a restart.
    with pytest.raises(RuntimeError, match="unknown transport writer state"):
        engine.step(track=[request])
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS


@pytest.mark.parametrize("codes, uncertain, raises", [([-704], False, False), ([-800], True, True), (None, True, True)])
def test_sync_load_path_fails_the_worker_on_an_unknown_writer_state(engine_factory, codes, uncertain, raises):
    engine = engine_factory("recompute")
    pool = engine.pool
    pool.m_store.get_with_writer_state = lambda keys, addrs, sizes, **_: (codes, uncertain)
    if raises:
        with pytest.raises(RuntimeError, match="Restart the engine"):
            pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]])
    else:
        assert pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]]) == codes


class _FakeMooncake:
    def __init__(self, codes, sleep_s=0.0, raises=False):
        self.codes, self.sleep_s, self.raises = codes, sleep_s, raises

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        time.sleep(self.sleep_s)
        if self.raises:
            raise RuntimeError("binding raised")
        return self.codes


def _backend(fake):
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = fake
    return backend


@pytest.mark.parametrize(
    "fake, expected",
    [
        # A fast TRANSFER_FAIL is still a submitted transfer: the pinned
        # client has no cancel/join API, so duration proves nothing.
        (_FakeMooncake([-800, 4096]), ([-800, 0], True)),
        (_FakeMooncake([-800]), ([-800], True)),
        # Pre-submission failures never started a writer for that key.
        (_FakeMooncake([-704, 4096]), ([-704, 0], False)),
        (_FakeMooncake([-600, -702, -704, -710]), ([-600, -702, -704, -710], False)),
        # Reported only after the transfer completed: writer stopped.
        (_FakeMooncake([-801, 0]), ([-801, 0], False)),
        (_FakeMooncake([-707, 0]), ([-707, 0], False)),
        # An error class the pinned source does not prove pre-submission.
        (_FakeMooncake([-1102, 4096]), ([-1102, 0], True)),
        # One uncertain key makes the whole batch uncertain.
        (_FakeMooncake([-704, -800]), ([-704, -800], True)),
        (_FakeMooncake([8192, 8192], sleep_s=0.12), ([0, 0], False)),
        (_FakeMooncake([], raises=True), (None, True)),
    ],
    ids=[
        "quick-transfer-fail-with-success",
        "quick-transfer-fail",
        "never-submitted-with-success",
        "all-never-submitted",
        "checksum-mismatch",
        "lease-expired",
        "unproven-error-class",
        "mixed-never-submitted-and-transfer-fail",
        "slow-success",
        "binding-raised",
    ],
)
def test_backend_classifies_a_failed_get_by_result_code_not_duration(fake, expected):
    # One result per requested key: mixed-outcome scenarios request as many
    # keys as the fake returns codes for.
    count = max(1, len(fake.codes))
    keys = [f"k{index}" for index in range(count)]
    addrs = [[index + 1] for index in range(count)]
    # A positive result is a byte count: give it a destination of that size so
    # it is a complete read, not a short read.
    sizes = [[code if code > 0 else 8] for code in fake.codes] or [[8]]
    assert _backend(fake).get_with_writer_state(keys, addrs, sizes) == expected


def test_backend_does_not_release_an_unsubmitted_store_as_a_failure():
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = True
    backend._store_initialized = False
    backend.store = _FakeMooncake([-800])
    # Lazy init has not run: the GET never reaches the store, so no writer
    # can exist. This is the one non-result path that is proven terminal.
    assert backend.get_with_writer_state(["k"], [[1]], [[8]]) == (None, False)


def test_backend_result_classifier_table():
    unknown = mooncake_backend.writer_state_unknown
    assert unknown([0, 0]) is False
    assert unknown([]) is False
    assert unknown([-600, -702, -704, -710]) is False
    assert unknown([-801, -707]) is False
    assert unknown([-800]) is True
    assert unknown([-1102]) is True
    assert unknown([-704, -800]) is True
    assert unknown(None) is True


def test_backend_result_classifier_ignores_elapsed_time():
    # The removed 10 s heuristic must not come back through a duration-based
    # branch: the same code has the same disposition for any call duration.
    assert mooncake_backend.writer_state_unknown([-800]) is True
    assert mooncake_backend.writer_state_unknown([-801]) is False
    assert mooncake_backend.writer_state_unknown([-704]) is False


def test_a_store_double_without_the_classifier_takes_the_plain_get_path():
    """A duck-typed store double auto-creates any attribute; the writer-state
    probe must not take that attribute for the real classifier (a MagicMock
    call returns a mock, not a (codes, writer_unknown) tuple). Instance-level
    injection and a class-level declaration must both still be honoured."""
    from unittest.mock import MagicMock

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
